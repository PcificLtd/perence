//! Perence tool request routing and lossless JSON schema structural lookahead planner.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default Perence release bundle version when a caller omits an explicit release.
pub const DEFAULT_TOOL_RELEASE: &str = "2.0.0";

const HEADER_TOOL: &str = "x-perence-tool";
const HEADER_RELEASE: &str = "x-perence-release";

// Exact frozen system-prompt opening markers from Perence v2.0.0 release bundles.
const PLANNER_MARKER: &str = "System prompt: tool-alpha.";
const PLANNER_PRICE_MARKER: &str = "System prompt: tool-beta.";
const REVIEWER_MARKER: &str = "System prompt: tool-gamma.";
const REVIEWER_FAQ_MARKER: &str = "System prompt: tool-delta.";
const CHAT_ASSISTANT_MARKER: &str = "System prompt: tool-chat,";
/// `tool-price` and `tool-eval` share [`PLANNER_PRICE_MARKER`]; the judge continues so.
const PLANNER_PRICE_JUDGE_CONTINUATION: &str = "Your separate job is to evaluate";
const SUMMARY_PACK_MARKER: &str = "System prompt: tool-summary";

const PLANNER_PRICE_ID: &str = "tool-price";
const PLANNER_PRICE_JUDGE_ID: &str = "tool-eval";
const REVIEWER_FAQ_ID: &str = "tool-faq";
const SUMMARY_PACK_ID: &str = "doc-summary";

/// Tool ids of the 7 shipped PERENCE tools, each with its own `.q4state` prefix snapshot.
pub const DEFAULT_TOOL_IDS: [&str; 7] = [
    "planner",
    PLANNER_PRICE_ID,
    PLANNER_PRICE_JUDGE_ID,
    "reviewer",
    REVIEWER_FAQ_ID,
    "chat-assistant",
    SUMMARY_PACK_ID,
];

/// Known Perence AI tools plus extensible custom tool identifiers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ToolId {
    Planner,
    Reviewer,
    ChatAssistant,
    Custom(String),
}

impl ToolId {
    pub fn as_tool_id(&self) -> &str {
        match self {
            ToolId::Planner => "planner",
            ToolId::Reviewer => "reviewer",
            ToolId::ChatAssistant => "chat-assistant",
            ToolId::Custom(name) => name.as_str(),
        }
    }

    pub fn parse_tool_id(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return None;
        }
        match normalized.as_str() {
            "planner" => Some(ToolId::Planner),
            "reviewer" => Some(ToolId::Reviewer),
            "chat-assistant" | "chat_assistant" | "ask" => Some(ToolId::ChatAssistant),
            _ => {
                let dashed = normalized.replace('_', "-");
                let id = if DEFAULT_TOOL_IDS.contains(&dashed.as_str()) {
                    dashed
                } else {
                    normalized
                };
                Some(ToolId::Custom(id))
            }
        }
    }

    /// Whether this is one of the [`DEFAULT_TOOL_IDS`].
    pub fn is_production_tool(&self) -> bool {
        DEFAULT_TOOL_IDS.contains(&self.as_tool_id())
    }

    /// Shipped releases of a production tool, newest first; empty for other tools.
    pub fn known_releases(&self) -> &'static [&'static str] {
        match self.as_tool_id() {
            "planner" | "chat-assistant" => &["2.0.1", "2.0.0"],
            "reviewer" => &["2.0.2", "2.0.0"],
            PLANNER_PRICE_ID | PLANNER_PRICE_JUDGE_ID => &["2.0.1"],
            REVIEWER_FAQ_ID => &["2.0.2"],
            SUMMARY_PACK_ID => &["1.0.0"],
            _ => &[],
        }
    }

    /// The release assumed when only the system prompt names the tool:
    /// [`DEFAULT_TOOL_RELEASE`] if that release shipped, else the newest one.
    fn prompt_detected_release(&self) -> &'static str {
        let releases = self.known_releases();
        if releases.is_empty() || releases.contains(&DEFAULT_TOOL_RELEASE) {
            DEFAULT_TOOL_RELEASE
        } else {
            releases[0]
        }
    }
}

/// Resolved PERENCE tool + release routing hint for selecting a `.q4state` snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RequestToolHint {
    pub tool: ToolId,
    pub release: String,
}

impl RequestToolHint {
    pub fn new(tool: ToolId, release: impl Into<String>) -> Self {
        Self {
            tool,
            release: release.into(),
        }
    }

    /// Parses `x-perence-tool` and `x-perence-release` from HTTP request headers (case-insensitive).
    pub fn from_headers<'a, I>(headers: I) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let (tool, release) = extract_header_parts(headers);
        let tool = tool?;
        Some(Self {
            tool,
            release: release.unwrap_or_else(|| DEFAULT_TOOL_RELEASE.to_string()),
        })
    }

    /// Parses tool and release hints from an OpenAI chat completion request body
    /// (`metadata`, `extra_body`, `user`, or system message prefix fallback).
    pub fn from_openai_body(body: &Value) -> Option<Self> {
        let (explicit_tool, explicit_release) = extract_body_explicit_parts(body);
        if let Some(tool) = explicit_tool {
            return Some(Self {
                tool,
                release: explicit_release.unwrap_or_else(|| DEFAULT_TOOL_RELEASE.to_string()),
            });
        }
        let system_prompt = extract_system_prompt_from_body(body)?;
        let mut detected = Self::from_system_prompt(&system_prompt)?;
        if let Some(release) = explicit_release {
            detected.release = release;
        }
        Some(detected)
    }

    /// Detects a PERENCE tool from its frozen system prompt prefix markers.
    pub fn from_system_prompt(system_prompt: &str) -> Option<Self> {
        let trimmed = system_prompt.trim_start();
        let tool = if trimmed.starts_with(PLANNER_MARKER) {
            ToolId::Planner
        } else if let Some(rest) = trimmed.strip_prefix(PLANNER_PRICE_MARKER) {
            let id = if rest
                .trim_start()
                .starts_with(PLANNER_PRICE_JUDGE_CONTINUATION)
            {
                PLANNER_PRICE_JUDGE_ID
            } else {
                PLANNER_PRICE_ID
            };
            ToolId::Custom(id.to_string())
        } else if trimmed.starts_with(REVIEWER_MARKER) {
            ToolId::Reviewer
        } else if trimmed.starts_with(REVIEWER_FAQ_MARKER) {
            ToolId::Custom(REVIEWER_FAQ_ID.to_string())
        } else if trimmed.starts_with(CHAT_ASSISTANT_MARKER) {
            ToolId::ChatAssistant
        } else if trimmed.starts_with(SUMMARY_PACK_MARKER) {
            ToolId::Custom(SUMMARY_PACK_ID.to_string())
        } else {
            return None;
        };
        let release = tool.prompt_detected_release();
        Some(Self::new(tool, release))
    }

    /// Resolves the tool hint in strict priority order:
    /// HTTP headers > OpenAI body (`metadata` / `extra_body` / `user`) > system prompt heuristic.
    ///
    /// An explicit release from a higher-priority source (such as `x-perence-release`) is preserved
    /// even when the tool itself was inferred from a lower-priority source.
    pub fn resolve<'a, I>(
        headers: I,
        body: Option<&Value>,
        system_prompt: Option<&str>,
    ) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let (hdr_tool, hdr_release) = extract_header_parts(headers);
        let (body_tool, body_release) = body
            .map(extract_body_explicit_parts)
            .unwrap_or((None, None));

        let chosen_release = hdr_release.or(body_release);

        if let Some(tool) = hdr_tool.or(body_tool) {
            return Some(Self {
                tool,
                release: chosen_release.unwrap_or_else(|| DEFAULT_TOOL_RELEASE.to_string()),
            });
        }

        let prompt_hint = system_prompt
            .and_then(Self::from_system_prompt)
            .or_else(|| {
                body.and_then(extract_system_prompt_from_body)
                    .and_then(|s| Self::from_system_prompt(&s))
            });

        prompt_hint.map(|mut hint| {
            if let Some(release) = chosen_release {
                hint.release = release;
            }
            hint
        })
    }
}

fn non_empty_trimmed(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn extract_header_parts<'a, I>(headers: I) -> (Option<ToolId>, Option<String>)
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let mut tool = None;
    let mut release = None;
    for (name, value) in headers {
        if name.eq_ignore_ascii_case(HEADER_TOOL) {
            if let Some(parsed) = ToolId::parse_tool_id(value) {
                tool = Some(parsed);
            }
        } else if name.eq_ignore_ascii_case(HEADER_RELEASE)
            && let Some(rel) = non_empty_trimmed(value)
        {
            release = Some(rel);
        }
    }
    (tool, release)
}

fn extract_object_hint(
    obj: &serde_json::Map<String, Value>,
) -> (Option<ToolId>, Option<String>) {
    let tool = obj
        .get("perence_tool")
        .or_else(|| obj.get("tool"))
        .and_then(Value::as_str)
        .and_then(ToolId::parse_tool_id);
    let release = obj
        .get("perence_release")
        .or_else(|| obj.get("release"))
        .and_then(Value::as_str)
        .and_then(non_empty_trimmed);
    (tool, release)
}

fn extract_user_hint(user: &str) -> (Option<ToolId>, Option<String>) {
    let trimmed = user.trim();
    if let Some(rest) = trimmed
        .strip_prefix("perence:")
        .or_else(|| trimmed.strip_prefix("PERENCE:"))
    {
        let mut parts = rest.splitn(2, ':');
        let tool = parts.next().and_then(ToolId::parse_tool_id);
        let release = parts.next().and_then(non_empty_trimmed);
        return (tool, release);
    }
    if let Some(rest) = trimmed
        .strip_prefix("perence/")
        .or_else(|| trimmed.strip_prefix("PERENCE/"))
    {
        let mut parts = rest.splitn(2, '/');
        let tool = parts.next().and_then(ToolId::parse_tool_id);
        let release = parts.next().and_then(non_empty_trimmed);
        return (tool, release);
    }
    (None, None)
}

fn extract_body_explicit_parts(body: &Value) -> (Option<ToolId>, Option<String>) {
    let Some(root) = body.as_object() else {
        return (None, None);
    };

    let (meta_tool, meta_rel) = root
        .get("metadata")
        .and_then(Value::as_object)
        .map(extract_object_hint)
        .unwrap_or((None, None));
    let (extra_tool, extra_rel) = root
        .get("extra_body")
        .and_then(Value::as_object)
        .map(extract_object_hint)
        .unwrap_or((None, None));
    let (user_tool, user_rel) = root
        .get("user")
        .and_then(Value::as_str)
        .map(extract_user_hint)
        .unwrap_or((None, None));

    (
        meta_tool.or(extra_tool).or(user_tool),
        meta_rel.or(extra_rel).or(user_rel),
    )
}

fn extract_system_prompt_from_body(body: &Value) -> Option<String> {
    let messages = body.get("messages")?.as_array()?;
    for msg in messages {
        if msg.get("role").and_then(Value::as_str) != Some("system") {
            continue;
        }
        match msg.get("content") {
            Some(Value::String(s)) if !s.trim().is_empty() => return Some(s.clone()),
            Some(Value::Array(parts)) => {
                let mut combined = String::new();
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        combined.push_str(text);
                    }
                }
                if !combined.trim().is_empty() {
                    return Some(combined);
                }
            }
            _ => {}
        }
    }
    None
}

/// Expected JSON value category for a schema property, used only to open unambiguous delimiters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JsonValueKind {
    String,
    Number,
    Boolean,
    Array,
    Object,
    Any,
}

/// Ordered property specification inside a top-level JSON object schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonFieldSpec {
    pub name: String,
    pub value_kind: JsonValueKind,
}

impl JsonFieldSpec {
    pub fn new(name: impl Into<String>, value_kind: JsonValueKind) -> Self {
        Self {
            name: name.into(),
            value_kind,
        }
    }
}

/// Formatting preference for speculative JSON structural delimiters (auto-detected from prefix when possible).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonFormattingStyle {
    /// Standard single-line spaced JSON (`": "`, `", "`).
    Spaced,
    /// Compact JSON (`":"`, `","`).
    Compact,
    /// Pretty-printed multi-line JSON with `indent_spaces` spaces per nesting depth.
    Pretty { indent_spaces: usize },
}

impl Default for JsonFormattingStyle {
    fn default() -> Self {
        Self::Pretty { indent_spaces: 2 }
    }
}

/// Single property specification inside a recursive [`JsonSchemaNode::Object`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonObjectField {
    pub name: String,
    pub required: bool,
    pub schema: JsonSchemaNode,
}

/// Recursive JSON Schema AST used for lossless structural lookahead across arbitrary nesting depths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonSchemaNode {
    /// JSON object schema with ordered properties (`required` first, then remaining) and optional
    /// schema for dynamic keys (`additionalProperties`).
    Object {
        fields: Vec<JsonObjectField>,
        additional_properties: Option<Box<JsonSchemaNode>>,
    },
    /// JSON array schema with optional element schema (`items`).
    Array { items: Option<Box<JsonSchemaNode>> },
    /// Single unambiguous JSON literal value derived from `"const"` or a 1-element `"enum"`.
    Constant {
        kind: JsonValueKind,
        literal: String,
    },
    /// String value restricted to two or more options (`"enum": ["important", "minor", ...]`):
    /// the opening quote is unambiguous and a typed prefix completes once it matches one option.
    StringEnum(Vec<String>),
    /// Primitive or open-ended value (`string`, `number`/`integer`, `boolean`, or `any`/nullable).
    Primitive(JsonValueKind),
}

impl JsonSchemaNode {
    /// Parses a JSON Schema value recursively into a [`JsonSchemaNode`] tree.
    pub fn from_schema(schema: &Value) -> Self {
        let Some(obj) = schema.as_object() else {
            return Self::Primitive(JsonValueKind::Any);
        };

        if let Some(const_val) = obj.get("const")
            && let Some(node) = constant_node_from_value(const_val)
        {
            return node;
        }
        if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array)
            && enum_vals.len() == 1
            && let Some(node) = constant_node_from_value(&enum_vals[0])
        {
            return node;
        }
        if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array)
            && enum_vals.len() >= 2
            && let Some(options) = enum_vals
                .iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect::<Option<Vec<String>>>()
        {
            return Self::StringEnum(options);
        }

        let single_type = match obj.get("type") {
            Some(Value::String(ty)) => Some(ty.as_str()),
            Some(Value::Array(arr)) => {
                if arr.len() == 1 {
                    arr[0].as_str()
                } else {
                    // Multi-type union such as `["string", "null"]`: opener is ambiguous.
                    return Self::Primitive(JsonValueKind::Any);
                }
            }
            _ => None,
        };

        let inferred_type = single_type.or_else(|| {
            if obj.get("properties").is_some_and(Value::is_object)
                || obj
                    .get("additionalProperties")
                    .is_some_and(Value::is_object)
            {
                Some("object")
            } else if obj.get("items").is_some_and(Value::is_object) {
                Some("array")
            } else {
                None
            }
        });

        match inferred_type {
            Some("object") => {
                let mut fields = Vec::new();
                if let Some(props) = obj.get("properties").and_then(Value::as_object) {
                    let mut seen = std::collections::HashSet::with_capacity(props.len());
                    if let Some(required) = obj.get("required").and_then(Value::as_array) {
                        for req in required {
                            if let Some(name) = req.as_str()
                                && let Some(prop_schema) = props.get(name)
                                && seen.insert(name.to_string())
                            {
                                fields.push(JsonObjectField {
                                    name: name.to_string(),
                                    required: true,
                                    schema: Self::from_schema(prop_schema),
                                });
                            }
                        }
                    }
                    for (name, prop_schema) in props {
                        if seen.insert(name.clone()) {
                            fields.push(JsonObjectField {
                                name: name.clone(),
                                required: false,
                                schema: Self::from_schema(prop_schema),
                            });
                        }
                    }
                }

                let additional_properties = obj
                    .get("additionalProperties")
                    .filter(|v| v.is_object())
                    .map(|ap| Box::new(Self::from_schema(ap)));

                Self::Object {
                    fields,
                    additional_properties,
                }
            }
            Some("array") => {
                let items = obj
                    .get("items")
                    .filter(|v| v.is_object())
                    .map(|it| Box::new(Self::from_schema(it)));
                Self::Array { items }
            }
            Some("string") => Self::Primitive(JsonValueKind::String),
            Some("number") | Some("integer") => Self::Primitive(JsonValueKind::Number),
            Some("boolean") => Self::Primitive(JsonValueKind::Boolean),
            _ => Self::Primitive(JsonValueKind::Any),
        }
    }

    pub fn value_kind(&self) -> JsonValueKind {
        match self {
            Self::Object { .. } => JsonValueKind::Object,
            Self::Array { .. } => JsonValueKind::Array,
            Self::Constant { kind, .. } => *kind,
            Self::StringEnum(_) => JsonValueKind::String,
            Self::Primitive(kind) => *kind,
        }
    }
}

fn constant_node_from_value(val: &Value) -> Option<JsonSchemaNode> {
    let kind = match val {
        Value::String(_) => JsonValueKind::String,
        Value::Number(_) => JsonValueKind::Number,
        Value::Bool(_) => JsonValueKind::Boolean,
        Value::Null => JsonValueKind::Any,
        Value::Array(_) | Value::Object(_) => return None,
    };
    let literal = serde_json::to_string(val).ok()?;
    Some(JsonSchemaNode::Constant { kind, literal })
}

#[derive(Debug, Default)]
struct CachedPrefixScan {
    prefix: String,
    cursor: JsonLookaheadCursor,
    initialized: bool,
    total_bytes_scanned: usize,
}

impl CachedPrefixScan {
    fn sync_prefix(&mut self, prefix: &str) {
        if self.initialized
            && prefix.len() >= self.prefix.len()
            && prefix.as_bytes().starts_with(self.prefix.as_bytes())
        {
            let delta = &prefix[self.prefix.len()..];
            if !delta.is_empty() {
                self.cursor.advance(delta);
                self.prefix.push_str(delta);
                self.total_bytes_scanned += delta.len();
            }
        } else {
            self.cursor.reset();
            self.cursor.advance(prefix);
            self.prefix.clear();
            self.prefix.push_str(prefix);
            self.initialized = true;
            self.total_bytes_scanned += prefix.len();
        }
    }
}

#[derive(Default)]
struct ScanCache(std::sync::Mutex<CachedPrefixScan>);

impl ScanCache {
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, CachedPrefixScan> {
        match self.0.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl std::fmt::Debug for ScanCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScanCache(..)")
    }
}

impl Clone for ScanCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for ScanCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for ScanCache {}

/// Lightweight, 100%-lossless recursive speculative structural literal planner for JSON outputs.
///
/// Candidate tokens proposed here are verified identically to MTP by the target model, so any
/// mismatch is safely rejected at zero accuracy cost while exact structural matches skip decode steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonSchemaLookahead {
    fields: Vec<JsonFieldSpec>,
    root: JsonSchemaNode,
    default_style: JsonFormattingStyle,
    close_after_all_fields: bool,
    /// Also drafts likely (not forced) steps: an array's first element opener, `]` after one
    /// scalar element, and the next optional key once an optional key was written. Each guess
    /// is still verified, so a wrong one only costs the draft.
    eager: bool,
    /// Verbatim text the model is likely to copy, for suffix-matcher seeding.
    seeds: Vec<String>,
    cache: ScanCache,
}

impl JsonSchemaLookahead {
    pub fn new(fields: Vec<JsonFieldSpec>) -> Self {
        let obj_fields = fields
            .iter()
            .map(|spec| JsonObjectField {
                name: spec.name.clone(),
                required: true,
                schema: match spec.value_kind {
                    JsonValueKind::Object => JsonSchemaNode::Object {
                        fields: Vec::new(),
                        additional_properties: None,
                    },
                    JsonValueKind::Array => JsonSchemaNode::Array { items: None },
                    kind => JsonSchemaNode::Primitive(kind),
                },
            })
            .collect();
        Self {
            fields,
            root: JsonSchemaNode::Object {
                fields: obj_fields,
                additional_properties: None,
            },
            default_style: JsonFormattingStyle::default(),
            close_after_all_fields: true,
            eager: false,
            seeds: Vec::new(),
            cache: ScanCache::default(),
        }
    }

    pub fn from_property_names<S: Into<String>>(names: impl IntoIterator<Item = S>) -> Self {
        Self::new(
            names
                .into_iter()
                .map(|n| JsonFieldSpec::new(n, JsonValueKind::Any))
                .collect(),
        )
    }

    /// Builds a lookahead planner directly from a [`JsonSchemaNode::Object`] tree, preserving the
    /// exact declared field ordering inside `root`.
    pub fn from_root_schema(root: JsonSchemaNode) -> Option<Self> {
        let fields = match &root {
            JsonSchemaNode::Object { fields, .. } if !fields.is_empty() => fields
                .iter()
                .map(|f| JsonFieldSpec::new(f.name.clone(), f.schema.value_kind()))
                .collect(),
            _ => return None,
        };
        Some(Self {
            fields,
            root,
            default_style: JsonFormattingStyle::default(),
            close_after_all_fields: true,
            eager: false,
            seeds: Vec::new(),
            cache: ScanCache::default(),
        })
    }

    pub fn with_style(mut self, style: JsonFormattingStyle) -> Self {
        self.default_style = style;
        self
    }

    pub fn with_close_after_all_fields(mut self, close: bool) -> Self {
        self.close_after_all_fields = close;
        self
    }

    /// Enables drafting likely, not only forced, steps (see the `eager` field).
    pub fn with_eager_drafting(mut self, eager: bool) -> Self {
        self.eager = eager;
        self
    }

    /// Keeps the hints' seller quotes and gaps as [`Self::seed_fragments`].
    pub fn with_schema_hints(mut self, hints: &SchemaHints) -> Self {
        self.seeds = hints.seed_fragments();
        self
    }

    /// Verbatim text the model is likely to copy (seller quotes, Doc Summary gaps), for
    /// seeding a [`SuffixDraftMatcher`].
    pub fn seed_fragments(&self) -> Vec<String> {
        self.seeds.clone()
    }

    /// Builds a recursive lookahead planner from a JSON Schema object (`type == "object"` with `"properties"`).
    ///
    /// Properties listed in `"required"` are ordered first in their declared order, followed by
    /// any remaining properties from `"properties"`, recursively across nested objects and arrays.
    pub fn from_json_schema(schema: &Value) -> Option<Self> {
        let obj = schema.as_object()?;
        if let Some(ty) = obj.get("type").and_then(Value::as_str)
            && ty != "object"
        {
            return None;
        }
        let props = obj.get("properties")?.as_object()?;
        if props.is_empty() {
            return None;
        }

        let root = JsonSchemaNode::from_schema(schema);
        Self::from_root_schema(root)
    }

    /// Builds a recursive lookahead planner from an OpenAI `response_format` JSON object
    /// (`{"type": "json_schema", "json_schema": {"schema": {...}}}`).
    ///
    /// The Doc Summary `structured_summary` schema gets compact style and eager arrays,
    /// because its output is compact JSON whose `evidence` arrays usually hold one reference.
    pub fn from_response_format(response_format: &Value) -> Option<Self> {
        let rf = response_format.as_object()?;
        if let Some(ty) = rf.get("type").and_then(Value::as_str)
            && ty != "json_schema"
        {
            return None;
        }
        let json_schema = rf.get("json_schema").and_then(Value::as_object);
        let schema = json_schema
            .and_then(|js| js.get("schema"))
            .or_else(|| rf.get("schema"))?;
        let la = Self::from_json_schema(schema)?;
        let is_doc_summary = json_schema
            .and_then(|js| js.get("name"))
            .and_then(Value::as_str)
            == Some(SUMMARY_PACK_SCHEMA_NAME);
        Some(if is_doc_summary {
            la.with_style(JsonFormattingStyle::Compact)
                .with_eager_drafting(true)
        } else {
            la
        })
    }

    /// Alias for [`Self::propose_next_literal`].
    pub fn next_literal(&self, generated_prefix: &str) -> Option<String> {
        self.propose_next_literal(generated_prefix)
    }

    /// Post-MTP speculative lookahead: predicts the exact structural literal immediately following
    /// `generated_prefix` concatenated with a speculative `candidate_suffix`.
    ///
    /// Reuses the cached incremental scanner state for `generated_prefix` so repeated candidate
    /// evaluations do O(delta) work without mutating or re-scanning the committed prefix.
    pub fn next_literal_for_candidate(
        &self,
        generated_prefix: &str,
        candidate_suffix: &str,
    ) -> Option<String> {
        if !self.is_plannable() {
            return None;
        }
        if candidate_suffix.is_empty() {
            return self.propose_next_literal(generated_prefix);
        }
        let mut candidate_cursor = {
            let mut cache = self.cache.lock_inner();
            cache.sync_prefix(generated_prefix);
            cache.cursor.clone()
        };
        candidate_cursor.advance(candidate_suffix);
        self.propose_from_cursor(&candidate_cursor)
    }

    /// Proposes the next structural literal directly from an externally maintained
    /// [`JsonLookaheadCursor`] with zero prefix re-scanning.
    pub fn next_literal_from_cursor(&self, cursor: &JsonLookaheadCursor) -> Option<String> {
        if !self.is_plannable() {
            return None;
        }
        self.propose_from_cursor(cursor)
    }

    /// Proposes the next structural literal from an externally maintained [`JsonLookaheadCursor`]
    /// followed by a speculative `candidate_suffix` without mutating `cursor`.
    pub fn next_literal_from_cursor_with_candidate(
        &self,
        cursor: &JsonLookaheadCursor,
        candidate_suffix: &str,
    ) -> Option<String> {
        if !self.is_plannable() {
            return None;
        }
        if candidate_suffix.is_empty() {
            return self.propose_from_cursor(cursor);
        }
        let mut candidate = cursor.clone();
        candidate.advance(candidate_suffix);
        self.propose_from_cursor(&candidate)
    }

    /// Builds a compact-JSON planner for one XML tool-call parameter value whose schema is an
    /// object (with fields or `additionalProperties`) or an array.
    fn for_tool_parameter(root: JsonSchemaNode) -> Option<Self> {
        let fields = match &root {
            JsonSchemaNode::Object { fields, .. } => fields
                .iter()
                .map(|f| JsonFieldSpec::new(f.name.clone(), f.schema.value_kind()))
                .collect(),
            JsonSchemaNode::Array { .. } => Vec::new(),
            _ => return None,
        };
        Some(Self {
            fields,
            root,
            default_style: JsonFormattingStyle::Compact,
            close_after_all_fields: true,
            eager: false,
            seeds: Vec::new(),
            cache: ScanCache::default(),
        })
    }

    /// A planner can draft when its root declares fields, dynamic keys, or array items.
    fn is_plannable(&self) -> bool {
        !self.fields.is_empty()
            || matches!(
                &self.root,
                JsonSchemaNode::Object {
                    additional_properties: Some(_),
                    ..
                } | JsonSchemaNode::Array { .. }
            )
    }

    pub fn fields(&self) -> &[JsonFieldSpec] {
        &self.fields
    }

    /// Returns the parsed recursive root [`JsonSchemaNode`].
    pub fn root_schema(&self) -> &JsonSchemaNode {
        &self.root
    }

    /// Proposes the exact next JSON structural literal string if `generated_prefix` ends at an
    /// unambiguous JSON structural position (at any nesting depth or mid-key BPE boundary);
    /// returns `None` everywhere else.
    pub fn propose_next_literal(&self, generated_prefix: &str) -> Option<String> {
        if !self.is_plannable() {
            return None;
        }
        let mut cache = self.cache.lock_inner();
        cache.sync_prefix(generated_prefix);
        self.propose_from_cursor(&cache.cursor)
    }

    /// Encodes the proposed structural literal (if any) into at most `max_tokens` speculative token IDs.
    pub fn propose_next_tokens<F>(
        &self,
        generated_prefix: &str,
        max_tokens: usize,
        encode: F,
    ) -> Vec<i32>
    where
        F: FnOnce(&str) -> Vec<i32>,
    {
        if max_tokens == 0 {
            return Vec::new();
        }
        let Some(literal) = self.propose_next_literal(generated_prefix) else {
            return Vec::new();
        };
        let mut tokens = encode(&literal);
        tokens.truncate(max_tokens);
        tokens
    }

    /// Chains [`Self::propose_next_literal`] across every deterministic step: an enum or
    /// constant string completion carries on into the `",\n  "next_key": "` transition and the
    /// next value opener, stopping at the first position the model must choose freely.
    pub fn propose_chained_literal(&self, generated_prefix: &str) -> Option<String> {
        if !self.is_plannable() {
            return None;
        }
        let cursor = {
            let mut cache = self.cache.lock_inner();
            cache.sync_prefix(generated_prefix);
            cache.cursor.clone()
        };
        self.chain_from_cursor(cursor)
    }

    /// [`Self::propose_chained_literal`] from an externally maintained cursor, without mutating it.
    pub fn next_chained_literal_from_cursor(&self, cursor: &JsonLookaheadCursor) -> Option<String> {
        if !self.is_plannable() {
            return None;
        }
        self.chain_from_cursor(cursor.clone())
    }

    /// Like [`Self::propose_chained_literal`] but without the 8-step cap, stopping at
    /// `max_chars` characters instead. Call it on committed text plus decoded DFlash2 drafts to
    /// extend a draft block past 7 tokens.
    pub fn propose_chained_after(&self, committed_text: &str, max_chars: usize) -> Option<String> {
        if !self.is_plannable() || max_chars == 0 {
            return None;
        }
        let mut cursor = {
            let mut cache = self.cache.lock_inner();
            cache.sync_prefix(committed_text);
            cache.cursor.clone()
        };
        let mut out = String::new();
        while out.chars().count() < max_chars {
            let Some(step) = self.propose_from_cursor(&cursor) else {
                break;
            };
            cursor.advance(&step);
            out.push_str(&step);
        }
        non_empty(truncate_chars(out, max_chars))
    }

    fn chain_from_cursor(&self, mut cursor: JsonLookaheadCursor) -> Option<String> {
        let mut out = String::new();
        for _ in 0..MAX_LITERAL_CHAIN_STEPS {
            let Some(step) = self.propose_from_cursor(&cursor) else {
                break;
            };
            cursor.advance(&step);
            out.push_str(&step);
        }
        non_empty(out)
    }

    #[cfg(test)]
    fn propose_next_literal_uncached(&self, parts: &[&str]) -> Option<String> {
        if !self.is_plannable() {
            return None;
        }
        let cursor = scan_json_parts(parts);
        self.propose_from_cursor(&cursor)
    }

    #[cfg(test)]
    fn cached_total_bytes_scanned(&self) -> usize {
        self.cache.lock_inner().total_bytes_scanned
    }

    fn propose_from_cursor(&self, scan: &JsonLookaheadCursor) -> Option<String> {
        if scan.invalid || scan.root_closed || scan.fence.is_in_progress() {
            return None;
        }

        let (detected, top_inline) = scan.effective_detected_and_top_inline();

        if scan.stack.is_empty() {
            if scan.in_string {
                return None;
            }
            let style = resolve_effective_style(&detected, None, self.default_style);
            let mut out = String::new();
            if push_value_opener(&mut out, &self.root, 0, &style, 0) {
                return Some(out);
            }
            return None;
        }

        let schema_stack = self.resolve_schema_stack(&scan.stack);
        let top_idx = scan.stack.len() - 1;
        let top_depth = scan.stack.len();
        let top_frame = &scan.stack[top_idx];
        let top_schema = schema_stack[top_idx];
        let style = resolve_effective_style(&detected, top_inline, self.default_style);

        // Case 1: Inside a JSON string (BPE-boundary key completion or constant string completion).
        if scan.in_string {
            if scan.escaped {
                return None;
            }
            if scan.capturing_key {
                if scan.string_has_complex_escape {
                    return None;
                }
                let JsonSchemaNode::Object { fields, .. } = top_schema? else {
                    return None;
                };
                let target_field = match_partial_key_field(
                    fields,
                    &top_frame.emitted_keys,
                    &scan.string_buf,
                    top_frame.key_after_comma,
                )?;
                let remaining_key = target_field.name.strip_prefix(&scan.string_buf)?;
                let mut out = String::new();
                push_json_escaped_str(&mut out, remaining_key);
                out.push('"');
                out.push_str(style.colon_sep());
                push_value_opener(&mut out, &target_field.schema, top_depth, &style, 0);
                return Some(out);
            }

            // Inside a string value: only complete if the schema forces a single exact constant string.
            if scan.string_truncated || scan.string_has_complex_escape {
                return None;
            }
            let value_schema = active_value_schema(top_schema, top_frame)?;
            if let JsonSchemaNode::Constant {
                kind: JsonValueKind::String,
                literal,
            } = value_schema
                && let Ok(expected) = serde_json::from_str::<String>(literal)
                && let Some(rest) = expected.strip_prefix(&scan.string_buf)
            {
                let mut out = String::new();
                push_json_escaped_str(&mut out, rest);
                out.push('"');
                return Some(out);
            }
            if let JsonSchemaNode::StringEnum(options) = value_schema
                && let Some(rest) = unique_enum_completion(options, &scan.string_buf)
            {
                let mut out = String::new();
                push_json_escaped_str(&mut out, rest);
                out.push('"');
                return Some(out);
            }
            return None;
        }

        // Case 2: Outside a string, dispatch on the active container's state.
        match &top_frame.state {
            ContainerState::ObjExpectFirstKey { trailing_ws } => {
                let JsonSchemaNode::Object { fields, .. } = top_schema? else {
                    return None;
                };
                let has_any_required = fields.iter().any(|f| f.required);
                let first =
                    next_unemitted_field(fields, &top_frame.emitted_keys, !has_any_required)?;
                let target_ws = style.opener_ws(top_depth);
                let rem_ws = remaining_ws(&target_ws, trailing_ws)?;
                let mut out = String::from(rem_ws);
                push_key_and_opener(&mut out, first, top_depth, &style, 0);
                Some(out)
            }
            ContainerState::ObjExpectKeyAfterComma { trailing_ws } => {
                let JsonSchemaNode::Object { fields, .. } = top_schema? else {
                    return None;
                };
                let next = next_unemitted_field(fields, &top_frame.emitted_keys, true)?;
                let target_ws = style.after_comma_ws(top_depth);
                let rem_ws = remaining_ws(&target_ws, trailing_ws)?;
                let mut out = String::from(rem_ws);
                push_key_and_opener(&mut out, next, top_depth, &style, 0);
                Some(out)
            }
            ContainerState::ObjExpectColon => {
                let value_schema = active_value_schema(top_schema, top_frame)?;
                let mut out = String::from(style.colon_sep());
                push_value_opener(&mut out, value_schema, top_depth, &style, 0);
                Some(out)
            }
            ContainerState::ObjExpectValue { trailing_ws } => {
                let value_schema = active_value_schema(top_schema, top_frame)?;
                let mut opener = String::new();
                if !push_value_opener(&mut opener, value_schema, top_depth, &style, 0) {
                    return None;
                }
                let target_ws = if style.has_colon_space() { " " } else { "" };
                let rem_ws = remaining_ws(target_ws, trailing_ws)?;
                let mut out = String::with_capacity(rem_ws.len() + opener.len());
                out.push_str(rem_ws);
                out.push_str(&opener);
                Some(out)
            }
            ContainerState::ObjAfterValue { trailing_ws } => {
                self.propose_after_object_value(&scan.stack, &schema_stack, &detected, trailing_ws)
            }
            ContainerState::ObjInPrimitive { token } => {
                if matches!(token.as_str(), "true" | "false" | "null") {
                    self.propose_after_object_value(&scan.stack, &schema_stack, &detected, "")
                } else if let Some(JsonSchemaNode::Constant {
                    kind: JsonValueKind::Number | JsonValueKind::Boolean | JsonValueKind::Any,
                    literal,
                }) = active_value_schema(top_schema, top_frame)
                    && let Some(rest) = literal.strip_prefix(token.as_str())
                    && !rest.is_empty()
                {
                    Some(rest.to_string())
                } else if self.eager
                    && let Some(JsonSchemaNode::Primitive(JsonValueKind::Boolean)) =
                        active_value_schema(top_schema, top_frame)
                {
                    ["true", "false"]
                        .iter()
                        .find_map(|b| b.strip_prefix(token.as_str()))
                        .filter(|rest| !rest.is_empty())
                        .map(str::to_string)
                } else {
                    None
                }
            }
            ContainerState::ArrExpectElemAfterComma { trailing_ws } => {
                let JsonSchemaNode::Array {
                    items: Some(item_schema),
                } = top_schema?
                else {
                    return None;
                };
                let mut opener = String::new();
                if !push_value_opener(&mut opener, item_schema, top_depth, &style, 0) {
                    return None;
                }
                let target_ws = style.after_comma_ws(top_depth);
                let rem_ws = remaining_ws(&target_ws, trailing_ws)?;
                let mut out = String::with_capacity(rem_ws.len() + opener.len());
                out.push_str(rem_ws);
                out.push_str(&opener);
                Some(out)
            }
            ContainerState::ArrExpectFirstElem { trailing_ws } if self.eager => {
                let JsonSchemaNode::Array {
                    items: Some(item_schema),
                } = top_schema?
                else {
                    return None;
                };
                let mut opener = String::new();
                if !push_value_opener(&mut opener, item_schema, top_depth, &style, 0) {
                    return None;
                }
                let target_ws = style.opener_ws(top_depth);
                let rem_ws = remaining_ws(&target_ws, trailing_ws)?;
                Some(format!("{rem_ws}{opener}"))
            }
            ContainerState::ArrAfterElem if self.eager => {
                // Guess a single scalar element (such as one `evidence` reference). After an
                // object element another one is as likely as `]`, so stop there.
                let JsonSchemaNode::Array {
                    items: Some(item_schema),
                } = top_schema?
                else {
                    return None;
                };
                if matches!(
                    item_schema.value_kind(),
                    JsonValueKind::Object | JsonValueKind::Array
                ) {
                    return None;
                }
                Some(style.close_bracket(top_depth))
            }
            ContainerState::ArrExpectFirstElem { .. }
            | ContainerState::ArrAfterElem
            | ContainerState::ArrInPrimitive { .. } => None,
        }
    }

    fn resolve_schema_stack<'a>(&'a self, stack: &[ScanFrame]) -> Vec<Option<&'a JsonSchemaNode>> {
        let mut schemas = Vec::with_capacity(stack.len());
        let mut current: Option<&'a JsonSchemaNode> = Some(&self.root);
        for (idx, frame) in stack.iter().enumerate() {
            schemas.push(current);
            if idx + 1 >= stack.len() {
                break;
            }
            current = match (current, frame.kind) {
                (
                    Some(JsonSchemaNode::Object {
                        fields,
                        additional_properties,
                    }),
                    Container::Object,
                ) => frame.current_key.as_deref().and_then(|key| {
                    fields
                        .iter()
                        .find(|f| f.name == key)
                        .map(|f| &f.schema)
                        .or(additional_properties.as_deref())
                }),
                (Some(JsonSchemaNode::Array { items }), Container::Array) => items.as_deref(),
                _ => None,
            };
        }
        schemas
    }

    fn propose_after_object_value(
        &self,
        stack: &[ScanFrame],
        schema_stack: &[Option<&JsonSchemaNode>],
        detected: &DetectedFormat,
        initial_trailing_ws: &str,
    ) -> Option<String> {
        let mut out = String::new();
        let mut idx = stack.len() - 1;
        let mut trailing_ws = initial_trailing_ws;

        loop {
            let frame = &stack[idx];
            let depth = idx + 1;
            let Some(JsonSchemaNode::Object { fields, .. }) = schema_stack[idx] else {
                break;
            };
            if fields.is_empty() {
                break;
            }

            let style = resolve_effective_style(detected, frame.inline, self.default_style);
            let has_any_required = fields.iter().any(|f| f.required);
            let wrote_optional = self.eager
                && frame
                    .emitted_keys
                    .last()
                    .is_some_and(|last| fields.iter().any(|f| &f.name == last && !f.required));
            if let Some(next) = next_unemitted_field(
                fields,
                &frame.emitted_keys,
                !has_any_required || wrote_optional,
            ) {
                if trailing_ws.contains('\n') {
                    // Model emitted a newline after value without a comma, which indicates closing `}`.
                    break;
                }
                out.push(',');
                out.push_str(&style.after_comma_ws(depth));
                push_key_and_opener(&mut out, next, depth, &style, 0);
                break;
            }

            if idx == 0 && !self.close_after_all_fields {
                break;
            }

            let close_str = style.close_brace(depth);
            if !trailing_ws.is_empty() {
                if let Some(rem) = close_str.strip_prefix(trailing_ws) {
                    out.push_str(rem);
                } else {
                    break;
                }
            } else {
                out.push_str(&close_str);
            }
            trailing_ws = "";

            if idx == 0 {
                break;
            }
            idx -= 1;
            // After closing a child object inside an array, the array could either add another
            // element or close with `]`, so stop deterministically at the child's closing brace.
            if stack[idx].kind != Container::Object {
                break;
            }
        }

        if out.is_empty() { None } else { Some(out) }
    }
}

const MAX_CHAIN_DEPTH: usize = 8;
/// `response_format.json_schema.name` of the Doc Summary 1.0.0 write-up.
const SUMMARY_PACK_SCHEMA_NAME: &str = "structured_summary";
/// Upper bound on chained single-step literals; 7 draft tokens never need more steps.
const MAX_LITERAL_CHAIN_STEPS: usize = 8;
const MAX_VALUE_STRING_CAPTURE_BYTES: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
enum EffectiveStyle {
    Compact,
    Spaced,
    Pretty {
        newline: &'static str,
        indent: String,
        colon_space: bool,
    },
}

impl EffectiveStyle {
    fn colon_sep(&self) -> &'static str {
        match self {
            Self::Compact => ":",
            Self::Spaced => ": ",
            Self::Pretty { colon_space, .. } => {
                if *colon_space {
                    ": "
                } else {
                    ":"
                }
            }
        }
    }

    fn has_colon_space(&self) -> bool {
        match self {
            Self::Compact => false,
            Self::Spaced => true,
            Self::Pretty { colon_space, .. } => *colon_space,
        }
    }

    fn opener_ws(&self, depth: usize) -> String {
        match self {
            Self::Compact | Self::Spaced => String::new(),
            Self::Pretty {
                newline, indent, ..
            } => {
                let mut s = String::with_capacity(newline.len() + indent.len() * depth);
                s.push_str(newline);
                for _ in 0..depth {
                    s.push_str(indent);
                }
                s
            }
        }
    }

    fn after_comma_ws(&self, depth: usize) -> String {
        match self {
            Self::Compact => String::new(),
            Self::Spaced => " ".to_string(),
            Self::Pretty {
                newline, indent, ..
            } => {
                let mut s = String::with_capacity(newline.len() + indent.len() * depth);
                s.push_str(newline);
                for _ in 0..depth {
                    s.push_str(indent);
                }
                s
            }
        }
    }

    fn close_brace(&self, depth: usize) -> String {
        self.close_container(depth, '}')
    }

    fn close_bracket(&self, depth: usize) -> String {
        self.close_container(depth, ']')
    }

    fn close_container(&self, depth: usize, closer: char) -> String {
        match self {
            Self::Compact | Self::Spaced => closer.to_string(),
            Self::Pretty {
                newline, indent, ..
            } => {
                let parent_depth = depth.saturating_sub(1);
                let mut s = String::with_capacity(newline.len() + indent.len() * parent_depth + 1);
                s.push_str(newline);
                for _ in 0..parent_depth {
                    s.push_str(indent);
                }
                s.push(closer);
                s
            }
        }
    }
}

fn resolve_effective_style(
    detected: &DetectedFormat,
    frame_inline: Option<bool>,
    default_style: JsonFormattingStyle,
) -> EffectiveStyle {
    if frame_inline == Some(true) {
        if detected.colon_space == Some(false) || detected.comma_space == Some(false) {
            return EffectiveStyle::Compact;
        }
        if detected.colon_space == Some(true) || detected.comma_space == Some(true) {
            return EffectiveStyle::Spaced;
        }
        return match default_style {
            JsonFormattingStyle::Compact => EffectiveStyle::Compact,
            JsonFormattingStyle::Spaced | JsonFormattingStyle::Pretty { .. } => {
                EffectiveStyle::Spaced
            }
        };
    }

    if let Some(newline) = detected.newline {
        let indent = detected
            .indent_unit
            .clone()
            .unwrap_or_else(|| match default_style {
                JsonFormattingStyle::Pretty { indent_spaces } if indent_spaces > 0 => {
                    " ".repeat(indent_spaces)
                }
                _ => "  ".to_string(),
            });
        return EffectiveStyle::Pretty {
            newline,
            indent,
            colon_space: detected.colon_space.unwrap_or(true),
        };
    }

    if detected.colon_space == Some(false) || detected.comma_space == Some(false) {
        return EffectiveStyle::Compact;
    }
    if detected.colon_space == Some(true) || detected.comma_space == Some(true) {
        return EffectiveStyle::Spaced;
    }

    match default_style {
        JsonFormattingStyle::Spaced => EffectiveStyle::Spaced,
        JsonFormattingStyle::Compact => EffectiveStyle::Compact,
        JsonFormattingStyle::Pretty { indent_spaces } => EffectiveStyle::Pretty {
            newline: "\n",
            indent: " ".repeat(indent_spaces.max(1)),
            colon_space: true,
        },
    }
}

fn remaining_ws<'a>(target_ws: &'a str, trailing_ws: &str) -> Option<&'a str> {
    if let Some(rest) = target_ws.strip_prefix(trailing_ws) {
        Some(rest)
    } else if trailing_ws.is_empty() {
        Some(target_ws)
    } else if !trailing_ws.contains('\n') && !target_ws.contains('\n') {
        Some("")
    } else {
        None
    }
}

fn active_value_schema<'a>(
    container_schema: Option<&'a JsonSchemaNode>,
    frame: &ScanFrame,
) -> Option<&'a JsonSchemaNode> {
    match (container_schema, frame.kind) {
        (
            Some(JsonSchemaNode::Object {
                fields,
                additional_properties,
            }),
            Container::Object,
        ) => {
            let key = frame.current_key.as_deref()?;
            fields
                .iter()
                .find(|f| f.name == key)
                .map(|f| &f.schema)
                .or(additional_properties.as_deref())
        }
        (Some(JsonSchemaNode::Array { items }), Container::Array) => items.as_deref(),
        _ => None,
    }
}

fn next_unemitted_field<'a>(
    fields: &'a [JsonObjectField],
    emitted_keys: &[String],
    allow_optional: bool,
) -> Option<&'a JsonObjectField> {
    let is_unemitted = |f: &JsonObjectField| !emitted_keys.iter().any(|k| k == &f.name);
    let last_req_idx = fields.iter().rposition(|f| f.required && is_unemitted(f));

    if !allow_optional && last_req_idx.is_none() {
        return None;
    }

    let window = match last_req_idx {
        Some(max_idx) => &fields[..=max_idx],
        None => fields,
    };

    if let Some(last_key) = emitted_keys.last()
        && let Some(last_idx) = fields.iter().position(|f| &f.name == last_key)
        && last_idx + 1 < window.len()
        && let Some(next) = window[last_idx + 1..].iter().find(|f| is_unemitted(f))
    {
        return Some(next);
    }

    window.iter().find(|f| is_unemitted(f))
}

fn next_unemitted_matching<'a>(
    fields: &'a [JsonObjectField],
    emitted_keys: &[String],
    predicate: impl Fn(&JsonObjectField) -> bool,
) -> Option<&'a JsonObjectField> {
    if let Some(last_key) = emitted_keys.last()
        && let Some(last_idx) = fields.iter().position(|f| &f.name == last_key)
    {
        for field in &fields[last_idx + 1..] {
            if predicate(field) && !emitted_keys.iter().any(|k| k == &field.name) {
                return Some(field);
            }
        }
    }
    fields
        .iter()
        .find(|f| predicate(f) && !emitted_keys.iter().any(|k| k == &f.name))
}

fn match_partial_key_field<'a>(
    fields: &'a [JsonObjectField],
    emitted_keys: &[String],
    key_prefix: &str,
    after_comma: bool,
) -> Option<&'a JsonObjectField> {
    if key_prefix.is_empty() {
        let has_any_required = fields.iter().any(|f| f.required);
        return next_unemitted_field(fields, emitted_keys, after_comma || !has_any_required);
    }
    next_unemitted_matching(fields, emitted_keys, |f| f.name.starts_with(key_prefix))
}

/// Returns the rest of the only `options` entry starting with a non-empty `typed` prefix.
fn unique_enum_completion<'a>(options: &'a [String], typed: &str) -> Option<&'a str> {
    if typed.is_empty() {
        return None;
    }
    let mut matches = options.iter().filter(|o| o.starts_with(typed));
    let only = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    only.strip_prefix(typed)
}

fn push_json_escaped_str(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
}

fn push_key_and_opener(
    out: &mut String,
    field: &JsonObjectField,
    depth: usize,
    style: &EffectiveStyle,
    chain_depth: usize,
) {
    out.push('"');
    push_json_escaped_str(out, &field.name);
    out.push('"');
    out.push_str(style.colon_sep());
    push_value_opener(out, &field.schema, depth, style, chain_depth);
}

/// Appends the unambiguous structural opener (or constant literal) for `node` when nested inside a
/// container at `parent_depth`. Returns `true` if at least one character was appended.
fn push_value_opener(
    out: &mut String,
    node: &JsonSchemaNode,
    parent_depth: usize,
    style: &EffectiveStyle,
    chain_depth: usize,
) -> bool {
    match node {
        JsonSchemaNode::Constant { literal, .. } => {
            out.push_str(literal);
            true
        }
        JsonSchemaNode::Primitive(JsonValueKind::String) | JsonSchemaNode::StringEnum(_) => {
            out.push('"');
            true
        }
        JsonSchemaNode::Primitive(_) => false,
        JsonSchemaNode::Array { .. } => {
            out.push('[');
            true
        }
        JsonSchemaNode::Object { fields, .. } => {
            out.push('{');
            if chain_depth < MAX_CHAIN_DEPTH
                && let Some(first) = fields.first()
                && (first.required || fields.iter().any(|f| f.required))
            {
                let child_depth = parent_depth + 1;
                out.push_str(&style.opener_ws(child_depth));
                push_key_and_opener(out, first, child_depth, style, chain_depth + 1);
            }
            true
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ContainerState {
    ObjExpectFirstKey { trailing_ws: String },
    ObjExpectColon,
    ObjExpectValue { trailing_ws: String },
    ObjInPrimitive { token: String },
    ObjAfterValue { trailing_ws: String },
    ObjExpectKeyAfterComma { trailing_ws: String },
    ArrExpectFirstElem { trailing_ws: String },
    ArrInPrimitive { token: String },
    ArrAfterElem,
    ArrExpectElemAfterComma { trailing_ws: String },
}

#[derive(Debug, Clone)]
struct ScanFrame {
    kind: Container,
    state: ContainerState,
    emitted_keys: Vec<String>,
    current_key: Option<String>,
    inline: Option<bool>,
    key_after_comma: bool,
}

impl ScanFrame {
    fn new_object() -> Self {
        Self {
            kind: Container::Object,
            state: ContainerState::ObjExpectFirstKey {
                trailing_ws: String::new(),
            },
            emitted_keys: Vec::new(),
            current_key: None,
            inline: None,
            key_after_comma: false,
        }
    }

    fn new_array() -> Self {
        Self {
            kind: Container::Array,
            state: ContainerState::ArrExpectFirstElem {
                trailing_ws: String::new(),
            },
            emitted_keys: Vec::new(),
            current_key: None,
            inline: None,
            key_after_comma: false,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct DetectedFormat {
    newline: Option<&'static str>,
    indent_unit: Option<String>,
    colon_space: Option<bool>,
    comma_space: Option<bool>,
}

impl DetectedFormat {
    fn record_container_ws(
        &mut self,
        ws: &str,
        depth: usize,
        frame_inline: &mut Option<bool>,
        after_comma: bool,
    ) {
        if ws.contains('\n') {
            *frame_inline = Some(false);
            if self.newline.is_none() {
                self.newline = Some(if ws.contains("\r\n") { "\r\n" } else { "\n" });
            }
            if let Some((_, after_nl)) = ws.rsplit_once('\n')
                && !after_nl.is_empty()
                && depth >= 1
            {
                if depth == 1 {
                    self.indent_unit = Some(after_nl.to_string());
                } else if self.indent_unit.is_none()
                    && let Some(first_ch) = after_nl.chars().next()
                    && after_nl.chars().all(|c| c == first_ch)
                    && after_nl.len().is_multiple_of(depth)
                {
                    self.indent_unit = Some(after_nl[..after_nl.len() / depth].to_string());
                }
            }
        } else {
            if frame_inline.is_none() {
                *frame_inline = Some(true);
            }
            if after_comma {
                self.comma_space.get_or_insert(!ws.is_empty());
            }
        }
    }

    fn record_colon_ws(&mut self, ws: &str) {
        if !ws.contains('\n') {
            self.colon_space.get_or_insert(!ws.is_empty());
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum OpeningFenceState {
    #[default]
    Start,
    Backticks(u8),
    LangTag {
        matched: u8,
    },
    WaitNewline {
        saw_cr: bool,
    },
    Done,
}

impl OpeningFenceState {
    fn is_in_progress(self) -> bool {
        matches!(
            self,
            Self::Backticks(_) | Self::LangTag { .. } | Self::WaitNewline { .. }
        )
    }
}

/// Incremental O(delta) JSON structural scanner cursor for [`JsonSchemaLookahead`].
///
/// Tolerates an optional leading Markdown code fence (` ```json\n ` / ` ```\r\n ` / ` ```\n `,
/// including partial opening fences mid-token) and advances character-by-character so callers can
/// scan only newly emitted token deltas instead of re-scanning the entire JSON prefix each step.
#[derive(Debug, Clone, Default)]
pub struct JsonLookaheadCursor {
    stack: Vec<ScanFrame>,
    in_string: bool,
    escaped: bool,
    capturing_key: bool,
    string_buf: String,
    string_truncated: bool,
    string_has_complex_escape: bool,
    detected: DetectedFormat,
    fence: OpeningFenceState,
    root_closed: bool,
    invalid: bool,
    bytes_scanned: usize,
}

impl JsonLookaheadCursor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.stack.clear();
        self.in_string = false;
        self.escaped = false;
        self.capturing_key = false;
        self.string_buf.clear();
        self.string_truncated = false;
        self.string_has_complex_escape = false;
        self.detected = DetectedFormat::default();
        self.fence = OpeningFenceState::Start;
        self.root_closed = false;
        self.invalid = false;
        self.bytes_scanned = 0;
    }

    pub fn bytes_scanned(&self) -> usize {
        self.bytes_scanned
    }

    pub fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub fn is_root_closed(&self) -> bool {
        self.root_closed
    }

    /// Advances the incremental JSON scanner over `delta` in O(`delta.len()`) time.
    pub fn advance(&mut self, delta: &str) {
        self.bytes_scanned += delta.len();
        if self.invalid {
            return;
        }

        for ch in delta.chars() {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                    match ch {
                        '"' | '\\' | '/' => {
                            if self.capturing_key
                                || self.string_buf.len() < MAX_VALUE_STRING_CAPTURE_BYTES
                            {
                                self.string_buf.push(ch);
                            } else {
                                self.string_truncated = true;
                            }
                        }
                        _ => {
                            self.string_has_complex_escape = true;
                        }
                    }
                    continue;
                }
                if ch == '\\' {
                    self.escaped = true;
                    continue;
                }
                if ch == '"' {
                    self.in_string = false;
                    let Some(frame) = self.stack.last_mut() else {
                        self.invalid = true;
                        return;
                    };
                    if self.capturing_key {
                        self.capturing_key = false;
                        let key = std::mem::take(&mut self.string_buf);
                        frame.emitted_keys.push(key.clone());
                        frame.current_key = Some(key);
                        frame.state = ContainerState::ObjExpectColon;
                    } else {
                        self.string_buf.clear();
                        frame.state = match frame.kind {
                            Container::Object => ContainerState::ObjAfterValue {
                                trailing_ws: String::new(),
                            },
                            Container::Array => ContainerState::ArrAfterElem,
                        };
                    }
                    self.string_truncated = false;
                    self.string_has_complex_escape = false;
                    continue;
                }
                if self.capturing_key || self.string_buf.len() < MAX_VALUE_STRING_CAPTURE_BYTES {
                    self.string_buf.push(ch);
                } else {
                    self.string_truncated = true;
                }
                continue;
            }

            // Outside string literal.
            if self.stack.is_empty() {
                if !self.root_closed && self.fence != OpeningFenceState::Done {
                    match self.fence {
                        OpeningFenceState::Start => {
                            if ch.is_ascii_whitespace() {
                                continue;
                            }
                            if ch == '`' {
                                self.fence = OpeningFenceState::Backticks(1);
                                continue;
                            }
                            self.fence = OpeningFenceState::Done;
                        }
                        OpeningFenceState::Backticks(n) => {
                            if ch == '`' {
                                self.fence = if n == 1 {
                                    OpeningFenceState::Backticks(2)
                                } else {
                                    OpeningFenceState::LangTag { matched: 0 }
                                };
                                continue;
                            }
                            self.invalid = true;
                            return;
                        }
                        OpeningFenceState::LangTag { matched } => {
                            const JSON_TAG: [u8; 4] = *b"json";
                            if (matched == 0 || matched == 4) && ch == '\n' {
                                self.fence = OpeningFenceState::Done;
                                continue;
                            }
                            if (matched == 0 || matched == 4) && ch == '\r' {
                                self.fence = OpeningFenceState::WaitNewline { saw_cr: true };
                                continue;
                            }
                            if (matched == 0 || matched == 4) && matches!(ch, ' ' | '\t') {
                                self.fence = OpeningFenceState::WaitNewline { saw_cr: false };
                                continue;
                            }
                            if (matched as usize) < JSON_TAG.len()
                                && ch.is_ascii()
                                && (ch as u8).to_ascii_lowercase() == JSON_TAG[matched as usize]
                            {
                                self.fence = OpeningFenceState::LangTag {
                                    matched: matched + 1,
                                };
                                continue;
                            }
                            self.invalid = true;
                            return;
                        }
                        OpeningFenceState::WaitNewline { saw_cr } => {
                            if ch == '\n' {
                                self.fence = OpeningFenceState::Done;
                                continue;
                            }
                            if !saw_cr && ch == '\r' {
                                self.fence = OpeningFenceState::WaitNewline { saw_cr: true };
                                continue;
                            }
                            if !saw_cr && matches!(ch, ' ' | '\t') {
                                continue;
                            }
                            self.invalid = true;
                            return;
                        }
                        OpeningFenceState::Done => {}
                    }
                }

                if ch.is_ascii_whitespace() {
                    continue;
                }
                if self.root_closed {
                    self.invalid = true;
                    return;
                }
                match ch {
                    '{' => self.stack.push(ScanFrame::new_object()),
                    '[' => self.stack.push(ScanFrame::new_array()),
                    _ => {
                        self.invalid = true;
                        return;
                    }
                }
                continue;
            }

            let depth = self.stack.len();
            enum Action {
                None,
                PushObject,
                PushArray,
                Pop(Container),
                Invalid,
            }

            let action = {
                let frame = self.stack.last_mut().expect("stack non-empty");
                match &mut frame.state {
                    ContainerState::ObjExpectFirstKey { trailing_ws } => {
                        if ch.is_ascii_whitespace() {
                            trailing_ws.push(ch);
                            Action::None
                        } else if ch == '"' {
                            let ws = std::mem::take(trailing_ws);
                            self.detected
                                .record_container_ws(&ws, depth, &mut frame.inline, false);
                            self.in_string = true;
                            self.capturing_key = true;
                            frame.key_after_comma = false;
                            self.string_buf.clear();
                            self.string_truncated = false;
                            self.string_has_complex_escape = false;
                            Action::None
                        } else if ch == '}' {
                            Action::Pop(Container::Object)
                        } else {
                            Action::Invalid
                        }
                    }
                    ContainerState::ObjExpectKeyAfterComma { trailing_ws } => {
                        if ch.is_ascii_whitespace() {
                            trailing_ws.push(ch);
                            Action::None
                        } else if ch == '"' {
                            let ws = std::mem::take(trailing_ws);
                            self.detected
                                .record_container_ws(&ws, depth, &mut frame.inline, true);
                            self.in_string = true;
                            self.capturing_key = true;
                            frame.key_after_comma = true;
                            self.string_buf.clear();
                            self.string_truncated = false;
                            self.string_has_complex_escape = false;
                            Action::None
                        } else {
                            Action::Invalid
                        }
                    }
                    ContainerState::ObjExpectColon => {
                        if ch.is_ascii_whitespace() {
                            Action::None
                        } else if ch == ':' {
                            frame.state = ContainerState::ObjExpectValue {
                                trailing_ws: String::new(),
                            };
                            Action::None
                        } else {
                            Action::Invalid
                        }
                    }
                    ContainerState::ObjExpectValue { trailing_ws } => {
                        if ch.is_ascii_whitespace() {
                            trailing_ws.push(ch);
                            Action::None
                        } else {
                            let ws = std::mem::take(trailing_ws);
                            self.detected.record_colon_ws(&ws);
                            match ch {
                                '"' => {
                                    self.in_string = true;
                                    self.capturing_key = false;
                                    self.string_buf.clear();
                                    self.string_truncated = false;
                                    self.string_has_complex_escape = false;
                                    Action::None
                                }
                                '{' => Action::PushObject,
                                '[' => Action::PushArray,
                                '-' | '0'..='9' | 't' | 'f' | 'n' => {
                                    frame.state = ContainerState::ObjInPrimitive {
                                        token: ch.to_string(),
                                    };
                                    Action::None
                                }
                                _ => Action::Invalid,
                            }
                        }
                    }
                    ContainerState::ObjInPrimitive { token } => {
                        if ch.is_ascii_whitespace() {
                            frame.state = ContainerState::ObjAfterValue {
                                trailing_ws: ch.to_string(),
                            };
                            Action::None
                        } else if ch == ',' {
                            frame.state = ContainerState::ObjExpectKeyAfterComma {
                                trailing_ws: String::new(),
                            };
                            Action::None
                        } else if ch == '}' {
                            Action::Pop(Container::Object)
                        } else if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '+' | '-') {
                            token.push(ch);
                            Action::None
                        } else {
                            Action::Invalid
                        }
                    }
                    ContainerState::ObjAfterValue { trailing_ws } => {
                        if ch.is_ascii_whitespace() {
                            trailing_ws.push(ch);
                            Action::None
                        } else if ch == ',' {
                            frame.state = ContainerState::ObjExpectKeyAfterComma {
                                trailing_ws: String::new(),
                            };
                            Action::None
                        } else if ch == '}' {
                            Action::Pop(Container::Object)
                        } else {
                            Action::Invalid
                        }
                    }
                    ContainerState::ArrExpectFirstElem { trailing_ws } => {
                        if ch.is_ascii_whitespace() {
                            trailing_ws.push(ch);
                            Action::None
                        } else if ch == ']' {
                            Action::Pop(Container::Array)
                        } else {
                            let ws = std::mem::take(trailing_ws);
                            self.detected
                                .record_container_ws(&ws, depth, &mut frame.inline, false);
                            match ch {
                                '"' => {
                                    self.in_string = true;
                                    self.capturing_key = false;
                                    self.string_buf.clear();
                                    self.string_truncated = false;
                                    self.string_has_complex_escape = false;
                                    Action::None
                                }
                                '{' => Action::PushObject,
                                '[' => Action::PushArray,
                                '-' | '0'..='9' | 't' | 'f' | 'n' => {
                                    frame.state = ContainerState::ArrInPrimitive {
                                        token: ch.to_string(),
                                    };
                                    Action::None
                                }
                                _ => Action::Invalid,
                            }
                        }
                    }
                    ContainerState::ArrExpectElemAfterComma { trailing_ws } => {
                        if ch.is_ascii_whitespace() {
                            trailing_ws.push(ch);
                            Action::None
                        } else {
                            let ws = std::mem::take(trailing_ws);
                            self.detected
                                .record_container_ws(&ws, depth, &mut frame.inline, true);
                            match ch {
                                '"' => {
                                    self.in_string = true;
                                    self.capturing_key = false;
                                    self.string_buf.clear();
                                    self.string_truncated = false;
                                    self.string_has_complex_escape = false;
                                    Action::None
                                }
                                '{' => Action::PushObject,
                                '[' => Action::PushArray,
                                '-' | '0'..='9' | 't' | 'f' | 'n' => {
                                    frame.state = ContainerState::ArrInPrimitive {
                                        token: ch.to_string(),
                                    };
                                    Action::None
                                }
                                _ => Action::Invalid,
                            }
                        }
                    }
                    ContainerState::ArrInPrimitive { token } => {
                        if ch.is_ascii_whitespace() {
                            frame.state = ContainerState::ArrAfterElem;
                            Action::None
                        } else if ch == ',' {
                            frame.state = ContainerState::ArrExpectElemAfterComma {
                                trailing_ws: String::new(),
                            };
                            Action::None
                        } else if ch == ']' {
                            Action::Pop(Container::Array)
                        } else if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '+' | '-') {
                            token.push(ch);
                            Action::None
                        } else {
                            Action::Invalid
                        }
                    }
                    ContainerState::ArrAfterElem => {
                        if ch.is_ascii_whitespace() {
                            Action::None
                        } else if ch == ',' {
                            frame.state = ContainerState::ArrExpectElemAfterComma {
                                trailing_ws: String::new(),
                            };
                            Action::None
                        } else if ch == ']' {
                            Action::Pop(Container::Array)
                        } else {
                            Action::Invalid
                        }
                    }
                }
            };

            match action {
                Action::None => {}
                Action::PushObject => self.stack.push(ScanFrame::new_object()),
                Action::PushArray => self.stack.push(ScanFrame::new_array()),
                Action::Pop(expected) => {
                    if self.stack.last().map(|f| f.kind) != Some(expected) {
                        self.invalid = true;
                        return;
                    }
                    self.stack.pop();
                    if let Some(parent) = self.stack.last_mut() {
                        parent.state = match parent.kind {
                            Container::Object => ContainerState::ObjAfterValue {
                                trailing_ws: String::new(),
                            },
                            Container::Array => ContainerState::ArrAfterElem,
                        };
                    } else {
                        self.root_closed = true;
                    }
                }
                Action::Invalid => {
                    self.invalid = true;
                    return;
                }
            }
        }
    }

    /// Computes a non-mutating `(DetectedFormat, top_frame_inline)` view that accounts for
    /// incomplete trailing whitespace at the end of the prefix (e.g. `"{\n  "` or
    /// `"{\n  \"price\": {\n    "`) without baking partial indentation into incremental state.
    fn effective_detected_and_top_inline(&self) -> (DetectedFormat, Option<bool>) {
        let mut detected = self.detected.clone();
        let top_depth = self.stack.len();
        let mut top_inline = self.stack.last().and_then(|f| f.inline);
        if !self.invalid
            && !self.in_string
            && let Some(top) = self.stack.last()
        {
            let ws_opt = match &top.state {
                ContainerState::ObjExpectFirstKey { trailing_ws }
                | ContainerState::ObjExpectKeyAfterComma { trailing_ws }
                | ContainerState::ArrExpectFirstElem { trailing_ws }
                | ContainerState::ArrExpectElemAfterComma { trailing_ws }
                    if trailing_ws.contains('\n') =>
                {
                    Some(trailing_ws.as_str())
                }
                _ => None,
            };
            if let Some(ws) = ws_opt {
                detected.record_container_ws(ws, top_depth, &mut top_inline, false);
            }
        }
        (detected, top_inline)
    }
}

/// Sentinel separating static boilerplate segments from live history in [`SuffixDraftMatcher`].
const SUFFIX_SEGMENT_SENTINEL: i32 = i32::MIN;

#[derive(Debug, Default, Clone, Copy)]
struct FastNgramHasher(u64);

impl std::hash::Hasher for FastNgramHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for chunk in bytes.chunks_exact(4) {
            let v = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64;
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in bytes.chunks_exact(4).remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct FastNgramBuildHasher;

impl std::hash::BuildHasher for FastNgramBuildHasher {
    type Hasher = FastNgramHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastNgramHasher(0)
    }
}

/// Result of a [`SuffixDraftMatcher::propose`] lookup: proposed continuation tokens and the
/// matched n-gram order (`4`, `3`, or `0` when no `order >= 3` match exists).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixDraftMatch {
    pub tokens: Vec<i32>,
    pub order: usize,
}

/// Zero-weight, O(1)-lookup incremental 3-gram and 4-gram suffix draft matcher.
///
/// Indexes all 3-grams and 4-grams from optional static per-tool JSON boilerplate, the prompt,
/// and newly emitted generated tokens as they arrive. Overwriting entries on each `push` gives
/// strict recency priority while lookups check 4-grams before 3-grams (rejecting noisy `order < 3`
/// matches completely) with zero heap allocations per decode round.
#[derive(Debug, Clone)]
pub struct SuffixDraftMatcher {
    corpus: Vec<i32>,
    live_start: usize,
    run_len: usize,
    gram3: std::collections::HashMap<[i32; 3], u32, FastNgramBuildHasher>,
    gram4: std::collections::HashMap<[i32; 4], u32, FastNgramBuildHasher>,
}

impl Default for SuffixDraftMatcher {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

impl SuffixDraftMatcher {
    /// Pre-allocates corpus and hash tables for `capacity` expected tokens so decode rounds
    /// perform zero reallocations.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            corpus: Vec::with_capacity(capacity),
            live_start: 0,
            run_len: 0,
            gram3: std::collections::HashMap::with_capacity_and_hasher(
                capacity,
                FastNgramBuildHasher,
            ),
            gram4: std::collections::HashMap::with_capacity_and_hasher(
                capacity,
                FastNgramBuildHasher,
            ),
        }
    }

    /// Indexes a static boilerplate token sequence before live prompt/generated history starts.
    ///
    /// Separated by a sentinel so cross-boundary n-grams are never indexed and continuations
    /// stop cleanly at the end of the boilerplate fragment. Any later prompt or generated
    /// occurrence overrides boilerplate entries by recency.
    pub fn seed_boilerplate(&mut self, tokens: &[i32]) {
        if tokens.len() < 4 || self.live_start != self.corpus.len() {
            return;
        }
        for &tok in tokens {
            self.push(tok);
        }
        self.corpus.push(SUFFIX_SEGMENT_SENTINEL);
        self.run_len = 0;
        self.live_start = self.corpus.len();
    }

    /// Incrementally indexes one committed token in O(1) time.
    #[inline]
    pub fn push(&mut self, tok: i32) {
        if tok == SUFFIX_SEGMENT_SENTINEL {
            return;
        }
        let idx = self.corpus.len();
        if let Ok(cont_pos) = u32::try_from(idx) {
            if self.run_len >= 3 {
                let k3 = [
                    self.corpus[idx - 3],
                    self.corpus[idx - 2],
                    self.corpus[idx - 1],
                ];
                self.gram3.insert(k3, cont_pos);
            }
            if self.run_len >= 4 {
                let k4 = [
                    self.corpus[idx - 4],
                    self.corpus[idx - 3],
                    self.corpus[idx - 2],
                    self.corpus[idx - 1],
                ];
                self.gram4.insert(k4, cont_pos);
            }
        }
        self.corpus.push(tok);
        self.run_len += 1;
    }

    /// Incrementally indexes a slice of committed tokens in O(len) time.
    #[inline]
    pub fn push_slice(&mut self, tokens: &[i32]) {
        self.corpus.reserve(tokens.len());
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Computes the trailing up to 4 tokens of `[..live_history, cur_tok, ..existing_drafts]`
    /// on the stack without allocating.
    #[inline]
    fn extract_tail(&self, cur_tok: i32, existing_drafts: &[i32]) -> ([i32; 4], usize) {
        let live = &self.corpus[self.live_start..];
        let n = live.len();
        let total = n + 1 + existing_drafts.len();
        let tail_len = total.min(4);
        let mut tail = [0i32; 4];
        for (dst_idx, slot) in tail.iter_mut().take(tail_len).enumerate() {
            let virt_idx = total - tail_len + dst_idx;
            *slot = if virt_idx < n {
                live[virt_idx]
            } else if virt_idx == n {
                cur_tok
            } else {
                existing_drafts[virt_idx - n - 1]
            };
        }
        (tail, tail_len)
    }

    /// Looks up the longest `order >= 3` match (`4-gram > 3-gram`) for a pre-extracted tail,
    /// returning `(cont_start, matched_order)`.
    #[inline]
    fn lookup_tail(&self, tail: [i32; 4], tail_len: usize) -> Option<(usize, usize)> {
        if tail_len == 4
            && let Some(&pos) = self.gram4.get(&tail)
        {
            return Some((pos as usize, 4));
        }
        if tail_len >= 3 {
            let k3 = [tail[tail_len - 3], tail[tail_len - 2], tail[tail_len - 1]];
            if let Some(&pos) = self.gram3.get(&k3) {
                return Some((pos as usize, 3));
            }
        }
        None
    }

    /// Zero-allocation O(1) peek: returns the matched n-gram order (`4`, `3`, or `0`) for
    /// `[..live_history, cur_tok, ..existing_drafts]` when at least one non-sentinel continuation
    /// token is available.
    #[inline]
    pub fn peek_match_order(&self, cur_tok: i32, existing_drafts: &[i32]) -> usize {
        let (tail, tail_len) = self.extract_tail(cur_tok, existing_drafts);
        let Some((cont_start, order)) = self.lookup_tail(tail, tail_len) else {
            return 0;
        };
        match self.corpus.get(cont_start) {
            Some(&tok) if tok != SUFFIX_SEGMENT_SENTINEL => order,
            _ => 0,
        }
    }

    #[inline]
    fn copy_continuation(&self, cont_start: usize, max_extra: usize, out: &mut Vec<i32>) {
        let end = (cont_start + max_extra).min(self.corpus.len());
        for &tok in &self.corpus[cont_start..end] {
            if tok == SUFFIX_SEGMENT_SENTINEL {
                break;
            }
            out.push(tok);
        }
    }

    /// Zero-allocation O(1) lookup: appends up to `max_extra` continuation tokens into `out`
    /// and returns the matched n-gram order (`4`, `3`, or `0` when no `order >= 3` match exists).
    pub fn propose_into(
        &self,
        cur_tok: i32,
        existing_drafts: &[i32],
        max_extra: usize,
        out: &mut Vec<i32>,
    ) -> usize {
        if max_extra == 0 {
            return 0;
        }
        let (tail, tail_len) = self.extract_tail(cur_tok, existing_drafts);
        let Some((cont_start, order)) = self.lookup_tail(tail, tail_len) else {
            return 0;
        };
        let before = out.len();
        self.copy_continuation(cont_start, max_extra, out);
        if out.len() > before { order } else { 0 }
    }

    /// Zero-allocation in-place extension of `drafts` up to `max_total_drafts`, returning the
    /// matched n-gram order (`4`, `3`, or `0` when no tokens were appended).
    pub fn extend_drafts_in_place(
        &self,
        cur_tok: i32,
        drafts: &mut Vec<i32>,
        max_total_drafts: usize,
    ) -> usize {
        let max_extra = max_total_drafts.saturating_sub(drafts.len());
        if max_extra == 0 {
            return 0;
        }
        let (tail, tail_len) = self.extract_tail(cur_tok, drafts.as_slice());
        let Some((cont_start, order)) = self.lookup_tail(tail, tail_len) else {
            return 0;
        };
        let before = drafts.len();
        self.copy_continuation(cont_start, max_extra, drafts);
        if drafts.len() > before { order } else { 0 }
    }

    /// Convenience wrapper returning a [`SuffixDraftMatch`] with up to `max_extra` tokens.
    pub fn propose(
        &self,
        cur_tok: i32,
        existing_drafts: &[i32],
        max_extra: usize,
    ) -> SuffixDraftMatch {
        let mut tokens = Vec::with_capacity(max_extra);
        let order = self.propose_into(cur_tok, existing_drafts, max_extra, &mut tokens);
        SuffixDraftMatch { tokens, order }
    }
}

/// Static per-tool boilerplate for pre-seeding [`SuffixDraftMatcher`] when a known PERENCE tool
/// is active (prompt and generated tokens always override these entries by recency).
///
/// Fragments follow Qwen4's XML tool-call rendering (`<tool_call>\n<function=NAME>\n
/// <parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>`) with compact JSON for
/// object and array parameter values, and use the real PERENCE tool names and enums: Reviewer
/// `submit_check` importance `important | minor | warning`, Planner `submit_record`
/// (`item`, `sources`, `unfilled`) with sources `seller | photo | web | ai`, and Chat Assistant's
/// document tools.
pub fn static_tool_json_boilerplate(tool: &ToolId) -> &'static [&'static str] {
    match tool {
        ToolId::Reviewer => &[
            "<tool_call>\n<function=submit_check>\n<parameter=banned>\n{\"isBlocked\":false}",
            "\n</parameter>\n<parameter=fixes>\n[{\"importance\":\"",
            "{\"importance\":\"important\",\"problem\":\"",
            "{\"importance\":\"minor\",\"problem\":\"",
            "{\"importance\":\"warning\",\"problem\":\"",
            "\",\"fix\":\"",
            "\"},{\"field\":\"",
            "\n</parameter>\n<parameter=score>\n",
            "\n</parameter>\n<parameter=summary>\n",
            "\n</parameter>\n</function>\n</tool_call>",
        ],
        ToolId::Planner => &[
            "<tool_call>\n<function=submit_record>\n<parameter=item>\n{\"",
            "\n</parameter>\n<parameter=sources>\n{\"",
            "\":{\"from\":\"seller\",\"quote\":\"",
            "\":{\"from\":\"photo\"}",
            "\":{\"from\":\"web\"}",
            "\":{\"from\":\"ai\"}",
            "\n</parameter>\n<parameter=unfilled>\n[{\"field\":\"",
            "\",\"reason\":\"",
            "\n</parameter>\n</function>\n</tool_call>",
        ],
        ToolId::ChatAssistant => &[
            "<tool_call>\n<function=search_kb>\n<parameter=queries>\n[\"",
            "<tool_call>\n<function=get_chunks>\n<parameter=refs>\n[\"d",
            "<tool_call>\n<function=get_doc>\n<parameter=document>\nd",
            "\n</parameter>\n</function>\n</tool_call>",
        ],
        ToolId::Custom(_) => &[],
    }
}

const XML_TOOL_CALL_OPEN: &str = "<tool_call>";
const XML_TOOL_CALL_CLOSE: &str = "</tool_call>";
const XML_FUNCTION_OPEN: &str = "<function=";
const XML_FUNCTION_CLOSE: &str = "</function>";
const XML_PARAMETER_OPEN: &str = "<parameter=";
const XML_PARAMETER_CLOSE: &str = "</parameter>";
const THINK_CLOSE: &str = "</think>";
/// Whitespace Qwen4 emits between `</think>` and the turn's `<tool_call>`.
const THINK_TO_TOOL_CALL_GAP: &str = "\n\n";
/// What follows `<tool_call>` before the function name.
const XML_FUNCTION_HEADER: &str = "\n<function=";
/// What follows the last `</parameter>` (or an argument-less `<function=NAME>`).
const XML_CALL_TAIL: &str = "\n</function>\n</tool_call>";
/// Real Planner `sources[*].from` values (`planner/check.rs::SOURCES`).
const PLANNER_SOURCE_KINDS: [&str; 4] = ["seller", "photo", "web", "ai"];
const PLANNER_SUBMIT_RECORD: &str = "submit_record";
const REVIEWER_SUBMIT_CHECK: &str = "submit_check";
/// PERENCE submit tools whose JSON parameters are drafted eagerly, with nullable strings drafted
/// as strings.
const EAGER_FUNCTIONS: [&str; 3] =
    [PLANNER_SUBMIT_RECORD, REVIEWER_SUBMIT_CHECK, "submit_note"];
/// Reviewer `banned` once the model says the listing is banned: `kind` follows.
const REVIEWER_BANNED_TRUE: &str = "\"isBlocked\":true";
const REVIEWER_BANNED_KIND_OPENER: &str = ",\"kind\":\"";
/// The opener of an Planner source's `from` value, and the most common source after it.
const PLANNER_SOURCE_FROM_OPENER: &str = "\"from\":\"";
const PLANNER_SOURCE_SELLER_QUOTE: &str = "seller\",\"quote\":\"";
/// Step cap for [`ToolCallGrammarDrafter::propose_chained_after`]; `max_chars` is the real bound.
const MAX_EXTENDED_CHAIN_STEPS: usize = 64;

/// Optional standard-specific schema knowledge a PERENCE client sends with a request
/// (`perence_schema_hints`), used to pre-seed [`ToolCallGrammarDrafter`] and [`SuffixDraftMatcher`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SchemaHints {
    /// Tool the model is expected to call next, such as `submit_record`.
    pub expected_tool: Option<String>,
    /// The standard's own `item.*` field names, in form order.
    pub item_fields: Vec<String>,
    /// Fixed options per field path (`/condition` or `condition`).
    pub enum_options: std::collections::BTreeMap<String, Vec<String>>,
    /// Verbatim seller sentences the model is likely to quote in `sources`.
    pub seed_quotes: Vec<String>,
    /// Verbatim Doc Summary case-file gaps the write-up is likely to copy.
    pub gaps: Vec<String>,
}

impl SchemaHints {
    /// Verbatim text the model is likely to copy: seller quotes, then gaps.
    fn seed_fragments(&self) -> Vec<String> {
        self.seed_quotes
            .iter()
            .chain(&self.gaps)
            .filter(|s| !s.is_empty())
            .cloned()
            .collect()
    }
}

impl SchemaHints {
    fn enum_for(&self, field: &str) -> Option<&Vec<String>> {
        self.enum_options
            .get(field)
            .or_else(|| self.enum_options.get(&format!("/{field}")))
            .filter(|options| !options.is_empty())
    }
}

#[derive(Debug, Clone)]
struct ToolFunctionGrammar {
    name: String,
    /// Parameters in schema order (`required` first, then the remaining properties).
    params: Vec<JsonObjectField>,
    /// Compact JSON planner per parameter whose value is an object or array.
    json: Vec<Option<JsonSchemaLookahead>>,
    /// Whether the JSON planners draft likely steps (PERENCE submit tools).
    eager: bool,
}

impl ToolFunctionGrammar {
    fn new(name: String, params: Vec<JsonObjectField>) -> Self {
        let eager = EAGER_FUNCTIONS.contains(&name.as_str());
        let json = params
            .iter()
            .map(|p| Self::planner(p.schema.clone(), eager))
            .collect();
        Self {
            name,
            params,
            json,
            eager,
        }
    }

    fn planner(schema: JsonSchemaNode, eager: bool) -> Option<JsonSchemaLookahead> {
        JsonSchemaLookahead::for_tool_parameter(schema).map(|la| la.with_eager_drafting(eager))
    }

    fn param_index(&self, name: &str) -> Option<usize> {
        self.params.iter().position(|p| p.name == name)
    }

    /// The unambiguous start of a parameter's value right after `<parameter=KEY>\n`.
    fn value_opener(&self, idx: usize) -> String {
        self.json[idx]
            .as_ref()
            .and_then(|la| la.propose_next_literal(""))
            .unwrap_or_default()
    }

    /// The literal after a closed parameter: the next unemitted parameter after the last one
    /// written (tool-call arguments are written forward in schema order), or the call tail.
    fn after_params_literal(&self, emitted: &[String]) -> String {
        let start = emitted
            .last()
            .and_then(|last| self.param_index(last))
            .map_or(0, |idx| idx + 1);
        let next = self.params[start..]
            .iter()
            .position(|p| !emitted.contains(&p.name))
            .map(|offset| start + offset);
        match next {
            Some(idx) => format!(
                "\n{XML_PARAMETER_OPEN}{}>\n{}",
                self.params[idx].name,
                self.value_opener(idx)
            ),
            None => XML_CALL_TAIL.to_string(),
        }
    }
}

/// Lossless grammar drafter for Qwen4's XML tool calls, built from OpenAI-style `tools`.
///
/// Once `<function=NAME>` is known it drafts the schema-ordered `<parameter=KEY>` openers and
/// `</parameter>` closers, completes enum values, and delegates JSON-valued parameters (such as
/// `fixes`, `banned`, `sources`, `item`) to a compact [`JsonSchemaLookahead`]. Every proposal is
/// verified by the target model like any other draft, so a wrong guess costs nothing.
#[derive(Debug, Clone)]
pub struct ToolCallGrammarDrafter {
    functions: Vec<ToolFunctionGrammar>,
    expected_tool: Option<String>,
    /// Seller quotes and gaps from [`SchemaHints`].
    seeds: Vec<String>,
}

impl ToolCallGrammarDrafter {
    /// Builds the drafter from an OpenAI `tools` array (`[{"type":"function","function":{...}}]`).
    pub fn from_openai_tools(tools: &Value) -> Option<Self> {
        let mut functions = Vec::new();
        for tool in tools.as_array()? {
            let function = tool.get("function").unwrap_or(tool);
            let Some(name) = function.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut parameters = function.get("parameters").cloned();
            if EAGER_FUNCTIONS.contains(&name)
                && let Some(schema) = parameters.as_mut()
            {
                draft_nullable_as_non_null(schema);
            }
            let mut params = match parameters.as_ref().map(JsonSchemaNode::from_schema) {
                Some(JsonSchemaNode::Object { fields, .. }) => fields,
                _ => Vec::new(),
            };
            if name == PLANNER_SUBMIT_RECORD {
                attach_planner_source_schema(&mut params);
            }
            functions.push(ToolFunctionGrammar::new(name.to_string(), params));
        }
        if functions.is_empty() {
            return None;
        }
        Some(Self {
            functions,
            expected_tool: None,
            seeds: Vec::new(),
        })
    }

    /// Applies PERENCE schema hints: the expected tool, the standard's `item.*` fields and enum
    /// options for Planner `submit_record`, and seller quotes for suffix seeding.
    pub fn with_schema_hints(mut self, hints: &SchemaHints) -> Self {
        self.expected_tool = hints.expected_tool.clone();
        self.seeds = hints.seed_fragments();
        if hints.item_fields.is_empty() {
            return self;
        }
        for function in &mut self.functions {
            if function.name != PLANNER_SUBMIT_RECORD {
                continue;
            }
            let Some(idx) = function.param_index("item") else {
                continue;
            };
            let item_fields = hints
                .item_fields
                .iter()
                .map(|name| JsonObjectField {
                    name: name.clone(),
                    required: false,
                    schema: match hints.enum_for(name) {
                        Some(options) => JsonSchemaNode::StringEnum(options.clone()),
                        None => JsonSchemaNode::Primitive(JsonValueKind::Any),
                    },
                })
                .collect();
            function.params[idx].schema = JsonSchemaNode::Object {
                fields: item_fields,
                additional_properties: None,
            };
            function.json[idx] =
                ToolFunctionGrammar::planner(function.params[idx].schema.clone(), function.eager);
        }
        self
    }

    pub fn function_names(&self) -> Vec<&str> {
        self.functions.iter().map(|f| f.name.as_str()).collect()
    }

    /// Parameter names of `function` in the order the drafter proposes them.
    pub fn parameter_order(&self, function: &str) -> Option<Vec<&str>> {
        self.function(function)
            .map(|f| f.params.iter().map(|p| p.name.as_str()).collect())
    }

    fn function(&self, name: &str) -> Option<&ToolFunctionGrammar> {
        self.functions.iter().find(|f| f.name == name)
    }

    /// The function to draft before its name is typed: the hinted tool, or the only tool.
    fn default_function(&self) -> Option<&ToolFunctionGrammar> {
        match &self.expected_tool {
            Some(name) => self.function(name),
            None if self.functions.len() == 1 => self.functions.first(),
            None => None,
        }
    }

    /// The function a partially typed name resolves to: the hinted tool, else a unique match.
    fn match_function(&self, typed: &str) -> Option<&ToolFunctionGrammar> {
        if let Some(expected) = self.default_function()
            && expected.name.starts_with(typed)
        {
            return Some(expected);
        }
        let mut matches = self.functions.iter().filter(|f| f.name.starts_with(typed));
        let only = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        Some(only)
    }

    /// Proposes the exact next literal of the open XML tool call at the end of
    /// `generated_prefix`, or `None` outside a tool call or at an ambiguous position.
    pub fn propose_next_literal(&self, generated_prefix: &str) -> Option<String> {
        if let Some(envelope) = self.propose_hinted_envelope(generated_prefix) {
            return Some(envelope);
        }
        let open = generated_prefix.rfind(XML_TOOL_CALL_OPEN)?;
        let body = &generated_prefix[open + XML_TOOL_CALL_OPEN.len()..];
        if body.contains(XML_TOOL_CALL_CLOSE) {
            return None;
        }

        let Some(fn_at) = body.find(XML_FUNCTION_OPEN) else {
            let rest = XML_FUNCTION_HEADER.strip_prefix(body)?;
            let mut out = rest.to_string();
            if let Some(function) = self.default_function() {
                out.push_str(&function.name);
                out.push('>');
                out.push_str(&function.after_params_literal(&[]));
            }
            return non_empty(out);
        };

        let after_fn = &body[fn_at + XML_FUNCTION_OPEN.len()..];
        let Some(name_end) = after_fn.find('>') else {
            let function = self.match_function(after_fn)?;
            let mut out = function.name[after_fn.len()..].to_string();
            out.push('>');
            out.push_str(&function.after_params_literal(&[]));
            return Some(out);
        };
        let function = self.function(after_fn[..name_end].trim())?;
        let rest = &after_fn[name_end + 1..];

        if let Some(close) = rest.find(XML_FUNCTION_CLOSE) {
            let tail = &rest[close + XML_FUNCTION_CLOSE.len()..];
            let wanted = format!("\n{XML_TOOL_CALL_CLOSE}");
            return non_empty(wanted.strip_prefix(tail)?.to_string());
        }

        let mut emitted: Vec<String> = Vec::new();
        let mut closed: Vec<(String, &str)> = Vec::new();
        let mut cursor = rest;
        while let Some(p) = cursor.find(XML_PARAMETER_OPEN) {
            let after_open = &cursor[p + XML_PARAMETER_OPEN.len()..];
            let Some(key_end) = after_open.find('>') else {
                let next = next_unemitted_matching(&function.params, &emitted, |f| {
                    f.name.starts_with(after_open)
                })?;
                let idx = function.param_index(&next.name)?;
                return Some(format!(
                    "{}>\n{}",
                    &next.name[after_open.len()..],
                    function.value_opener(idx)
                ));
            };
            let key = after_open[..key_end].trim().to_string();
            let value_region = &after_open[key_end + 1..];
            match value_region.find(XML_PARAMETER_CLOSE) {
                Some(value_end) => {
                    closed.push((key.clone(), &value_region[..value_end]));
                    emitted.push(key);
                    cursor = &value_region[value_end + XML_PARAMETER_CLOSE.len()..];
                }
                None => {
                    emitted.push(key.clone());
                    return self.propose_in_value(function, &key, &emitted, &closed, value_region);
                }
            }
        }

        let wanted = function.after_params_literal(&emitted);
        non_empty(wanted.strip_prefix(cursor)?.to_string())
    }

    /// The rest of `</think>\n\n<tool_call>` while only that whitespace follows `</think>`. Only
    /// with a hinted `expected_tool`: PERENCE sets it when the turn must end in that call, whereas
    /// an unhinted request may answer in prose.
    fn propose_hinted_envelope(&self, generated_prefix: &str) -> Option<String> {
        self.expected_tool.as_ref()?;
        self.default_function()?;
        let close = generated_prefix.rfind(THINK_CLOSE)?;
        let typed = &generated_prefix[close + THINK_CLOSE.len()..];
        let rest = THINK_TO_TOOL_CALL_GAP.strip_prefix(typed)?;
        Some(format!("{rest}{XML_TOOL_CALL_OPEN}"))
    }

    /// Chains [`Self::propose_next_literal`] across every deterministic step, for example an
    /// enum completion followed by the next `"key":` of a JSON parameter or the next
    /// `</parameter>\n<parameter=KEY>\n` opener.
    pub fn propose_chained_literal(&self, generated_prefix: &str) -> Option<String> {
        let mut text = generated_prefix.to_string();
        for _ in 0..MAX_LITERAL_CHAIN_STEPS {
            let Some(step) = self.propose_next_literal(&text) else {
                break;
            };
            text.push_str(&step);
        }
        non_empty(text.split_off(generated_prefix.len()))
    }

    /// Like [`Self::propose_chained_literal`] but bounded by `max_chars` characters instead of
    /// 8 steps. Call it on committed text plus decoded DFlash2 drafts to extend a draft block
    /// past 7 tokens.
    pub fn propose_chained_after(&self, committed_text: &str, max_chars: usize) -> Option<String> {
        let mut text = committed_text.to_string();
        let mut chars = 0;
        for _ in 0..MAX_EXTENDED_CHAIN_STEPS {
            if chars >= max_chars {
                break;
            }
            let Some(step) = self.propose_next_literal(&text) else {
                break;
            };
            chars += step.chars().count();
            text.push_str(&step);
        }
        non_empty(truncate_chars(
            text.split_off(committed_text.len()),
            max_chars,
        ))
    }

    /// Seller quotes and Doc Summary gaps from the schema hints, for suffix-matcher seeding.
    pub fn seed_fragments(&self) -> Vec<String> {
        self.seeds.clone()
    }

    fn propose_in_value(
        &self,
        function: &ToolFunctionGrammar,
        key: &str,
        emitted: &[String],
        closed: &[(String, &str)],
        value_region: &str,
    ) -> Option<String> {
        let idx = function.param_index(key)?;
        if value_region.is_empty() {
            return Some(format!("\n{}", function.value_opener(idx)));
        }
        let (value, close) = match value_region.strip_prefix('\n') {
            Some(v) => (v, format!("\n{XML_PARAMETER_CLOSE}")),
            None => (value_region, XML_PARAMETER_CLOSE.to_string()),
        };
        let closing = format!("{close}{}", function.after_params_literal(emitted));

        if function.name == REVIEWER_SUBMIT_CHECK
            && key == "banned"
            && value.ends_with(REVIEWER_BANNED_TRUE)
        {
            return Some(REVIEWER_BANNED_KIND_OPENER.to_string());
        }

        let is_planner_sources = function.name == PLANNER_SUBMIT_RECORD && key == "sources";
        let mirrored = is_planner_sources
            .then(|| planner_sources_mirroring_item(function, closed))
            .flatten();
        if let Some(la) = mirrored.as_ref().or(function.json[idx].as_ref()) {
            let mut cursor = JsonLookaheadCursor::new();
            cursor.advance(value);
            if cursor.is_root_closed() {
                let end = value.rfind(['}', ']'])? + 1;
                return non_empty(closing.strip_prefix(&value[end..])?.to_string());
            }
            let mut literal = la.next_literal_from_cursor(&cursor)?;
            if is_planner_sources && literal.ends_with(PLANNER_SOURCE_FROM_OPENER) {
                literal.push_str(PLANNER_SOURCE_SELLER_QUOTE);
            }
            return Some(literal);
        }

        let options: Option<Vec<String>> = match &function.params[idx].schema {
            JsonSchemaNode::StringEnum(options) => Some(options.clone()),
            JsonSchemaNode::Constant { literal, .. } => Some(vec![
                serde_json::from_str::<String>(literal).unwrap_or(literal.clone()),
            ]),
            JsonSchemaNode::Primitive(JsonValueKind::Boolean) => {
                Some(vec!["true".to_string(), "false".to_string()])
            }
            _ => None,
        };
        if let Some(options) = options
            && let Some(rest) = unique_enum_completion(&options, value)
        {
            return Some(format!("{rest}{closing}"));
        }

        // A value ending in a partial `</parameter>` (at least `</`) closes the parameter.
        let mut typed_at = value_region.rfind("</")?;
        if close.starts_with('\n') && value_region[..typed_at].ends_with('\n') {
            typed_at -= 1;
        }
        non_empty(closing.strip_prefix(&value_region[typed_at..])?.to_string())
    }

    /// Structural fragments of every tool call plus [`Self::seed_fragments`], for
    /// suffix-matcher seeding.
    pub fn boilerplate_fragments(&self) -> Vec<String> {
        let mut fragments = Vec::new();
        for function in &self.functions {
            let mut emitted = Vec::new();
            let mut call = format!(
                "{XML_TOOL_CALL_OPEN}{XML_FUNCTION_HEADER}{}>{}",
                function.name,
                function.after_params_literal(&emitted)
            );
            for param in &function.params {
                emitted.push(param.name.clone());
                fragments.push(std::mem::take(&mut call));
                call = format!(
                    "\n{XML_PARAMETER_CLOSE}{}",
                    function.after_params_literal(&emitted)
                );
            }
            fragments.push(call);
        }
        fragments.extend(self.seeds.iter().cloned());
        fragments.retain(|f| !f.is_empty());
        fragments.dedup();
        fragments
    }

    /// Seeds `matcher` with [`Self::boilerplate_fragments`] encoded by `encode`.
    pub fn seed_suffix_matcher<F>(&self, matcher: &mut SuffixDraftMatcher, mut encode: F)
    where
        F: FnMut(&str) -> Vec<i32>,
    {
        for fragment in self.boilerplate_fragments() {
            matcher.seed_boilerplate(&encode(&fragment));
        }
    }
}

fn non_empty(s: String) -> Option<String> {
    if s.is_empty() { None } else { Some(s) }
}

/// The first `max_chars` characters of `s`.
fn truncate_chars(mut s: String, max_chars: usize) -> String {
    if let Some((cut, _)) = s.char_indices().nth(max_chars) {
        s.truncate(cut);
    }
    s
}

/// A planner for Planner `submit_record.sources` whose keys are `/<key>` for each key of the
/// already written `item`, in item order; `None` before `item` is closed.
fn planner_sources_mirroring_item(
    function: &ToolFunctionGrammar,
    closed: &[(String, &str)],
) -> Option<JsonSchemaLookahead> {
    let item = closed.iter().find(|(key, _)| key == "item")?.1;
    let body = item.trim().strip_suffix('}')?;
    let mut cursor = JsonLookaheadCursor::new();
    cursor.advance(body);
    let [frame] = cursor.stack.as_slice() else {
        return None;
    };
    if cursor.in_string || frame.emitted_keys.is_empty() {
        return None;
    }
    let idx = function.param_index("sources")?;
    let JsonSchemaNode::Object {
        additional_properties: Some(source),
        ..
    } = &function.params[idx].schema
    else {
        return None;
    };
    let fields = frame
        .emitted_keys
        .iter()
        .map(|key| JsonObjectField {
            name: format!("/{key}"),
            required: false,
            schema: (**source).clone(),
        })
        .collect();
    ToolFunctionGrammar::planner(
        JsonSchemaNode::Object {
            fields,
            additional_properties: Some(source.clone()),
        },
        function.eager,
    )
}

/// Rewrites `["string", "null"]`-style types to the non-null type and drops `null` from enums,
/// recursively, so drafting opens the string a PERENCE tool writes almost every time (a `null`
/// is still accepted, only not drafted).
fn draft_nullable_as_non_null(schema: &mut Value) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    if let Some(Value::Array(types)) = obj.get("type") {
        let non_null: Vec<&Value> = types
            .iter()
            .filter(|t| t.as_str() != Some("null"))
            .collect();
        if let [only] = non_null.as_slice() {
            let only = (*only).clone();
            obj.insert("type".to_string(), only);
        }
    }
    if let Some(Value::Array(options)) = obj.get_mut("enum") {
        options.retain(|v| !v.is_null());
    }
    for key in ["items", "additionalProperties"] {
        if let Some(child) = obj.get_mut(key) {
            draft_nullable_as_non_null(child);
        }
    }
    if let Some(Value::Object(props)) = obj.get_mut("properties") {
        props.values_mut().for_each(draft_nullable_as_non_null);
    }
}

/// Gives Planner `submit_record.sources` (declared as a bare object) its real value shape:
/// `{"/field": {"from": "seller | photo | web | ai", "quote": "..."}}`.
fn attach_planner_source_schema(params: &mut [JsonObjectField]) {
    for param in params.iter_mut().filter(|p| p.name == "sources") {
        if let JsonSchemaNode::Object {
            fields,
            additional_properties: additional @ None,
        } = &mut param.schema
            && fields.is_empty()
        {
            *additional = Some(Box::new(JsonSchemaNode::Object {
                fields: vec![
                    JsonObjectField {
                        name: "from".to_string(),
                        required: true,
                        schema: JsonSchemaNode::StringEnum(
                            PLANNER_SOURCE_KINDS.iter().map(|s| s.to_string()).collect(),
                        ),
                    },
                    JsonObjectField {
                        name: "quote".to_string(),
                        required: false,
                        schema: JsonSchemaNode::Primitive(JsonValueKind::String),
                    },
                ],
                additional_properties: None,
            }));
        }
    }
}

/// Largest verify batch (`B`): the committed token plus up to 7 drafts.
pub const V14_MAX_BATCH_B: usize = 8;
/// Most draft tokens a V14 verify round carries.
pub const V14_MAX_DRAFT_TOKENS: usize = V14_MAX_BATCH_B - 1;
/// MTP steps for open prose, where no grammar or suffix token is ready (`B = 3`).
pub const V14_PROSE_MTP_STEPS: usize = 2;
/// Verify batch cap when only 1 or 2 grammar/suffix tokens are ready.
pub const V14_MID_BATCH_B: usize = 4;
/// Most MTP steps the draft head runs in one round.
pub const V14_MAX_MTP_STEPS: usize = 4;
/// Grammar + suffix tokens from which MTP is skipped entirely (V12's `>= 3`: at 3 tokens
/// `combine_v14_drafts` would discard most MTP drafts anyway, so the `216 us` MTP run is waste).
const V14_SKIP_MTP_MIN_TOKENS: usize = 3;

/// MTP draft steps and verify batch size for one round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V14VerifyBudget {
    pub mtp_budget: usize,
    pub target_batch_b: usize,
}

/// One V14 verify round: deterministic grammar tokens, then suffix-copied tokens chained behind
/// them, plus how many MTP drafts follow and the resulting verify batch size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V14DraftPlan {
    /// `grammar_count` structural tokens followed by `suffix_count` suffix-matched tokens.
    pub draft_tokens: Vec<i32>,
    pub grammar_count: usize,
    pub suffix_count: usize,
    /// MTP draft steps to run after `draft_tokens` (`0` skips the MTP head this round).
    pub mtp_budget: usize,
    /// `1 + draft_tokens.len() + mtp_budget`, at most [`V14_MAX_BATCH_B`].
    pub target_batch_b: usize,
}

/// Adaptive verify batch: open prose stays at `B = 3` (2 MTP drafts) so it never pays the
/// `B = 8` MoE expert cost, 1..2 grammar/suffix tokens cap at `B = 4`, and 3 or more skip MTP
/// (and its draft time) entirely; the post-MTP extension then grows the batch toward `B = 8`.
pub fn select_v14_verify_budget(grammar_count: usize, suffix_count: usize) -> V14VerifyBudget {
    let deterministic = (grammar_count + suffix_count).min(V14_MAX_DRAFT_TOKENS);
    let mtp_budget = match deterministic {
        0 => V14_PROSE_MTP_STEPS,
        d if d >= V14_SKIP_MTP_MIN_TOKENS => 0,
        d => V14_MID_BATCH_B - 1 - d,
    };
    V14VerifyBudget {
        mtp_budget,
        target_batch_b: 1 + deterministic + mtp_budget,
    }
}

#[inline]
fn strip_think_prefix(raw: &str) -> &str {
    if let Some(idx) = raw.rfind("</think>") {
        &raw[idx + "</think>".len()..]
    } else {
        raw
    }
}

/// Plans one V14 verify round. The open XML tool call ([`ToolCallGrammarDrafter`]) or JSON
/// output ([`JsonSchemaLookahead`]) supplies the chained structural literal, encoded by `encode`
/// and capped at [`V14_MAX_DRAFT_TOKENS`]. Those speculated tokens then extend the suffix
/// matcher's lookup tail, so prompt-copied seller words follow in the same round.
///
/// Without a grammar anchor, only an `order >= 4` suffix match may pre-fill and skip MTP; shorter
/// 3-token matches collide frequently in long system prompts and are left to MTP + post-MTP
/// extension instead.
///
/// `generated_text` is the committed output including `cur_tok`, the last committed token.
pub fn plan_v14_chained_drafts<F>(
    generated_text: &str,
    cur_tok: i32,
    grammar: Option<&ToolCallGrammarDrafter>,
    json: Option<&JsonSchemaLookahead>,
    suffix: Option<&SuffixDraftMatcher>,
    encode: F,
) -> V14DraftPlan
where
    F: FnOnce(&str) -> Vec<i32>,
{
    let literal = grammar
        .and_then(|g| g.propose_chained_literal(generated_text))
        .or_else(|| json.and_then(|j| j.propose_chained_literal(strip_think_prefix(generated_text))));
    let mut draft_tokens = literal.map(|l| encode(&l)).unwrap_or_default();
    draft_tokens.truncate(V14_MAX_DRAFT_TOKENS);
    let grammar_count = draft_tokens.len();
    if let Some(matcher) = suffix {
        let min_order = if grammar_count > 0 { 3 } else { 4 };
        if matcher.peek_match_order(cur_tok, &draft_tokens) >= min_order {
            matcher.extend_drafts_in_place(cur_tok, &mut draft_tokens, V14_MAX_DRAFT_TOKENS);
        }
    }
    let suffix_count = draft_tokens.len() - grammar_count;
    let budget = select_v14_verify_budget(grammar_count, suffix_count);
    V14DraftPlan {
        draft_tokens,
        grammar_count,
        suffix_count,
        mtp_budget: budget.mtp_budget,
        target_batch_b: budget.target_batch_b,
    }
}

/// Inputs of [`extend_v14_drafts_post_mtp`].
pub struct V14PostMtpCtx<'a> {
    /// Committed output including `cur_tok`.
    pub committed_text: &'a str,
    pub cur_tok: i32,
    /// `true` when the pre-MTP plan already produced a grammar literal this round.
    pub pre_grammar: bool,
    pub grammar: Option<&'a ToolCallGrammarDrafter>,
    pub json: Option<&'a JsonSchemaLookahead>,
    pub suffix: &'a SuffixDraftMatcher,
    /// Engine draft cap (at most [`V14_MAX_DRAFT_TOKENS`] is used).
    pub max_total_drafts: usize,
    /// Draft cap when neither a grammar literal nor an `order >= 3` suffix match backs the tail.
    pub max_prose_drafts: usize,
}

/// Tokens [`extend_v14_drafts_post_mtp`] appended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct V14PostMtpExtension {
    pub grammar_added: usize,
    pub suffix_added: usize,
}

/// Post-MTP chained lookahead + suffix extension: the round's combined drafts (deterministic
/// and/or MTP) are decoded behind the committed text, the XML / JSON grammar proposes the next
/// structural literal after them, and the suffix matcher copies prompt tokens behind that. Every
/// appended token is a deterministic function of the drafts before it, so verifying it as a
/// point mass stays lossless. Grammar-backed or `order >= 3` tails may fill `B = 8`; otherwise
/// the tail stops at `max_prose_drafts` so unpredictable prose never over-speculates.
pub fn extend_v14_drafts_post_mtp<D, E>(
    drafts: &mut Vec<i32>,
    ctx: V14PostMtpCtx<'_>,
    decode: D,
    encode: E,
) -> V14PostMtpExtension
where
    D: FnOnce(&[i32]) -> String,
    E: FnOnce(&str) -> Vec<i32>,
{
    let cap_total = ctx.max_total_drafts.min(V14_MAX_DRAFT_TOKENS);
    let mut ext = V14PostMtpExtension::default();
    if drafts.is_empty() || drafts.len() >= cap_total {
        return ext;
    }
    let post_text = format!("{}{}", ctx.committed_text, decode(drafts.as_slice()));
    let literal = ctx
        .grammar
        .and_then(|g| g.propose_chained_literal(&post_text))
        .or_else(|| {
            ctx.json
                .and_then(|j| j.propose_chained_literal(strip_think_prefix(&post_text)))
        });
    if let Some(lit) = literal {
        let toks = encode(&lit);
        let take = toks.len().min(cap_total - drafts.len());
        drafts.extend_from_slice(&toks[..take]);
        ext.grammar_added = take;
    }
    let confident = ctx.pre_grammar
        || ext.grammar_added > 0
        || ctx.suffix.peek_match_order(ctx.cur_tok, drafts.as_slice()) >= 4;
    let cap = if confident {
        cap_total
    } else {
        ctx.max_prose_drafts.clamp(1, cap_total)
    };
    let before = drafts.len();
    ctx.suffix.extend_drafts_in_place(ctx.cur_tok, drafts, cap);
    ext.suffix_added = drafts.len() - before;
    ext
}

const HEADER_RUN_ID: &str = "x-perence-run-id";
const HEADER_TENANT_ID: &str = "x-perence-tenant-id";
const HEADER_PRIORITY: &str = "x-perence-priority";
const HEADER_ZDR: &str = "x-perence-zdr";
const HEADER_CACHE_TTL_SECS: &str = "x-perence-cache-ttl-sec";
const HEADER_CACHE_WRITE: &str = "x-perence-cache-write";
const HEADER_FINAL_TURN: &str = "x-perence-final-turn";
const HEADER_CACHE_KEY: &str = "x-perence-cache-key";
const HEADER_CACHE_TURN: &str = "x-perence-cache-turn";
const BODY_SCHEMA_HINTS: &str = "perence_schema_hints";

/// Longest any ephemeral prefix-cache entry may live, whatever the request asks for.
pub const MAX_EPHEMERAL_CACHE_TTL_SECS: u64 = 300;
/// Length of a canonical padded standard base64 encoding of 32 bytes.
const BLIND_CACHE_KEY_B64_LEN: usize = 44;

/// Prefix-cache lifetime for a non-ZDR request that names none: one hour.
pub const DEFAULT_CACHE_TTL_SECS: u64 = 3600;
/// Anthropic `cache_control: {"type": "ephemeral"}` without a `ttl` lives five minutes.
const ANTHROPIC_EPHEMERAL_TTL_SECS: u64 = 300;

/// Scheduling class of a PERENCE request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestPriority {
    /// A person is waiting on the answer (Chat Assistant chat).
    Interactive,
    /// Batch-like work (Planner listings, Reviewer reviews).
    Background,
}

impl RequestPriority {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "interactive" => Some(Self::Interactive),
            "background" => Some(Self::Background),
            _ => None,
        }
    }

    fn default_for(tool: &ToolId) -> Self {
        match tool {
            ToolId::ChatAssistant => Self::Interactive,
            _ => Self::Background,
        }
    }
}

/// Everything a PERENCE client tells the GPU server about one request, from `x-perence-*` headers
/// and OpenAI / Anthropic body fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestContract {
    pub tool: ToolId,
    pub release: String,
    /// `x-perence-run-id`, else OpenAI `prompt_cache_key`.
    pub run_id: Option<String>,
    pub tenant_id: Option<String>,
    pub priority: RequestPriority,
    /// Zero data retention: nothing from this request may outlive it, so no prefix cache.
    pub zdr: bool,
    /// How long this request's prefix may stay cached; always `0` under ZDR.
    pub cache_ttl_secs: u64,
    pub schema_hints: Option<SchemaHints>,
}

impl RequestContract {
    /// Parses the contract; `None` when no PERENCE tool can be resolved (see
    /// [`RequestToolHint::resolve`]). Headers take priority over body fields.
    pub fn parse<'a, I>(headers: I, body: Option<&Value>) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let headers: Vec<(&str, &str)> = headers.into_iter().collect();
        let hint = RequestToolHint::resolve(headers.iter().copied(), body, None)?;
        let fields = RequestFields::new(&headers, body);
        let header = |name: &str| fields.header(name);

        let run_id = header(HEADER_RUN_ID).or_else(|| fields.body_str("prompt_cache_key"));
        let tenant_id = header(HEADER_TENANT_ID);
        let priority = header(HEADER_PRIORITY)
            .and_then(|v| RequestPriority::parse(&v))
            .unwrap_or_else(|| RequestPriority::default_for(&hint.tool));
        let zdr = fields.zdr();
        let cache_ttl_secs = if zdr {
            0
        } else {
            fields
                .requested_cache_ttl_secs()
                .unwrap_or(DEFAULT_CACHE_TTL_SECS)
        };

        Some(Self {
            tool: hint.tool,
            release: hint.release,
            run_id,
            tenant_id,
            priority,
            zdr,
            cache_ttl_secs,
            schema_hints: fields.root.and_then(extract_schema_hints),
        })
    }

    pub fn tool_hint(&self) -> RequestToolHint {
        RequestToolHint::new(self.tool.clone(), self.release.clone())
    }

    /// Whether a person is waiting on this request.
    pub fn interactive_priority(&self) -> bool {
        self.priority == RequestPriority::Interactive
    }
}

/// Case-insensitive `x-perence-*` header and OpenAI body field reads shared by
/// [`RequestContract`] and [`PrivacyPolicy`], so both agree on ZDR and cache lifetime.
struct RequestFields<'h, 'b> {
    headers: &'h [(&'h str, &'h str)],
    body: Option<&'b Value>,
    root: Option<&'b serde_json::Map<String, Value>>,
}

impl<'h, 'b> RequestFields<'h, 'b> {
    fn new(headers: &'h [(&'h str, &'h str)], body: Option<&'b Value>) -> Self {
        Self {
            headers,
            body,
            root: body.and_then(Value::as_object),
        }
    }

    /// The last non-empty value of header `name`.
    fn header(&self, name: &str) -> Option<String> {
        self.headers
            .iter()
            .rev()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .and_then(|(_, v)| non_empty_trimmed(v))
    }

    fn header_flag(&self, name: &str) -> Option<bool> {
        match self.header(name)?.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        }
    }

    fn body_str(&self, key: &str) -> Option<String> {
        self.root
            .and_then(|r| r.get(key))
            .and_then(Value::as_str)
            .and_then(non_empty_trimmed)
    }

    /// Zero data retention: `x-perence-zdr: true`, `store: false`, or
    /// `prompt_cache_retention: "none"`.
    fn zdr(&self) -> bool {
        self.header_flag(HEADER_ZDR) == Some(true)
            || self
                .root
                .and_then(|r| r.get("store"))
                .and_then(Value::as_bool)
                == Some(false)
            || self
                .body_str("prompt_cache_retention")
                .is_some_and(|r| r.eq_ignore_ascii_case("none"))
    }

    /// The cache lifetime the request names, uncapped: `x-perence-cache-ttl-sec`, then
    /// `prompt_cache_retention`, then Anthropic `cache_control`.
    fn requested_cache_ttl_secs(&self) -> Option<u64> {
        self.header(HEADER_CACHE_TTL_SECS)
            .and_then(|v| v.parse::<u64>().ok())
            .or_else(|| {
                self.body_str("prompt_cache_retention")
                    .as_deref()
                    .and_then(parse_cache_retention_secs)
            })
            .or_else(|| self.body.and_then(anthropic_cache_control_ttl_secs))
    }
}

/// A client-derived 32-byte prefix-cache key (`x-perence-cache-key`). The server only compares
/// it, so its bytes must never reach a log or outlive the value: `Debug` prints
/// `BlindCacheKey([REDACTED])` and `Drop` overwrites every byte.
#[derive(Clone)]
pub struct BlindCacheKey([u8; 32]);

impl BlindCacheKey {
    /// Accepts exactly the canonical padded standard base64 encoding of 32 bytes (44
    /// characters, one `=`, zero trailing bits); anything else is `None`.
    pub fn parse(raw: &str) -> Option<Self> {
        use base64::Engine as _;
        if raw.len() != BLIND_CACHE_KEY_B64_LEN {
            return None;
        }
        let mut key = Self([0; 32]);
        let written = base64::engine::general_purpose::STANDARD
            .decode_slice(raw, &mut key.0)
            .ok()?;
        (written == key.0.len()).then_some(key)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::fmt::Debug for BlindCacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BlindCacheKey([REDACTED])")
    }
}

/// Constant-time, so comparing keys does not leak how many leading bytes match.
impl PartialEq for BlindCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.0
            .iter()
            .zip(other.0.iter())
            .fold(0u8, |diff, (a, b)| diff | (a ^ b))
            == 0
    }
}

impl Eq for BlindCacheKey {}

impl Drop for BlindCacheKey {
    fn drop(&mut self) {
        for byte in self.0.iter_mut() {
            // SAFETY: `byte` is a valid, aligned, exclusive reference into `self.0`. A volatile
            // write cannot be removed as a dead store, unlike a plain assignment before free.
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// What a request allows the server to keep, parsed from headers and body alone, before and
/// independently of tool resolution, so an unrecognised tool can never bypass ZDR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivacyPolicy {
    /// Zero data retention: no cache read or write.
    pub zdr: bool,
    /// Prefix-cache lifetime, at most [`MAX_EPHEMERAL_CACHE_TTL_SECS`]; `0` means no cache
    /// access (always `0` under ZDR or with a rejected cache key).
    pub cache_ttl_secs: u64,
    /// Whether this request may write the cache: `false` under `x-perence-cache-write: false`,
    /// on the final turn, under ZDR, or with a rejected cache key.
    pub cache_write: bool,
    /// `x-perence-final-turn: true`: no later turn will reuse this prefix.
    pub final_turn: bool,
    /// `x-perence-priority: interactive`.
    pub interactive_priority: bool,
    /// Valid `x-perence-cache-key`.
    pub cache_key: Option<BlindCacheKey>,
    /// `x-perence-cache-key` was present but malformed, so cache access is off (fail closed).
    pub cache_key_rejected: bool,
    /// `x-perence-cache-turn`: the conversation turn the cache key belongs to.
    pub cache_turn: Option<u32>,
}

impl PrivacyPolicy {
    pub fn parse<'a, I>(headers: I, body: Option<&Value>) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let headers: Vec<(&str, &str)> = headers.into_iter().collect();
        Self::from_fields(&RequestFields::new(&headers, body))
    }

    fn from_fields(fields: &RequestFields<'_, '_>) -> Self {
        let zdr = fields.zdr();
        let raw_key = fields.header(HEADER_CACHE_KEY);
        let cache_key = raw_key.as_deref().and_then(BlindCacheKey::parse);
        let cache_key_rejected = raw_key.is_some() && cache_key.is_none();
        let cache_ttl_secs = if zdr || cache_key_rejected {
            0
        } else {
            fields
                .requested_cache_ttl_secs()
                .unwrap_or(MAX_EPHEMERAL_CACHE_TTL_SECS)
                .min(MAX_EPHEMERAL_CACHE_TTL_SECS)
        };
        let final_turn = fields.header_flag(HEADER_FINAL_TURN) == Some(true);
        let cache_write = cache_ttl_secs > 0
            && !final_turn
            && fields.header_flag(HEADER_CACHE_WRITE) != Some(false);
        Self {
            zdr,
            cache_ttl_secs,
            cache_write,
            final_turn,
            interactive_priority: fields
                .header(HEADER_PRIORITY)
                .and_then(|v| RequestPriority::parse(&v))
                == Some(RequestPriority::Interactive),
            cache_key,
            cache_key_rejected,
            cache_turn: fields
                .header(HEADER_CACHE_TURN)
                .and_then(|v| v.parse().ok()),
        }
    }

    /// Whether a cached prefix may be restored for this request.
    pub fn allows_cache_read(&self) -> bool {
        !self.zdr && self.cache_ttl_secs > 0
    }

    /// Whether this request's prefix may be stored.
    pub fn allows_cache_write(&self) -> bool {
        self.allows_cache_read() && self.cache_write
    }
}

/// A request's [`PrivacyPolicy`], always present, next to its [`RequestContract`], which
/// is `None` when no PERENCE tool resolves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestEnvelope {
    pub privacy: PrivacyPolicy,
    pub contract: Option<RequestContract>,
}

impl RequestEnvelope {
    pub fn parse<'a, I>(headers: I, body: Option<&Value>) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let headers: Vec<(&str, &str)> = headers.into_iter().collect();
        Self {
            privacy: PrivacyPolicy::from_fields(&RequestFields::new(&headers, body)),
            contract: RequestContract::parse(headers.iter().copied(), body),
        }
    }

    pub fn cache_write(&self) -> bool {
        self.privacy.cache_write
    }

    pub fn final_turn(&self) -> bool {
        self.privacy.final_turn
    }

    pub fn interactive_priority(&self) -> bool {
        self.privacy.interactive_priority
    }
}

/// Parses a cache lifetime: `"5m"`, `"1h"`, `"24h"`, `"90s"`, `"7d"`, plain seconds, OpenAI
/// `"in-memory"` (five minutes), or `"none"` (zero).
pub fn parse_cache_retention_secs(raw: &str) -> Option<u64> {
    let normalized = raw.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "none" => return Some(0),
        "in-memory" | "in_memory" => return Some(300),
        _ => {}
    }
    if let Ok(secs) = normalized.parse::<u64>() {
        return Some(secs);
    }
    let unit_at = normalized.len().checked_sub(1)?;
    let amount: u64 = normalized[..unit_at].parse().ok()?;
    let scale = match &normalized[unit_at..] {
        "s" => 1,
        "m" => 60,
        "h" => 3600,
        "d" => 86_400,
        _ => return None,
    };
    amount.checked_mul(scale)
}

/// Longest Anthropic `cache_control` lifetime on the body, its `system` blocks, or any message
/// content part.
fn anthropic_cache_control_ttl_secs(body: &Value) -> Option<u64> {
    let ttl_of = |part: &Value| {
        let control = part.get("cache_control")?;
        match control.get("ttl").and_then(Value::as_str) {
            Some(ttl) => parse_cache_retention_secs(ttl),
            None => (control.get("type").and_then(Value::as_str) == Some("ephemeral"))
                .then_some(ANTHROPIC_EPHEMERAL_TTL_SECS),
        }
    };
    let mut parts: Vec<&Value> = vec![body];
    if let Some(system) = body.get("system").and_then(Value::as_array) {
        parts.extend(system);
    }
    for message in body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        parts.push(message);
        if let Some(content) = message.get("content").and_then(Value::as_array) {
            parts.extend(content);
        }
    }
    parts.into_iter().filter_map(ttl_of).max()
}

/// `perence_schema_hints` at the body top level, in `extra_body`, or in `metadata` (where OpenAI
/// only allows strings, so a JSON-encoded string is accepted).
fn extract_schema_hints(root: &serde_json::Map<String, Value>) -> Option<SchemaHints> {
    let candidates = [
        root.get(BODY_SCHEMA_HINTS),
        root.get("extra_body")
            .and_then(|e| e.get(BODY_SCHEMA_HINTS)),
        root.get("metadata").and_then(|m| m.get(BODY_SCHEMA_HINTS)),
    ];
    candidates.into_iter().flatten().find_map(|raw| match raw {
        Value::String(encoded) => serde_json::from_str(encoded).ok(),
        other => serde_json::from_value(other.clone()).ok(),
    })
}

#[cfg(test)]
fn scan_json_parts(parts: &[&str]) -> JsonLookaheadCursor {
    let mut cursor = JsonLookaheadCursor::new();
    for part in parts {
        cursor.advance(part);
    }
    cursor
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen4_cache::{FrozenToolState, FrozenToolStateInput, StateSnapshotHeader};
    use qwen4_core::KvCacheDType;
    use serde_json::json;

    #[test]
    fn parses_request_tool_hint_from_http_headers_case_insensitively() {
        let planner = RequestToolHint::from_headers([
            ("X-PERENCE-Tool", "Planner"),
            ("X-PERENCE-Release", "2.0.0"),
        ])
        .unwrap();
        assert_eq!(planner.tool, ToolId::Planner);
        assert_eq!(planner.tool.as_tool_id(), "planner");
        assert_eq!(planner.release, "2.0.0");

        let reviewer = RequestToolHint::from_headers([("x-perence-tool", "reviewer")]).unwrap();
        assert_eq!(reviewer.tool, ToolId::Reviewer);
        assert_eq!(reviewer.release, DEFAULT_TOOL_RELEASE);

        let ask = RequestToolHint::from_headers([
            ("x-perence-tool", "chat-assistant"),
            ("x-perence-release", "2.1.0"),
        ])
        .unwrap();
        assert_eq!(ask.tool, ToolId::ChatAssistant);
        assert_eq!(ask.tool.as_tool_id(), "chat-assistant");
        assert_eq!(ask.release, "2.1.0");

        let custom = RequestToolHint::from_headers([("x-perence-tool", "tool-price")]).unwrap();
        assert_eq!(custom.tool, ToolId::Custom("tool-price".to_string()));
        assert_eq!(custom.tool.as_tool_id(), "tool-price");
    }

    #[test]
    fn parses_request_tool_hint_from_openai_metadata_extra_body_and_user_with_priority() {
        let body_meta = json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "metadata": {
                "perence_tool": "reviewer",
                "perence_release": "2.0.0"
            }
        });
        let hint_meta = RequestToolHint::from_openai_body(&body_meta).unwrap();
        assert_eq!(hint_meta.tool, ToolId::Reviewer);
        assert_eq!(hint_meta.release, "2.0.0");

        let body_extra = json!({
            "extra_body": {
                "perence_tool": "chat-assistant",
                "perence_release": "2.0.2"
            }
        });
        let hint_extra = RequestToolHint::from_openai_body(&body_extra).unwrap();
        assert_eq!(hint_extra.tool, ToolId::ChatAssistant);
        assert_eq!(hint_extra.release, "2.0.2");

        let body_user = json!({
            "user": "perence:planner:2.0.0"
        });
        let hint_user = RequestToolHint::from_openai_body(&body_user).unwrap();
        assert_eq!(hint_user.tool, ToolId::Planner);
        assert_eq!(hint_user.release, "2.0.0");

        let resolved = RequestToolHint::resolve(
            [("x-perence-tool", "planner"), ("x-perence-release", "2.2.0")],
            Some(&body_meta),
            Some("System prompt: tool-chat, answering customers on behalf of the standard named below."),
        )
        .unwrap();
        assert_eq!(resolved.tool, ToolId::Planner);
        assert_eq!(resolved.release, "2.2.0");

        let resolved_release = RequestToolHint::resolve(
            [("x-perence-release", "2.0.3")],
            None,
            Some("System prompt: tool-gamma. You read one listing..."),
        )
        .unwrap();
        assert_eq!(resolved_release.tool, ToolId::Reviewer);
        assert_eq!(resolved_release.release, "2.0.3");
    }

    #[test]
    fn detects_real_perence_v2_0_0_system_prompt_prefixes() {
        let planner = RequestToolHint::from_system_prompt(
            "System prompt: tool-alpha. You turn what a seller tells you, and their photos, into a listing",
        )
        .unwrap();
        assert_eq!(planner.tool, ToolId::Planner);
        assert_eq!(planner.release, "2.0.0");

        let reviewer = RequestToolHint::from_system_prompt(
            "  System prompt: tool-gamma. You read one listing the way a careful buyer would",
        )
        .unwrap();
        assert_eq!(reviewer.tool, ToolId::Reviewer);
        assert_eq!(reviewer.release, "2.0.0");

        let ask = RequestToolHint::from_system_prompt(
            "System prompt: tool-chat, answering customers on behalf of the standard named below.\nOutput language is fixed:",
        )
        .unwrap();
        assert_eq!(ask.tool, ToolId::ChatAssistant);
        assert_eq!(ask.release, "2.0.0");

        let planner_price = RequestToolHint::from_system_prompt(
            "System prompt: tool-beta. You find what an exact item sells for",
        )
        .unwrap();
        assert_eq!(
            planner_price.tool,
            ToolId::Custom("tool-price".to_string())
        );

        let sg_faq = RequestToolHint::from_system_prompt(
            "System prompt: tool-delta. You read one listing",
        )
        .unwrap();
        assert_eq!(sg_faq.tool, ToolId::Custom("tool-faq".to_string()));

        assert!(RequestToolHint::from_system_prompt("You are a helpful assistant.").is_none());

        let body_messages = json!({
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "System prompt: tool-alpha. You turn what a seller tells you"}
                    ]
                },
                {"role": "user", "content": "iPhone 17 Pro 256GB"}
            ]
        });
        let from_msgs = RequestToolHint::from_openai_body(&body_messages).unwrap();
        assert_eq!(from_msgs.tool, ToolId::Planner);
    }

    #[test]
    fn json_schema_lookahead_proposes_exact_structural_literals_losslessly() {
        let planner = JsonSchemaLookahead::new(vec![
            JsonFieldSpec::new("verdict", JsonValueKind::String),
            JsonFieldSpec::new("score", JsonValueKind::Number),
            JsonFieldSpec::new("title", JsonValueKind::String),
            JsonFieldSpec::new("tags", JsonValueKind::Array),
        ]);

        assert_eq!(
            planner.propose_next_literal("").as_deref(),
            Some("{\n  \"verdict\": \"")
        );

        assert_eq!(
            planner.propose_next_literal("{").as_deref(),
            Some("\n  \"verdict\": \"")
        );

        let spaced_planner = planner.clone().with_style(JsonFormattingStyle::Spaced);
        assert_eq!(
            spaced_planner.propose_next_literal("").as_deref(),
            Some("{\"verdict\": \"")
        );
        assert_eq!(
            spaced_planner.propose_next_literal("{").as_deref(),
            Some("\"verdict\": \"")
        );

        assert_eq!(
            planner
                .propose_next_literal("{\"verdict\": \"approve\"")
                .as_deref(),
            Some(", \"score\": ")
        );

        assert_eq!(
            planner
                .propose_next_literal("{\"verdict\": \"approve\",")
                .as_deref(),
            Some(" \"score\": ")
        );

        assert_eq!(
            planner
                .propose_next_literal("{\"verdict\": \"approve\", ")
                .as_deref(),
            Some("\"score\": ")
        );

        assert_eq!(
            planner
                .propose_next_literal("{\"verdict\": \"approve\", \"score\": 9,")
                .as_deref(),
            Some(" \"title\": \"")
        );

        assert_eq!(
            planner
                .propose_next_literal("{\"verdict\": \"approve\", \"score\": 9, \"title\":")
                .as_deref(),
            Some(" \"")
        );
        assert_eq!(
            planner
                .propose_next_literal("{\"verdict\": \"approve\", \"score\": 9, \"title\": ")
                .as_deref(),
            Some("\"")
        );

        assert_eq!(
            planner
                .propose_next_literal(
                    "{\"verdict\": \"approve\", \"score\": 9, \"title\": \"Mint iPhone 17 Pro\""
                )
                .as_deref(),
            Some(", \"tags\": [")
        );

        assert_eq!(
            planner
                .propose_next_literal(
                    "{\"verdict\": \"approve\", \"score\": 9, \"title\": \"Mint iPhone 17 Pro\", \"tags\": [\"phone\"]"
                )
                .as_deref(),
            Some("}")
        );

        assert_eq!(
            planner
                .propose_next_literal("{\"verdict\":\"approve\"")
                .as_deref(),
            Some(",\"score\":")
        );
    }

    #[test]
    fn json_schema_lookahead_never_hallucinates_outside_structural_positions() {
        let planner = JsonSchemaLookahead::new(vec![
            JsonFieldSpec::new("verdict", JsonValueKind::String),
            JsonFieldSpec::new("score", JsonValueKind::Number),
            JsonFieldSpec::new("title", JsonValueKind::String),
        ]);

        assert_eq!(planner.propose_next_literal("{\"verdict\": \"appr"), None);

        assert_eq!(
            planner.propose_next_literal(
                "{\"verdict\": \"ok\", \"score\": 8, \"title\": \"6\\\" display"
            ),
            None
        );

        assert_eq!(
            planner.propose_next_literal("{\"verdict\": \"ok\", \"score\": 9"),
            None
        );

        assert_eq!(
            planner.propose_next_literal("{\"verdict\": \"ok\", \"score\":"),
            None
        );

        assert_eq!(planner.propose_next_literal("{\"nested\": {"), None);
        assert_eq!(planner.propose_next_literal("{\"nested\": [\"a\","), None);

        assert_eq!(
            planner.propose_next_literal("Sure, here is the listing:"),
            None
        );

        assert_eq!(
            planner.propose_next_literal("{\"verdict\": \"ok\", \"score\": 9, \"title\": \"x\"}"),
            None
        );

        let toks = planner.propose_next_tokens("{\"verdict\": \"ok\"", 2, |s| {
            s.bytes().map(i32::from).collect()
        });
        assert_eq!(toks.len(), 2);
        assert!(
            planner
                .propose_next_tokens("{\"verdict\": \"in-progress", 4, |s| {
                    s.bytes().map(i32::from).collect()
                })
                .is_empty()
        );
    }

    #[test]
    fn json_schema_lookahead_builds_from_json_schema_and_header_json_is_serde_json_compatible() {
        let schema = json!({
            "type": "object",
            "required": ["verdict", "score", "title"],
            "properties": {
                "title": { "type": "string" },
                "score": { "type": "integer" },
                "verdict": { "type": "string" },
                "fixes": { "type": "array" }
            }
        });
        let planner = JsonSchemaLookahead::from_json_schema(&schema).unwrap();
        let names: Vec<&str> = planner.fields().iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["verdict", "score", "title", "fixes"]);
        assert_eq!(
            planner.propose_next_literal("{").as_deref(),
            Some("\n  \"verdict\": \"")
        );

        let tokens = vec![101, 102, 103];
        let snap = FrozenToolState::build(FrozenToolStateInput {
            tool_id: "planner".to_string(),
            release: "2.0.0".to_string(),
            prompt_tokens: &tokens,
            next_rope_pos: 3,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 10,
            num_linear_layers: 30,
            full_k: &[1, 2],
            full_v: &[3, 4],
            mtp_k: None,
            mtp_v: None,
            mtp_last_hc: None,
            ssm: &[5, 6],
            conv: &[7, 8],
            ple_conv: None,
        })
        .unwrap();
        let header_json = snap.header().to_json();
        let roundtripped: StateSnapshotHeader = serde_json::from_str(&header_json).unwrap();
        assert_eq!(&roundtripped, snap.header());
    }

    fn test_planner_response_format() -> Value {
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "planner_listing_v2_0_0",
                "strict": true,
                "schema": {
                    "type": "object",
                    "required": ["category", "title", "description", "brand", "model", "condition", "price", "attributes", "sources", "unfilled"],
                    "properties": {
                        "category": { "type": "string" },
                        "title": { "type": "string" },
                        "description": { "type": "string" },
                        "brand": { "type": "string" },
                        "model": { "type": "string" },
                        "condition": { "type": "string", "enum": ["New", "Like New", "Good", "Fair", "Faulty"] },
                        "price": {
                            "type": "object",
                            "required": ["amount", "currency"],
                            "properties": {
                                "amount": { "type": "integer" },
                                "currency": { "type": "string" }
                            }
                        },
                        "attributes": { "type": "object" },
                        "sources": {
                            "type": "object",
                            "additionalProperties": {
                                "type": "object",
                                "required": ["from", "quote"],
                                "properties": {
                                    "from": { "type": "string" },
                                    "quote": { "type": "string" }
                                }
                            }
                        },
                        "unfilled": { "type": "array", "items": { "type": "object" } }
                    }
                }
            }
        })
    }

    fn test_reviewer_response_format() -> Value {
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "reviewer_review_v2_0_0",
                "strict": true,
                "schema": {
                    "type": "object",
                    "required": ["score", "summary", "banned", "fixes", "questions", "sellerQuestions"],
                    "properties": {
                        "score": { "type": "integer", "minimum": 0, "maximum": 10 },
                        "summary": { "type": "string" },
                        "banned": {
                            "type": "object",
                            "required": ["isBlocked", "kind", "reason"],
                            "properties": {
                                "isBlocked": { "type": "boolean" },
                                "kind": { "type": ["string", "null"], "enum": ["banned_item", "scam", null] },
                                "reason": { "type": ["string", "null"] }
                            }
                        },
                        "fixes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["importance", "problem", "fix"],
                                "properties": {
                                    "field": { "type": "string" },
                                    "target": { "type": "string", "enum": ["photos"] },
                                    "importance": { "type": "string", "enum": ["important", "minor", "warning"] },
                                    "problem": { "type": "string" },
                                    "fix": { "type": "string" }
                                }
                            }
                        },
                        "questions": { "type": "array", "items": { "type": "string" } },
                        "sellerQuestions": { "type": "array", "items": { "type": "object" } }
                    }
                }
            }
        })
    }

    #[test]
    fn recursive_lookahead_handles_planner_nested_price_compact_and_pretty() {
        let planner =
            JsonSchemaLookahead::from_response_format(&test_planner_response_format()).unwrap();

        // Compact nested price.{amount, currency}
        let compact_before_price = "{\"category\":\"Mobile Phones\",\"title\":\"iPhone 15 Pro\",\"description\":\"Clean\",\"brand\":\"Apple\",\"model\":\"15 Pro\",\"condition\":\"Good\"";
        assert_eq!(
            planner.next_literal(compact_before_price).as_deref(),
            Some(",\"price\":{\"amount\":")
        );
        let compact_after_amount_comma =
            format!("{compact_before_price},\"price\":{{\"amount\":540,");
        assert_eq!(
            planner.next_literal(&compact_after_amount_comma).as_deref(),
            Some("\"currency\":\"")
        );
        let compact_after_currency = format!("{compact_after_amount_comma}\"currency\":\"GBP\"");
        assert_eq!(
            planner.next_literal(&compact_after_currency).as_deref(),
            Some("},\"attributes\":{")
        );

        // Pretty-printed 2-space nested price.{amount, currency}
        let pretty2_before_price = "{\n  \"category\": \"Mobile Phones\",\n  \"title\": \"iPhone 15 Pro\",\n  \"description\": \"Clean\",\n  \"brand\": \"Apple\",\n  \"model\": \"15 Pro\",\n  \"condition\": \"Good\"";
        assert_eq!(
            planner.next_literal(pretty2_before_price).as_deref(),
            Some(",\n  \"price\": {\n    \"amount\": ")
        );
        let pretty2_after_amount_comma =
            format!("{pretty2_before_price},\n  \"price\": {{\n    \"amount\": 540,");
        assert_eq!(
            planner.next_literal(&pretty2_after_amount_comma).as_deref(),
            Some("\n    \"currency\": \"")
        );
        let pretty2_after_currency =
            format!("{pretty2_after_amount_comma}\n    \"currency\": \"GBP\"");
        assert_eq!(
            planner.next_literal(&pretty2_after_currency).as_deref(),
            Some("\n  },\n  \"attributes\": {")
        );

        // Pretty-printed 4-space indent detection at depth 1 and depth 2
        let pretty4_prefix =
            "{\n    \"category\": \"Mobile Phones\",\n    \"price\": {\n        \"amount\": 540,";
        assert_eq!(
            planner.next_literal(pretty4_prefix).as_deref(),
            Some("\n        \"currency\": \"")
        );

        // Planner additionalProperties: sources.*.{from, quote} (both inline and multiline)
        let sources_inline = format!(
            "{pretty2_after_currency}\n  }},\n  \"attributes\": {{\"storage\": \"256GB\"}},\n  \"sources\": {{\n    \"/price\": {{\"from\": \"seller\""
        );
        assert_eq!(
            planner.next_literal(&sources_inline).as_deref(),
            Some(", \"quote\": \"")
        );
        let sources_closed = format!("{sources_inline}, \"quote\": \"Asking 540\"}}");
        assert_eq!(planner.next_literal(&sources_closed), None);
        let after_sources = format!("{sources_closed}\n  }}");
        assert_eq!(
            planner.next_literal(&after_sources).as_deref(),
            Some(",\n  \"unfilled\": [")
        );
    }

    #[test]
    fn recursive_lookahead_handles_reviewer_banned_and_fixes_array_of_objects() {
        let planner =
            JsonSchemaLookahead::from_response_format(&test_reviewer_response_format()).unwrap();

        // Reviewer banned.{isBlocked, kind, reason} in pretty 2-space JSON
        let after_summary = "{\n  \"score\": 8,\n  \"summary\": \"Good listing overall.\"";
        assert_eq!(
            planner.next_literal(after_summary).as_deref(),
            Some(",\n  \"banned\": {\n    \"isBlocked\": ")
        );
        let after_is_banned =
            format!("{after_summary},\n  \"banned\": {{\n    \"isBlocked\": false");
        assert_eq!(
            planner.next_literal(&after_is_banned).as_deref(),
            Some(",\n    \"kind\": ")
        );
        let after_kind = format!("{after_is_banned},\n    \"kind\": null");
        assert_eq!(
            planner.next_literal(&after_kind).as_deref(),
            Some(",\n    \"reason\": ")
        );
        let after_reason = format!("{after_kind},\n    \"reason\": null");
        assert_eq!(
            planner.next_literal(&after_reason).as_deref(),
            Some("\n  },\n  \"fixes\": [")
        );

        // Reviewer fixes[].{field, importance, problem, fix}
        let fix_after_field = format!(
            "{after_reason}\n  }},\n  \"fixes\": [\n    {{\n      \"field\": \"description\""
        );
        assert_eq!(
            planner.next_literal(&fix_after_field).as_deref(),
            Some(",\n      \"importance\": \"")
        );
        let fix_after_importance =
            format!("{fix_after_field},\n      \"importance\": \"important\"");
        assert_eq!(
            planner.next_literal(&fix_after_importance).as_deref(),
            Some(",\n      \"problem\": \"")
        );
        let fix_after_problem =
            format!("{fix_after_importance},\n      \"problem\": \"Missing IMEI check\"");
        assert_eq!(
            planner.next_literal(&fix_after_problem).as_deref(),
            Some(",\n      \"fix\": \"")
        );
        let fix_after_fix = format!("{fix_after_problem},\n      \"fix\": \"Confirm clean IMEI\"");
        assert_eq!(
            planner.next_literal(&fix_after_fix).as_deref(),
            Some("\n    }")
        );

        // Single-element enum `"target": {"enum": ["photos"]}` emits the exact constant literal
        let fix_target_partial =
            format!("{after_reason}\n  }},\n  \"fixes\": [\n    {{\n      \"tar");
        assert_eq!(
            planner.next_literal(&fix_target_partial).as_deref(),
            Some("get\": \"photos\"")
        );

        // After closing fixes[], parent resumes with questions
        let after_fixes_array = format!("{fix_after_fix}\n    }}\n  ]");
        assert_eq!(
            planner.next_literal(&after_fixes_array).as_deref(),
            Some(",\n  \"questions\": [")
        );

        // Compact Reviewer array-of-objects
        let compact_fix = "{\"score\":7,\"summary\":\"ok\",\"banned\":{\"isBlocked\":false,\"kind\":null,\"reason\":null},\"fixes\":[{\"field\":\"title\"";
        assert_eq!(
            planner.next_literal(compact_fix).as_deref(),
            Some(",\"importance\":\"")
        );
    }

    #[test]
    fn recursive_lookahead_completes_bpe_merged_opening_quote_and_partial_keys() {
        let planner =
            JsonSchemaLookahead::from_response_format(&test_planner_response_format()).unwrap();

        // BPE-merged opening quote right after "{\n  "
        assert_eq!(
            planner.next_literal("{\n  \"").as_deref(),
            Some("category\": \"")
        );

        // BPE-merged opening quote after comma + newline + indent
        assert_eq!(
            planner
                .next_literal("{\n  \"category\": \"Mobile Phones\",\n  \"")
                .as_deref(),
            Some("title\": \"")
        );

        // Partial key mid-word
        assert_eq!(
            planner
                .next_literal(
                    "{\n  \"category\": \"Mobile Phones\",\n  \"title\": \"iPhone\",\n  \"desc"
                )
                .as_deref(),
            Some("ription\": \"")
        );

        // Partial key for nested object chains right into its first required field
        assert_eq!(
            planner
                .next_literal("{\n  \"category\": \"Mobile Phones\",\n  \"pr")
                .as_deref(),
            Some("ice\": {\n    \"amount\": ")
        );

        // Complete key before closing quote
        assert_eq!(
            planner
                .next_literal("{\n  \"category\": \"Mobile Phones\",\n  \"title")
                .as_deref(),
            Some("\": \"")
        );

        // Partial key inside nested object
        assert_eq!(
            planner
                .next_literal("{\n  \"price\": {\n    \"amount\": 540,\n    \"cur")
                .as_deref(),
            Some("rency\": \"")
        );

        // Never completes inside a string value or after trailing backslash escape
        assert_eq!(planner.next_literal("{\n  \"category\": \"Mob"), None);
        assert_eq!(planner.next_literal("{\n  \"cat\\"), None);
        assert_eq!(planner.next_literal("{\n  \"unknown_xyz"), None);
    }

    #[test]
    fn recursive_lookahead_post_mtp_next_literal_for_candidate_bridges_closing_tokens() {
        let planner =
            JsonSchemaLookahead::from_response_format(&test_planner_response_format()).unwrap();

        // Prefix ends mid-string (lookahead alone returns None), candidate closes string `"`
        let mid_string = "{\n  \"category\": \"Mobile Phones";
        assert_eq!(planner.next_literal(mid_string), None);
        assert_eq!(
            planner
                .next_literal_for_candidate(mid_string, "\"")
                .as_deref(),
            Some(",\n  \"title\": \"")
        );

        // Candidate still inside string returns None
        assert_eq!(planner.next_literal_for_candidate(mid_string, " 256GB"), None);

        // Candidate closes nested price.currency string -> closes price and opens attributes
        let mid_currency = "{\n  \"category\": \"Phones\",\n  \"title\": \"T\",\n  \"description\": \"D\",\n  \"brand\": \"Apple\",\n  \"model\": \"15\",\n  \"condition\": \"Good\",\n  \"price\": {\n    \"amount\": 540,\n    \"currency\": \"GBP";
        assert_eq!(
            planner
                .next_literal_for_candidate(mid_currency, "\"")
                .as_deref(),
            Some("\n  },\n  \"attributes\": {")
        );

        // Reviewer candidate completes `false` -> predicts `,\n    "kind": `
        let reviewer =
            JsonSchemaLookahead::from_response_format(&test_reviewer_response_format()).unwrap();
        let mid_bool =
            "{\n  \"score\": 9,\n  \"summary\": \"Great\",\n  \"banned\": {\n    \"isBlocked\": fal";
        assert_eq!(reviewer.next_literal(mid_bool), None);
        assert_eq!(
            reviewer
                .next_literal_for_candidate(mid_bool, "se")
                .as_deref(),
            Some(",\n    \"kind\": ")
        );

        // Const field support (`"const": "GBP"`)
        let const_schema = json!({
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "required": ["amount", "currency"],
                    "properties": {
                        "amount": { "type": "integer" },
                        "currency": { "type": "string", "const": "GBP" }
                    }
                }
            }
        });
        let const_planner = JsonSchemaLookahead::from_response_format(&const_schema).unwrap();
        assert_eq!(
            const_planner
                .next_literal_for_candidate("{\"amount\": 540", ",")
                .as_deref(),
            Some(" \"currency\": \"GBP\"")
        );
    }

    #[test]
    fn v8_lookahead_strips_markdown_code_fences_and_handles_partial_opening_fences() {
        let reviewer =
            JsonSchemaLookahead::from_response_format(&test_reviewer_response_format()).unwrap();

        // Partial opening fences must return None without permanently invalidating later tokens.
        for partial in [
            "`",
            "``",
            "```",
            "```j",
            "```js",
            "```jso",
            "```json",
            "```JSON",
            "```json  ",
            "```json\r",
        ] {
            assert_eq!(
                reviewer.next_literal(partial),
                None,
                "partial opening fence {partial:?} should wait for newline"
            );
        }

        // Complete opening fence line (```json\n, ```JSON\r\n, ```\n, leading ws) exposes JSON root.
        assert_eq!(
            reviewer.next_literal("```json\n").as_deref(),
            Some("{\n  \"score\": ")
        );
        assert_eq!(
            reviewer.next_literal("```JSON\r\n").as_deref(),
            Some("{\n  \"score\": ")
        );
        assert_eq!(
            reviewer.next_literal("  \n```\n").as_deref(),
            Some("{\n  \"score\": ")
        );

        // Multi-part candidate completing the opening fence newline immediately proposes root opener.
        assert_eq!(
            reviewer
                .next_literal_for_candidate("```json", "\n")
                .as_deref(),
            Some("{\n  \"score\": ")
        );

        // Live V7 Reviewer regression case: fenced 2-space pretty JSON works through the entire object.
        let fenced_prefix = "```json\n{\n  \"score\": 8,\n  \"summary\": \"Good listing overall.\"";
        assert_eq!(
            reviewer.next_literal(fenced_prefix).as_deref(),
            Some(",\n  \"banned\": {\n    \"isBlocked\": ")
        );
        assert_eq!(
            reviewer
                .next_literal_for_candidate(
                    "```json\n{\n  \"score\": 8,\n  \"summary\": \"Good listing overall.",
                    "\""
                )
                .as_deref(),
            Some(",\n  \"banned\": {\n    \"isBlocked\": ")
        );

        // Non-json fence language tags remain invalid.
        assert_eq!(reviewer.next_literal("```python\n{"), None);
    }

    #[test]
    fn v8_lookahead_defaults_to_pretty_2_space_while_auto_detecting_other_styles() {
        assert_eq!(
            JsonFormattingStyle::default(),
            JsonFormattingStyle::Pretty { indent_spaces: 2 }
        );

        let planner =
            JsonSchemaLookahead::from_response_format(&test_planner_response_format()).unwrap();
        assert_eq!(
            planner.next_literal("").as_deref(),
            Some("{\n  \"category\": \"")
        );
        assert_eq!(
            planner.next_literal("{").as_deref(),
            Some("\n  \"category\": \"")
        );
        assert_eq!(
            planner.next_literal("{\n").as_deref(),
            Some("  \"category\": \"")
        );
        assert_eq!(
            planner.next_literal("{\n  ").as_deref(),
            Some("\"category\": \"")
        );

        // Explicit Spaced and Compact overrides continue to work.
        let spaced = planner.clone().with_style(JsonFormattingStyle::Spaced);
        assert_eq!(
            spaced.next_literal("").as_deref(),
            Some("{\"category\": \"")
        );
        let compact = planner.clone().with_style(JsonFormattingStyle::Compact);
        assert_eq!(
            compact.next_literal("").as_deref(),
            Some("{\"category\":\"")
        );

        // Auto-detection still overrides default Pretty when model emits Spaced, Compact, or 4-space.
        assert_eq!(
            planner.next_literal("{\"category\": \"Phones\"").as_deref(),
            Some(", \"title\": \"")
        );
        assert_eq!(
            planner.next_literal("{\"category\":\"Phones\"").as_deref(),
            Some(",\"title\":\"")
        );
        assert_eq!(
            planner
                .next_literal("{\n    \"category\": \"Phones\"")
                .as_deref(),
            Some(",\n    \"title\": \"")
        );
    }

    #[test]
    fn v8_lookahead_preserves_declared_property_order_when_optional_precedes_required() {
        // Explicit schema AST where optional `"field"` is declared BEFORE required `"importance"`,
        // `"problem"`, `"fix"` (matching reviewer.fixes.items declaration order).
        let fix_item = JsonSchemaNode::Object {
            fields: vec![
                JsonObjectField {
                    name: "field".to_string(),
                    required: false,
                    schema: JsonSchemaNode::Primitive(JsonValueKind::String),
                },
                JsonObjectField {
                    name: "importance".to_string(),
                    required: true,
                    schema: JsonSchemaNode::Primitive(JsonValueKind::String),
                },
                JsonObjectField {
                    name: "problem".to_string(),
                    required: true,
                    schema: JsonSchemaNode::Primitive(JsonValueKind::String),
                },
                JsonObjectField {
                    name: "fix".to_string(),
                    required: true,
                    schema: JsonSchemaNode::Primitive(JsonValueKind::String),
                },
                JsonObjectField {
                    name: "target".to_string(),
                    required: false,
                    schema: JsonSchemaNode::Constant {
                        kind: JsonValueKind::String,
                        literal: "\"photos\"".to_string(),
                    },
                },
            ],
            additional_properties: None,
        };
        let planner = JsonSchemaLookahead::from_root_schema(fix_item).unwrap();

        // Follows declared order: proposes optional `"field"` first instead of jumping to `"importance"`.
        assert_eq!(
            planner.next_literal("{").as_deref(),
            Some("\n  \"field\": \"")
        );
        assert_eq!(
            planner
                .next_literal("{\n  \"field\": \"description\"")
                .as_deref(),
            Some(",\n  \"importance\": \"")
        );
        assert_eq!(
            planner
                .next_literal("{\n  \"field\": \"description\",\n  \"importance\": \"important\"")
                .as_deref(),
            Some(",\n  \"problem\": \"")
        );
        assert_eq!(
            planner
                .next_literal(
                    "{\n  \"field\": \"description\",\n  \"importance\": \"important\",\n  \"problem\": \"Missing IMEI\""
                )
                .as_deref(),
            Some(",\n  \"fix\": \"")
        );
        // Once all required fields are emitted, closes the object instead of speculating trailing `"target"`.
        assert_eq!(
            planner
                .next_literal(
                    "{\n  \"field\": \"description\",\n  \"importance\": \"important\",\n  \"problem\": \"Missing IMEI\",\n  \"fix\": \"Add IMEI\""
                )
                .as_deref(),
            Some("\n}")
        );
        // If the model skipped optional `"field"` and emitted `"importance"`, it advances to `"problem"` and closes after `"fix"`.
        assert_eq!(
            planner
                .next_literal("{\n  \"importance\": \"important\"")
                .as_deref(),
            Some(",\n  \"problem\": \"")
        );
        assert_eq!(
            planner
                .next_literal(
                    "{\n  \"importance\": \"important\",\n  \"problem\": \"No box\",\n  \"fix\": \"Mention box\""
                )
                .as_deref(),
            Some("\n}")
        );
    }

    #[test]
    fn v8_incremental_cursor_and_cache_match_full_scan_with_o_delta_work() {
        let reviewer =
            JsonSchemaLookahead::from_response_format(&test_reviewer_response_format()).unwrap();

        let full_doc = "```json\n{\n  \"score\": 8,\n  \"summary\": \"Good listing overall with clean earpads and box.\",\n  \"banned\": {\n    \"isBlocked\": false,\n    \"kind\": null,\n    \"reason\": null\n  },\n  \"fixes\": [\n    {\n      \"field\": \"delivery\",\n      \"importance\": \"minor\",\n      \"problem\": \"No postage details\",\n      \"fix\": \"Add delivery options\"\n    }\n  ],\n  \"questions\": [\"Is postage tracked?\"],\n  \"sellerQuestions\": []\n}";

        // Character-by-character incremental cursor MUST match fresh one-shot scanning at every single boundary.
        let mut cursor = JsonLookaheadCursor::new();
        let fresh_planner =
            JsonSchemaLookahead::from_response_format(&test_reviewer_response_format()).unwrap();
        let mut prefix = String::new();
        for ch in full_doc.chars() {
            let mut ch_buf = [0u8; 4];
            let delta = ch.encode_utf8(&mut ch_buf);
            prefix.push_str(delta);
            cursor.advance(delta);

            let via_cursor = reviewer.next_literal_from_cursor(&cursor);
            let via_cached = reviewer.next_literal(&prefix);
            let via_fresh = fresh_planner.propose_next_literal_uncached(&[prefix.as_str()]);
            assert_eq!(
                via_cursor,
                via_fresh,
                "cursor diverged from fresh scan at prefix len {}",
                prefix.len()
            );
            assert_eq!(
                via_cached,
                via_fresh,
                "cached scan diverged from fresh scan at prefix len {}",
                prefix.len()
            );
        }

        // Verify total bytes scanned across the entire O(N) growing sequence is O(N), not O(N^2)!
        assert_eq!(cursor.bytes_scanned(), full_doc.len());
        assert_eq!(reviewer.cached_total_bytes_scanned(), full_doc.len());

        // Candidate suffix queries reuse the cached prefix without re-scanning or polluting the cache.
        let mid = "```json\n{\n  \"score\": 8,\n  \"summary\": \"Good listing";
        let _ = reviewer.next_literal(mid);
        let before_cand = reviewer.cached_total_bytes_scanned();
        assert_eq!(
            reviewer.next_literal_for_candidate(mid, "\"").as_deref(),
            Some(",\n  \"banned\": {\n    \"isBlocked\": ")
        );
        assert_eq!(
            reviewer
                .next_literal_for_candidate(mid, " overall\"")
                .as_deref(),
            Some(",\n  \"banned\": {\n    \"isBlocked\": ")
        );
        assert_eq!(
            reviewer.cached_total_bytes_scanned(),
            before_cand,
            "candidate suffix calls must reuse cached prefix without re-scanning it"
        );
    }

    #[test]
    fn v11_suffix_draft_matcher_prompt_incremental_priority_recency_and_cap() {
        // 1. Prompt match: 4-gram beats 3-gram even if 3-gram appeared more recently!
        let mut matcher = SuffixDraftMatcher::with_capacity(64);
        matcher.push_slice(&[
            1, 2, 3, 4, 100, 101, 102, 103, // earlier 4-gram [1,2,3,4] -> [100,101,102,103]
            9, 2, 3, 4, 200, 201, // more recent 3-gram [2,3,4] -> [200,201]
            1, 2, 3,
        ]);
        let m4 = matcher.propose(4, &[], 3);
        assert_eq!(m4.order, 4);
        assert_eq!(m4.tokens, vec![100, 101, 102]);

        // Cap respected (max_extra = 2 truncates 4-token continuation to 2).
        let m4_cap = matcher.propose(4, &[], 2);
        assert_eq!(m4_cap.order, 4);
        assert_eq!(m4_cap.tokens, vec![100, 101]);

        // 2. 3-gram match when 4-gram does not exist.
        let mut m3 = SuffixDraftMatcher::with_capacity(32);
        m3.push_slice(&[9, 2, 3, 4, 200, 201, 202, 7, 2, 3]);
        let res3 = m3.propose(4, &[], 3);
        assert_eq!(res3.order, 3);
        assert_eq!(res3.tokens, vec![200, 201, 202]);

        // 3. Recency priority: newer occurrence of the same 4-gram wins over older one.
        let mut rec = SuffixDraftMatcher::with_capacity(32);
        rec.push_slice(&[
            10, 20, 30, 40, 111, 112, 10, 20, 30, 40, 222, 223, 10, 20, 30,
        ]);
        let rec_res = rec.propose(40, &[], 2);
        assert_eq!(rec_res.order, 4);
        assert_eq!(rec_res.tokens, vec![222, 223]);

        // 4. Incremental generated-token self-repetition indexing (O(1) push).
        let mut inc = SuffixDraftMatcher::with_capacity(32);
        inc.push_slice(&[500, 501, 502]);
        assert_eq!(inc.propose(503, &[], 3).order, 0);
        // Model generates [503, 600, 601, 602, 501, 502], then emits cur_tok = 503.
        inc.push(503);
        inc.push_slice(&[600, 601, 602, 501, 502]);
        let inc_res = inc.propose(503, &[], 3);
        assert_eq!(inc_res.order, 3);
        assert_eq!(inc_res.tokens, vec![600, 601, 602]);

        // 5. Noisy order < 3 (2-gram only) MUST be rejected.
        let mut m2 = SuffixDraftMatcher::with_capacity(32);
        m2.push_slice(&[8, 8, 3, 4, 300, 301, 302, 7, 7, 3]);
        let res2 = m2.propose(4, &[], 3);
        assert_eq!(res2.order, 0);
        assert!(res2.tokens.is_empty());

        // 6. MTP tail extension across `[..history, cur_tok, ..existing_drafts]` using zero-alloc `propose_into`.
        let mut ext = SuffixDraftMatcher::with_capacity(32);
        ext.push_slice(&[10, 20, 30, 40, 50, 60, 70, 10, 20]);
        let mut drafts = vec![40];
        let order = ext.propose_into(30, &drafts.clone(), 2, &mut drafts);
        assert_eq!(order, 4);
        assert_eq!(drafts, vec![40, 50, 60]);

        // 7. Static boilerplate seeding: matches fallback, stops at boundary, overridden by live history.
        let mut bp = SuffixDraftMatcher::with_capacity(64);
        bp.seed_boilerplate(&[901, 902, 903, 904, 905]);
        bp.seed_boilerplate(&[910, 911, 912, 913]);
        bp.push_slice(&[901, 902]);
        let bp_res = bp.propose(903, &[], 5);
        assert_eq!(bp_res.order, 3);
        assert_eq!(bp_res.tokens, vec![904, 905]); // stops cleanly at boilerplate boundary!
        // Once live history emits [901, 902, 903, 999], live history overrides boilerplate.
        bp.push_slice(&[903, 999, 901, 902]);
        let live_res = bp.propose(903, &[], 5);
        assert_eq!(live_res.order, 3);
        assert_eq!(live_res.tokens, vec![999, 901, 902]);
    }

    #[test]
    fn v12_suffix_draft_matcher_unlocks_7_token_continuation_and_peeks_order() {
        let mut matcher = SuffixDraftMatcher::with_capacity(64);
        matcher.push_slice(&[
            10, 20, 30, 40, // 4-gram anchor
            101, 102, 103, 104, 105, 106, 107, 108, // 8 continuation tokens
            10, 20, 30,
        ]);

        // Zero-allocation peek reports order 4 before drafting.
        assert_eq!(matcher.peek_match_order(40, &[]), 4);
        assert_eq!(matcher.peek_match_order(999, &[]), 0);

        // `propose_into` returns up to 7 continuation tokens (`B = 8`).
        let mut out = Vec::new();
        let order = matcher.propose_into(40, &[], 7, &mut out);
        assert_eq!(order, 4);
        assert_eq!(out, vec![101, 102, 103, 104, 105, 106, 107]);

        // `extend_drafts_in_place` extends an existing 2-token MTP draft up to 7 total drafts (`B = 8`).
        let mut m3 = SuffixDraftMatcher::with_capacity(64);
        m3.push_slice(&[
            50, 60, 70, 201, 202, 203, 204, 205,
            206, // 3-gram [50,60,70] -> 6 continuation tokens
            50,
        ]);
        let mut drafts = vec![70];
        assert_eq!(m3.peek_match_order(60, &drafts), 3);
        let ext_order = m3.extend_drafts_in_place(60, &mut drafts, 7);
        assert_eq!(ext_order, 3);
        assert_eq!(drafts, vec![70, 201, 202, 203, 204, 205, 206]);
    }
}

#[cfg(test)]
mod wave1c_tests {
    use super::*;
    use serde_json::json;

    /// Real Reviewer 2.0.2 tool array (`find_option` + `submit_check`, web search off),
    /// copied from `PERENCE-Standard-R/backend/src/release_bundles/v2_0_2/reviewer_review.rs`.
    fn reviewer_v2_0_2_tools() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "find_option",
                    "description": "Search a field's options when it has too many to list.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "field": { "type": "string", "description": "The field path, like /model" },
                            "words": { "type": "string", "description": "A few words to match" }
                        },
                        "required": ["field", "words"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_check",
                    "description": "Send the review for the backend to check.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "score": { "type": "integer", "minimum": 0, "maximum": 10 },
                            "summary": { "type": "string", "minLength": 1, "maxLength": 600 },
                            "banned": {
                                "type": "object",
                                "properties": {
                                    "isBlocked": { "type": "boolean" },
                                    "kind": { "type": ["string", "null"], "enum": ["banned_item", "scam", null] },
                                    "reason": { "type": ["string", "null"], "maxLength": 300 }
                                },
                                "required": ["isBlocked"]
                            },
                            "fixes": {
                                "type": "array",
                                "maxItems": 10,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "field": { "type": "string" },
                                        "target": { "type": "string", "enum": ["photos"] },
                                        "importance": { "type": "string", "enum": ["important", "minor", "warning"] },
                                        "problem": { "type": "string", "minLength": 1, "maxLength": 300 },
                                        "fix": { "type": "string", "minLength": 1, "maxLength": 300 }
                                    },
                                    "required": ["importance", "problem", "fix"]
                                }
                            },
                            "questions": { "type": "array", "maxItems": 6, "items": { "type": "string" } },
                            "sources": {
                                "type": "array",
                                "maxItems": 6,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "url": { "type": "string", "minLength": 1 },
                                        "title": { "type": "string" },
                                        "finding": { "type": "string", "minLength": 1 }
                                    },
                                    "required": ["url", "finding"]
                                }
                            }
                        }
                    }
                }
            }
        ])
    }

    /// Real Planner 2.0.1 tools subset (`ask_seller`, `cannot_list`, `submit_record`), copied from
    /// `PERENCE-Standard-R/backend/src/release_bundles/v2_0_1/planner_run.rs`.
    pub(super) fn planner_v2_0_1_tools() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "ask_seller",
                    "description": "Ask the seller what only they know, or resolve a source discrepancy with its URL. Pauses the listing.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "questions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "question": { "type": "string" },
                                        "photoMismatch": { "type": "boolean" },
                                        "field": { "type": "string" }
                                    },
                                    "required": ["question"]
                                }
                            }
                        },
                        "required": ["questions"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "cannot_list",
                    "description": "End the listing.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cause": { "type": "string", "enum": ["not_sold", "photos_dont_match"] },
                            "reason": { "type": "string" }
                        },
                        "required": ["cause", "reason"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_record",
                    "description": "Submit the finished listing for the backend to check.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "item": { "type": "object", "description": "The listing, in the standard's field names" },
                            "sources": { "type": "object", "description": "Field path to where its value came from" },
                            "unfilled": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": { "field": { "type": "string" }, "reason": { "type": "string" } }
                                }
                            }
                        },
                        "required": ["item"]
                    }
                }
            }
        ])
    }

    /// Real Chat Assistant 2.0.1 tools subset, copied from
    /// `PERENCE-Standard-R/backend/src/release_bundles/v2_0_1/ask_answer.rs`.
    fn ask_v2_0_1_tools() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "search_kb",
                    "description": "Search the standard's documents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "queries": { "type": "array", "items": { "type": "string" } },
                            "top_k": { "type": "integer" }
                        },
                        "required": ["queries"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_doc",
                    "description": "Open one of the standard's documents and read all of it.",
                    "parameters": {
                        "type": "object",
                        "properties": { "document": { "type": "string" } },
                        "required": ["document"]
                    }
                }
            }
        ])
    }

    pub(super) fn planner_hints() -> SchemaHints {
        SchemaHints {
            expected_tool: Some("submit_record".to_string()),
            item_fields: vec![
                "title".to_string(),
                "condition".to_string(),
                "price".to_string(),
            ],
            enum_options: [(
                "/condition".to_string(),
                vec![
                    "New".to_string(),
                    "Like New".to_string(),
                    "Good".to_string(),
                    "Fair".to_string(),
                    "Faulty".to_string(),
                ],
            )]
            .into_iter()
            .collect(),
            seed_quotes: vec!["Battery health is 91% in Settings.".to_string()],
            gaps: Vec::new(),
        }
    }

    #[test]
    fn wave1c_json_lookahead_completes_multi_value_string_enums_by_unique_prefix() {
        let la = JsonSchemaLookahead::from_json_schema(&json!({
            "type": "object",
            "properties": {
                "importance": { "type": "string", "enum": ["important", "minor", "warning"] },
                "problem": { "type": "string" }
            },
            "required": ["importance", "problem"]
        }))
        .expect("schema");
        assert_eq!(
            la.propose_next_literal(r#"{"importance": "w"#).as_deref(),
            Some(r#"arning""#)
        );
        assert_eq!(
            la.propose_next_literal(r#"{"importance": "mi"#).as_deref(),
            Some(r#"nor""#)
        );
        // Ambiguous (three options) and out-of-enum prefixes never draft.
        assert_eq!(la.propose_next_literal(r#"{"importance": ""#), None);
        assert_eq!(la.propose_next_literal(r#"{"importance": "critical"#), None);
        // A completed enum value still flows into the next key.
        assert_eq!(
            la.propose_next_literal(r#"{"importance": "minor""#)
                .as_deref(),
            Some(r#", "problem": ""#)
        );
    }

    #[test]
    fn wave1c_grammar_drafter_follows_real_qwen4_xml_for_reviewer_submit_check() {
        let drafter =
            ToolCallGrammarDrafter::from_openai_tools(&reviewer_v2_0_2_tools()).expect("tools");
        assert_eq!(
            drafter.function_names(),
            vec!["find_option", "submit_check"]
        );
        assert_eq!(
            drafter.parameter_order("find_option"),
            Some(vec!["field", "words"])
        );

        // Two functions, no hint: only the shared XML scaffold is drafted.
        assert_eq!(
            drafter.propose_next_literal("<tool_call>").as_deref(),
            Some("\n<function=")
        );
        assert_eq!(
            drafter.propose_next_literal("<tool_call>\n<fun").as_deref(),
            Some("ction=")
        );
        // Unique function-name prefix completes the header and the first parameter opener.
        assert_eq!(
            drafter
                .propose_next_literal("<tool_call>\n<function=sub")
                .as_deref(),
            Some("mit_review>\n<parameter=banned>\n{\"isBlocked\":")
        );

        let head = "<tool_call>\n<function=submit_check>\n";
        // Nested JSON parameter delegates to the JSON lookahead (compact, as Qwen4 renders it).
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{head}<parameter=fixes>\n[{{"))
                .as_deref(),
            Some("\"importance\":\"")
        );
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{head}<parameter=fixes>\n[{{\"importance\":\"w"))
                .as_deref(),
            Some("arning\"")
        );
        assert_eq!(
            drafter
                .propose_next_literal(&format!(
                    "{head}<parameter=fixes>\n[{{\"importance\":\"minor\""
                ))
                .as_deref(),
            Some(",\"problem\":\"")
        );
        // A closed JSON root closes the parameter and opens the next one in schema order.
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{head}<parameter=fixes>\n[]"))
                .as_deref(),
            Some("\n</parameter>\n<parameter=questions>\n[")
        );
        // Primitive values: partial `</parameter>` completes the close + next opener.
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{head}<parameter=score>\n7\n</"))
                .as_deref(),
            Some("parameter>\n<parameter=sources>\n[")
        );
        assert_eq!(
            drafter.propose_next_literal(&format!("{head}<parameter=score>\n7")),
            None
        );
        // Partial parameter key completes in schema order.
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{head}<parameter=sum"))
                .as_deref(),
            Some("mary>\n")
        );
        // After the last parameter, the function and tool call close.
        assert_eq!(
            drafter
                .propose_next_literal(&format!(
                    "{head}<parameter=summary>\nClean listing.\n</parameter>"
                ))
                .as_deref(),
            Some("\n</function>\n</tool_call>")
        );
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{head}</function>"))
                .as_deref(),
            Some("\n</tool_call>")
        );
        // Outside a tool call, or after it closed, nothing is drafted.
        assert_eq!(drafter.propose_next_literal("Plain answer text"), None);
        assert_eq!(
            drafter.propose_next_literal(&format!("{head}</function>\n</tool_call>")),
            None
        );
        // Unknown function names never draft.
        assert_eq!(
            drafter.propose_next_literal("<tool_call>\n<function=web_search>\n"),
            None
        );
    }

    #[test]
    fn wave1c_grammar_drafter_uses_perence_schema_hints_for_planner_submit_record() {
        let drafter = ToolCallGrammarDrafter::from_openai_tools(&planner_v2_0_1_tools())
            .expect("tools")
            .with_schema_hints(&planner_hints());

        // The expected tool is drafted straight after `<tool_call>`.
        assert_eq!(
            drafter.propose_next_literal("<tool_call>").as_deref(),
            Some("\n<function=submit_record>\n<parameter=item>\n{")
        );
        let item = "<tool_call>\n<function=submit_record>\n<parameter=item>\n";
        // Standard `item.*` field names come from the hints.
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{item}{{\"ti"))
                .as_deref(),
            Some("tle\":")
        );
        // Standard enum options complete by unique prefix.
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{item}{{\"title\":\"iPhone\",\"condition\":\"Li"))
                .as_deref(),
            Some("ke New\"")
        );
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{item}{{\"title\":\"iPhone\",\"condition\":\"Fa")),
            None
        );
        // `item` closes, then the real `sources` and `unfilled` parameters follow in order.
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{item}{{\"title\":\"iPhone\"}}"))
                .as_deref(),
            Some("\n</parameter>\n<parameter=sources>\n{")
        );
        let sources =
            format!("{item}{{\"title\":\"iPhone\"}}\n</parameter>\n<parameter=sources>\n");
        // `sources` values use the real Planner source enum (`seller | photo | web | ai`), drafting
        // the most common `seller` source with its quote.
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{sources}{{\"/title\":"))
                .as_deref(),
            Some("{\"from\":\"seller\",\"quote\":\"")
        );
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{sources}{{\"/title\":{{\"from\":\"s"))
                .as_deref(),
            Some("eller\"")
        );
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{sources}{{\"/title\":{{\"from\":\"w"))
                .as_deref(),
            Some("eb\"")
        );
        assert_eq!(
            drafter
                .propose_next_literal(&format!("{sources}{{}}"))
                .as_deref(),
            Some("\n</parameter>\n<parameter=unfilled>\n[")
        );
        // Top-level string enum parameters complete too (`cannot_list.cause`).
        assert_eq!(
            drafter
                .propose_next_literal("<tool_call>\n<function=cannot_list>\n<parameter=cause>\nph")
                .as_deref(),
            Some("otos_dont_match\n</parameter>\n<parameter=reason>\n")
        );

        // Grammar fragments + seller quotes pre-seed the suffix matcher.
        let frags = drafter.boilerplate_fragments();
        assert!(
            frags
                .iter()
                .any(|f| f.contains("<function=submit_record>"))
        );
        assert!(
            frags
                .iter()
                .any(|f| f == "Battery health is 91% in Settings.")
        );
        let encode = |s: &str| s.bytes().map(i32::from).collect::<Vec<i32>>();
        let mut matcher = SuffixDraftMatcher::with_capacity(512);
        drafter.seed_suffix_matcher(&mut matcher, encode);
        matcher.push_slice(&encode("\"quote\":\"Battery hea"));
        let res = matcher.propose(i32::from(b'l'), &[], 8);
        assert_eq!(res.order, 4);
        assert_eq!(res.tokens, encode("th is 91"));
    }

    #[test]
    fn wave7b_grammar_drafter_opens_the_hinted_tool_call_right_after_think() {
        let drafter = ToolCallGrammarDrafter::from_openai_tools(&planner_v2_0_1_tools())
            .expect("tools")
            .with_schema_hints(&planner_hints());
        // `</think>` with a hinted tool: the envelope is the only continuation PERENCE expects.
        assert_eq!(
            drafter.propose_next_literal("Photos match.</think>").as_deref(),
            Some("\n\n<tool_call>")
        );
        assert_eq!(
            drafter.propose_next_literal("Photos match.</think>\n").as_deref(),
            Some("\n<tool_call>")
        );
        assert_eq!(
            drafter.propose_next_literal("Photos match.</think>\n\n").as_deref(),
            Some("<tool_call>")
        );
        // Chained: envelope, function header and the first parameter opener in one round.
        let chained = drafter
            .propose_chained_literal("Photos match.</think>")
            .expect("chained envelope");
        assert!(
            chained.starts_with("\n\n<tool_call>\n<function=submit_record>\n<parameter=item>\n{"),
            "{chained:?}"
        );
        // Prose after `</think>`, a still-open think block, or a finished call never draft.
        assert_eq!(drafter.propose_next_literal("ok</think>\n\nThe"), None);
        assert_eq!(drafter.propose_next_literal("Still checking the photos"), None);
        assert_eq!(
            drafter.propose_next_literal(
                "ok</think>\n\n<tool_call>\n<function=submit_record>\n</function>\n</tool_call>"
            ),
            None
        );

        // Without a hinted tool the model may answer in prose, so nothing is drafted.
        let unhinted =
            ToolCallGrammarDrafter::from_openai_tools(&reviewer_v2_0_2_tools()).expect("tools");
        assert_eq!(unhinted.propose_next_literal("ok</think>"), None);
        let single = ToolCallGrammarDrafter::from_openai_tools(&json!([ask_v2_0_1_tools()[1]]))
            .expect("tools");
        assert_eq!(single.propose_next_literal("ok</think>"), None);
    }

    #[test]
    fn wave1c_grammar_drafter_handles_ask_tools_and_single_function_defaults() {
        let drafter =
            ToolCallGrammarDrafter::from_openai_tools(&ask_v2_0_1_tools()).expect("tools");
        assert_eq!(
            drafter
                .propose_next_literal("<tool_call>\n<function=search_kb>")
                .as_deref(),
            Some("\n<parameter=queries>\n[")
        );
        assert_eq!(
            drafter
                .propose_next_literal(
                    "<tool_call>\n<function=get_doc>\n<parameter=document>\nd3\n</"
                )
                .as_deref(),
            Some("parameter>\n</function>\n</tool_call>")
        );
        assert!(ToolCallGrammarDrafter::from_openai_tools(&json!([])).is_none());
        assert!(ToolCallGrammarDrafter::from_openai_tools(&json!({"not": "tools"})).is_none());
    }

    #[test]
    fn wave1c_static_boilerplate_uses_real_perence_enums_and_qwen4_xml_tool_calls() {
        let sg = static_tool_json_boilerplate(&ToolId::Reviewer);
        assert!(sg.iter().all(|f| !f.contains("critical")), "{sg:?}");
        for importance in ["important", "minor", "warning"] {
            let needle = format!("\"importance\":\"{importance}\"");
            assert!(sg.iter().any(|f| f.contains(&needle)), "missing {needle}");
        }
        assert!(sg.iter().any(|f| f.contains("<function=submit_check>")));

        let planner = static_tool_json_boilerplate(&ToolId::Planner);
        for needle in [
            "<function=submit_record>\n<parameter=item>\n",
            "\n</parameter>\n<parameter=sources>\n",
            "\n</parameter>\n<parameter=unfilled>\n",
            "{\"from\":\"seller\",\"quote\":\"",
            "\n</parameter>\n</function>\n</tool_call>",
        ] {
            assert!(
                planner.iter().any(|f| f.contains(needle)),
                "missing {needle:?}"
            );
        }

        let ask = static_tool_json_boilerplate(&ToolId::ChatAssistant);
        assert!(ask.iter().any(|f| f.contains("<function=search_kb>")));
        assert!(static_tool_json_boilerplate(&ToolId::Custom("x".into())).is_empty());

        // Every fragment is long enough (>= 4 byte tokens) to be seeded.
        for frag in sg.iter().chain(planner).chain(ask) {
            assert!(frag.len() >= 4, "{frag:?}");
        }
    }

    #[test]
    fn wave1c_request_contract_parses_headers_with_tool_priority_defaults() {
        let headers = [
            ("X-PERENCE-Tool", "planner"),
            ("x-perence-release", "2.0.1"),
            ("x-perence-run-id", "run_planner_1"),
            ("x-perence-tenant-id", "tenant_meridian"),
        ];
        let c = RequestContract::parse(headers, None).expect("contract");
        assert_eq!(c.tool, ToolId::Planner);
        assert_eq!(c.release, "2.0.1");
        assert_eq!(c.run_id.as_deref(), Some("run_planner_1"));
        assert_eq!(c.tenant_id.as_deref(), Some("tenant_meridian"));
        assert_eq!(c.priority, RequestPriority::Background);
        assert!(!c.zdr);
        assert_eq!(c.cache_ttl_secs, DEFAULT_CACHE_TTL_SECS);
        assert_eq!(DEFAULT_CACHE_TTL_SECS, 3600);
        assert_eq!(c.schema_hints, None);
        assert_eq!(
            c.tool_hint(),
            RequestToolHint::new(ToolId::Planner, "2.0.1")
        );

        let sg = RequestContract::parse([("x-perence-tool", "reviewer")], None).unwrap();
        assert_eq!(sg.priority, RequestPriority::Background);
        assert_eq!(sg.release, DEFAULT_TOOL_RELEASE);

        let ask = RequestContract::parse([("x-perence-tool", "chat-assistant")], None).unwrap();
        assert_eq!(ask.priority, RequestPriority::Interactive);
        let ask_bg = RequestContract::parse(
            [
                ("x-perence-tool", "chat-assistant"),
                ("X-Perence-Priority", "Background"),
            ],
            None,
        )
        .unwrap();
        assert_eq!(ask_bg.priority, RequestPriority::Background);
        let planner_fg = RequestContract::parse(
            [
                ("x-perence-tool", "planner"),
                ("x-perence-priority", "interactive"),
            ],
            None,
        )
        .unwrap();
        assert_eq!(planner_fg.priority, RequestPriority::Interactive);

        // No resolvable tool: no contract.
        assert!(RequestContract::parse([("x-other", "1")], None).is_none());
    }

    #[test]
    fn wave1c_request_contract_reads_openai_and_anthropic_cache_fields_and_zdr() {
        let empty: [(&str, &str); 0] = [];
        // OpenAI `prompt_cache_key` + `prompt_cache_retention`.
        let body = json!({
            "metadata": { "perence_tool": "chat-assistant", "perence_release": "2.0.1" },
            "prompt_cache_key": "run_ask_7",
            "prompt_cache_retention": "24h"
        });
        let c = RequestContract::parse(empty, Some(&body)).unwrap();
        assert_eq!(c.tool, ToolId::ChatAssistant);
        assert_eq!(c.release, "2.0.1");
        assert_eq!(c.run_id.as_deref(), Some("run_ask_7"));
        assert_eq!(c.cache_ttl_secs, 86_400);
        // Header run id wins over `prompt_cache_key`; header TTL wins over body retention.
        let c = RequestContract::parse(
            [
                ("x-perence-run-id", "hdr_run"),
                ("x-perence-cache-ttl-sec", "600"),
            ],
            Some(&body),
        )
        .unwrap();
        assert_eq!(c.run_id.as_deref(), Some("hdr_run"));
        assert_eq!(c.cache_ttl_secs, 600);

        for (raw, secs) in [
            ("5m", Some(300)),
            ("1h", Some(3600)),
            ("24h", Some(86_400)),
            ("90s", Some(90)),
            ("in-memory", Some(300)),
            ("in_memory", Some(300)),
            ("none", Some(0)),
            ("1200", Some(1200)),
            ("soon", None),
        ] {
            assert_eq!(parse_cache_retention_secs(raw), secs, "{raw}");
        }

        // Anthropic `cache_control` breakpoints on message content parts.
        let anthropic = json!({
            "messages": [
                { "role": "system", "content": [
                    { "type": "text", "text": "System prompt: tool-gamma. Rules.",
                      "cache_control": { "type": "ephemeral", "ttl": "1h" } }
                ]},
                { "role": "user", "content": "listing" }
            ]
        });
        let c = RequestContract::parse(empty, Some(&anthropic)).unwrap();
        assert_eq!(c.tool, ToolId::Reviewer);
        assert_eq!(c.cache_ttl_secs, 3600);
        let ephemeral = json!({
            "messages": [
                { "role": "system", "content": [
                    { "type": "text", "text": "System prompt: tool-alpha.",
                      "cache_control": { "type": "ephemeral" } }
                ]}
            ]
        });
        assert_eq!(
            RequestContract::parse(empty, Some(&ephemeral))
                .unwrap()
                .cache_ttl_secs,
            300
        );

        // ZDR: header, `store: false`, or `prompt_cache_retention: "none"`, always TTL 0.
        let zdr_hdr = RequestContract::parse(
            [
                ("x-perence-tool", "chat-assistant"),
                ("x-perence-zdr", "true"),
                ("x-perence-cache-ttl-sec", "600"),
            ],
            None,
        )
        .unwrap();
        assert!(zdr_hdr.zdr);
        assert_eq!(zdr_hdr.cache_ttl_secs, 0);
        let store_false = json!({ "metadata": { "perence_tool": "planner" }, "store": false });
        let c = RequestContract::parse(empty, Some(&store_false)).unwrap();
        assert!(c.zdr);
        assert_eq!(c.cache_ttl_secs, 0);
        let retention_none =
            json!({ "metadata": { "perence_tool": "planner" }, "prompt_cache_retention": "none" });
        let c = RequestContract::parse(empty, Some(&retention_none)).unwrap();
        assert!(c.zdr);
        assert_eq!(c.cache_ttl_secs, 0);
        let not_zdr = RequestContract::parse(
            [("x-perence-tool", "planner"), ("x-perence-zdr", "false")],
            None,
        )
        .unwrap();
        assert!(!not_zdr.zdr);
    }

    #[test]
    fn wave1c_request_contract_parses_schema_hints_from_body_or_metadata_string() {
        let hints_json = json!({
            "expected_tool": "submit_record",
            "item_fields": ["title", "condition", "price"],
            "enum_options": { "/condition": ["New", "Like New", "Good", "Fair", "Faulty"] },
            "seed_quotes": ["Battery health is 91% in Settings."]
        });
        let body = json!({
            "metadata": { "perence_tool": "planner" },
            "perence_schema_hints": hints_json
        });
        let empty: [(&str, &str); 0] = [];
        let c = RequestContract::parse(empty, Some(&body)).unwrap();
        assert_eq!(c.schema_hints, Some(planner_hints()));

        // OpenAI `metadata` values are strings: accept JSON-encoded hints there too.
        let body = json!({
            "metadata": {
                "perence_tool": "planner",
                "perence_schema_hints": hints_json.to_string()
            }
        });
        let c = RequestContract::parse(empty, Some(&body)).unwrap();
        assert_eq!(c.schema_hints, Some(planner_hints()));
    }
}

#[cfg(test)]
mod v14_tests {
    use super::wave1c_tests::{planner_hints, planner_v2_0_1_tools};
    use super::*;
    use serde_json::json;

    /// Multi-character pieces a BPE vocabulary merges (structural JSON and Qwen4 XML tool-call
    /// punctuation). Anything else is a word (`[ ]?[A-Za-z0-9/%£]+`) or a single character.
    const TEST_VOCAB: &[&str] = &[
        "<tool_call>",
        "<function=",
        "<parameter=",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "\",\n      \"",
        "\",\n  \"",
        ",\n  \"",
        "\", \"",
        "\": [\n    {\n      \"",
        "\": \"",
        "\": {",
        "\",\"",
        "\":\"",
        "\":",
        "\": ",
        "{\"",
        "{\n  \"",
    ];

    fn piece_id(piece: &str) -> i32 {
        let mut h: u32 = 0x811c_9dc5;
        for b in piece.bytes() {
            h ^= u32::from(b);
            h = h.wrapping_mul(0x0100_0193);
        }
        (h & 0x3fff_ffff) as i32
    }

    fn is_word_char(c: char) -> bool {
        c.is_ascii_alphanumeric() || matches!(c, '/' | '%' | '£' | '_')
    }

    /// Deterministic greedy longest-match test tokenizer.
    fn encode(text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            if let Some(piece) = TEST_VOCAB
                .iter()
                .filter(|p| rest.starts_with(**p))
                .max_by_key(|p| p.len())
            {
                out.push(piece_id(piece));
                rest = &rest[piece.len()..];
                continue;
            }
            let mut chars = rest.char_indices();
            let (_, first) = chars.next().expect("non-empty");
            let starts_word = is_word_char(first)
                || (first == ' ' && rest[1..].chars().next().is_some_and(is_word_char));
            let end = if starts_word {
                rest[first.len_utf8()..]
                    .char_indices()
                    .find(|(_, c)| !is_word_char(*c))
                    .map_or(rest.len(), |(i, _)| i + first.len_utf8())
            } else {
                first.len_utf8()
            };
            out.push(piece_id(&rest[..end]));
            rest = &rest[end..];
        }
        out
    }

    /// Classic Planner `response_format` (`category, title, description, price, condition, sources`).
    fn classic_planner_lookahead() -> JsonSchemaLookahead {
        JsonSchemaLookahead::from_response_format(&json!({
            "type": "json_schema",
            "json_schema": { "name": "planner", "schema": {
                "type": "object",
                "required": ["category", "title", "description", "price", "condition", "sources"],
                "properties": {
                    "category": { "type": "string" },
                    "title": { "type": "string" },
                    "description": { "type": "string" },
                    "price": {
                        "type": "object",
                        "required": ["amount", "currency"],
                        "properties": {
                            "amount": { "type": "integer" },
                            "currency": { "type": "string" }
                        }
                    },
                    "condition": { "type": "string", "enum": ["New", "Like New", "Good", "Fair", "Faulty"] },
                    "sources": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "required": ["from", "quote"],
                            "properties": {
                                "from": { "type": "string", "enum": ["seller", "photo", "web", "ai"] },
                                "quote": { "type": "string" }
                            }
                        }
                    }
                }
            }}
        }))
        .expect("planner lookahead")
    }

    /// Classic Reviewer `response_format` (`score, summary, issues, banned`).
    fn classic_reviewer_lookahead() -> JsonSchemaLookahead {
        JsonSchemaLookahead::from_response_format(&json!({
            "type": "json_schema",
            "json_schema": { "name": "reviewer", "schema": {
                "type": "object",
                "required": ["score", "summary", "issues", "banned"],
                "properties": {
                    "score": { "type": "integer" },
                    "summary": { "type": "string" },
                    "issues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["importance", "problem"],
                            "properties": {
                                "importance": { "type": "string", "enum": ["important", "minor", "warning"] },
                                "problem": { "type": "string" }
                            }
                        }
                    },
                    "banned": {
                        "type": "object",
                        "required": ["isBlocked"],
                        "properties": { "isBlocked": { "type": "boolean" } }
                    }
                }
            }}
        }))
        .expect("reviewer lookahead")
    }

    #[test]
    fn v14_json_lookahead_chains_enum_close_into_next_key_transitions() {
        let planner = classic_planner_lookahead();
        let prefix = "{\n  \"category\": \"Mobile Phones\",\n  \"title\": \"Apple iPhone 15 Pro\",\n  \"description\": \"Clean\",\n  \"price\": {\n    \"amount\": 540,\n    \"currency\": \"GBP\"\n  },\n  \"condition\": \"Li";
        // The single-step literal stops at the closing quote of the enum value ...
        assert_eq!(planner.next_literal(prefix).as_deref(), Some("ke New\""));
        // ... while the chained literal carries straight into the next key's value opener.
        assert_eq!(
            planner.propose_chained_literal(prefix).as_deref(),
            Some("ke New\",\n  \"sources\": {")
        );
        // Multi-key transition after a nested object closes: `"GBP"` -> `\n  },\n  "condition": "`.
        let after_currency = "{\n  \"category\": \"Mobile Phones\",\n  \"title\": \"Apple iPhone 15 Pro\",\n  \"description\": \"Clean\",\n  \"price\": {\n    \"amount\": 540,\n    \"currency\": \"GBP\"";
        assert_eq!(
            planner.propose_chained_literal(after_currency).as_deref(),
            Some("\n  },\n  \"condition\": \"")
        );
        // Inside a free string the chain proposes nothing.
        assert_eq!(
            planner.propose_chained_literal("{\n  \"category\": \"Mobile"),
            None
        );

        let reviewer = classic_reviewer_lookahead();
        let issue = "{\n  \"score\": 6,\n  \"summary\": \"Mostly fine\",\n  \"issues\": [\n    {\n      \"importance\": \"mi";
        assert_eq!(reviewer.next_literal(issue).as_deref(), Some("nor\""));
        assert_eq!(
            reviewer.propose_chained_literal(issue).as_deref(),
            Some("nor\",\n      \"problem\": \"")
        );
        let after_summary = "{\n  \"score\": 6,\n  \"summary\": \"Mostly fine\"";
        assert_eq!(
            reviewer.propose_chained_literal(after_summary).as_deref(),
            Some(",\n  \"issues\": [")
        );
        // A cursor-based chain matches the prefix-based chain exactly.
        let mut cursor = JsonLookaheadCursor::new();
        cursor.advance(issue);
        assert_eq!(
            reviewer.next_chained_literal_from_cursor(&cursor),
            reviewer.propose_chained_literal(issue)
        );
    }

    #[test]
    fn v14_select_verify_budget_is_adaptive_to_deterministic_draft_count() {
        let b = |g, s| {
            let v = select_v14_verify_budget(g, s);
            (v.mtp_budget, v.target_batch_b)
        };
        // Open prose: lean MTP_STEPS = 2 (B = 3).
        assert_eq!(b(0, 0), (V14_PROSE_MTP_STEPS, 3));
        // 1..2 deterministic tokens: capped at B = 4.
        assert_eq!(b(1, 0), (2, 4));
        assert_eq!(b(0, 1), (2, 4));
        assert_eq!(b(2, 0), (1, 4));
        assert_eq!(b(1, 1), (1, 4));
        // >= 3: skip MTP entirely (V12's proven threshold), verify only the deterministic drafts.
        assert_eq!(b(3, 0), (0, 4));
        assert_eq!(b(2, 1), (0, 4));
        assert_eq!(b(4, 0), (0, 5));
        assert_eq!(b(3, 2), (0, 6));
        assert_eq!(b(5, 2), (0, V14_MAX_BATCH_B));
        // Never exceeds B = 8 even with oversized inputs.
        assert_eq!(b(9, 9), (0, V14_MAX_BATCH_B));
    }

    #[test]
    fn v14_classic_json_chains_grammar_then_suffix_seller_quote_and_skips_mtp() {
        let planner = classic_planner_lookahead();
        // Trip 2 context: trip 1's listing is in the prompt, so its seller quote is copyable.
        let prompt = "{\n  \"condition\": \"Good\",\n  \"sources\": {\n    \"/condition\": {\"from\": \"seller\", \"quote\": \"Battery health is 91% in Settings.\"}\n  }\n}";
        let committed = "{\n  \"category\": \"Mobile Phones\",\n  \"title\": \"Apple iPhone 15 Pro\",\n  \"description\": \"Clean\",\n  \"price\": {\n    \"amount\": 540,\n    \"currency\": \"GBP\"\n  },\n  \"condition\": \"Good\",\n  \"sources\": {\n    \"/condition\": {\"from\": \"sel";
        let mut history = encode(committed);
        let cur_tok = history.pop().expect("cur tok");
        let mut matcher = SuffixDraftMatcher::with_capacity(512);
        matcher.push_slice(&encode(prompt));
        matcher.push_slice(&history);

        let plan =
            plan_v14_chained_drafts(committed, cur_tok, None, Some(&planner), Some(&matcher), encode);
        // Enum completion + `, "quote": "` transition, then the seller's words copied from the prompt.
        let structural = encode("ler\", \"quote\": \"");
        assert_eq!(plan.grammar_count, structural.len());
        assert_eq!(&plan.draft_tokens[..plan.grammar_count], structural.as_slice());
        assert_eq!(plan.suffix_count, V14_MAX_DRAFT_TOKENS - plan.grammar_count);
        assert_eq!(
            plan.draft_tokens,
            encode("ler\", \"quote\": \"Battery health is")
        );
        assert!((5..=V14_MAX_DRAFT_TOKENS).contains(&plan.draft_tokens.len()));
        assert_eq!(plan.mtp_budget, 0);
        assert!((6..=8).contains(&plan.target_batch_b));
        assert_eq!(plan.target_batch_b, plan.draft_tokens.len() + 1);
    }

    #[test]
    fn v14_xml_tool_call_chains_grammar_then_suffix_from_prior_tool_call() {
        let drafter = ToolCallGrammarDrafter::from_openai_tools(&planner_v2_0_1_tools())
            .expect("tools")
            .with_schema_hints(&planner_hints());
        let item = "<tool_call>\n<function=submit_record>\n<parameter=item>\n";
        let partial = format!("{item}{{\"title\":\"iPhone 15 Pro\",\"condition\":\"Li");
        assert_eq!(
            drafter.propose_chained_literal(&partial).as_deref(),
            Some("ke New\",\"price\":")
        );

        // Trip 1's tool call is in the trip-2 prompt.
        let prior = format!(
            "{item}{{\"title\":\"iPhone 15 Pro\",\"condition\":\"Like New\",\"price\":{{\"amount\":540,\"currency\":\"GBP\"}}}}\n</parameter>\n"
        );
        let mut matcher = SuffixDraftMatcher::with_capacity(512);
        drafter.seed_suffix_matcher(&mut matcher, encode);
        matcher.push_slice(&encode(&prior));
        let mut history = encode(&partial);
        let cur_tok = history.pop().expect("cur tok");
        matcher.push_slice(&history);

        let plan = plan_v14_chained_drafts(
            &partial,
            cur_tok,
            Some(&drafter),
            None,
            Some(&matcher),
            encode,
        );
        let structural = encode("ke New\",\"price\":");
        assert_eq!(plan.grammar_count, structural.len());
        assert!(plan.suffix_count >= 2, "{plan:?}");
        let expected = encode("ke New\",\"price\":{\"amount\":540");
        assert_eq!(plan.draft_tokens, expected[..plan.draft_tokens.len()]);
        assert!((5..=V14_MAX_DRAFT_TOKENS).contains(&plan.draft_tokens.len()));
        assert_eq!(plan.mtp_budget, 0);
        assert!((6..=8).contains(&plan.target_batch_b));

        // Outside the tool call the grammar drafter yields nothing and JSON is consulted next.
        let planner = classic_planner_lookahead();
        let json_prefix = "{\n  \"category\": \"Mobile Phones\"";
        let plan = plan_v14_chained_drafts(
            json_prefix,
            *encode(json_prefix).last().unwrap(),
            Some(&drafter),
            Some(&planner),
            None,
            encode,
        );
        assert_eq!(plan.draft_tokens, encode(",\n  \"title\": \""));
        assert_eq!(plan.grammar_count, 3);
        assert_eq!(plan.suffix_count, 0);
        assert_eq!((plan.mtp_budget, plan.target_batch_b), (0, 4));
    }

    #[test]
    fn v14_open_prose_stays_lean_at_b3_and_suffix_only_caps_at_b4() {
        let planner = classic_planner_lookahead();
        let prose = "The phone looks great and the battery";
        let history = encode(prose);
        let mut matcher = SuffixDraftMatcher::with_capacity(64);
        matcher.push_slice(&history[..history.len() - 1]);
        let plan = plan_v14_chained_drafts(
            prose,
            *history.last().unwrap(),
            None,
            Some(&planner),
            Some(&matcher),
            encode,
        );
        assert!(plan.draft_tokens.is_empty());
        assert_eq!((plan.grammar_count, plan.suffix_count), (0, 0));
        assert_eq!(plan.mtp_budget, V14_PROSE_MTP_STEPS);
        assert_eq!(plan.target_batch_b, 3);

        // No drafters at all: same lean plan.
        let plan = plan_v14_chained_drafts(prose, 7, None, None, None, encode);
        assert_eq!((plan.mtp_budget, plan.target_batch_b), (2, 3));

        // Suffix-only (prose copy with an order >= 4 match) caps at B = 4 when only 2 tokens follow.
        let mut matcher = SuffixDraftMatcher::with_capacity(64);
        matcher.seed_boilerplate(&encode(" the battery health is 91 percent"));
        let tail = encode(" said the battery health is");
        matcher.push_slice(&tail[..tail.len() - 1]);
        let plan = plan_v14_chained_drafts(
            "said the battery health is",
            *tail.last().unwrap(),
            None,
            None,
            Some(&matcher),
            encode,
        );
        assert_eq!(plan.grammar_count, 0);
        assert_eq!(plan.suffix_count, 2);
        assert_eq!(plan.draft_tokens, encode(" 91 percent"));
        assert_eq!((plan.mtp_budget, plan.target_batch_b), (1, 4));
    }

    #[test]
    fn v14_post_mtp_extension_chains_json_literal_after_mid_string_mtp_drafts() {
        let planner = classic_planner_lookahead();
        // `cur_tok` is mid-string, so the pre-MTP plan has nothing; MTP closes the value.
        let committed = "{\n  \"category\": \"Mobile";
        let mtp = encode(" Phones\"");
        let mut drafts = mtp.clone();
        let matcher = SuffixDraftMatcher::with_capacity(64);
        let ext = extend_v14_drafts_post_mtp(
            &mut drafts,
            V14PostMtpCtx {
                committed_text: committed,
                cur_tok: 1,
                pre_grammar: false,
                grammar: None,
                json: Some(&planner),
                suffix: &matcher,
                max_total_drafts: V14_MAX_DRAFT_TOKENS,
                max_prose_drafts: 4,
            },
            |_| " Phones\"".to_string(),
            encode,
        );
        let mut expected = mtp.clone();
        expected.extend(encode(",\n  \"title\": \""));
        assert_eq!(drafts, expected);
        assert_eq!(ext.grammar_added, 3);
        assert_eq!(ext.suffix_added, 0);
        assert!(drafts.len() <= V14_MAX_DRAFT_TOKENS);
    }

    #[test]
    fn v14_post_mtp_extension_appends_suffix_copy_and_respects_caps() {
        // Prompt holds "a b c d e f g h i j k"; live tail "a b" + `cur_tok` "c" + draft "d"
        // gives an order == 4 match so the suffix copies "e f g ..." up to B = 8.
        let prompt = encode(" a b c d e f g h i j k");
        let mut matcher = SuffixDraftMatcher::with_capacity(64);
        matcher.push_slice(&prompt);
        matcher.push_slice(&prompt[..2]);
        let cur_tok = prompt[2];
        let ctx = |max_total| V14PostMtpCtx {
            committed_text: "",
            cur_tok,
            pre_grammar: false,
            grammar: None,
            json: None,
            suffix: &matcher,
            max_total_drafts: max_total,
            max_prose_drafts: 4,
        };
        let mut drafts = vec![prompt[3]];
        let ext = extend_v14_drafts_post_mtp(&mut drafts, ctx(V14_MAX_DRAFT_TOKENS), |_| String::new(), encode);
        assert_eq!(drafts, prompt[3..10].to_vec(), "order >= 4 copy fills up to B = 8");
        assert_eq!(ext.suffix_added, 6);
        assert_eq!(ext.grammar_added, 0);

        // The engine cap always wins, and a full draft list is left untouched.
        let mut drafts = vec![prompt[3]];
        extend_v14_drafts_post_mtp(&mut drafts, ctx(3), |_| String::new(), encode);
        assert_eq!(drafts, prompt[3..6].to_vec());
        let mut full: Vec<i32> = (0..7).collect();
        let ext = extend_v14_drafts_post_mtp(&mut full, ctx(V14_MAX_DRAFT_TOKENS), |_| String::new(), encode);
        assert_eq!(full, (0..7).collect::<Vec<i32>>());
        assert_eq!((ext.grammar_added, ext.suffix_added), (0, 0));
    }

    #[test]
    fn v14_json_chained_drafts_strips_think_block_before_json_lookahead() {
        let planner = classic_planner_lookahead();
        let committed = "<think>\nChecking photos and price.\n</think>\n\n{\n  \"category\": \"Mobile Phones\"";
        let plan = plan_v14_chained_drafts(committed, 1, None, Some(&planner), None, encode);
        assert!(
            plan.grammar_count > 0,
            "JSON lookahead must fire after a leading <think>...</think> block"
        );
        assert_eq!(plan.draft_tokens, encode(",\n  \"title\": \""));

        // Post-MTP extension must also see JSON after `<think>...</think>`.
        let mid = "<think>\nThinking...\n</think>\n\n{\n  \"category\": \"Mobile";
        let mut drafts = encode(" Phones\"");
        let matcher = SuffixDraftMatcher::with_capacity(64);
        let ext = extend_v14_drafts_post_mtp(
            &mut drafts,
            V14PostMtpCtx {
                committed_text: mid,
                cur_tok: 1,
                pre_grammar: false,
                grammar: None,
                json: Some(&planner),
                suffix: &matcher,
                max_total_drafts: V14_MAX_DRAFT_TOKENS,
                max_prose_drafts: 4,
            },
            |_| " Phones\"".to_string(),
            encode,
        );
        assert_eq!(ext.grammar_added, 3);
    }

    #[test]
    fn v14_chained_drafts_does_not_skip_mtp_on_order3_prose_suffix_match() {
        // Prompt contains "the item is clean and tested carefully here today".
        // In a long system prompt, a 3-token prose match (`order == 3`) frequently collides on
        // common phrases/punctuation and has low acceptance; without a grammar anchor, only an
        // `order >= 4` match may pre-fill and skip MTP.
        let prompt = encode(" the item is clean and tested carefully here today");
        let mut matcher = SuffixDraftMatcher::with_capacity(64);
        matcher.push_slice(&prompt);
        let unrelated = encode(" unrelated words");
        matcher.push_slice(&unrelated);
        matcher.push(prompt[0]);
        matcher.push(prompt[1]);
        // Tail = [prompt[0], prompt[1], prompt[2]] -> order == 3 only.
        let plan_ord3 = plan_v14_chained_drafts(
            "unrelated words the item is",
            prompt[2],
            None,
            None,
            Some(&matcher),
            encode,
        );
        assert_eq!(
            plan_ord3.suffix_count, 0,
            "order-3 prose suffix match without grammar must not skip MTP or force B = 8"
        );
        assert!(plan_ord3.mtp_budget > 0);
        assert!(plan_ord3.target_batch_b <= 4);

        // With 4 matching tokens (`order == 4`), suffix pre-fill and MTP skip DO fire.
        matcher.push(prompt[2]);
        let plan_ord4 = plan_v14_chained_drafts(
            "unrelated words the item is clean",
            prompt[3],
            None,
            None,
            Some(&matcher),
            encode,
        );
        assert!(plan_ord4.suffix_count >= 3);
        assert_eq!(plan_ord4.mtp_budget, 0);
        assert_eq!(plan_ord4.target_batch_b, plan_ord4.draft_tokens.len() + 1);
    }
}

#[cfg(test)]
mod track_e1_tests {
    use super::*;
    use serde_json::json;

    /// `base64(0x00, 0x01, .., 0x1f)`: 32 bytes, canonical padded standard alphabet.
    const KEY_B64: &str = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8=";

    fn key_bytes() -> [u8; 32] {
        std::array::from_fn(|i| i as u8)
    }

    // ---------------------------------------------------------------------------------------
    // PrivacyPolicy
    // ---------------------------------------------------------------------------------------

    #[test]
    fn e1_privacy_policy_is_parsed_even_when_no_tool_resolves() {
        let headers = [("X-PERENCE-ZDR", "true"), ("x-perence-cache-ttl-sec", "300")];
        assert!(RequestContract::parse(headers, None).is_none());

        let envelope = RequestEnvelope::parse(headers, None);
        assert!(envelope.contract.is_none());
        assert!(envelope.privacy.zdr);
        assert_eq!(envelope.privacy.cache_ttl_secs, 0);
        assert!(!envelope.privacy.cache_write);
        assert!(!envelope.privacy.allows_cache_read());
        assert!(!envelope.privacy.allows_cache_write());
    }

    #[test]
    fn e1_body_store_false_or_retention_none_forces_zdr() {
        for body in [
            json!({"store": false}),
            json!({"prompt_cache_retention": "none"}),
        ] {
            let p = PrivacyPolicy::parse([], Some(&body));
            assert!(p.zdr, "{body}");
            assert_eq!(p.cache_ttl_secs, 0);
            assert!(!p.cache_write);
        }
    }

    #[test]
    fn e1_cache_ttl_is_capped_at_300_seconds_and_zero_means_no_cache() {
        let ttl = |headers: &[(&str, &str)], body: Option<&Value>| {
            PrivacyPolicy::parse(headers.iter().copied(), body).cache_ttl_secs
        };
        assert_eq!(MAX_EPHEMERAL_CACHE_TTL_SECS, 300);
        assert_eq!(ttl(&[("x-perence-cache-ttl-sec", "3600")], None), 300);
        assert_eq!(ttl(&[("x-perence-cache-ttl-sec", "120")], None), 120);
        assert_eq!(ttl(&[], None), 300);
        assert_eq!(
            ttl(&[], Some(&json!({"prompt_cache_retention": "24h"}))),
            300
        );
        assert_eq!(
            ttl(&[], Some(&json!({"prompt_cache_retention": "90s"}))),
            90
        );

        let zero = PrivacyPolicy::parse([("x-perence-cache-ttl-sec", "0")], None);
        assert_eq!(zero.cache_ttl_secs, 0);
        assert!(!zero.zdr);
        assert!(!zero.allows_cache_read());
        assert!(!zero.allows_cache_write());
    }

    #[test]
    fn e1_cache_write_final_turn_and_priority_flags() {
        let default = PrivacyPolicy::parse([], None);
        assert!(default.cache_write && !default.final_turn && !default.interactive_priority);
        assert!(default.allows_cache_read() && default.allows_cache_write());

        let no_write = PrivacyPolicy::parse([("x-perence-cache-write", "false")], None);
        assert!(!no_write.cache_write);
        assert!(no_write.allows_cache_read() && !no_write.allows_cache_write());

        let last = PrivacyPolicy::parse([("x-perence-final-turn", "true")], None);
        assert!(last.final_turn && !last.cache_write);

        let chat = PrivacyPolicy::parse(
            [
                ("x-perence-priority", "Interactive"),
                ("x-perence-cache-turn", "3"),
            ],
            None,
        );
        assert!(chat.interactive_priority);
        assert_eq!(chat.cache_turn, Some(3));
    }

    #[test]
    fn e1_blind_cache_key_accepts_only_canonical_44_char_standard_base64() {
        assert_eq!(
            BlindCacheKey::parse(KEY_B64).unwrap().as_bytes(),
            &key_bytes()
        );

        let rejects = [
            // Unpadded (43 characters).
            KEY_B64.trim_end_matches('='),
            // URL-safe alphabet.
            "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwd-h_=",
            // Non-zero trailing bits in the last data character (`9` where only `8` is canonical).
            "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh9=",
            // 36 bytes.
            "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gISIj",
            // Surrounding whitespace.
            " AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8=",
            "",
        ];
        for raw in rejects {
            assert!(BlindCacheKey::parse(raw).is_none(), "{raw:?}");
        }
    }

    #[test]
    fn e1_blind_cache_key_never_appears_in_debug_output() {
        let p = PrivacyPolicy::parse([("x-perence-cache-key", KEY_B64)], None);
        assert!(p.cache_key.is_some());
        let shown = format!("{p:?}");
        assert!(shown.contains("BlindCacheKey([REDACTED])"), "{shown}");
        assert!(!shown.contains(KEY_B64));
        assert!(!shown.contains("31"), "no raw key byte values: {shown}");
        assert_eq!(
            format!("{:?}", BlindCacheKey::parse(KEY_B64).unwrap()),
            "BlindCacheKey([REDACTED])"
        );
    }

    #[test]
    fn e1_blind_cache_key_drop_zeroes_its_bytes() {
        let mut slot = std::mem::MaybeUninit::new(BlindCacheKey::parse(KEY_B64).unwrap());
        // SAFETY: `slot` was initialised above and is dropped exactly once here.
        unsafe { slot.assume_init_drop() };
        // SAFETY: `BlindCacheKey` is a plain `[u8; 32]`, and its `Drop` wrote every byte, so the
        // storage is initialised bytes still owned by `slot`.
        let bytes: [u8; 32] = unsafe { std::ptr::read(slot.as_ptr().cast::<[u8; 32]>()) };
        assert_eq!(bytes, [0u8; 32]);
    }

    #[test]
    fn e1_malformed_cache_key_fails_closed() {
        let p = PrivacyPolicy::parse(
            [
                ("x-perence-cache-key", "not-a-key"),
                ("x-perence-cache-ttl-sec", "200"),
            ],
            None,
        );
        assert!(p.cache_key.is_none());
        assert!(p.cache_key_rejected);
        assert_eq!(p.cache_ttl_secs, 0);
        assert!(!p.cache_write);
        assert!(!p.allows_cache_read());
    }

    #[test]
    fn e1_envelope_exposes_privacy_flags_next_to_the_contract() {
        let headers = [
            ("x-perence-tool", "tool-faq"),
            ("x-perence-release", "2.0.2"),
            ("x-perence-final-turn", "true"),
            ("x-perence-priority", "interactive"),
            ("x-perence-cache-key", KEY_B64),
        ];
        let envelope = RequestEnvelope::parse(headers, None);
        let contract = envelope.contract.as_ref().expect("tool resolves");
        assert_eq!(contract.tool.as_tool_id(), "tool-faq");
        assert_eq!(contract.zdr, envelope.privacy.zdr);
        assert!(contract.interactive_priority());
        assert!(envelope.final_turn());
        assert!(!envelope.cache_write());
        assert!(envelope.interactive_priority());
        assert_eq!(
            envelope.privacy.cache_key.as_ref().unwrap().as_bytes(),
            &key_bytes()
        );
    }

    // ---------------------------------------------------------------------------------------
    // All 7 production tools
    // ---------------------------------------------------------------------------------------

    #[test]
    fn e1_recognizes_all_seven_production_tool_ids_and_aliases() {
        assert_eq!(DEFAULT_TOOL_IDS.len(), 7);
        for id in DEFAULT_TOOL_IDS {
            let hint = RequestToolHint::from_headers([("x-perence-tool", id)]).unwrap();
            assert_eq!(hint.tool.as_tool_id(), id);
            assert!(hint.tool.is_production_tool(), "{id}");
            assert!(!hint.tool.known_releases().is_empty(), "{id}");
        }
        for (alias, id) in [
            ("planner_price", "tool-price"),
            ("Planner_Price_Judge", "tool-eval"),
            ("reviewer_faq", "tool-faq"),
            ("doc_summary", "doc-summary"),
        ] {
            assert_eq!(ToolId::parse_tool_id(alias).unwrap().as_tool_id(), id);
        }
        assert!(!ToolId::Custom("my-tool".into()).is_production_tool());
        assert_eq!(ToolId::Planner.known_releases(), &["2.0.1", "2.0.0"]);
        assert_eq!(ToolId::Reviewer.known_releases(), &["2.0.2", "2.0.0"]);
        assert_eq!(ToolId::ChatAssistant.known_releases(), &["2.0.1", "2.0.0"]);
    }

    #[test]
    fn e1_detects_price_judge_faq_and_doc_summary_from_system_prompts() {
        let judge = RequestToolHint::from_system_prompt(
            "System prompt: tool-beta. Your separate job is to evaluate the candidate \
             offers and suggest three prices.",
        )
        .unwrap();
        assert_eq!(judge.tool.as_tool_id(), "tool-eval");
        assert_eq!(judge.release, "2.0.1");

        let finder = RequestToolHint::from_system_prompt(
            "System prompt: tool-beta. Your first job is to find candidate listings,",
        )
        .unwrap();
        assert_eq!(finder.tool.as_tool_id(), "tool-price");
        assert_eq!(finder.release, "2.0.1");

        let faq = RequestToolHint::from_system_prompt(
            "System prompt: tool-delta. You read one listing",
        )
        .unwrap();
        assert_eq!(faq.release, "2.0.2");

        let summary = RequestToolHint::from_system_prompt(
            "System prompt: tool-summary for the standard that holds it.",
        )
        .unwrap();
        assert_eq!(summary.tool.as_tool_id(), "doc-summary");
        assert_eq!(summary.release, "1.0.0");

        // Tools whose default release still exists keep it.
        let planner =
            RequestToolHint::from_system_prompt("System prompt: tool-alpha. You turn").unwrap();
        assert_eq!(planner.release, DEFAULT_TOOL_RELEASE);
    }

    // ---------------------------------------------------------------------------------------
    // Doc Summary strict response_format
    // ---------------------------------------------------------------------------------------

    fn summary_response_format() -> Value {
        let part = json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["text", "evidence"],
            "properties": {
                "text": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string", "enum": [
                    "Listing v1", "Listing at sale", "Message 2", "Sale",
                    "What the records do not hold"
                ]}},
            },
        });
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "structured_summary",
                "strict": true,
                "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["summary", "whatYouNeedToKnow"],
                    "properties": {"summary": part, "whatYouNeedToKnow": {"type": "array", "items": part}},
                },
            },
        })
    }

    #[test]
    fn e1_doc_summary_lookahead_drafts_the_whole_skeleton() {
        let la = JsonSchemaLookahead::from_response_format(&summary_response_format()).unwrap();
        let chain = |p: &str| la.propose_chained_literal(p);

        assert_eq!(chain("").as_deref(), Some("{\"summary\":{\"text\":\""));
        let s = "{\"summary\":{\"text\":\"The case file holds the sale.\"";
        assert_eq!(chain(s).as_deref(), Some(",\"evidence\":[\""));
        let s = format!("{s},\"evidence\":[\"Sa");
        assert_eq!(
            chain(&s).as_deref(),
            Some("le\"]},\"whatYouNeedToKnow\":[{\"text\":\"")
        );
        // Ambiguous enum prefix waits; one more character completes it.
        let amb = "{\"summary\":{\"text\":\"x\",\"evidence\":[\"Listing";
        assert_eq!(chain(amb), None);
        assert_eq!(
            chain(&format!("{amb} a")).as_deref(),
            Some("t sale\"]},\"whatYouNeedToKnow\":[{\"text\":\"")
        );

        let w = "{\"summary\":{\"text\":\"x\",\"evidence\":[\"Sale\"]},\"whatYouNeedToKnow\":[{\"text\":\"No tracking is held.\"";
        assert_eq!(chain(w).as_deref(), Some(",\"evidence\":[\""));
        assert_eq!(
            chain(&format!("{w},\"evidence\":[\"What")).as_deref(),
            Some(" the records do not hold\"]}")
        );
    }

    #[test]
    fn e1_doc_summary_lookahead_exposes_gap_and_quote_seeds() {
        let hints = SchemaHints {
            gaps: vec!["No tracking is held for this order.".into()],
            seed_quotes: vec!["Sent it on Monday.".into()],
            ..Default::default()
        };
        let la = JsonSchemaLookahead::from_response_format(&summary_response_format())
            .unwrap()
            .with_schema_hints(&hints);
        assert_eq!(
            la.seed_fragments(),
            vec![
                "Sent it on Monday.".to_string(),
                "No tracking is held for this order.".to_string()
            ]
        );
    }

    #[test]
    fn e1_propose_chained_after_truncates_on_char_boundaries() {
        let la = JsonSchemaLookahead::from_response_format(&summary_response_format()).unwrap();
        let full = la.propose_chained_literal("").unwrap();
        assert_eq!(
            la.propose_chained_after("", 1000).as_deref(),
            Some(full.as_str())
        );
        assert_eq!(la.propose_chained_after("", 5).as_deref(), Some("{\"sum"));
        assert_eq!(la.propose_chained_after("", 0), None);
    }

    // ---------------------------------------------------------------------------------------
    // Reviewer submit_check / submit_note
    // ---------------------------------------------------------------------------------------

    fn faq_items() -> Value {
        json!({
            "type": "array", "minItems": 3, "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": ["string", "null"]},
                    "needsSeller": {"type": "boolean"},
                },
                "required": ["question", "answer", "needsSeller"],
            },
        })
    }

    fn reviewer_tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "submit_check", "parameters": {
                "type": "object",
                "properties": {
                    "score": {"type": "integer"},
                    "summary": {"type": "string"},
                    "banned": {"type": "object", "properties": {
                        "isBlocked": {"type": "boolean"},
                        "kind": {"type": ["string", "null"], "enum": ["banned_item", "scam", null]},
                        "reason": {"type": ["string", "null"]},
                    }, "required": ["isBlocked"]},
                    "fixes": {"type": "array", "items": {"type": "object", "properties": {
                        "field": {"type": "string"},
                        "importance": {"type": "string", "enum": ["important", "minor", "warning"]},
                        "problem": {"type": "string"},
                        "fix": {"type": "string"},
                    }, "required": ["importance", "problem", "fix"]}},
                    "questions": {"type": "array", "items": {"type": "string"}},
                    "sellerQuestions": {"type": "array", "items": {"type": "object", "properties": {
                        "question": {"type": "string"}, "field": {"type": "string"},
                    }, "required": ["question"]}},
                    "sources": {"type": "array", "items": {"type": "object", "properties": {
                        "url": {"type": "string"}, "title": {"type": "string"}, "finding": {"type": "string"},
                    }, "required": ["url", "finding"]}},
                    "faq": faq_items(),
                },
            }}},
            {"type": "function", "function": {"name": "submit_note", "parameters": {
                "type": "object", "properties": {"faq": faq_items()}, "required": ["faq"],
            }}},
        ])
    }

    fn param(function: &str, key: &str, value: &str) -> String {
        format!("<tool_call>\n<function={function}>\n<parameter={key}>\n{value}")
    }

    #[test]
    fn e1_submit_note_drafts_question_answer_needs_seller_transitions() {
        let d = ToolCallGrammarDrafter::from_openai_tools(&reviewer_tools()).unwrap();
        let p = "<tool_call>\n<function=submit_note>\n<parameter=faq>\n";
        assert_eq!(
            d.propose_chained_literal(p).as_deref(),
            Some("[{\"question\":\"")
        );
        let q = param("submit_note", "faq", "[{\"question\":\"Is it unlocked?\"");
        assert_eq!(
            d.propose_chained_literal(&q).as_deref(),
            Some(",\"answer\":\"")
        );
        let a = format!("{q},\"answer\":\"Yes.\"");
        assert_eq!(
            d.propose_chained_literal(&a).as_deref(),
            Some(",\"needsSeller\":")
        );
        assert_eq!(
            d.propose_chained_literal(&format!("{a},\"needsSeller\":f"))
                .as_deref(),
            Some("alse}")
        );
    }

    #[test]
    fn e1_submit_check_drafts_banned_fixes_questions_and_sources() {
        let d = ToolCallGrammarDrafter::from_openai_tools(&reviewer_tools()).unwrap();
        let chain = |p: &str| d.propose_chained_literal(p);

        assert_eq!(
            chain(&param("submit_check", "banned", "")).as_deref(),
            Some("{\"isBlocked\":")
        );
        let not_banned = chain(&param("submit_check", "banned", "{\"isBlocked\":f")).unwrap();
        assert!(
            not_banned.starts_with("alse}\n</parameter>\n<parameter="),
            "{not_banned:?}"
        );
        assert_eq!(
            chain(&param("submit_check", "banned", "{\"isBlocked\":t")).as_deref(),
            Some("rue,\"kind\":\"")
        );
        assert_eq!(
            chain(&param(
                "submit_check",
                "banned",
                "{\"isBlocked\":true,\"kind\":\"sc"
            ))
            .as_deref(),
            Some("am\",\"reason\":\"")
        );
        assert_eq!(
            chain(&param("submit_check", "fixes", "")).as_deref(),
            Some("[{\"importance\":\"")
        );
        assert_eq!(
            chain(&param("submit_check", "fixes", "[{\"importance\":\"imp")).as_deref(),
            Some("ortant\",\"problem\":\"")
        );
        assert_eq!(
            chain(&param("submit_check", "questions", "")).as_deref(),
            Some("[\"")
        );
        assert_eq!(
            chain(&param("submit_check", "sellerQuestions", "")).as_deref(),
            Some("[{\"question\":\"")
        );
        assert_eq!(
            chain(&param("submit_check", "sources", "")).as_deref(),
            Some("[{\"url\":\"")
        );
    }

    // ---------------------------------------------------------------------------------------
    // Planner submit_record
    // ---------------------------------------------------------------------------------------

    fn planner_listing_tools() -> Value {
        json!([{"type": "function", "function": {"name": "submit_record", "parameters": {
            "type": "object",
            "properties": {
                "item": {"type": "object"},
                "sources": {"type": "object"},
                "unfilled": {"type": "array", "items": {"type": "object", "properties": {
                    "field": {"type": "string"}, "reason": {"type": "string"},
                }}},
            },
            "required": ["item"],
        }}}])
    }

    fn planner_hints_e1() -> SchemaHints {
        SchemaHints {
            expected_tool: Some("submit_record".into()),
            item_fields: vec!["title".into(), "condition".into(), "price".into()],
            enum_options: [(
                "/condition".to_string(),
                vec!["Good".to_string(), "Fair".to_string()],
            )]
            .into_iter()
            .collect(),
            seed_quotes: vec!["Barely used, no scratches.".into()],
            gaps: Vec::new(),
        }
    }

    #[test]
    fn e1_planner_sources_mirror_the_emitted_item_keys() {
        let d = ToolCallGrammarDrafter::from_openai_tools(&planner_listing_tools())
            .unwrap()
            .with_schema_hints(&planner_hints_e1());
        let item = "<tool_call>\n<function=submit_record>\n<parameter=item>\n{\"title\":\"iPhone 15\",\"condition\":\"Good\"}";
        let at_sources = format!("{item}\n</parameter>\n<parameter=sources>\n");
        assert_eq!(
            d.propose_chained_literal(&at_sources).as_deref(),
            Some("{\"/title\":{\"from\":\"seller\",\"quote\":\"")
        );
        let after_quote =
            format!("{at_sources}{{\"/title\":{{\"from\":\"seller\",\"quote\":\"iPhone 15\"");
        assert_eq!(
            d.propose_chained_literal(&after_quote).as_deref(),
            Some("},\"/condition\":{\"from\":\"seller\",\"quote\":\"")
        );
        let last = format!("{after_quote}}},\"/condition\":{{\"from\":\"photo\"");
        let tail = d.propose_chained_literal(&last).unwrap();
        assert!(
            tail.starts_with("}}\n</parameter>\n<parameter=unfilled>\n["),
            "{tail:?}"
        );
    }

    #[test]
    fn e1_grammar_drafter_seed_fragments_are_quotes_and_gaps() {
        let mut hints = planner_hints_e1();
        hints.gaps = vec!["No tracking is held for this order.".into()];
        let d = ToolCallGrammarDrafter::from_openai_tools(&planner_listing_tools())
            .unwrap()
            .with_schema_hints(&hints);
        assert_eq!(
            d.seed_fragments(),
            vec![
                "Barely used, no scratches.".to_string(),
                "No tracking is held for this order.".to_string()
            ]
        );
    }

    #[test]
    fn e1_grammar_drafter_propose_chained_after_extends_past_dflash_drafts() {
        let d = ToolCallGrammarDrafter::from_openai_tools(&reviewer_tools()).unwrap();
        // Committed text plus decoded DFlash2 drafts that end mid enum value.
        let committed = param("submit_check", "fixes", "[{\"importance\":\"wa");
        assert_eq!(
            d.propose_chained_after(&committed, 64).as_deref(),
            Some("rning\",\"problem\":\"")
        );
        assert_eq!(
            d.propose_chained_after(&committed, 4).as_deref(),
            Some("rnin")
        );
    }
}
