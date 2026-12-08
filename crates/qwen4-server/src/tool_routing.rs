//! Generic tool request routing, privacy contracts, and lossless JSON schema structural lookahead.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::extension::{DefaultRequestExtension, RequestExtension};

/// Default tool release tag when a caller omits an explicit release header or body field.
pub const DEFAULT_TOOL_RELEASE: &str = "1.0.0";

/// Default HTTP request header prefix used by Perence (`x-perence-*`).
pub const HEADER_PREFIX: &str = "x-perence-";

const HEADER_TOOL_SUFFIX: &str = "tool";
const HEADER_RELEASE_SUFFIX: &str = "release";

/// Normalized tool identifier (`x-perence-tool`, `metadata.tool`, or custom classifier output).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolId(pub String);

impl ToolId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_tool_id(&self) -> &str {
        self.0.as_str()
    }

    pub fn parse_tool_id(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return None;
        }
        Some(Self(normalized))
    }
}

/// Resolved tool + release routing hint for selecting a `.q4state` snapshot.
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

    /// Parses `x-perence-tool` and `x-perence-release` (plus any extension aliases) from HTTP headers.
    pub fn from_headers_with_ext<'a, I>(headers: I, ext: &dyn RequestExtension) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let (tool, release) = extract_header_parts(headers, ext);
        let tool = tool?;
        Some(Self {
            tool,
            release: release.unwrap_or_else(|| DEFAULT_TOOL_RELEASE.to_string()),
        })
    }

    /// Parses `x-perence-tool` and `x-perence-release` from HTTP request headers (case-insensitive).
    pub fn from_headers<'a, I>(headers: I) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        Self::from_headers_with_ext(headers, &DefaultRequestExtension)
    }

    /// Parses tool and release hints from an OpenAI chat completion request body
    /// (`metadata`, `extra_body`, `user`, or extension system-prompt classifier fallback).
    pub fn from_openai_body_with_ext(body: &Value, ext: &dyn RequestExtension) -> Option<Self> {
        let (explicit_tool, explicit_release) = extract_body_explicit_parts(body);
        if let Some(tool) = explicit_tool {
            return Some(Self {
                tool,
                release: explicit_release.unwrap_or_else(|| DEFAULT_TOOL_RELEASE.to_string()),
            });
        }
        let system_prompt = extract_system_prompt_from_body(body)?;
        let mut detected = ext.classify_system_prompt(&system_prompt)?;
        if let Some(release) = explicit_release {
            detected.release = release;
        }
        Some(detected)
    }

    /// Parses tool and release hints from an OpenAI chat completion request body using the default extension.
    pub fn from_openai_body(body: &Value) -> Option<Self> {
        Self::from_openai_body_with_ext(body, &DefaultRequestExtension)
    }

    /// Resolves the tool hint in strict priority order:
    /// HTTP headers > OpenAI body (`metadata` / `extra_body` / `user`) > extension prompt classifier.
    pub fn resolve_with_ext<'a, I>(
        headers: I,
        body: Option<&Value>,
        system_prompt: Option<&str>,
        ext: &dyn RequestExtension,
    ) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let (hdr_tool, hdr_release) = extract_header_parts(headers, ext);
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
            .and_then(|s| ext.classify_system_prompt(s))
            .or_else(|| {
                body.and_then(extract_system_prompt_from_body)
                    .and_then(|s| ext.classify_system_prompt(&s))
            });

        prompt_hint.map(|mut hint| {
            if let Some(release) = chosen_release {
                hint.release = release;
            }
            hint
        })
    }

    /// Resolves the tool hint using [`DefaultRequestExtension`].
    pub fn resolve<'a, I>(
        headers: I,
        body: Option<&Value>,
        system_prompt: Option<&str>,
    ) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        Self::resolve_with_ext(headers, body, system_prompt, &DefaultRequestExtension)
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

/// Returns `true` when HTTP header `name` matches `<prefix><suffix>` for either the default
/// `x-perence-` prefix or any alias prefix provided by `ext`.
pub(crate) fn header_matches_suffix(name: &str, suffix: &str, ext: &dyn RequestExtension) -> bool {
    for prefix in std::iter::once(HEADER_PREFIX).chain(ext.header_prefix_aliases().iter().copied()) {
        if name.len() == prefix.len() + suffix.len()
            && name
                .get(..prefix.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(prefix))
            && name
                .get(prefix.len()..)
                .is_some_and(|s| s.eq_ignore_ascii_case(suffix))
        {
            return true;
        }
    }
    false
}

fn extract_header_parts<'a, I>(
    headers: I,
    ext: &dyn RequestExtension,
) -> (Option<ToolId>, Option<String>)
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let mut tool = None;
    let mut release = None;
    for (name, value) in headers {
        if header_matches_suffix(name, HEADER_TOOL_SUFFIX, ext) {
            if let Some(parsed) = ToolId::parse_tool_id(value) {
                tool = Some(parsed);
            }
        } else if header_matches_suffix(name, HEADER_RELEASE_SUFFIX, ext)
            && let Some(rel) = non_empty_trimmed(value)
        {
            release = Some(rel);
        }
    }
    (tool, release)
}

fn extract_object_hint(obj: &serde_json::Map<String, Value>) -> (Option<ToolId>, Option<String>) {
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

#[derive(Debug, Clone, Default)]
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
        Self(std::sync::Mutex::new(self.lock_inner().clone()))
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

    /// Keeps the hints' verbatim seed fragments as [`Self::seed_fragments`].
    pub fn with_schema_hints(mut self, hints: &SchemaHints) -> Self {
        self.seeds = hints.seed_fragments();
        self
    }

    /// Verbatim text the model is likely to copy, for seeding a [`SuffixDraftMatcher`].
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
    /// (`{"type": "json_schema", "json_schema": {"schema": {...}}}`), consulting `ext` to decide
    /// whether a named schema should use compact formatting and eager array drafting.
    pub fn from_response_format_with_ext(
        response_format: &Value,
        ext: &dyn RequestExtension,
    ) -> Option<Self> {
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
        let eager_compact = json_schema
            .and_then(|js| js.get("name"))
            .and_then(Value::as_str)
            .is_some_and(|name| ext.is_eager_compact_schema(name));
        Some(if eager_compact {
            la.with_style(JsonFormattingStyle::Compact)
                .with_eager_drafting(true)
        } else {
            la
        })
    }

    /// Builds a recursive lookahead planner from an OpenAI `response_format` JSON object using
    /// [`DefaultRequestExtension`].
    pub fn from_response_format(response_format: &Value) -> Option<Self> {
        Self::from_response_format_with_ext(response_format, &DefaultRequestExtension)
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

/// Optional static structural boilerplate supplied by a [`RequestExtension`] profile for
/// pre-seeding [`SuffixDraftMatcher`] (prompt and generated tokens always override by recency).
pub fn static_tool_json_boilerplate_with_ext(
    tool: &ToolId,
    ext: &dyn RequestExtension,
) -> &'static [&'static str] {
    ext.tool_lookahead_profile(tool.as_tool_id())
        .map_or(&[], |p| p.static_json_boilerplate)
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
/// Step cap for [`ToolCallGrammarDrafter::propose_chained_after`]; `max_chars` is the real bound.
const MAX_EXTENDED_CHAIN_STEPS: usize = 64;

/// Optional request-scoped schema knowledge (`perence_schema_hints`) used to pre-seed
/// [`ToolCallGrammarDrafter`] and [`SuffixDraftMatcher`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SchemaHints {
    /// Tool function name the model is expected to call next.
    pub expected_tool: Option<String>,
    /// Optional target function name whose object parameter receives `object_fields`.
    pub target_function: Option<String>,
    /// Optional target object parameter name (defaults to `"item"` when `target_function` is set).
    pub target_object_param: Option<String>,
    /// Dynamic object field names, in preferred order.
    pub object_fields: Vec<String>,
    /// Fixed enum options per field path (`/condition` or `condition`).
    pub enum_options: std::collections::BTreeMap<String, Vec<String>>,
    /// Verbatim text fragments the model is likely to copy into structured output.
    pub seed_fragments: Vec<String>,
}

impl SchemaHints {
    /// Non-empty verbatim text fragments for suffix-matcher seeding.
    pub fn seed_fragments(&self) -> Vec<String> {
        self.seed_fragments
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect()
    }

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
}

impl ToolFunctionGrammar {
    fn new(name: String, params: Vec<JsonObjectField>, eager: bool) -> Self {
        let json = params
            .iter()
            .map(|p| Self::planner(p.schema.clone(), eager))
            .collect();
        Self { name, params, json }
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
/// `</parameter>` closers, completes enum values, and delegates JSON-valued parameters to a
/// compact [`JsonSchemaLookahead`]. Every proposal is verified by the target model like any
/// other draft, so a wrong guess costs nothing.
#[derive(Debug, Clone)]
pub struct ToolCallGrammarDrafter {
    functions: Vec<ToolFunctionGrammar>,
    expected_tool: Option<String>,
    seeds: Vec<String>,
}

impl ToolCallGrammarDrafter {
    /// Builds the drafter from an OpenAI `tools` array (`[{"type":"function","function":{...}}]`).
    pub fn from_openai_tools(tools: &Value) -> Option<Self> {
        Self::from_openai_tools_with_eager(tools, &[])
    }

    /// Builds the drafter from an OpenAI `tools` array, enabling eager JSON parameter drafting
    /// on function names listed in `eager_functions`.
    pub fn from_openai_tools_with_eager(tools: &Value, eager_functions: &[&str]) -> Option<Self> {
        let mut functions = Vec::new();
        for tool in tools.as_array()? {
            let function = tool.get("function").unwrap_or(tool);
            let Some(name) = function.get("name").and_then(Value::as_str) else {
                continue;
            };
            let eager = eager_functions.contains(&name);
            let mut parameters = function.get("parameters").cloned();
            if eager && let Some(schema) = parameters.as_mut() {
                draft_nullable_as_non_null(schema);
            }
            let params = match parameters.as_ref().map(JsonSchemaNode::from_schema) {
                Some(JsonSchemaNode::Object { fields, .. }) => fields,
                _ => Vec::new(),
            };
            functions.push(ToolFunctionGrammar::new(name.to_string(), params, eager));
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

    /// Applies request-scoped [`SchemaHints`]: expected tool name, dynamic object fields and
    /// enum options on `target_function` (or `expected_tool`), and verbatim seed fragments.
    pub fn with_schema_hints(mut self, hints: &SchemaHints) -> Self {
        self.expected_tool = hints.expected_tool.clone();
        self.seeds = hints.seed_fragments();
        if hints.object_fields.is_empty() {
            return self;
        }
        let target_fn = hints
            .target_function
            .as_deref()
            .or(hints.expected_tool.as_deref());
        let target_param = hints.target_object_param.as_deref().unwrap_or("item");
        for function in &mut self.functions {
            if let Some(expected_fn) = target_fn
                && function.name != expected_fn
            {
                continue;
            }
            let Some(idx) = function.param_index(target_param) else {
                continue;
            };
            let fields = hints
                .object_fields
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
                fields,
                additional_properties: None,
            };
            function.json[idx] =
                ToolFunctionGrammar::planner(function.params[idx].schema.clone(), false);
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
    /// with a hinted `expected_tool`: callers set it when the turn must end in that call, whereas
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

    /// Verbatim seed fragments from [`SchemaHints`], for suffix-matcher seeding.
    pub fn seed_fragments(&self) -> Vec<String> {
        self.seeds.clone()
    }

    fn propose_in_value(
        &self,
        function: &ToolFunctionGrammar,
        key: &str,
        emitted: &[String],
        _closed: &[(String, &str)],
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

        if let Some(la) = function.json[idx].as_ref() {
            let mut cursor = JsonLookaheadCursor::new();
            cursor.advance(value);
            if cursor.is_root_closed() {
                let end = value.rfind(['}', ']'])? + 1;
                return non_empty(closing.strip_prefix(&value[end..])?.to_string());
            }
            return la.next_literal_from_cursor(&cursor);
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

/// Rewrites `["string", "null"]`-style types to the non-null type and drops `null` from enums,
/// recursively, so eager drafting opens the non-null type directly (`null` is still accepted).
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

const HEADER_RUN_ID_SUFFIX: &str = "run-id";
const HEADER_TENANT_ID_SUFFIX: &str = "tenant-id";
const HEADER_PRIORITY_SUFFIX: &str = "priority";
const HEADER_ZDR_SUFFIX: &str = "zdr";
const HEADER_CACHE_TTL_SECS_SUFFIX: &str = "cache-ttl-sec";
const HEADER_CACHE_WRITE_SUFFIX: &str = "cache-write";
const HEADER_FINAL_TURN_SUFFIX: &str = "final-turn";
const HEADER_CACHE_KEY_SUFFIX: &str = "cache-key";
const HEADER_CACHE_TURN_SUFFIX: &str = "cache-turn";
const BODY_SCHEMA_HINTS: &str = "perence_schema_hints";

/// Longest any ephemeral prefix-cache entry may live, whatever the request asks for.
/// Hard ceiling on two-factor blind ephemeral cache lifetimes (5 minutes).
pub const MAX_EPHEMERAL_CACHE_TTL_SECS: u64 = 300;
/// Maximum cache lifetime honored for non-blind server-managed prefix/session caches (24 hours).
pub const MAX_NON_BLIND_CACHE_TTL_SECS: u64 = 86_400;
/// Length of a canonical padded standard base64 encoding of 32 bytes.
const BLIND_CACHE_KEY_B64_LEN: usize = 44;

/// Prefix-cache lifetime for a non-ZDR request that names none: one hour.
pub const DEFAULT_CACHE_TTL_SECS: u64 = 3600;
/// Anthropic `cache_control: {"type": "ephemeral"}` without a `ttl` lives five minutes.
const ANTHROPIC_EPHEMERAL_TTL_SECS: u64 = 300;

/// Scheduling class of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestPriority {
    /// A person is waiting on the answer (interactive chat).
    Interactive,
    /// Batch-like background work.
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
}

/// Request metadata parsed from `x-perence-*` headers (plus extension aliases) and OpenAI /
/// Anthropic body fields.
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
    /// Deletion-fence ticket the server took when it admitted the request. Every commit of
    /// run-keyed state the request leaves behind (a queued checkpoint save, a blind seal, a
    /// vision-index entry) presents it, so a run deleted meanwhile is never recreated.
    #[serde(skip)]
    pub run_generation: qwen4_cache::RunGeneration,
}

impl RequestContract {
    /// Parses the contract using `ext`; `None` when no tool id resolves.
    pub fn parse_with_ext<'a, I>(
        headers: I,
        body: Option<&Value>,
        ext: &dyn RequestExtension,
    ) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let headers: Vec<(&str, &str)> = headers.into_iter().collect();
        let hint = RequestToolHint::resolve_with_ext(headers.iter().copied(), body, None, ext)?;
        let fields = RequestFields::new(&headers, body, ext);

        let run_id = fields
            .header_suffix(HEADER_RUN_ID_SUFFIX)
            .or_else(|| fields.body_str("prompt_cache_key"));
        let tenant_id = fields.header_suffix(HEADER_TENANT_ID_SUFFIX);
        let priority = fields
            .header_suffix(HEADER_PRIORITY_SUFFIX)
            .and_then(|v| RequestPriority::parse(&v))
            .unwrap_or_else(|| ext.default_priority(hint.tool.as_tool_id()));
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
            schema_hints: fields.root.and_then(|r| extract_schema_hints(r, ext)),
            run_generation: qwen4_cache::RunGeneration::default(),
        })
    }

    /// Parses the contract with [`DefaultRequestExtension`].
    pub fn parse<'a, I>(headers: I, body: Option<&Value>) -> Option<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        Self::parse_with_ext(headers, body, &DefaultRequestExtension)
    }

    pub fn tool_hint(&self) -> RequestToolHint {
        RequestToolHint::new(self.tool.clone(), self.release.clone())
    }

    /// Whether a person is waiting on this request.
    pub fn interactive_priority(&self) -> bool {
        self.priority == RequestPriority::Interactive
    }
}

/// Case-insensitive `x-perence-*` (and extension alias) header and OpenAI body field reads shared
/// by [`RequestContract`] and [`PrivacyPolicy`], so both agree on ZDR and cache lifetime.
struct RequestFields<'h, 'b, 'e> {
    headers: &'h [(&'h str, &'h str)],
    body: Option<&'b Value>,
    root: Option<&'b serde_json::Map<String, Value>>,
    ext: &'e dyn RequestExtension,
}

impl<'h, 'b, 'e> RequestFields<'h, 'b, 'e> {
    fn new(
        headers: &'h [(&'h str, &'h str)],
        body: Option<&'b Value>,
        ext: &'e dyn RequestExtension,
    ) -> Self {
        Self {
            headers,
            body,
            root: body.and_then(Value::as_object),
            ext,
        }
    }

    /// The last non-empty value of `<prefix><suffix>` (default prefix `x-perence-` or alias).
    fn header_suffix(&self, suffix: &str) -> Option<String> {
        self.headers
            .iter()
            .rev()
            .find(|(k, _)| header_matches_suffix(k, suffix, self.ext))
            .and_then(|(_, v)| non_empty_trimmed(v))
    }

    fn header_flag(&self, suffix: &str) -> Option<bool> {
        match self.header_suffix(suffix)?.to_ascii_lowercase().as_str() {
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
        self.header_flag(HEADER_ZDR_SUFFIX) == Some(true)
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
        self.header_suffix(HEADER_CACHE_TTL_SECS_SUFFIX)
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
    /// `x-perence-priority`, when the request names one.
    pub priority: Option<RequestPriority>,
    /// Valid `x-perence-cache-key`.
    pub cache_key: Option<BlindCacheKey>,
    /// `x-perence-cache-key` was present but malformed, so cache access is off (fail closed).
    pub cache_key_rejected: bool,
    /// `x-perence-cache-turn`: the conversation turn the cache key belongs to.
    pub cache_turn: Option<u32>,
}

impl PrivacyPolicy {
    pub fn parse_with_ext<'a, I>(
        headers: I,
        body: Option<&Value>,
        ext: &dyn RequestExtension,
    ) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let headers: Vec<(&str, &str)> = headers.into_iter().collect();
        Self::from_fields(&RequestFields::new(&headers, body, ext))
    }

    pub fn parse<'a, I>(headers: I, body: Option<&Value>) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        Self::parse_with_ext(headers, body, &DefaultRequestExtension)
    }

    fn from_fields(fields: &RequestFields<'_, '_, '_>) -> Self {
        let zdr = fields.zdr();
        let raw_key = fields.header_suffix(HEADER_CACHE_KEY_SUFFIX);
        let cache_key = raw_key.as_deref().and_then(BlindCacheKey::parse);
        let cache_key_rejected = raw_key.is_some() && cache_key.is_none();
        let max_ttl = if cache_key.is_some() {
            MAX_EPHEMERAL_CACHE_TTL_SECS
        } else {
            MAX_NON_BLIND_CACHE_TTL_SECS
        };
        let cache_ttl_secs = if zdr || cache_key_rejected {
            0
        } else {
            fields
                .requested_cache_ttl_secs()
                .unwrap_or(MAX_EPHEMERAL_CACHE_TTL_SECS)
                .min(max_ttl)
        };
        let final_turn = fields.header_flag(HEADER_FINAL_TURN_SUFFIX) == Some(true);
        let cache_write = cache_ttl_secs > 0
            && !final_turn
            && fields.header_flag(HEADER_CACHE_WRITE_SUFFIX) != Some(false);
        Self {
            zdr,
            cache_ttl_secs,
            cache_write,
            final_turn,
            priority: fields
                .header_suffix(HEADER_PRIORITY_SUFFIX)
                .and_then(|v| RequestPriority::parse(&v)),
            cache_key,
            cache_key_rejected,
            cache_turn: fields
                .header_suffix(HEADER_CACHE_TURN_SUFFIX)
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
/// is `None` when no tool id resolves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestEnvelope {
    pub privacy: PrivacyPolicy,
    pub contract: Option<RequestContract>,
}

impl RequestEnvelope {
    pub fn parse_with_ext<'a, I>(
        headers: I,
        body: Option<&Value>,
        ext: &dyn RequestExtension,
    ) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let headers: Vec<(&str, &str)> = headers.into_iter().collect();
        Self {
            privacy: PrivacyPolicy::from_fields(&RequestFields::new(&headers, body, ext)),
            contract: RequestContract::parse_with_ext(headers.iter().copied(), body, ext),
        }
    }

    pub fn parse<'a, I>(headers: I, body: Option<&Value>) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        Self::parse_with_ext(headers, body, &DefaultRequestExtension)
    }

    pub fn cache_write(&self) -> bool {
        self.privacy.cache_write
    }

    pub fn final_turn(&self) -> bool {
        self.privacy.final_turn
    }

    pub fn interactive_priority(&self) -> bool {
        self.privacy.priority == Some(RequestPriority::Interactive)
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

/// `perence_schema_hints` (or extension alias) at the body top level, in `extra_body`, or in
/// `metadata` (where OpenAI only allows strings, so a JSON-encoded string is accepted).
fn extract_schema_hints(
    root: &serde_json::Map<String, Value>,
    ext: &dyn RequestExtension,
) -> Option<SchemaHints> {
    for key in std::iter::once(BODY_SCHEMA_HINTS).chain(ext.schema_hints_body_alias()) {
        let candidates = [
            root.get(key),
            root.get("extra_body").and_then(|e| e.get(key)),
            root.get("metadata").and_then(|m| m.get(key)),
        ];
        if let Some(found) = candidates.into_iter().flatten().find_map(|raw| match raw {
            Value::String(encoded) => serde_json::from_str(encoded).ok(),
            other => serde_json::from_value(other.clone()).ok(),
        }) {
            return Some(found);
        }
    }
    None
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
    use crate::extension::{RequestExtension, ToolLookaheadProfile};
    use serde_json::json;

    struct DemoExtension;

    impl RequestExtension for DemoExtension {
        fn header_prefix_aliases(&self) -> &[&str] {
            &["x-vendor-"]
        }

        fn schema_hints_body_alias(&self) -> Option<&str> {
            Some("vendor_schema_hints")
        }

        fn vision_hash_prefix_aliases(&self) -> &[&str] {
            &["vendor-sha256:"]
        }

        fn classify_system_prompt(&self, system_prompt: &str) -> Option<RequestToolHint> {
            let trimmed = system_prompt.trim_start();
            if trimmed.starts_with("System: alpha agent") {
                Some(RequestToolHint::new(ToolId::new("alpha"), "2.1.0"))
            } else if trimmed.starts_with("System: chat agent") {
                Some(RequestToolHint::new(ToolId::new("chat"), "1.2.0"))
            } else {
                None
            }
        }

        fn default_priority(&self, tool_id: &str) -> RequestPriority {
            if tool_id == "chat" {
                RequestPriority::Interactive
            } else {
                RequestPriority::Background
            }
        }

        fn is_eager_compact_schema(&self, schema_name: &str) -> bool {
            schema_name == "compact_report"
        }

        fn tool_lookahead_profile(&self, tool_id: &str) -> Option<ToolLookaheadProfile> {
            (tool_id == "alpha").then_some(ToolLookaheadProfile {
                static_json_boilerplate: &["<tool_call>\n<function=save_item>\n"],
                eager_functions: &["save_item"],
            })
        }
    }

    #[test]
    fn resolves_neutral_headers_and_body_hints() {
        let hint = RequestToolHint::from_headers([
            ("X-Perence-Tool", "Alpha-Tool"),
            ("X-Perence-Release", "3.0.1"),
        ])
        .expect("header hint");
        assert_eq!(hint.tool, ToolId::new("alpha-tool"));
        assert_eq!(hint.release, "3.0.1");

        let body = json!({
            "metadata": {"perence_tool": "worker", "perence_release": "2.4.0"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let from_body = RequestToolHint::from_openai_body(&body).expect("body hint");
        assert_eq!(from_body.tool, ToolId::new("worker"));
        assert_eq!(from_body.release, "2.4.0");

        let from_user = RequestToolHint::from_openai_body(&json!({
            "user": "perence:summarizer:1.5.0"
        }))
        .expect("user hint");
        assert_eq!(from_user.tool, ToolId::new("summarizer"));
        assert_eq!(from_user.release, "1.5.0");
    }

    #[test]
    fn extension_supports_header_aliases_prompt_classifier_and_default_priority() {
        let ext = DemoExtension;
        let body = json!({
            "messages": [{"role": "system", "content": "System: chat agent ready."}],
            "vendor_schema_hints": {"expected_tool": "lookup", "seed_fragments": ["exact snippet"]}
        });
        let contract = RequestContract::parse_with_ext(
            [
                ("x-vendor-tenant-id", "tenant-1"),
                ("x-vendor-run-id", "run-99"),
                ("x-vendor-cache-ttl-sec", "180"),
            ],
            Some(&body),
            &ext,
        )
        .expect("contract via extension");
        assert_eq!(contract.tool, ToolId::new("chat"));
        assert_eq!(contract.release, "1.2.0");
        assert_eq!(contract.tenant_id.as_deref(), Some("tenant-1"));
        assert_eq!(contract.run_id.as_deref(), Some("run-99"));
        assert_eq!(contract.priority, RequestPriority::Interactive);
        assert_eq!(contract.cache_ttl_secs, 180);
        assert_eq!(
            contract.schema_hints.as_ref().and_then(|h| h.expected_tool.as_deref()),
            Some("lookup")
        );
    }

    #[test]
    fn blind_cache_key_validates_redacts_and_fails_closed() {
        let valid_b64 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
        let key = BlindCacheKey::parse(valid_b64).expect("valid 32-byte base64");
        assert_eq!(format!("{key:?}"), "BlindCacheKey([REDACTED])");
        assert_eq!(key.as_bytes(), &[0u8; 32]);
        assert!(BlindCacheKey::parse("too-short").is_none());

        let policy = PrivacyPolicy::parse(
            [("x-perence-cache-key", "not-valid-base64")],
            None,
        );
        assert!(policy.cache_key_rejected);
        assert_eq!(policy.cache_ttl_secs, 0);
        assert!(!policy.allows_cache_read());
        assert!(!policy.allows_cache_write());

        let zdr_policy = PrivacyPolicy::parse(
            [("x-perence-zdr", "true"), ("x-perence-cache-key", valid_b64)],
            None,
        );
        assert!(zdr_policy.zdr);
        assert!(!zdr_policy.allows_cache_read());

        // Non-blind caches honor 3600s and 24h TTLs; blind caches still clamp to 300s.
        let non_blind_24h = PrivacyPolicy::parse([("x-perence-cache-ttl-sec", "86400")], None);
        assert_eq!(non_blind_24h.cache_ttl_secs, 86_400);
        assert!(non_blind_24h.allows_cache_read());
        assert!(non_blind_24h.allows_cache_write());
        let non_blind_1h = PrivacyPolicy::parse(
            [],
            Some(&json!({"prompt_cache_retention": "3600s"})),
        );
        assert_eq!(non_blind_1h.cache_ttl_secs, 3600);
        let blind_capped = PrivacyPolicy::parse(
            [
                ("x-perence-cache-key", valid_b64),
                ("x-perence-cache-ttl-sec", "86400"),
            ],
            None,
        );
        assert_eq!(blind_capped.cache_ttl_secs, MAX_EPHEMERAL_CACHE_TTL_SECS);
    }

    #[test]
    fn json_schema_lookahead_and_eager_compact_extension_hook() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "compact_report",
                "schema": {
                    "type": "object",
                    "required": ["status", "tags"],
                    "properties": {
                        "status": {"type": "string", "enum": ["approved", "rejected"]},
                        "tags": {"type": "array", "items": {"type": "string"}}
                    }
                }
            }
        });
        let la = JsonSchemaLookahead::from_response_format_with_ext(&rf, &DemoExtension)
            .expect("lookahead");
        assert_eq!(la.propose_next_literal(""), Some("{\"status\":\"".to_string()));
        assert_eq!(
            la.propose_next_literal("{\"status\":\"app"),
            Some("roved\"".to_string())
        );
        assert_eq!(
            la.propose_chained_literal("{\"status\":\"app"),
            Some("roved\",\"tags\":[\"".to_string())
        );
        assert_eq!(
            la.propose_next_literal_uncached(&["{\"status\":\"app"]),
            Some("roved\"".to_string())
        );
        assert!(la.cached_total_bytes_scanned() > 0);
    }

    #[test]
    fn tool_call_grammar_drafter_and_generic_schema_hints() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "save_item",
                "parameters": {
                    "type": "object",
                    "required": ["item", "confidence"],
                    "properties": {
                        "item": {"type": "object"},
                        "confidence": {"type": "string", "enum": ["high", "low"]}
                    }
                }
            }
        }]);
        let hints = SchemaHints {
            expected_tool: Some("save_item".to_string()),
            target_function: Some("save_item".to_string()),
            target_object_param: Some("item".to_string()),
            object_fields: vec!["title".to_string(), "grade".to_string()],
            enum_options: [("grade".to_string(), vec!["mint".to_string(), "used".to_string()])]
                .into_iter()
                .collect(),
            seed_fragments: vec!["verbatim note".to_string()],
        };
        let drafter = ToolCallGrammarDrafter::from_openai_tools_with_eager(&tools, &["save_item"])
            .expect("drafter")
            .with_schema_hints(&hints);
        assert_eq!(
            drafter.propose_next_literal("</think>\n"),
            Some("\n<tool_call>".to_string())
        );
        assert_eq!(
            drafter.propose_next_literal("<tool_call>"),
            Some("\n<function=save_item>\n<parameter=item>\n{".to_string())
        );
        assert_eq!(drafter.seed_fragments(), vec!["verbatim note".to_string()]);
    }

    #[test]
    fn suffix_draft_matcher_finds_prompt_and_boilerplate_matches() {
        let mut matcher = SuffixDraftMatcher::with_capacity(256);
        matcher.push_slice(&[10, 20, 30, 40, 50, 60, 10, 20]);
        let m = matcher.propose(30, &[], 3);
        assert_eq!(m.tokens, vec![40, 50, 60]);

        let frags = static_tool_json_boilerplate_with_ext(&ToolId::new("alpha"), &DemoExtension);
        assert_eq!(frags, &["<tool_call>\n<function=save_item>\n"]);
    }

    #[test]
    fn parse_cache_retention_units_and_bounds() {
        assert_eq!(parse_cache_retention_secs("none"), Some(0));
        assert_eq!(parse_cache_retention_secs("in-memory"), Some(300));
        assert_eq!(parse_cache_retention_secs("90s"), Some(90));
        assert_eq!(parse_cache_retention_secs("5m"), Some(300));
        assert_eq!(parse_cache_retention_secs("2h"), Some(7200));
        assert_eq!(parse_cache_retention_secs("1d"), Some(86400));
        assert_eq!(parse_cache_retention_secs("bad"), None);
    }

    #[test]
    fn scan_json_parts_handles_chunked_tokens() {
        let cursor = scan_json_parts(&["{\"a\":", "\"hello\"", ",\"b\":1}"]);
        assert!(cursor.is_root_closed());
    }
}
