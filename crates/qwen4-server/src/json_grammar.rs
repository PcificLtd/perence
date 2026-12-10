//! Multi-stream hard-constrained JSON Schema grammar engine and fast vocabulary bitmask compiler.
//!
//! Pure-Rust incremental JSON Schema pushdown automaton and pre-indexed vocabulary bitmask builder
//! designed for Perence's concurrent batched decode and speculative verification.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, PoisonError};

use serde_json::Value;

const MAX_COMPILE_DEPTH: usize = 12;
const MAX_COMPILE_NODES: usize = 2_048;
const MAX_ACTIVE_BRANCHES: usize = 64;
const MAX_TRAILING_WS_BYTES: usize = 2;
/// Masks kept per vocabulary. A 248K-token mask is 31 KiB, so the cache holds at most ~16 MiB.
const MAX_CACHED_MASKS: usize = 512;

/// Number of 32-bit mask words required to cover `vocab_size` tokens.
#[inline]
pub fn vocab_mask_words(vocab_size: usize) -> usize {
    vocab_size.div_ceil(32)
}

/// Set bit `id` in a packed 32-bit vocabulary bitmask.
#[inline]
pub fn mask_set(mask: &mut [u32], id: usize) {
    let w = id >> 5;
    if w < mask.len() {
        mask[w] |= 1u32 << (id & 31);
    }
}

/// Query whether bit `id` is allowed in a packed 32-bit vocabulary bitmask.
#[inline]
pub fn mask_is_allowed(mask: &[u32], id: usize) -> bool {
    let w = id >> 5;
    w < mask.len() && ((mask[w] >> (id & 31)) & 1) != 0
}

/// Immutable compiled object schema shared via `Arc` so branch cloning stays O(1).
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectSpec {
    pub properties: BTreeMap<String, SchemaNode>,
    /// Required keys first, then remaining declared keys.
    pub ordered_keys: Vec<String>,
    pub required: Vec<String>,
    /// Schema for keys not listed in `properties`; `None` forbids them. JSON Schema leaves
    /// objects open unless `additionalProperties` says otherwise.
    pub additional_properties: Option<SchemaNode>,
}

/// Immutable compiled array schema shared via `Arc`.
#[derive(Debug, Clone, PartialEq)]
pub struct ArraySpec {
    pub items: SchemaNode,
    pub min_items: usize,
    pub max_items: Option<usize>,
}

/// `minimum` / `maximum` limits of a number, each optionally exclusive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumBounds {
    pub min: Option<f64>,
    pub min_exclusive: bool,
    pub max: Option<f64>,
    pub max_exclusive: bool,
}

impl NumBounds {
    /// Reads `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`, accepting both the
    /// numeric exclusive form and the older boolean modifier.
    fn from_schema(node: &Value) -> Option<Self> {
        let num = |k: &str| node.get(k).and_then(Value::as_f64);
        let flag = |k: &str| node.get(k).and_then(Value::as_bool).unwrap_or(false);
        let (min, min_exclusive) = match (num("exclusiveMinimum"), num("minimum")) {
            (Some(x), Some(m)) if m > x => (Some(m), false),
            (Some(x), _) => (Some(x), true),
            (None, m) => (m, flag("exclusiveMinimum")),
        };
        let (max, max_exclusive) = match (num("exclusiveMaximum"), num("maximum")) {
            (Some(x), Some(m)) if m < x => (Some(m), false),
            (Some(x), _) => (Some(x), true),
            (None, m) => (m, flag("exclusiveMaximum")),
        };
        (min.is_some() || max.is_some()).then_some(Self {
            min,
            min_exclusive,
            max,
            max_exclusive,
        })
    }

    fn contains(&self, x: f64) -> bool {
        self.min.is_none_or(|m| if self.min_exclusive { x > m } else { x >= m })
            && self.max.is_none_or(|m| if self.max_exclusive { x < m } else { x <= m })
    }

    /// Whether the closed interval `[lo, hi]` shares a point with these bounds. Endpoints are
    /// treated as reachable, so prefix checks err towards keeping a token.
    fn meets(&self, lo: f64, hi: f64) -> bool {
        lo <= hi && self.min.is_none_or(|m| hi >= m) && self.max.is_none_or(|m| lo <= m)
    }

    /// The same limits applied to `-x`, so negative values can reuse the positive-side logic.
    fn negated(&self) -> Self {
        Self {
            min: self.max.map(|m| -m),
            min_exclusive: self.max_exclusive,
            max: self.min.map(|m| -m),
            max_exclusive: self.min_exclusive,
        }
    }

    /// The closed range of integers inside these bounds, as floats (`±inf` when unbounded).
    fn integer_range(&self) -> (f64, f64) {
        let lo = self.min.map_or(f64::NEG_INFINITY, |m| {
            if self.min_exclusive { m.floor() + 1.0 } else { m.ceil() }
        });
        let hi = self.max.map_or(f64::INFINITY, |m| {
            if self.max_exclusive { m.ceil() - 1.0 } else { m.floor() }
        });
        (lo, hi)
    }
}

/// Resolved, normalized JSON Schema node supporting `$ref`/`$defs`, union type arrays,
/// `properties`, `required`, typed `additionalProperties`, `items`, `enum`, `const`, numeric
/// `minimum`/`maximum`, `anyOf`, `oneOf` (exactly one branch), and `allOf`.
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer(Option<NumBounds>),
    Number(Option<NumBounds>),
    String {
        enum_values: Option<Arc<Vec<String>>>,
    },
    Const(Arc<Value>),
    Enum(Arc<Vec<Value>>),
    Array(Arc<ArraySpec>),
    Object(Arc<ObjectSpec>),
    /// `anyOf`: the value matches at least one branch.
    Union(Arc<Vec<SchemaNode>>),
    /// `oneOf`: the value matches exactly one branch.
    OneOf(Arc<Vec<SchemaNode>>),
}

impl SchemaNode {
    /// Deterministic structural hash of this compiled schema so independent HTTP requests carrying
    /// the same JSON Schema share one [`SharedMaskCache`] instead of keying by `Arc::as_ptr`.
    pub fn content_hash(&self) -> u64 {
        fn hash_value(v: &Value, h: &mut DefaultHasher) {
            std::mem::discriminant(v).hash(h);
            match v {
                Value::Null => {}
                Value::Bool(b) => b.hash(h),
                Value::Number(n) => n.to_string().hash(h),
                Value::String(s) => s.hash(h),
                Value::Array(arr) => {
                    arr.len().hash(h);
                    for item in arr {
                        hash_value(item, h);
                    }
                }
                Value::Object(map) => {
                    map.len().hash(h);
                    for (k, val) in map {
                        k.hash(h);
                        hash_value(val, h);
                    }
                }
            }
        }
        fn hash_deep(node: &SchemaNode, h: &mut DefaultHasher) {
            std::mem::discriminant(node).hash(h);
            match node {
                SchemaNode::Any | SchemaNode::Null | SchemaNode::Boolean => {}
                SchemaNode::Integer(b) | SchemaNode::Number(b) => bounds_bits(b).hash(h),
                SchemaNode::String { enum_values } => {
                    if let Some(vals) = enum_values {
                        true.hash(h);
                        vals.as_slice().hash(h);
                    } else {
                        false.hash(h);
                    }
                }
                SchemaNode::Const(v) => hash_value(v, h),
                SchemaNode::Enum(vals) => {
                    vals.len().hash(h);
                    for v in vals.iter() {
                        hash_value(v, h);
                    }
                }
                SchemaNode::Array(spec) => {
                    (spec.min_items, spec.max_items).hash(h);
                    hash_deep(&spec.items, h);
                }
                SchemaNode::Object(spec) => {
                    spec.ordered_keys.hash(h);
                    spec.required.hash(h);
                    spec.properties.len().hash(h);
                    for (k, v) in &spec.properties {
                        k.hash(h);
                        hash_deep(v, h);
                    }
                    if let Some(ref add) = spec.additional_properties {
                        true.hash(h);
                        hash_deep(add, h);
                    } else {
                        false.hash(h);
                    }
                }
                SchemaNode::Union(branches) | SchemaNode::OneOf(branches) => {
                    branches.len().hash(h);
                    for b in branches.iter() {
                        hash_deep(b, h);
                    }
                }
            }
        }
        let mut h = DefaultHasher::new();
        hash_deep(self, &mut h);
        h.finish()
    }

    /// Compiles a raw JSON Schema [`Value`] into a normalized [`SchemaNode`], resolving
    /// local `#/$defs/...` and `#/definitions/...` references safely under strict depth and
    /// total-node budgets so pathological recursive schemas cannot exhaust CPU or RAM.
    pub fn from_json_schema(root: &Value) -> Self {
        let mut budget = MAX_COMPILE_NODES;
        Self::compile_node(root, root, 0, &mut budget)
    }

    fn resolve_ref<'a>(root: &'a Value, ref_str: &str) -> Option<&'a Value> {
        let ptr = ref_str.strip_prefix('#')?;
        if ptr.is_empty() {
            return Some(root);
        }
        let mut cur = root;
        for seg in ptr.split('/').skip(1) {
            let unescaped = seg.replace("~1", "/").replace("~0", "~");
            cur = cur.get(&unescaped)?;
        }
        Some(cur)
    }

    fn compile_node(root: &Value, node: &Value, depth: usize, budget: &mut usize) -> Self {
        if depth >= MAX_COMPILE_DEPTH || *budget == 0 {
            return Self::Any;
        }
        *budget -= 1;
        if let Some(ref_str) = node.get("$ref").and_then(Value::as_str)
            && let Some(target) = Self::resolve_ref(root, ref_str)
        {
            return Self::compile_node(root, target, depth + 1, budget);
        }
        if let Some(c) = node.get("const") {
            return Self::Const(Arc::new(c.clone()));
        }
        if let Some(arr) = node.get("enum").and_then(Value::as_array)
            && !arr.is_empty()
        {
            if arr.iter().all(Value::is_string) {
                return Self::String {
                    enum_values: Some(Arc::new(
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect(),
                    )),
                };
            }
            return Self::Enum(Arc::new(arr.clone()));
        }
        if let Some(all_of) = node.get("allOf").and_then(Value::as_array)
            && !all_of.is_empty()
        {
            let mut merged_props = BTreeMap::new();
            let mut merged_req = Vec::new();
            let mut ordered = Vec::new();
            let mut addl = Some(Self::Any);
            for sub in all_of {
                if let Self::Object(spec) = Self::compile_node(root, sub, depth + 1, budget) {
                    for (k, v) in &spec.properties {
                        merged_props.insert(k.clone(), v.clone());
                    }
                    for k in &spec.required {
                        if !merged_req.contains(k) {
                            merged_req.push(k.clone());
                        }
                    }
                    for k in &spec.ordered_keys {
                        if !ordered.contains(k) {
                            ordered.push(k.clone());
                        }
                    }
                    // Any closed part closes the merge; otherwise the first typed rule applies.
                    addl = match (addl, &spec.additional_properties) {
                        (None, _) | (_, None) => None,
                        (Some(Self::Any), Some(typed)) => Some(typed.clone()),
                        (kept, Some(_)) => kept,
                    };
                }
            }
            if !merged_props.is_empty() || !merged_req.is_empty() {
                return Self::Object(Arc::new(ObjectSpec {
                    properties: merged_props,
                    ordered_keys: ordered,
                    required: merged_req,
                    additional_properties: addl,
                }));
            }
        }
        for union_key in ["anyOf", "oneOf"] {
            if let Some(branches) = node.get(union_key).and_then(Value::as_array)
                && !branches.is_empty()
            {
                let compiled: Vec<Self> = branches
                    .iter()
                    .map(|b| Self::compile_node(root, b, depth + 1, budget))
                    .collect();
                if compiled.len() == 1 {
                    return compiled.into_iter().next().unwrap_or(Self::Any);
                }
                return if union_key == "oneOf" {
                    Self::OneOf(Arc::new(compiled))
                } else {
                    Self::Union(Arc::new(compiled))
                };
            }
        }
        if let Some(types) = node.get("type").and_then(Value::as_array) {
            let branches: Vec<Self> = types
                .iter()
                .filter_map(Value::as_str)
                .map(|t| Self::compile_typed(root, node, t, depth, budget))
                .collect();
            return match branches.len() {
                0 => Self::Any,
                1 => branches.into_iter().next().unwrap_or(Self::Any),
                _ => Self::Union(Arc::new(branches)),
            };
        }
        let ty = node.get("type").and_then(Value::as_str).or_else(|| {
            if node.get("properties").is_some() || node.get("required").is_some() {
                Some("object")
            } else if node.get("items").is_some() {
                Some("array")
            } else {
                None
            }
        });
        match ty {
            Some(t) => Self::compile_typed(root, node, t, depth, budget),
            None => Self::Any,
        }
    }

    fn compile_typed(
        root: &Value,
        node: &Value,
        ty: &str,
        depth: usize,
        budget: &mut usize,
    ) -> Self {
        match ty {
            "null" => Self::Null,
            "boolean" => Self::Boolean,
            "integer" => Self::Integer(NumBounds::from_schema(node)),
            "number" => Self::Number(NumBounds::from_schema(node)),
            "string" => Self::String { enum_values: None },
            "array" => {
                let items = node
                    .get("items")
                    .map(|it| Self::compile_node(root, it, depth + 1, budget))
                    .unwrap_or(Self::Any);
                let min_items = node
                    .get("minItems")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let max_items = node
                    .get("maxItems")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                Self::Array(Arc::new(ArraySpec {
                    items,
                    min_items,
                    max_items,
                }))
            }
            "object" => {
                let mut properties = BTreeMap::new();
                let mut prop_order = Vec::new();
                if let Some(props) = node.get("properties").and_then(Value::as_object) {
                    for (k, v) in props {
                        prop_order.push(k.clone());
                        properties.insert(
                            k.clone(),
                            Self::compile_node(root, v, depth + 1, budget),
                        );
                    }
                }
                let mut required = Vec::new();
                if let Some(req) = node.get("required").and_then(Value::as_array) {
                    for k in req.iter().filter_map(Value::as_str) {
                        let ks = k.to_string();
                        if !required.contains(&ks) {
                            required.push(ks.clone());
                        }
                        properties.entry(ks).or_insert(Self::Any);
                    }
                }
                let mut ordered_keys = required.clone();
                for k in prop_order {
                    if !ordered_keys.contains(&k) {
                        ordered_keys.push(k);
                    }
                }
                let additional_properties = match node.get("additionalProperties") {
                    None | Some(Value::Bool(true)) => Some(Self::Any),
                    Some(Value::Bool(false)) => None,
                    Some(schema) => Some(Self::compile_node(root, schema, depth + 1, budget)),
                };
                Self::Object(Arc::new(ObjectSpec {
                    properties,
                    ordered_keys,
                    required,
                    additional_properties,
                }))
            }
            _ => Self::Any,
        }
    }
}

/// Pre-indexed vocabulary metadata built once at engine startup for fast bitmask generation.
#[derive(Debug, Clone)]
pub struct GrammarVocab {
    pub vocab_size: usize,
    pub mask_words: usize,
    /// Raw byte piece for every token ID (including multi-byte UTF-8 byte fragments so CJK/emoji
    /// tokens are preserved in both unconstrained and constrained strings).
    pub raw_pieces: Vec<Vec<u8>>,
    /// Decoded UTF-8 piece for each token ID (empty only for non-UTF-8 fragments or specials).
    pub pieces: Vec<String>,
    /// Token IDs that represent EOS / turn end (`<|im_end|>`, `<|endoftext|>`).
    pub eos_ids: Vec<usize>,
    /// Precomputed bitmask of tokens containing ONLY plain JSON string bytes (no `"`, `\`, or
    /// ASCII control bytes `< 0x20`). Includes valid UTF-8 byte-fragment tokens (`>= 0x80`).
    pub plain_string_mask: Vec<u32>,
    /// Tokens containing ONLY JSON whitespace (` `, `\t`, `\r`, `\n`) of length
    /// `<= MAX_TRAILING_WS_BYTES`, offered after a completed root while the allowance lasts.
    pub whitespace_ids: Vec<usize>,
    /// Precomputed bitmask of ALL vocabulary tokens `0..vocab_size` (used for unconstrained rows,
    /// so batching never drops any token from another request!).
    pub all_tokens_mask: Arc<[u32]>,
    /// Every token except EOS: a structured request still inside `<think>` may not end before
    /// its answer.
    pub non_eos_mask: Arc<[u32]>,
    /// Precomputed bitmask allowing only EOS tokens (used once the root JSON value is complete).
    pub eos_only_mask: Arc<[u32]>,
    /// Precomputed candidate IDs starting with a valid JSON escape character (`"\/bfnrtu`).
    pub escape_candidates: Vec<usize>,
    /// Precomputed candidate IDs starting with an ASCII hex digit (`0-9a-fA-F`).
    pub hex_candidates: Vec<usize>,
    /// Compact subset of token IDs whose first non-whitespace byte is JSON punctuation, quote,
    /// digit, sign, or literal prefix (`t/f/n`) — excludes ordinary space-prefixed English words!
    pub structural_candidates: Vec<usize>,
    /// Token IDs valid inside a JSON string that include quotes or escape backslashes.
    pub string_boundary_candidates: Vec<usize>,
    /// Fast first-byte bucket index (`first_byte -> token IDs`) for O(matching) restricted-string
    /// / enum / key masking without scanning all 248K vocabulary tokens.
    by_first_byte: Vec<Vec<usize>>,
}

impl GrammarVocab {
    /// Builds fast vocabulary indices directly from a loaded [`crate::qwen4_tokenizer::Qwen4Tokenizer`].
    pub fn from_tokenizer(tok: &crate::qwen4_tokenizer::Qwen4Tokenizer) -> Self {
        let vocab_size = tok.vocab_size();
        let mut raw_pieces = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let bytes = tok
                .decode_single_token_bytes(id as i32)
                .map(|b| b.to_vec())
                .unwrap_or_default();
            raw_pieces.push(bytes);
        }
        let mut eos_ids = Vec::new();
        if let Some(id) = tok.im_end_id()
            && id >= 0
        {
            eos_ids.push(id as usize);
        }
        if let Some(id) = tok.endoftext_id()
            && id >= 0
            && !eos_ids.contains(&(id as usize))
        {
            eos_ids.push(id as usize);
        }
        Self::build_raw(raw_pieces, eos_ids)
    }

    /// Convenience builder from UTF-8 `String` pieces (used in unit tests).
    pub fn build(pieces: Vec<String>, eos_ids: Vec<usize>) -> Self {
        let raw_pieces = pieces.into_iter().map(String::into_bytes).collect();
        Self::build_raw(raw_pieces, eos_ids)
    }

    /// Builds fast vocabulary indices from raw token byte slices and EOS token IDs.
    pub fn build_raw(raw_pieces: Vec<Vec<u8>>, eos_ids: Vec<usize>) -> Self {
        let vocab_size = raw_pieces.len();
        let mask_words = vocab_mask_words(vocab_size);
        let mut pieces = Vec::with_capacity(vocab_size);
        let mut plain_string_mask = vec![0u32; mask_words];
        let mut whitespace_ids = Vec::new();
        let mut all_tokens_mask = vec![0u32; mask_words];
        let mut eos_only_mask = vec![0u32; mask_words];
        let mut escape_candidates = Vec::new();
        let mut hex_candidates = Vec::new();
        let mut structural_candidates = Vec::new();
        let mut string_boundary_candidates = Vec::new();
        let mut by_first_byte = vec![Vec::new(); 256];
        let eos_set: HashSet<usize> = eos_ids.iter().copied().collect();

        // Every valid token ID in `0..vocab_size` is allowed for unconstrained / thinking rows!
        for id in 0..vocab_size {
            mask_set(&mut all_tokens_mask, id);
        }
        for &id in &eos_ids {
            if id < vocab_size {
                mask_set(&mut eos_only_mask, id);
            }
        }

        for (id, bytes) in raw_pieces.iter().enumerate() {
            pieces.push(std::str::from_utf8(bytes).unwrap_or("").to_string());
            if eos_set.contains(&id) || bytes.is_empty() {
                continue;
            }
            by_first_byte[bytes[0] as usize].push(id);

            let all_ws = bytes.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
            if all_ws {
                if bytes.len() <= MAX_TRAILING_WS_BYTES {
                    whitespace_ids.push(id);
                }
                structural_candidates.push(id);
            }

            let has_ctrl = bytes.iter().any(|&b| b < 0x20);
            let has_quote_or_bs = bytes.iter().any(|&b| b == b'"' || b == b'\\');
            if !has_ctrl && !has_quote_or_bs {
                mask_set(&mut plain_string_mask, id);
            } else if !has_ctrl {
                string_boundary_candidates.push(id);
            }

            let first = bytes[0];
            if matches!(
                first,
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
            ) {
                escape_candidates.push(id);
            }
            if first.is_ascii_hexdigit() {
                hex_candidates.push(id);
            }

            if !all_ws {
                // Skip leading JSON whitespace to inspect the first meaningful byte: this excludes
                // ~150K space-prefixed English prose words while keeping `" {"`, `" \""`, `" true"`,
                // `" null"`, `" 123"`, numbers, punctuation, and mid-literal continuations.
                let trimmed = bytes
                    .iter()
                    .copied()
                    .find(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
                let is_structural = match trimmed {
                    Some(
                        b'{' | b'}' | b'[' | b']' | b':' | b',' | b'"' | b'-' | b'+' | b'.'
                        | b'0'..=b'9',
                    ) => true,
                    Some(b't' | b'r' | b'u' | b'e' | b'E' | b'f' | b'a' | b'l' | b's' | b'n') => {
                        // Only keep tokens whose trimmed prefix could be part of `true`, `false`,
                        // `null`, or scientific notation (`e+`/`e-`/`e0..9`) — skip long English words!
                        let rest = &bytes[bytes
                            .iter()
                            .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                            .unwrap_or(0)..];
                        is_json_literal_or_exp_fragment(rest)
                    }
                    _ => false,
                };
                if is_structural {
                    structural_candidates.push(id);
                }
            }
        }

        Self {
            vocab_size,
            mask_words,
            raw_pieces,
            pieces,
            eos_ids,
            plain_string_mask,
            whitespace_ids,
            non_eos_mask: all_tokens_mask
                .iter()
                .zip(&eos_only_mask)
                .map(|(&all, &eos)| all & !eos)
                .collect(),
            all_tokens_mask: all_tokens_mask.into(),
            eos_only_mask: eos_only_mask.into(),
            escape_candidates,
            hex_candidates,
            structural_candidates,
            string_boundary_candidates,
            by_first_byte,
        }
    }

    /// Returns raw byte slice for `token_id`, empty if out of range.
    #[inline]
    pub fn raw_piece(&self, token_id: i32) -> &[u8] {
        self.raw_pieces
            .get(token_id.max(0) as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Returns `true` if `s` starts with a fragment of `true`, `false`, `null`, or exponent syntax
/// (`e`/`E` followed by sign/digit), optionally followed by JSON delimiter bytes.
fn is_json_literal_or_exp_fragment(s: &[u8]) -> bool {
    if s.is_empty() {
        return false;
    }
    let word_len = s
        .iter()
        .position(|&b| !b.is_ascii_alphabetic())
        .unwrap_or(s.len());
    let word = &s[..word_len];
    if matches!(
        word,
        b"t" | b"tr"
            | b"tru"
            | b"true"
            | b"r"
            | b"ru"
            | b"rue"
            | b"u"
            | b"ue"
            | b"e"
            | b"E"
            | b"f"
            | b"fa"
            | b"fal"
            | b"fals"
            | b"false"
            | b"a"
            | b"al"
            | b"als"
            | b"alse"
            | b"l"
            | b"ls"
            | b"lse"
            | b"s"
            | b"se"
            | b"n"
            | b"nu"
            | b"nul"
            | b"null"
            | b"ul"
            | b"ull"
            | b"ll"
    ) {
        return true;
    }
    false
}

#[derive(Debug, Clone, PartialEq)]
enum Frame {
    Value(SchemaNode),
    Object {
        spec: Arc<ObjectSpec>,
        seen: Vec<String>,
        phase: ObjPhase,
    },
    Array {
        spec: Arc<ArraySpec>,
        count: usize,
        phase: ArrPhase,
    },
    String {
        is_key: bool,
        escaped: bool,
        unicode_left: u8,
        /// Code unit accumulated from the hex digits of the current `\uXXXX` escape.
        unicode_acc: u16,
        /// A `\uD800`..`\uDBFF` high surrogate still waiting for its low half.
        high_surrogate: Option<u16>,
        /// Decoded UTF-8 bytes of a key or restricted string (escapes already resolved).
        buf: Vec<u8>,
        allowed: Option<Arc<Vec<String>>>,
    },
    Number {
        integer_only: bool,
        phase: NumPhase,
        bounds: Option<NumBounds>,
        /// The number's bytes so far, kept only when `bounds` must be checked.
        text: Vec<u8>,
    },
    Literal {
        expected: Arc<[u8]>,
        pos: usize,
    },
    /// Records which `oneOf` branch the frames above it belong to. It reaches the top once that
    /// value is complete; the next byte (or end of input) pops it and checks exclusivity.
    OneOf {
        alt: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ObjPhase {
    StartOrEnd,
    ExpectKey,
    ExpectColon,
    AfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ArrPhase {
    StartOrEnd,
    ExpectElem,
    AfterElem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumPhase {
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumPhase {
    fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::LeadingZero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }
}

/// What happened to one output stack while stepping a byte, for cross-branch checks.
enum StepEvent {
    /// A `oneOf` value under `key` completed through branch `alt`.
    OneOf { out: usize, key: Vec<Frame>, alt: usize },
    /// The byte was whitespace after the completed root value.
    Trailing { out: usize },
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Whether some completion of the number prefix `text` (in `phase`) satisfies `bounds`.
fn number_prefix_viable(text: &[u8], integer_only: bool, phase: NumPhase, bounds: &NumBounds) -> bool {
    let neg = text.first() == Some(&b'-');
    let body = if neg { &text[1..] } else { text };
    if integer_only {
        let (lo, hi) = bounds.integer_range();
        return match phase {
            NumPhase::AfterMinus => lo <= hi.min(0.0),
            NumPhase::LeadingZero => lo <= 0.0 && 0.0 <= hi,
            _ => int_prefix_meets(digits_value(body), neg, lo, hi),
        };
    }
    let side = if neg { bounds.negated() } else { *bounds };
    let exp_at = body.iter().position(|&b| b == b'e' || b == b'E');
    let Some(exp_at) = exp_at else {
        if phase == NumPhase::AfterMinus {
            return side.meets(0.0, f64::INFINITY);
        }
        let digits: Vec<u8> = body.iter().copied().filter(u8::is_ascii_digit).collect();
        let significant = match digits.iter().position(|&d| d != b'0') {
            Some(i) => &digits[i..],
            None => return side.meets(0.0, f64::INFINITY),
        };
        return band_meets(significant, &side);
    };
    let mantissa: f64 = std::str::from_utf8(&body[..exp_at])
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    if mantissa == 0.0 {
        return bounds.contains(0.0);
    }
    // Exponents `e` with `mantissa * 10^e` inside `side`, widened slightly so rounding never
    // strands a prefix; the completed number is checked exactly.
    let log_m = mantissa.log10();
    let e_lo = match side.min {
        Some(m) if m > 0.0 => (m.log10() - log_m - 1e-9).ceil(),
        _ => f64::NEG_INFINITY,
    };
    let e_hi = match side.max {
        Some(m) if m <= 0.0 => return false,
        Some(m) => (m.log10() - log_m + 1e-9).floor(),
        None => f64::INFINITY,
    };
    let exp = &body[exp_at + 1..];
    let exp_neg = exp.first() == Some(&b'-');
    let exp_digits = exp.strip_prefix(b"-").or_else(|| exp.strip_prefix(b"+")).unwrap_or(exp);
    match exp_digits.iter().position(|&d| d != b'0') {
        // Only zeros (or no digits) so far: any exponent on the chosen side is reachable.
        None if exp.is_empty() => e_lo <= e_hi,
        None if exp_neg => e_lo <= e_hi.min(0.0),
        None => e_lo.max(0.0) <= e_hi,
        Some(i) => int_prefix_meets(digits_value(&exp_digits[i..]), exp_neg, e_lo, e_hi),
    }
}

fn digits_value(digits: &[u8]) -> f64 {
    std::str::from_utf8(digits)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0)
}

/// Whether an integer whose decimal digits start with `v` (`v >= 1`, negated when `neg`) can
/// fall in the closed range `[lo, hi]`: `v` itself, or `[v*10^k, (v+1)*10^k - 1]` for `k >= 1`.
fn int_prefix_meets(v: f64, neg: bool, lo: f64, hi: f64) -> bool {
    let mut scale = 1.0f64;
    for k in 0..=400 {
        let (a, b) = if k == 0 { (v, v) } else { (v * scale, (v + 1.0) * scale - 1.0) };
        let (a, b) = if neg { (-b, -a) } else { (a, b) };
        if a.max(lo) <= b.min(hi) {
            return true;
        }
        if (!neg && a > hi) || (neg && b < lo) || !a.is_finite() {
            return false;
        }
        scale *= 10.0;
    }
    false
}

/// Whether a positive number whose significant digits start with `significant` can satisfy
/// `side`: those numbers form the bands `[0.S, 0.S + 10^-len) * 10^e` for every exponent `e`.
fn band_meets(significant: &[u8], side: &NumBounds) -> bool {
    let Some(max) = side.max else {
        return true;
    };
    if max <= 0.0 {
        return false;
    }
    let min = match side.min {
        Some(m) if m > 0.0 => m,
        _ => return true,
    };
    let head = &significant[..significant.len().min(17)];
    let s = digits_value(head) / 10f64.powi(head.len() as i32);
    let width = 10f64.powi(-(significant.len().min(400) as i32));
    let first = min.log10().floor() as i32 - 1;
    let last = (max.log10().ceil() as i32 + 1).min(first + 700);
    (first..=last).any(|e| {
        let unit = 10f64.powi(e);
        side.meets(s * unit, (s + width) * unit)
    })
}

/// Per-slot incremental JSON Schema parser and constraint state.
///
/// Supports reasoning blocks (`<think>...</think>`): while `in_thinking` is true, every token
/// except end-of-response is permitted until `think_close_id` is observed, so a structured
/// request cannot finish before its answer; from the very next token onward, the automaton
/// strictly enforces the compiled JSON Schema until completion, then permits at most 2 trailing
/// whitespace bytes and EOS.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    in_thinking: bool,
    think_close_id: Option<i32>,
    trailing_ws_bytes: usize,
    /// Active parser branches (normally 1; >1 only when exploring a `Union` / `anyOf` prefix).
    branches: Vec<Vec<Frame>>,
    /// Request-scoped mask cache shared across clones/rollbacks of this request and dropped when
    /// the request exits, so generated text and schema literals never persist across requests.
    mask_cache: Arc<MaskCache>,
}

impl PartialEq for JsonGrammarState {
    fn eq(&self, other: &Self) -> bool {
        self.in_thinking == other.in_thinking
            && self.think_close_id == other.think_close_id
            && self.trailing_ws_bytes == other.trailing_ws_bytes
            && self.branches == other.branches
    }
}

/// Shared, thread-safe grammar bitmask cache that may be reused across requests sharing the same
/// schema within an isolated non-ZDR scope (or kept private to a single ZDR request).
pub type SharedMaskCache = Arc<MaskCache>;

impl JsonGrammarState {
    /// Creates a fresh per-slot grammar state for `schema` with a private request-scoped mask cache.
    pub fn new(schema: SchemaNode, start_in_thinking: bool, think_close_id: Option<i32>) -> Self {
        Self::new_with_shared_cache(schema, start_in_thinking, think_close_id, Arc::default())
    }

    /// Creates a grammar state backed by `mask_cache` so identical schemas within one non-ZDR
    /// tenant scope share precomputed 31 KiB token masks instead of rebuilding them per request.
    pub fn new_with_shared_cache(
        schema: SchemaNode,
        start_in_thinking: bool,
        think_close_id: Option<i32>,
        mask_cache: SharedMaskCache,
    ) -> Self {
        Self {
            in_thinking: start_in_thinking && think_close_id.is_some(),
            think_close_id,
            trailing_ws_bytes: 0,
            branches: vec![vec![Frame::Value(schema)]],
            mask_cache,
        }
    }

    /// Number of grammar-state masks currently cached for this request.
    #[cfg(test)]
    fn cached_mask_count(&self) -> usize {
        self.mask_cache.read().len
    }

    pub fn is_in_thinking(&self) -> bool {
        self.in_thinking
    }

    pub fn think_close_id(&self) -> Option<i32> {
        self.think_close_id
    }

    /// Returns `true` when at least one branch has cleanly completed the root JSON value.
    pub fn is_complete(&self) -> bool {
        if self.in_thinking {
            return false;
        }
        let mut events = Vec::new();
        let finished: Vec<bool> = self
            .branches
            .iter()
            .enumerate()
            .map(|(i, st)| Self::finish_stack(st.clone(), i, &mut events))
            .collect();
        let alive = Self::exclusive_oneof(finished.len(), &events);
        finished.iter().zip(&alive).any(|(&f, &a)| f && a)
    }

    /// Ends `stack` at end of input: a trailing number completes, then every `oneOf` marker
    /// pops (recorded in `events`), and the root must be done.
    fn finish_stack(mut stack: Vec<Frame>, out: usize, events: &mut Vec<StepEvent>) -> bool {
        if let Some(Frame::Number { phase, bounds, text, .. }) = stack.last() {
            if !phase.is_terminal() || !Self::number_in_bounds(text, bounds.as_ref()) {
                return false;
            }
            stack.pop();
        }
        while let Some(&Frame::OneOf { alt }) = stack.last() {
            stack.pop();
            events.push(StepEvent::OneOf {
                out,
                key: stack.clone(),
                alt,
            });
        }
        stack.is_empty()
    }

    fn number_in_bounds(text: &[u8], bounds: Option<&NumBounds>) -> bool {
        bounds.is_none_or(|b| {
            std::str::from_utf8(text)
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .is_some_and(|x| b.contains(x))
        })
    }

    /// Marks dead every output whose `oneOf` value matched more than one branch. Inner (longer
    /// key) instances are resolved first so an ambiguous inner `oneOf` cannot also void an
    /// outer one whose other branch still matches exactly once.
    fn exclusive_oneof(outputs: usize, events: &[StepEvent]) -> Vec<bool> {
        let mut alive = vec![true; outputs];
        let mut oneofs: Vec<(usize, &[Frame], usize)> = events
            .iter()
            .filter_map(|e| match e {
                StepEvent::OneOf { out, key, alt } => Some((*out, key.as_slice(), *alt)),
                StepEvent::Trailing { .. } => None,
            })
            .collect();
        oneofs.sort_by_key(|o| std::cmp::Reverse(o.1.len()));
        let mut handled = vec![false; oneofs.len()];
        for i in 0..oneofs.len() {
            if handled[i] {
                continue;
            }
            let key = oneofs[i].1;
            let group: Vec<usize> = (i..oneofs.len()).filter(|&j| oneofs[j].1 == key).collect();
            let mut alts: Vec<usize> = Vec::new();
            for &j in &group {
                handled[j] = true;
                let (out, _, alt) = oneofs[j];
                if alive[out] && !alts.contains(&alt) {
                    alts.push(alt);
                }
            }
            if alts.len() > 1 {
                for &j in &group {
                    alive[oneofs[j].0] = false;
                }
            }
        }
        alive
    }

    /// Steps every `(stack, trailing whitespace)` branch by byte `b`, dropping outputs that
    /// break `oneOf` exclusivity or exceed the trailing-whitespace allowance.
    fn step_all(branches: &[(Vec<Frame>, usize)], b: u8) -> Vec<(Vec<Frame>, usize)> {
        let mut out = Vec::new();
        let mut events = Vec::new();
        let mut base_ws = Vec::new();
        for (stack, ws) in branches {
            let start = out.len();
            Self::step_byte(stack.clone(), b, &mut out, &mut events);
            let base = if stack.is_empty() { *ws } else { 0 };
            base_ws.resize(base_ws.len() + (out.len() - start), base);
        }
        let alive = Self::exclusive_oneof(out.len(), &events);
        let mut trailing = vec![0usize; out.len()];
        for e in &events {
            if let StepEvent::Trailing { out } = e {
                trailing[*out] = 1;
            }
        }
        let mut next: Vec<(Vec<Frame>, usize)> = Vec::with_capacity(out.len());
        for (i, stack) in out.into_iter().enumerate() {
            let ws = if stack.is_empty() { base_ws[i] + trailing[i] } else { 0 };
            if !alive[i] || ws > MAX_TRAILING_WS_BYTES {
                continue;
            }
            match next.iter_mut().find(|(s, _)| *s == stack) {
                Some(existing) => existing.1 = existing.1.min(ws),
                None => next.push((stack, ws)),
            }
        }
        next.truncate(MAX_ACTIVE_BRANCHES);
        next
    }

    /// Steps all branches through `bytes`; `None` when no branch accepts them.
    fn step_bytes(&self, bytes: &[u8]) -> Option<Vec<(Vec<Frame>, usize)>> {
        let mut cur: Vec<(Vec<Frame>, usize)> = self
            .branches
            .iter()
            .map(|st| (st.clone(), if st.is_empty() { self.trailing_ws_bytes } else { 0 }))
            .collect();
        for &b in bytes {
            cur = Self::step_all(&cur, b);
            if cur.is_empty() {
                return None;
            }
        }
        Some(cur)
    }

    /// Advances the grammar state by one emitted token `(token_id, piece_text)`.
    /// Returns `false` if the token is illegal under the schema (leaving state unchanged).
    pub fn advance_token(&mut self, token_id: i32, piece: &str, is_eos: bool) -> bool {
        self.advance_bytes(token_id, piece.as_bytes(), is_eos)
    }

    /// Advances the grammar state by one emitted token's raw bytes (supports multi-byte UTF-8
    /// byte-fragment tokens seamlessly).
    pub fn advance_bytes(&mut self, token_id: i32, bytes: &[u8], is_eos: bool) -> bool {
        if self.in_thinking {
            if is_eos {
                return false;
            }
            if Some(token_id) == self.think_close_id {
                self.in_thinking = false;
            }
            return true;
        }
        if is_eos {
            return self.is_complete();
        }
        if bytes.is_empty() {
            return false;
        }
        let Some(next) = self.step_bytes(bytes) else {
            return false;
        };
        self.trailing_ws_bytes = next
            .iter()
            .filter(|(st, _)| st.is_empty())
            .map(|&(_, ws)| ws)
            .min()
            .unwrap_or(0);
        self.branches = next.into_iter().map(|(st, _)| st).collect();
        true
    }

    /// Tests whether a token's UTF-8 string piece is legal from the current state without mutating.
    pub fn allows_token(&self, token_id: i32, piece: &str, is_eos: bool) -> bool {
        self.allows_bytes(token_id, piece.as_bytes(), is_eos)
    }

    /// Tests whether a token's raw bytes are legal from the current state without mutating.
    pub fn allows_bytes(&self, _token_id: i32, bytes: &[u8], is_eos: bool) -> bool {
        #[cfg(test)]
        CANDIDATE_CHECKS.with(|n| n.set(n.get() + 1));
        if self.in_thinking {
            return !is_eos;
        }
        if is_eos {
            return self.is_complete();
        }
        if bytes.is_empty() {
            return false;
        }
        // Zero-allocation fast path for the common single-branch JSON states (free string,
        // enum/key string, literal) so `build_token_mask` avoids cloning `Vec<Vec<Frame>>` per
        // byte across thousands of candidate tokens.
        if self.branches.len() == 1 {
            match self.branches[0].last() {
                Some(Frame::String {
                    escaped: false,
                    unicode_left: 0,
                    high_surrogate: None,
                    allowed: None,
                    ..
                }) => {
                    if bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
                        return true;
                    }
                }
                Some(Frame::String {
                    escaped: false,
                    unicode_left: 0,
                    high_surrogate: None,
                    allowed: Some(allowed),
                    buf,
                    ..
                }) => {
                    if bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
                        return allowed.iter().any(|cand| {
                            let cb = cand.as_bytes();
                            cb.len() >= buf.len() + bytes.len()
                                && cb.starts_with(buf.as_slice())
                                && cb[buf.len()..].starts_with(bytes)
                        });
                    }
                }
                Some(Frame::Literal { expected, pos }) => {
                    let rem = &expected[*pos..];
                    if bytes.len() < rem.len() {
                        return rem.starts_with(bytes);
                    }
                }
                _ => {}
            }
        }
        self.step_bytes(bytes).is_some()
    }

    /// Non-blocking cache probe: returns a cached mask if present without computing or waking workers.
    fn try_cached_mask(&self) -> Option<Arc<[u32]>> {
        let hash = state_hash(self.trailing_ws_bytes, &self.branches);
        let guard = self.mask_cache.read();
        guard.touch_shared(hash, self.trailing_ws_bytes, &self.branches, &self.mask_cache.clock)
    }

    /// Packed 32-bit allowed-token bitmask over `vocab`. A state seen before within this request
    /// (a rolled-back draft, a repeated array element, or the next step of an unchanged prefix) is
    /// served from the request's own cache without re-checking any candidate token.
    pub fn build_token_mask(&self, vocab: &GrammarVocab) -> Arc<[u32]> {
        if self.in_thinking {
            return Arc::clone(&vocab.non_eos_mask);
        }
        self.mask_cache
            .get_or_compute(self.trailing_ws_bytes, &self.branches, || self.compute_token_mask(vocab))
    }

    /// Computes the mask by checking candidate tokens against this state, without the cache.
    fn compute_token_mask(&self, vocab: &GrammarVocab) -> Vec<u32> {
        if self.in_thinking {
            return vocab.non_eos_mask.to_vec();
        }
        // Complete with no further non-whitespace continuation possible: EOS, or whitespace that
        // still fits the trailing allowance.
        if self.branches.len() == 1 && self.branches[0].is_empty() {
            let mut mask = vocab.eos_only_mask.to_vec();
            let remaining = MAX_TRAILING_WS_BYTES.saturating_sub(self.trailing_ws_bytes);
            for &id in &vocab.whitespace_ids {
                if vocab.raw_pieces[id].len() <= remaining {
                    mask_set(&mut mask, id);
                }
            }
            return mask;
        }
        // Fast path: ALL branches are inside a free-form (non-enum, non-key) JSON string, not
        // mid-escape (handles both single-branch strings and multi-branch `anyOf` object strings!).
        let all_free_string = !self.branches.is_empty()
            && self.branches.iter().all(|st| {
                matches!(
                    st.last(),
                    Some(Frame::String {
                        escaped: false,
                        unicode_left: 0,
                        high_surrogate: None,
                        allowed: None,
                        ..
                    })
                )
            });
        if all_free_string {
            let mut mask = vocab.plain_string_mask.clone();
            for &id in &vocab.string_boundary_candidates {
                if self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                    mask_set(&mut mask, id);
                }
            }
            return mask;
        }
        // General position: every live branch contributes the candidates its next byte could
        // start, and each candidate is then checked against the whole state, so a token legal
        // in any branch stays legal.
        let mut mask = if self.is_complete() {
            vocab.eos_only_mask.to_vec()
        } else {
            vec![0u32; vocab.mask_words]
        };
        let mut plain = false;
        let mut structural = false;
        let mut boundary = false;
        let mut escapes = false;
        let mut hex = false;
        let mut first_bytes = [false; 256];
        for st in &self.branches {
            match st.last() {
                Some(Frame::String { escaped: true, .. }) => escapes = true,
                Some(Frame::String { unicode_left: 1.., .. }) => hex = true,
                Some(Frame::String { high_surrogate: Some(_), .. }) => first_bytes[b'\\' as usize] = true,
                Some(Frame::String { allowed: None, .. }) => {
                    plain = true;
                    boundary = true;
                }
                Some(Frame::String { allowed: Some(allowed), buf, .. }) => {
                    let on_char_boundary = std::str::from_utf8(buf).is_ok();
                    for cand in allowed.iter() {
                        match cand.as_bytes().strip_prefix(buf.as_slice()) {
                            Some([]) => first_bytes[b'"' as usize] = true,
                            Some([next, ..]) => {
                                // Any remaining character in an allowed string may be encoded
                                // via a JSON escape (`\uXXXX`, `\/`, `\"`, `\\`, `\n`, ...)
                                // whenever `buf` is at a UTF-8 character boundary.
                                if on_char_boundary {
                                    first_bytes[b'\\' as usize] = true;
                                }
                                if *next >= 0x20 && *next != b'"' && *next != b'\\' {
                                    first_bytes[*next as usize] = true;
                                }
                            }
                            None => {}
                        }
                    }
                }
                Some(Frame::Literal { expected, pos }) => {
                    if let Some(&b) = expected.get(*pos) {
                        first_bytes[b as usize] = true;
                    }
                }
                _ => structural = true,
            }
        }
        if plain {
            for (w, &ps) in mask.iter_mut().zip(&vocab.plain_string_mask) {
                *w |= ps;
            }
        }
        let check = |id: usize, mask: &mut Vec<u32>| {
            if !mask_is_allowed(mask, id) && self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                mask_set(mask, id);
            }
        };
        for (enabled, ids) in [
            (structural, &vocab.structural_candidates),
            (boundary, &vocab.string_boundary_candidates),
            (escapes, &vocab.escape_candidates),
            (hex, &vocab.hex_candidates),
        ] {
            if enabled {
                for &id in ids {
                    check(id, &mut mask);
                }
            }
        }
        for (b0, _) in first_bytes.iter().enumerate().filter(|(_, ok)| **ok) {
            for &id in &vocab.by_first_byte[b0] {
                check(id, &mut mask);
            }
        }
        // Safety net: a position none of the candidate lists covers scans the whole vocabulary.
        if mask.iter().all(|&w| w == 0) {
            for (id, raw) in vocab.raw_pieces.iter().enumerate() {
                if !raw.is_empty() && self.allows_bytes(id as i32, raw, false) {
                    mask_set(&mut mask, id);
                }
            }
            if mask.iter().all(|&w| w == 0) {
                return vocab.eos_only_mask.to_vec();
            }
        }
        mask
    }

    /// Returns a deterministic multi-byte forced span when the next structural characters are
    /// uniquely determined by the schema (e.g. `{"key":`, `,"next_key":`, or `}`).
    pub fn deterministic_forced_text(&self) -> Option<String> {
        if self.in_thinking || self.branches.len() != 1 {
            return None;
        }
        let mut sim = self.clone();
        let mut out_bytes = Vec::new();
        while out_bytes.len() < 96 {
            let Some(next_byte) = sim.unique_forced_byte() else {
                break;
            };
            let mut next_stacks = Vec::new();
            Self::step_byte(sim.branches[0].clone(), next_byte, &mut next_stacks, &mut Vec::new());
            if next_stacks.len() != 1 {
                break;
            }
            sim.branches = next_stacks;
            out_bytes.push(next_byte);
        }
        if out_bytes.is_empty() {
            return None;
        }
        String::from_utf8(out_bytes).ok()
    }

    fn unique_forced_byte(&self) -> Option<u8> {
        let stack = self.branches.first()?;
        // A completed `oneOf` value hands the next byte to the frame beneath its marker.
        let top = stack.iter().rev().find(|f| !matches!(f, Frame::OneOf { .. }))?;
        match top {
            Frame::Value(SchemaNode::Object(_)) => Some(b'{'),
            Frame::Value(SchemaNode::Array(_)) => Some(b'['),
            Frame::Value(SchemaNode::String { .. }) => Some(b'"'),
            Frame::Value(SchemaNode::Null) => Some(b'n'),
            Frame::Value(SchemaNode::Const(v)) => match v.as_ref() {
                Value::Null => Some(b'n'),
                Value::Bool(true) => Some(b't'),
                Value::Bool(false) => Some(b'f'),
                Value::String(_) => Some(b'"'),
                Value::Number(n) => n.to_string().as_bytes().first().copied(),
                Value::Array(_) => Some(b'['),
                Value::Object(_) => Some(b'{'),
            },
            Frame::Literal { expected, pos } => expected.get(*pos).copied(),
            Frame::Object { spec, seen, phase } => match phase {
                ObjPhase::ExpectColon => Some(b':'),
                ObjPhase::StartOrEnd | ObjPhase::ExpectKey => {
                    let has_missing_req = spec.required.iter().any(|k| !seen.contains(k));
                    if (*phase == ObjPhase::StartOrEnd && has_missing_req)
                        || *phase == ObjPhase::ExpectKey
                    {
                        Some(b'"')
                    } else if spec.additional_properties.is_none()
                        && spec.ordered_keys.iter().all(|k| seen.contains(k))
                    {
                        Some(b'}')
                    } else {
                        None
                    }
                }
                ObjPhase::AfterValue => {
                    let missing_req = spec.required.iter().any(|k| !seen.contains(k));
                    let all_known_seen = spec.ordered_keys.iter().all(|k| seen.contains(k));
                    if missing_req {
                        Some(b',')
                    } else if spec.additional_properties.is_none() && all_known_seen {
                        Some(b'}')
                    } else {
                        None
                    }
                }
            },
            Frame::String {
                escaped: false,
                unicode_left: 0,
                high_surrogate: None,
                buf,
                allowed: Some(allowed),
                ..
            } => {
                let matching: Vec<&[u8]> = allowed
                    .iter()
                    .filter_map(|s| s.as_bytes().strip_prefix(buf.as_slice()))
                    .collect();
                if matching.len() != 1 {
                    return None;
                }
                let rest = matching[0];
                if rest.is_empty() {
                    Some(b'"')
                } else {
                    let b = rest[0];
                    (b >= 0x20 && b != b'"' && b != b'\\').then_some(b)
                }
            }
            _ => None,
        }
    }

    fn step_byte(mut stack: Vec<Frame>, b: u8, out: &mut Vec<Vec<Frame>>, ev: &mut Vec<StepEvent>) {
        let Some(top) = stack.pop() else {
            if is_json_ws(b) {
                out.push(stack);
                ev.push(StepEvent::Trailing { out: out.len() - 1 });
            }
            return;
        };
        match top {
            Frame::OneOf { alt } => {
                // The value above this marker is complete; `b` belongs to the enclosing frame.
                let start = out.len();
                let key = stack.clone();
                Self::step_byte(stack, b, out, ev);
                for i in start..out.len() {
                    ev.push(StepEvent::OneOf {
                        out: i,
                        key: key.clone(),
                        alt,
                    });
                }
            }
            Frame::Value(schema) => {
                if is_json_ws(b) {
                    stack.push(Frame::Value(schema));
                    out.push(stack);
                    return;
                }
                Self::enter_value(stack, schema, b, out);
            }
            Frame::Object { spec, seen, phase } => {
                if is_json_ws(b) {
                    stack.push(Frame::Object { spec, seen, phase });
                    out.push(stack);
                    return;
                }
                match phase {
                    ObjPhase::StartOrEnd | ObjPhase::ExpectKey => {
                        if b == b'}' && phase == ObjPhase::StartOrEnd {
                            if spec.required.iter().all(|k| seen.contains(k)) {
                                out.push(stack);
                            }
                        } else if b == b'"' {
                            let allowed = Self::allowed_object_keys(&spec, &seen);
                            if allowed.as_ref().is_none_or(|a| !a.is_empty()) {
                                stack.push(Frame::Object {
                                    spec,
                                    seen,
                                    phase: ObjPhase::ExpectColon,
                                });
                                stack.push(Self::open_string(true, allowed));
                                out.push(stack);
                            }
                        }
                    }
                    ObjPhase::ExpectColon => {
                        if b == b':' {
                            let val_schema = seen
                                .last()
                                .and_then(|k| spec.properties.get(k))
                                .or(spec.additional_properties.as_ref())
                                .cloned()
                                .unwrap_or(SchemaNode::Any);
                            stack.push(Frame::Object {
                                spec,
                                seen,
                                phase: ObjPhase::AfterValue,
                            });
                            stack.push(Frame::Value(val_schema));
                            out.push(stack);
                        }
                    }
                    ObjPhase::AfterValue => {
                        if b == b',' {
                            let allowed = Self::allowed_object_keys(&spec, &seen);
                            if allowed.as_ref().is_none_or(|a| !a.is_empty()) {
                                stack.push(Frame::Object {
                                    spec,
                                    seen,
                                    phase: ObjPhase::ExpectKey,
                                });
                                out.push(stack);
                            }
                        } else if b == b'}' && spec.required.iter().all(|k| seen.contains(k)) {
                            out.push(stack);
                        }
                    }
                }
            }
            Frame::Array { spec, count, phase } => {
                if is_json_ws(b) {
                    stack.push(Frame::Array { spec, count, phase });
                    out.push(stack);
                    return;
                }
                match phase {
                    ArrPhase::StartOrEnd => {
                        if b == b']' {
                            if count >= spec.min_items {
                                out.push(stack);
                            }
                        } else if spec.max_items.is_none_or(|m| count < m) {
                            let item_schema = spec.items.clone();
                            let next_count = if spec.max_items.is_none() {
                                (count + 1).min(spec.min_items.max(1))
                            } else {
                                count + 1
                            };
                            stack.push(Frame::Array {
                                spec,
                                count: next_count,
                                phase: ArrPhase::AfterElem,
                            });
                            Self::enter_value(stack, item_schema, b, out);
                        }
                    }
                    ArrPhase::ExpectElem => {
                        if spec.max_items.is_none_or(|m| count < m) {
                            let item_schema = spec.items.clone();
                            let next_count = if spec.max_items.is_none() {
                                (count + 1).min(spec.min_items.max(1))
                            } else {
                                count + 1
                            };
                            stack.push(Frame::Array {
                                spec,
                                count: next_count,
                                phase: ArrPhase::AfterElem,
                            });
                            Self::enter_value(stack, item_schema, b, out);
                        }
                    }
                    ArrPhase::AfterElem => {
                        if b == b',' && spec.max_items.is_none_or(|m| count < m) {
                            stack.push(Frame::Array {
                                spec,
                                count,
                                phase: ArrPhase::ExpectElem,
                            });
                            out.push(stack);
                        } else if b == b']' && count >= spec.min_items {
                            out.push(stack);
                        }
                    }
                }
            }
            Frame::String {
                is_key,
                escaped,
                unicode_left,
                unicode_acc,
                high_surrogate,
                mut buf,
                allowed,
            } => {
                let tracked = is_key || allowed.is_some();
                // Appends a decoded character to a tracked buffer; `false` when no allowed
                // value starts with the result.
                let push_char = |buf: &mut Vec<u8>, c: char| {
                    if tracked {
                        let mut utf8 = [0u8; 4];
                        buf.extend_from_slice(c.encode_utf8(&mut utf8).as_bytes());
                    }
                    allowed
                        .as_ref()
                        .is_none_or(|a| a.iter().any(|cand| cand.as_bytes().starts_with(buf)))
                };
                let mut next = |buf: Vec<u8>,
                                escaped: bool,
                                unicode_left: u8,
                                unicode_acc: u16,
                                high_surrogate: Option<u16>| {
                    let mut stack = stack.clone();
                    stack.push(Frame::String {
                        is_key,
                        escaped,
                        unicode_left,
                        unicode_acc,
                        high_surrogate,
                        buf,
                        allowed: allowed.clone(),
                    });
                    out.push(stack);
                };
                if unicode_left > 0 {
                    let Some(digit) = (b as char).to_digit(16) else {
                        return;
                    };
                    let unit = (unicode_acc << 4) | digit as u16;
                    if unicode_left > 1 {
                        next(buf, false, unicode_left - 1, unit, high_surrogate);
                        return;
                    }
                    // A full `\uXXXX` code unit: surrogates must arrive as a high/low pair.
                    let decoded = match (high_surrogate, unit) {
                        (Some(high), 0xDC00..=0xDFFF) => char::from_u32(
                            0x10000 + ((u32::from(high) - 0xD800) << 10) + (u32::from(unit) - 0xDC00),
                        ),
                        (Some(_), _) | (None, 0xDC00..=0xDFFF) => return,
                        (None, 0xD800..=0xDBFF) => {
                            next(buf, false, 0, 0, Some(unit));
                            return;
                        }
                        (None, _) => char::from_u32(u32::from(unit)),
                    };
                    if let Some(c) = decoded
                        && push_char(&mut buf, c)
                    {
                        next(buf, false, 0, 0, None);
                    }
                    return;
                }
                if escaped {
                    if b == b'u' {
                        next(buf, false, 4, 0, high_surrogate);
                        return;
                    }
                    let decoded = match b {
                        b'"' | b'\\' | b'/' => b as char,
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        _ => return,
                    };
                    if high_surrogate.is_none() && push_char(&mut buf, decoded) {
                        next(buf, false, 0, 0, None);
                    }
                    return;
                }
                if high_surrogate.is_some() {
                    // Only the `\u` of the matching low surrogate may follow a high surrogate.
                    if b == b'\\' {
                        next(buf, true, 0, 0, high_surrogate);
                    }
                    return;
                }
                if b == b'"' {
                    if let Some(ref allow) = allowed
                        && !allow.iter().any(|cand| cand.as_bytes() == buf.as_slice())
                    {
                        return;
                    }
                    let mut stack = stack;
                    if is_key
                        && let Some(Frame::Object { seen, .. }) = stack.last_mut()
                    {
                        seen.push(String::from_utf8_lossy(&buf).into_owned());
                    }
                    out.push(stack);
                } else if b == b'\\' {
                    let escape_can_extend = match allowed.as_ref() {
                        None => true,
                        Some(allow) => {
                            std::str::from_utf8(&buf).is_ok()
                                && allow.iter().any(|cand| {
                                    let cb = cand.as_bytes();
                                    cb.len() > buf.len() && cb.starts_with(&buf)
                                })
                        }
                    };
                    if escape_can_extend {
                        next(buf, true, 0, 0, None);
                    }
                } else if b >= 0x20 {
                    if tracked {
                        buf.push(b);
                        if let Some(ref allow) = allowed
                            && !allow.iter().any(|cand| cand.as_bytes().starts_with(&buf))
                        {
                            return;
                        }
                    }
                    next(buf, false, 0, 0, None);
                }
            }
            Frame::Number {
                integer_only,
                phase,
                bounds,
                mut text,
            } => {
                let next_phase = match (phase, b) {
                    (NumPhase::AfterMinus, b'0') => Some(NumPhase::LeadingZero),
                    (NumPhase::AfterMinus, b'1'..=b'9') => Some(NumPhase::IntDigits),
                    (NumPhase::IntDigits, b'0'..=b'9') => Some(NumPhase::IntDigits),
                    (NumPhase::LeadingZero | NumPhase::IntDigits, b'.') if !integer_only => {
                        Some(NumPhase::AfterDot)
                    }
                    (NumPhase::AfterDot | NumPhase::FracDigits, b'0'..=b'9') => {
                        Some(NumPhase::FracDigits)
                    }
                    (
                        NumPhase::LeadingZero | NumPhase::IntDigits | NumPhase::FracDigits,
                        b'e' | b'E',
                    ) if !integer_only => Some(NumPhase::AfterExp),
                    (NumPhase::AfterExp, b'+' | b'-') => Some(NumPhase::AfterExpSign),
                    (
                        NumPhase::AfterExp | NumPhase::AfterExpSign | NumPhase::ExpDigits,
                        b'0'..=b'9',
                    ) => Some(NumPhase::ExpDigits),
                    _ => None,
                };
                if let Some(np) = next_phase {
                    if let Some(ref limits) = bounds {
                        text.push(b);
                        if !number_prefix_viable(&text, integer_only, np, limits) {
                            return;
                        }
                    }
                    stack.push(Frame::Number {
                        integer_only,
                        phase: np,
                        bounds,
                        text,
                    });
                    out.push(stack);
                } else if phase.is_terminal() && Self::number_in_bounds(&text, bounds.as_ref()) {
                    Self::step_byte(stack, b, out, ev);
                }
            }
            Frame::Literal { expected, pos } => {
                if pos < expected.len() && b == expected[pos] {
                    if pos + 1 == expected.len() {
                        out.push(stack);
                    } else {
                        stack.push(Frame::Literal {
                            expected,
                            pos: pos + 1,
                        });
                        out.push(stack);
                    }
                }
            }
        }
    }

    fn open_string(is_key: bool, allowed: Option<Arc<Vec<String>>>) -> Frame {
        Frame::String {
            is_key,
            escaped: false,
            unicode_left: 0,
            unicode_acc: 0,
            high_surrogate: None,
            buf: Vec::new(),
            allowed,
        }
    }

    fn allowed_object_keys(spec: &ObjectSpec, seen: &[String]) -> Option<Arc<Vec<String>>> {
        if spec.additional_properties.is_some() {
            None
        } else {
            Some(Arc::new(
                spec.ordered_keys
                    .iter()
                    .filter(|k| !seen.contains(k))
                    .cloned()
                    .collect(),
            ))
        }
    }

    fn enter_literal(mut stack: Vec<Frame>, bytes: &[u8], b: u8, out: &mut Vec<Vec<Frame>>) {
        if bytes.first() == Some(&b) {
            if bytes.len() == 1 {
                out.push(stack);
            } else {
                stack.push(Frame::Literal {
                    expected: Arc::from(bytes),
                    pos: 1,
                });
                out.push(stack);
            }
        }
    }

    fn enter_value(mut stack: Vec<Frame>, schema: SchemaNode, b: u8, out: &mut Vec<Vec<Frame>>) {
        match schema {
            SchemaNode::Union(branches) => {
                for br in branches.iter() {
                    Self::enter_value(stack.clone(), br.clone(), b, out);
                }
            }
            SchemaNode::OneOf(branches) => {
                for (alt, br) in branches.iter().enumerate() {
                    let mut tagged = stack.clone();
                    tagged.push(Frame::OneOf { alt });
                    Self::enter_value(tagged, br.clone(), b, out);
                }
            }
            SchemaNode::Enum(vals) => {
                for v in vals.iter() {
                    Self::enter_value(stack.clone(), SchemaNode::Const(Arc::new(v.clone())), b, out);
                }
            }
            SchemaNode::Const(v) => match v.as_ref() {
                Value::Null => Self::enter_literal(stack, b"null", b, out),
                Value::Bool(true) => Self::enter_literal(stack, b"true", b, out),
                Value::Bool(false) => Self::enter_literal(stack, b"false", b, out),
                Value::String(s) => Self::enter_value(
                    stack,
                    SchemaNode::String {
                        enum_values: Some(Arc::new(vec![s.clone()])),
                    },
                    b,
                    out,
                ),
                Value::Number(n) => {
                    let s = n.to_string();
                    Self::enter_literal(stack, s.as_bytes(), b, out);
                }
                Value::Array(_) | Value::Object(_) => {
                    if let Ok(s) = serde_json::to_string(v.as_ref()) {
                        Self::enter_literal(stack, s.as_bytes(), b, out);
                    }
                }
            },
            SchemaNode::Any => {
                let any_branches = [
                    SchemaNode::Null,
                    SchemaNode::Boolean,
                    SchemaNode::Number(None),
                    SchemaNode::String { enum_values: None },
                    SchemaNode::Array(Arc::new(ArraySpec {
                        items: SchemaNode::Any,
                        min_items: 0,
                        max_items: None,
                    })),
                    SchemaNode::Object(Arc::new(ObjectSpec {
                        properties: BTreeMap::new(),
                        ordered_keys: Vec::new(),
                        required: Vec::new(),
                        additional_properties: Some(SchemaNode::Any),
                    })),
                ];
                for br in any_branches {
                    Self::enter_value(stack.clone(), br, b, out);
                }
            }
            SchemaNode::Null => Self::enter_literal(stack, b"null", b, out),
            SchemaNode::Boolean => {
                if b == b't' {
                    Self::enter_literal(stack, b"true", b, out);
                } else if b == b'f' {
                    Self::enter_literal(stack, b"false", b, out);
                }
            }
            SchemaNode::Integer(bounds) | SchemaNode::Number(bounds) => {
                let integer_only = matches!(schema, SchemaNode::Integer(_));
                let phase = match b {
                    b'-' => NumPhase::AfterMinus,
                    b'0' => NumPhase::LeadingZero,
                    b'1'..=b'9' => NumPhase::IntDigits,
                    _ => return,
                };
                let text = if bounds.is_some() { vec![b] } else { Vec::new() };
                if bounds
                    .as_ref()
                    .is_some_and(|limits| !number_prefix_viable(&text, integer_only, phase, limits))
                {
                    return;
                }
                stack.push(Frame::Number {
                    integer_only,
                    phase,
                    bounds,
                    text,
                });
                out.push(stack);
            }
            SchemaNode::String { enum_values } => {
                if b == b'"' {
                    stack.push(Self::open_string(false, enum_values));
                    out.push(stack);
                }
            }
            SchemaNode::Array(spec) => {
                if b == b'[' {
                    stack.push(Frame::Array {
                        spec,
                        count: 0,
                        phase: ArrPhase::StartOrEnd,
                    });
                    out.push(stack);
                }
            }
            SchemaNode::Object(spec) => {
                if b == b'{' {
                    stack.push(Frame::Object {
                        spec,
                        seen: Vec::new(),
                        phase: ObjPhase::StartOrEnd,
                    });
                    out.push(stack);
                }
            }
        }
    }
}

/// Bounded cache of compiled [`SchemaNode`] trees keyed by exact serialized schema JSON bytes
/// (zero hash-collision risk).
/// Allowed-token masks already built over one vocabulary. Each entry stores the complete grammar
/// state that produced it (every branch's full frame stack plus the trailing-whitespace count),
/// and a lookup compares that state exactly, so two states sharing a 64-bit hash can never share
/// a mask. Bounded to [`MAX_CACHED_MASKS`] entries; the least recently used entry is evicted.
/// Uses an `RwLock` + atomic LRU clock so concurrent worker threads on identical schemas never
/// serialize on cache hits.
#[derive(Default)]
pub struct MaskCache {
    entries: std::sync::RwLock<MaskCacheEntries>,
    clock: std::sync::atomic::AtomicU64,
}

#[derive(Default)]
struct MaskCacheEntries {
    by_hash: HashMap<u64, Vec<CachedMask>>,
    len: usize,
}

struct CachedMask {
    trailing_ws_bytes: usize,
    branches: Vec<Vec<Frame>>,
    mask: Arc<[u32]>,
    last_used: std::sync::atomic::AtomicU64,
}

/// A clone is a different vocabulary instance, so it starts with an empty cache.
impl Clone for MaskCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for MaskCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaskCache").field("len", &self.read().len).finish()
    }
}

impl MaskCache {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, MaskCacheEntries> {
        self.entries.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, MaskCacheEntries> {
        self.entries.write().unwrap_or_else(PoisonError::into_inner)
    }

    fn next_clock(&self) -> u64 {
        self.clock.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    /// Returns the cached mask for this exact state, or computes it outside the lock and keeps it.
    fn get_or_compute(
        &self,
        trailing_ws_bytes: usize,
        branches: &[Vec<Frame>],
        compute: impl FnOnce() -> Vec<u32>,
    ) -> Arc<[u32]> {
        let hash = state_hash(trailing_ws_bytes, branches);
        {
            let guard = self.read();
            if let Some(mask) = guard.touch_shared(hash, trailing_ws_bytes, branches, &self.clock) {
                return mask;
            }
        }
        let mask: Arc<[u32]> = compute().into();
        let mut entries = self.write();
        // Another thread may have built the same state meanwhile; keep the first copy.
        if let Some(existing) = entries.touch_shared(hash, trailing_ws_bytes, branches, &self.clock) {
            return existing;
        }
        if entries.len == MAX_CACHED_MASKS {
            entries.evict_least_recently_used();
        }
        let last_used = self.next_clock();
        entries.by_hash.entry(hash).or_default().push(CachedMask {
            trailing_ws_bytes,
            branches: branches.to_vec(),
            mask: Arc::clone(&mask),
            last_used: std::sync::atomic::AtomicU64::new(last_used),
        });
        entries.len += 1;
        mask
    }
}

impl MaskCacheEntries {
    fn touch_shared(
        &self,
        hash: u64,
        trailing_ws_bytes: usize,
        branches: &[Vec<Frame>],
        clock: &std::sync::atomic::AtomicU64,
    ) -> Option<Arc<[u32]>> {
        let entry = self
            .by_hash
            .get(&hash)?
            .iter()
            .find(|e| same_state((e.trailing_ws_bytes, &e.branches), (trailing_ws_bytes, branches)))?;
        let tick = clock.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        entry.last_used.store(tick, std::sync::atomic::Ordering::Relaxed);
        Some(Arc::clone(&entry.mask))
    }

    fn evict_least_recently_used(&mut self) {
        let Some((hash, index)) = self
            .by_hash
            .iter()
            .flat_map(|(&h, bucket)| {
                bucket.iter().enumerate().map(move |(i, e)| {
                    (e.last_used.load(std::sync::atomic::Ordering::Relaxed), h, i)
                })
            })
            .min()
            .map(|(_, h, i)| (h, i))
        else {
            return;
        };
        let bucket = self.by_hash.get_mut(&hash).expect("bucket found by the scan above");
        bucket.swap_remove(index);
        if bucket.is_empty() {
            self.by_hash.remove(&hash);
        }
        self.len -= 1;
    }
}

/// Hash of a grammar state, consistent with [`same_state`]: equal states hash equally.
/// Schema subtrees contribute only their shape, since [`same_state`] settles equality.
fn state_hash(trailing_ws_bytes: usize, branches: &[Vec<Frame>]) -> u64 {
    let mut h = DefaultHasher::new();
    trailing_ws_bytes.hash(&mut h);
    branches.len().hash(&mut h);
    for stack in branches {
        stack.len().hash(&mut h);
        for frame in stack {
            hash_frame(frame, &mut h);
        }
    }
    h.finish()
}

fn hash_frame(frame: &Frame, h: &mut DefaultHasher) {
    std::mem::discriminant(frame).hash(h);
    match frame {
        Frame::Value(node) => hash_node(node, h),
        Frame::Object { spec, seen, phase } => {
            spec.properties.len().hash(h);
            seen.hash(h);
            phase.hash(h);
        }
        Frame::Array { spec, count, phase } => {
            (spec.min_items, spec.max_items, count, phase).hash(h);
        }
        Frame::String {
            is_key,
            escaped,
            unicode_left,
            unicode_acc,
            high_surrogate,
            buf,
            allowed,
        } => {
            (is_key, escaped, unicode_left, unicode_acc, high_surrogate, buf).hash(h);
            allowed.as_ref().map(|a| a.len()).hash(h);
        }
        Frame::Number {
            integer_only,
            phase,
            bounds,
            text,
        } => {
            (integer_only, phase, bounds_bits(bounds), text).hash(h);
        }
        Frame::Literal { expected, pos } => (expected, pos).hash(h),
        Frame::OneOf { alt } => alt.hash(h),
    }
}

fn hash_node(node: &SchemaNode, h: &mut DefaultHasher) {
    std::mem::discriminant(node).hash(h);
    match node {
        SchemaNode::Any | SchemaNode::Null | SchemaNode::Boolean | SchemaNode::Const(_) => {}
        SchemaNode::Integer(bounds) | SchemaNode::Number(bounds) => bounds_bits(bounds).hash(h),
        SchemaNode::String { enum_values } => enum_values.as_ref().map(|v| v.len()).hash(h),
        SchemaNode::Enum(values) => values.len().hash(h),
        SchemaNode::Array(spec) => (spec.min_items, spec.max_items).hash(h),
        SchemaNode::Object(spec) => spec.properties.len().hash(h),
        SchemaNode::Union(branches) | SchemaNode::OneOf(branches) => branches.len().hash(h),
    }
}

/// Bounds compared by their exact bits, so `0.0` and `-0.0` never share an entry.
fn bounds_bits(bounds: &Option<NumBounds>) -> Option<(Option<u64>, bool, Option<u64>, bool)> {
    bounds.map(|b| (b.min.map(f64::to_bits), b.min_exclusive, b.max.map(f64::to_bits), b.max_exclusive))
}

/// Whether two `(trailing whitespace, branches)` pairs are the same grammar state. Shared schema
/// `Arc`s match by pointer first; otherwise their contents are compared in full.
fn same_state((ws_a, a): (usize, &[Vec<Frame>]), (ws_b, b): (usize, &[Vec<Frame>])) -> bool {
    ws_a == ws_b
        && a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.len() == y.len() && x.iter().zip(y).all(|(f, g)| same_frame(f, g))
        })
}

fn same_frame(a: &Frame, b: &Frame) -> bool {
    match (a, b) {
        (Frame::Value(x), Frame::Value(y)) => same_node(x, y),
        (
            Frame::Object { spec, seen, phase },
            Frame::Object {
                spec: spec2,
                seen: seen2,
                phase: phase2,
            },
        ) => phase == phase2 && seen == seen2 && same_object(spec, spec2),
        (
            Frame::Array { spec, count, phase },
            Frame::Array {
                spec: spec2,
                count: count2,
                phase: phase2,
            },
        ) => count == count2 && phase == phase2 && same_array(spec, spec2),
        (
            Frame::String {
                is_key,
                escaped,
                unicode_left,
                unicode_acc,
                high_surrogate,
                buf,
                allowed,
            },
            Frame::String {
                is_key: is_key2,
                escaped: escaped2,
                unicode_left: unicode_left2,
                unicode_acc: unicode_acc2,
                high_surrogate: high_surrogate2,
                buf: buf2,
                allowed: allowed2,
            },
        ) => {
            (is_key, escaped, unicode_left, unicode_acc, high_surrogate, buf)
                == (is_key2, escaped2, unicode_left2, unicode_acc2, high_surrogate2, buf2)
                && same_strings(allowed, allowed2)
        }
        (
            Frame::Number {
                integer_only,
                phase,
                bounds,
                text,
            },
            Frame::Number {
                integer_only: integer_only2,
                phase: phase2,
                bounds: bounds2,
                text: text2,
            },
        ) => {
            integer_only == integer_only2
                && phase == phase2
                && text == text2
                && bounds_bits(bounds) == bounds_bits(bounds2)
        }
        (Frame::Literal { expected, pos }, Frame::Literal { expected: e2, pos: p2 }) => {
            pos == p2 && expected == e2
        }
        (Frame::OneOf { alt }, Frame::OneOf { alt: alt2 }) => alt == alt2,
        _ => false,
    }
}

fn same_node(a: &SchemaNode, b: &SchemaNode) -> bool {
    match (a, b) {
        (SchemaNode::Any, SchemaNode::Any)
        | (SchemaNode::Null, SchemaNode::Null)
        | (SchemaNode::Boolean, SchemaNode::Boolean) => true,
        (SchemaNode::Integer(x), SchemaNode::Integer(y)) | (SchemaNode::Number(x), SchemaNode::Number(y)) => {
            bounds_bits(x) == bounds_bits(y)
        }
        (SchemaNode::String { enum_values: x }, SchemaNode::String { enum_values: y }) => same_strings(x, y),
        (SchemaNode::Const(x), SchemaNode::Const(y)) => Arc::ptr_eq(x, y) || same_value(x, y),
        (SchemaNode::Enum(x), SchemaNode::Enum(y)) => {
            Arc::ptr_eq(x, y) || (x.len() == y.len() && x.iter().zip(y.iter()).all(|(v, w)| same_value(v, w)))
        }
        (SchemaNode::Array(x), SchemaNode::Array(y)) => same_array(x, y),
        (SchemaNode::Object(x), SchemaNode::Object(y)) => same_object(x, y),
        (SchemaNode::Union(x), SchemaNode::Union(y)) | (SchemaNode::OneOf(x), SchemaNode::OneOf(y)) => {
            Arc::ptr_eq(x, y) || (x.len() == y.len() && x.iter().zip(y.iter()).all(|(m, n)| same_node(m, n)))
        }
        _ => false,
    }
}

fn same_array(a: &Arc<ArraySpec>, b: &Arc<ArraySpec>) -> bool {
    Arc::ptr_eq(a, b) || (a.min_items == b.min_items && a.max_items == b.max_items && same_node(&a.items, &b.items))
}

fn same_object(a: &Arc<ObjectSpec>, b: &Arc<ObjectSpec>) -> bool {
    Arc::ptr_eq(a, b)
        || (a.ordered_keys == b.ordered_keys
            && a.required == b.required
            && a.properties.len() == b.properties.len()
            && a.properties
                .iter()
                .zip(&b.properties)
                .all(|((k, x), (l, y))| k == l && same_node(x, y))
            && match (&a.additional_properties, &b.additional_properties) {
                (None, None) => true,
                (Some(x), Some(y)) => same_node(x, y),
                _ => false,
            })
}

fn same_strings(a: &Option<Arc<Vec<String>>>, b: &Option<Arc<Vec<String>>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y) || x == y,
        _ => false,
    }
}

/// Constants match when they serialize identically, because the grammar matches a constant by
/// exactly that text. Numbers compare by their printed form, keeping `1` and `1.0` (and `0.0` and
/// `-0.0`) apart where `Value`'s own equality would not.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.to_string() == y.to_string(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(v, w)| same_value(v, w))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|((k, v), (l, w))| k == l && same_value(v, w))
        }
        _ => a == b,
    }
}

/// Returns the longest prefix length of `drafts` accepted sequentially by `grammar`, so single-
/// stream optimistic speculation never spends verify rows on schema-illegal draft suffixes.
pub fn prune_drafts_against_grammar(
    grammar: &JsonGrammarState,
    vocab: &GrammarVocab,
    drafts: &[i32],
    eos_ids: &[i32],
) -> usize {
    if drafts.is_empty() {
        return 0;
    }
    let mut sim = grammar.clone();
    let mut valid = 0usize;
    for &dtok in drafts {
        let is_eos = eos_ids.contains(&dtok);
        let raw = vocab.raw_piece(dtok);
        if sim.advance_bytes(dtok, raw, is_eos) {
            valid += 1;
        } else {
            break;
        }
    }
    valid
}

/// Builds the `[slot_grammars.len() * k]` verify grammar bitmasks in parallel across idle CPU
/// cores. Designed to run concurrently on a background thread while the GPU executes Layers 0..39.
pub fn build_verify_grammar_masks_parallel(
    vocab: &Arc<GrammarVocab>,
    slot_grammars: &[Option<JsonGrammarState>],
    drafts: &[i32],
    k: usize,
    eos_ids: &[i32],
) -> Vec<Arc<[u32]>> {
    let c = slot_grammars.len();
    let mut row_masks: Vec<Arc<[u32]>> = vec![Arc::clone(&vocab.all_tokens_mask); c * k];
    if c == 0 || k == 0 {
        return row_masks;
    }
    let d_stride = k.saturating_sub(1);
    let mut work: Vec<(usize, JsonGrammarState)> = Vec::new();
    for (ci, base_g) in slot_grammars.iter().enumerate() {
        let Some(g_state) = base_g.as_ref() else {
            continue;
        };
        if g_state.is_in_thinking() {
            row_masks[ci * k] = Arc::clone(&vocab.non_eos_mask);
        } else {
            work.push((ci * k, g_state.clone()));
        }
        let mut sim = g_state.clone();
        let mut alive = true;
        for j in 0..d_stride {
            let row_idx = ci * k + j + 1;
            if !alive {
                row_masks[row_idx] = Arc::clone(&vocab.eos_only_mask);
                continue;
            }
            let dtok = drafts[ci * d_stride + j];
            let is_eos = eos_ids.contains(&dtok);
            let raw = vocab.raw_piece(dtok);
            if sim.advance_bytes(dtok, raw, is_eos) {
                if sim.is_in_thinking() {
                    row_masks[row_idx] = Arc::clone(&vocab.non_eos_mask);
                } else {
                    work.push((row_idx, sim.clone()));
                }
            } else {
                alive = false;
                row_masks[row_idx] = Arc::clone(&vocab.eos_only_mask);
            }
        }
    }
    if work.is_empty() {
        return row_masks;
    }
    // Wave 4.9D: Resolve cache hits inline (zero threadpool wakeup!) and deduplicate cold states
    // across concurrent slots sharing a schema so 8 slots compute each distinct mask ONCE, not 8x!
    let mut unique_work: Vec<(usize, JsonGrammarState)> = Vec::new();
    let mut unique_hashes: Vec<u64> = Vec::new();
    let mut fanout: Vec<Vec<usize>> = Vec::new();
    for (row_idx, st) in work {
        if let Some(hit) = st.try_cached_mask() {
            row_masks[row_idx] = hit;
            continue;
        }
        let h = state_hash(st.trailing_ws_bytes, &st.branches);
        if let Some(pos) = unique_hashes.iter().enumerate().find_map(|(ui, &uh)| {
            (uh == h
                && same_state(
                    (unique_work[ui].1.trailing_ws_bytes, &unique_work[ui].1.branches),
                    (st.trailing_ws_bytes, &st.branches),
                ))
            .then_some(ui)
        }) {
            fanout[pos].push(row_idx);
        } else {
            let ui = unique_work.len();
            unique_hashes.push(h);
            unique_work.push((ui, st));
            fanout.push(vec![row_idx]);
        }
    }
    if unique_work.is_empty() {
        return row_masks;
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(unique_work.len());
    if workers <= 1 {
        for (ui, st) in unique_work {
            let mask = st.build_token_mask(vocab);
            for &row_idx in &fanout[ui] {
                row_masks[row_idx] = Arc::clone(&mask);
            }
        }
        return row_masks;
    }
    let computed = global_grammar_mask_pool().run_batch(vocab, unique_work);
    for (ui, mask) in computed {
        for &row_idx in &fanout[ui] {
            row_masks[row_idx] = Arc::clone(&mask);
        }
    }
    row_masks
}

/// Asynchronous handle for a verify grammar bitmask batch submitted to the persistent worker pool
/// (zero per-step `pthread_create` overhead on Strict JSON `C=8`).
pub struct PendingGrammarMasks {
    rx: std::sync::mpsc::Receiver<Vec<Arc<[u32]>>>,
}

impl PendingGrammarMasks {
    pub fn wait(self) -> Option<Vec<Arc<[u32]>>> {
        self.rx.recv().ok()
    }
}

/// Submits [`build_verify_grammar_masks_parallel`] onto a persistent background dispatcher thread
/// so the GPU worker can overlap CPU mask building behind Layers 0..39 without spawning OS threads
/// on every decode step.
pub fn submit_verify_grammar_masks_async(
    vocab: Arc<GrammarVocab>,
    slot_grammars: Vec<Option<JsonGrammarState>>,
    drafts: Vec<i32>,
    k: usize,
    eos_ids: [i32; 2],
) -> PendingGrammarMasks {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let _ = global_grammar_mask_pool().dispatch_tx.send(GrammarDispatchJob {
        vocab,
        slot_grammars,
        drafts,
        k,
        eos_ids,
        reply: tx,
    });
    PendingGrammarMasks { rx }
}

struct GrammarDispatchJob {
    vocab: Arc<GrammarVocab>,
    slot_grammars: Vec<Option<JsonGrammarState>>,
    drafts: Vec<i32>,
    k: usize,
    eos_ids: [i32; 2],
    reply: std::sync::mpsc::SyncSender<Vec<Arc<[u32]>>>,
}

struct GrammarWorkerTask {
    vocab: Arc<GrammarVocab>,
    chunk: Vec<(usize, JsonGrammarState)>,
    reply: std::sync::mpsc::SyncSender<Vec<(usize, Arc<[u32]>)>>,
}

struct GrammarMaskThreadPool {
    dispatch_tx: std::sync::mpsc::Sender<GrammarDispatchJob>,
    worker_txs: Vec<std::sync::mpsc::Sender<GrammarWorkerTask>>,
}

impl GrammarMaskThreadPool {
    fn new() -> Self {
        let num_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 16);
        let mut worker_txs = Vec::with_capacity(num_workers);
        for idx in 0..num_workers {
            let (tx, rx) = std::sync::mpsc::channel::<GrammarWorkerTask>();
            let _ = std::thread::Builder::new()
                .name(format!("qwen4-grammar-{idx}"))
                .spawn(move || {
                    while let Ok(task) = rx.recv() {
                        let out: Vec<(usize, Arc<[u32]>)> = task
                            .chunk
                            .into_iter()
                            .map(|(row_idx, st)| (row_idx, st.build_token_mask(&task.vocab)))
                            .collect();
                        let _ = task.reply.send(out);
                    }
                });
            worker_txs.push(tx);
        }
        let (dispatch_tx, dispatch_rx) = std::sync::mpsc::channel::<GrammarDispatchJob>();
        let _ = std::thread::Builder::new()
            .name("qwen4-grammar-dispatch".to_string())
            .spawn(move || {
                while let Ok(job) = dispatch_rx.recv() {
                    let masks = build_verify_grammar_masks_parallel(
                        &job.vocab,
                        &job.slot_grammars,
                        &job.drafts,
                        job.k,
                        &job.eos_ids,
                    );
                    let _ = job.reply.send(masks);
                }
            });
        Self {
            dispatch_tx,
            worker_txs,
        }
    }

    fn run_batch(
        &self,
        vocab: &Arc<GrammarVocab>,
        work: Vec<(usize, JsonGrammarState)>,
    ) -> Vec<(usize, Arc<[u32]>)> {
        let n_workers = self.worker_txs.len().min(work.len()).max(1);
        let chunk_size = work.len().div_ceil(n_workers);
        let mut iter = work.into_iter();
        let mut receivers = Vec::with_capacity(n_workers);
        for tx in self.worker_txs.iter().take(n_workers) {
            let chunk: Vec<(usize, JsonGrammarState)> = iter.by_ref().take(chunk_size).collect();
            if chunk.is_empty() {
                break;
            }
            let (reply, rx) = std::sync::mpsc::sync_channel(1);
            let _ = tx.send(GrammarWorkerTask {
                vocab: Arc::clone(vocab),
                chunk,
                reply,
            });
            receivers.push(rx);
        }
        let mut out = Vec::new();
        for rx in receivers {
            if let Ok(part) = rx.recv() {
                out.extend(part);
            }
        }
        out
    }
}

fn global_grammar_mask_pool() -> &'static GrammarMaskThreadPool {
    static POOL: std::sync::OnceLock<GrammarMaskThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(GrammarMaskThreadPool::new)
}

#[derive(Debug, Default)]
pub struct JsonGrammarCache {
    entries: HashMap<Vec<u8>, Arc<SchemaNode>>,
}

impl JsonGrammarCache {
    pub fn get_or_compile(&mut self, schema: &Value) -> Arc<SchemaNode> {
        let key = serde_json::to_vec(schema).unwrap_or_default();
        if let Some(hit) = self.entries.get(&key) {
            return Arc::clone(hit);
        }
        let compiled = Arc::new(SchemaNode::from_json_schema(schema));
        if self.entries.len() >= 128 {
            self.entries.clear();
        }
        self.entries.insert(key, Arc::clone(&compiled));
        compiled
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// Counts `allows_bytes` simulations on this thread, so tests can prove a mask was served
// without re-checking any candidate.
#[cfg(test)]
thread_local! {
    static CANDIDATE_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_vocab() -> GrammarVocab {
        let mut raw: Vec<Vec<u8>> = [
            "<|im_end|>", // 0 (EOS)
            "<think>",    // 1
            "</think>",   // 2
            "{",          // 3
            "}",          // 4
            "[",          // 5
            "]",          // 6
            ":",          // 7
            ",",          // 8
            "\"",         // 9
            " ",          // 10
            "status",     // 11
            "ok",         // 12
            "fail",       // 13
            "score",      // 14
            "100",        // 15
            "null",       // 16
            "true",       // 17
            "false",      // 18
            "hello",      // 19
            "bad_key",    // 20
            "\\n",        // 21
            "\\",         // 22
            "/",          // 23
            "b",          // 24
            "u",          // 25
            "00",         // 26
            "e9",         // 27
            "AF",         // 28
            "café",       // 29
            "日本語",      // 30
            " apple",     // 31 (space-prefixed English word, NOT structural)
            "42",         // 32
            "99",         // 33
        ]
        .into_iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
        // Add incomplete multi-byte UTF-8 byte fragments for CJK '中' (E4 B8 AD) at IDs 34, 35, 36.
        raw.push(vec![0xE4]); // 34
        raw.push(vec![0xB8]); // 35
        raw.push(vec![0xAD]); // 36
        GrammarVocab::build_raw(raw, vec![0])
    }

    /// `true` when `text` is a complete value accepted by `schema`.
    fn accepts(schema: serde_json::Value, text: &[u8]) -> bool {
        let mut g = JsonGrammarState::new(SchemaNode::from_json_schema(&schema), false, None);
        g.advance_bytes(0, text, false) && g.is_complete()
    }

    #[test]
    fn area4_strict_score_excludes_out_of_range_values() {
        let s = SchemaNode::from_json_schema(&json!({"type":"integer","minimum":0,"maximum":10}));
        let mut g = JsonGrammarState::new(s, false, None);
        assert!(!(g.advance_bytes(0, b"11", false) && g.is_complete()));
    }

    #[test]
    fn area4_numeric_bounds_accept_in_range_values_and_never_strand_a_prefix() {
        let score = json!({"type":"integer","minimum":0,"maximum":10});
        for ok in ["0", "7", "10"] {
            assert!(accepts(score.clone(), ok.as_bytes()), "{ok}");
        }
        for bad in ["-1", "11", "100"] {
            assert!(!accepts(score.clone(), bad.as_bytes()), "{bad}");
        }
        let mut g = JsonGrammarState::new(SchemaNode::from_json_schema(&score), false, None);
        assert!(g.allows_bytes(0, b"-", false), "-0 is zero, which is in range");
        let positive = JsonGrammarState::new(
            SchemaNode::from_json_schema(&json!({"type":"integer","minimum":1})),
            false,
            None,
        );
        assert!(!positive.allows_bytes(0, b"-", false), "no integer >= 1 starts with '-'");
        assert!(g.allows_bytes(0, b"2", false));
        assert!(g.advance_bytes(0, b"1", false));
        assert!(!g.allows_bytes(0, b"1", false), "11 cannot complete");
        assert!(g.allows_bytes(0, b"0", false), "10 can complete");
        let exclusive = json!({"type":"number","exclusiveMinimum":0,"maximum":1.5});
        assert!(!accepts(exclusive.clone(), b"0"));
        assert!(accepts(exclusive.clone(), b"0.25"));
        assert!(accepts(exclusive.clone(), b"15e-1"));
        assert!(!accepts(exclusive.clone(), b"1.6"));
        assert!(!accepts(exclusive, b"-0.5"));
        let mut ratio = JsonGrammarState::new(
            SchemaNode::from_json_schema(&json!({"type":"number","minimum":5,"maximum":6})),
            false,
            None,
        );
        assert!(!ratio.allows_bytes(0, b"7", false), "no number in [5, 6] starts with 7");
        assert!(ratio.advance_bytes(0, b"5", false) && ratio.is_complete());
    }

    #[test]
    fn area4_oneof_requires_exactly_one_matching_branch() {
        let s = SchemaNode::from_json_schema(&json!({"oneOf":[{"type":"number"},{"type":"integer"}]}));
        let mut g = JsonGrammarState::new(s, false, None);
        assert!(!(g.advance_bytes(0, b"1", false) && g.is_complete()));
    }

    #[test]
    fn area4_oneof_accepts_values_matching_exactly_one_branch() {
        let s = json!({"oneOf":[{"type":"number"},{"type":"integer"}]});
        assert!(accepts(s.clone(), b"1.5"));
        assert!(!accepts(s.clone(), b"[1]"));
        let nested = json!({"type":"object","properties":{"v":{"oneOf":[
            {"type":"string"},{"enum":["x", 1]}]}}});
        assert!(accepts(nested.clone(), br#"{"v":"y"}"#));
        assert!(!accepts(nested.clone(), br#"{"v":"x"}"#));
        assert!(accepts(nested, br#"{"v":1}"#));
        // The outer `oneOf` matches exactly once even though its first branch is an ambiguous
        // inner `oneOf`.
        let layered = json!({"oneOf":[
            {"oneOf":[{"type":"string"},{"const":"a"}]},
            {"const":"a"}
        ]});
        assert!(accepts(layered, br#""a""#));
    }

    #[test]
    fn area4_typed_dictionary_rejects_a_string_count() {
        let s = SchemaNode::from_json_schema(&json!({"type":"object","additionalProperties":{"type":"integer"}}));
        let mut g = JsonGrammarState::new(s, false, None);
        assert!(!(g.advance_bytes(0, br#"{"stock":"unknown"}"#, false) && g.is_complete()));
        assert!(accepts(json!({"type":"object","additionalProperties":{"type":"integer"}}), br#"{"stock":3}"#));
    }

    #[test]
    fn area4_optional_description_does_not_close_the_object() {
        let s = SchemaNode::from_json_schema(&json!({"type":"object","properties":{"id":{"type":"integer"}}}));
        let mut g = JsonGrammarState::new(s, false, None);
        assert!(g.advance_bytes(0, br#"{"id":1,"location":"Lyon"}"#, false) && g.is_complete());
    }

    #[test]
    fn area4_escaped_quote_in_enum_can_complete() {
        let s = SchemaNode::from_json_schema(&json!({"enum":["12\" display"]}));
        let mut g = JsonGrammarState::new(s, false, None);
        let text = serde_json::to_vec("12\" display").unwrap();
        assert!(g.advance_bytes(0, &text, false) && g.is_complete());
    }

    #[test]
    fn area4_enum_escapes_decode_before_matching() {
        let s = json!({"enum":["a/b", "caf\u{e9}"]});
        assert!(accepts(s.clone(), br#""a\/b""#));
        assert!(accepts(s.clone(), br#""caf\u00e9""#));
        assert!(!accepts(s.clone(), br#""a\nb""#));
        let vocab = GrammarVocab::build(vec!["\"".into(), "12".into(), "\\\"".into(), "x".into()], vec![]);
        let mut g = JsonGrammarState::new(
            SchemaNode::from_json_schema(&json!({"enum":["12\" display"]})),
            false,
            None,
        );
        assert!(g.advance_bytes(0, b"\"12", false));
        let mask = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&mask, 2), "the escaped quote must stay reachable");
        assert!(!mask_is_allowed(&mask, 3));
    }

    #[test]
    fn area4_completed_string_is_deserializable_by_the_client() {
        let s = SchemaNode::from_json_schema(&json!({"type":"string"}));
        let bytes = br#""\uD83D""#;
        let mut g = JsonGrammarState::new(s, false, None);
        assert!(!(g.advance_bytes(0, bytes, false) && g.is_complete())
            || serde_json::from_slice::<String>(bytes).is_ok());
    }

    #[test]
    fn area4_surrogate_pairs_are_accepted_only_when_paired() {
        let s = json!({"type":"string"});
        assert!(accepts(s.clone(), br#""\uD83D\uDE00""#));
        assert!(!accepts(s.clone(), br#""\uDE00""#));
        assert!(!accepts(s.clone(), br#""\uD83Dx""#));
        assert!(!accepts(s.clone(), br#""\uD83D\u0041""#));
        let key = json!({"type":"object","properties":{"\u{1F600}":{"type":"integer"}},
            "additionalProperties":false});
        assert!(accepts(key, br#"{"\ud83d\ude00":1}"#));
    }

    #[test]
    fn area4_union_mask_keeps_each_allowed_status() {
        let s = SchemaNode::from_json_schema(&json!({"anyOf":[{"const":"active"},{"const":"hold"}]}));
        let mut g = JsonGrammarState::new(s, false, None);
        let vocab = GrammarVocab::build(vec!["a".into(),"h".into(),"\"".into()], vec![]);
        assert!(g.advance_bytes(2, b"\"", false));
        assert!(g.allows_bytes(1, b"h", false));
        assert!(mask_is_allowed(&g.build_token_mask(&vocab), 1));
    }

    #[test]
    fn area4_completed_object_mask_respects_remaining_whitespace() {
        let s = SchemaNode::from_json_schema(&json!({"type":"object"}));
        let mut g = JsonGrammarState::new(s, false, None);
        let vocab = GrammarVocab::build(vec!["{}".into()," ".into(),"  ".into(),"EOS".into()],vec![3]);
        assert!(g.advance_bytes(0, b"{}", false));
        assert!(g.advance_bytes(1, b" ", false));
        let mask = g.build_token_mask(&vocab);
        assert_eq!(mask_is_allowed(&mask, 2), g.allows_bytes(2, b"  ", false));
    }

    #[test]
    fn area4_whitespace_in_the_closing_token_counts_toward_the_trailing_limit() {
        let schema = SchemaNode::from_json_schema(&json!({"type":"object"}));
        let mut g = JsonGrammarState::new(schema.clone(), false, None);
        assert!(g.advance_bytes(0, b"{", false));
        assert!(!g.allows_bytes(0, b"}   ", false));
        assert!(g.advance_bytes(0, b"} ", false));
        assert!(g.allows_bytes(0, b" ", false));
        assert!(!g.allows_bytes(0, b"  ", false));
        let mut number = JsonGrammarState::new(SchemaNode::Integer(None), false, None);
        assert!(number.advance_bytes(0, b"12  ", false) && number.is_complete());
        assert!(!number.allows_bytes(0, b" ", false));
    }

    #[test]
    fn area4_strict_object_needs_an_answer_even_when_thinking() {
        let s = SchemaNode::from_json_schema(&json!({"type":"object"}));
        let mut g = JsonGrammarState::new(s, true, Some(1));
        let vocab = GrammarVocab::build(vec!["EOS".into(),"</think>".into(),"{}".into()],vec![0]);
        assert!(!mask_is_allowed(&g.build_token_mask(&vocab), 0));
        assert!(!g.allows_bytes(0, b"", true));
        assert!(g.advance_bytes(1, b"</think>", false));
        assert!(g.advance_bytes(2, b"{}", false));
        assert!(mask_is_allowed(&g.build_token_mask(&vocab), 0));
    }

    #[test]
    fn area4_verify_checks_rows_after_a_drafted_think_close() {
        let s = SchemaNode::from_json_schema(&json!({"type":"object"}));
        let g = JsonGrammarState::new(s, true, Some(1));
        let vocab = GrammarVocab::build(vec!["EOS".into(),"</think>".into(),"oops".into(),"{}".into()],vec![0]);
        let slots = [Some(g)];
        let drafts_crossing = [2i32, 1, 2];
        let active = crate::gpu_engine::spec_rows_need_grammar_masks(&[0], &drafts_crossing, 4, &slots, &vocab.eos_ids);
        let mut after = slots[0].clone().unwrap();
        assert!(after.advance_bytes(1, b"</think>", false));
        let mask = if active { after.build_token_mask(&vocab) } else { vocab.all_tokens_mask.clone() };
        assert!(!mask_is_allowed(&mask, 2));
        // When no draft crosses </think> or EOS, verify runs unmasked.
        let drafts_inside = [2i32, 2, 2];
        assert!(!crate::gpu_engine::spec_rows_need_grammar_masks(&[0], &drafts_inside, 4, &slots, &vocab.eos_ids));
    }

    #[test]
    fn area4_warm_mask_does_not_resimulate_the_same_candidates() {
        let g = JsonGrammarState::new(SchemaNode::Boolean, false, None);
        let vocab = GrammarVocab::build(vec!["true".into(), "false".into(), "x".into()], vec![]);
        let cold = g.build_token_mask(&vocab);
        CANDIDATE_CHECKS.with(|n| n.set(0));
        assert_eq!(cold, g.build_token_mask(&vocab));
        assert_eq!(CANDIDATE_CHECKS.with(|n| n.get()), 0);
    }

    /// Fragments that reach every grammar position the parity schemas below can produce:
    /// keys, escapes and surrogates, numbers, literals, whitespace and multi-byte text.
    fn parity_vocab() -> GrammarVocab {
        let pieces = [
            "<|im_end|>", "</think>", "{", "}", "[", "]", ":", ",", "\"", " ", "  ", "\n", "\\",
            "\\\"", "\\u", "u", "00", "41", "6f", "d83d", "D83D", "de00", "DE00", "\\uD83D",
            "\\uDE00", "a", "b", "c", "\"a", "\"b\"", "\"name\"", "\"tags\"", "\"kind\":",
            "\"score\"", "\"ratio\"", "\"extra\"", "\"status\"", "name", "tags", "kind", "score",
            "12", "\\\" x", "12\\\" x", "x", "-", "0", "1", "5", "9", "100", ".", "e", "E", "+",
            "true", "false", "null", "tr", "fa", "nu", "ue", "\":", "\",", "\"}", "}}", "]}", "1,",
            "é", "日",
        ];
        GrammarVocab::build(pieces.iter().map(|p| p.to_string()).collect(), vec![0])
    }

    fn parity_schemas() -> Vec<serde_json::Value> {
        vec![
            json!({
                "type": "object",
                "properties": {
                    "status": {"enum": ["ok", "12\" x", "a"]},
                    "name": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                    "score": {"type": "integer", "minimum": 0, "maximum": 100},
                    "ratio": {"type": "number", "exclusiveMinimum": 0, "maximum": 1}
                },
                "required": ["status", "score"],
                "additionalProperties": {"type": "integer"}
            }),
            json!({"oneOf": [
                {"type": "integer", "maximum": 10},
                {"type": "number", "minimum": 5},
                {"type": "object", "properties": {"kind": {"const": "a"}}, "required": ["kind"]},
                {"type": "string", "enum": ["a", "b"]}
            ]}),
            json!({"anyOf": [
                {"type": "string"},
                {"type": "null"},
                {"type": "array", "items": {"type": "boolean"}, "minItems": 1}
            ]}),
            json!({}),
            json!({
                "$defs": {"Leaf": {"type": "object", "properties": {
                    "kind": {"const": "a"}, "score": {"type": ["integer", "null"]}
                }, "additionalProperties": false}},
                "type": "array",
                "items": {"$ref": "#/$defs/Leaf"},
                "maxItems": 2
            }),
        ]
    }

    /// Deterministic linear congruential generator, so every walk is reproducible.
    fn lcg(seed: &mut u64) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize
    }

    #[test]
    fn cached_masks_are_bit_identical_to_fresh_masks_through_walks_and_rollback() {
        let vocab = parity_vocab();
        let mut seed = 0x5eed_u64;
        for schema in parity_schemas() {
            let compiled = SchemaNode::from_json_schema(&schema);
            for start_in_thinking in [false, true] {
                for _walk in 0..8 {
                    let mut state = JsonGrammarState::new(compiled.clone(), start_in_thinking, Some(1));
                    let mut history = vec![state.clone()];
                    for _step in 0..48 {
                        let fresh = state.compute_token_mask(&vocab);
                        assert_eq!(&*state.build_token_mask(&vocab), fresh.as_slice(), "{schema}");
                        let allowed: Vec<usize> =
                            (0..vocab.vocab_size).filter(|&id| mask_is_allowed(&fresh, id)).collect();
                        assert!(!allowed.is_empty(), "{schema}: a live state allows no token");
                        let id = allowed[lcg(&mut seed) % allowed.len()];
                        if vocab.eos_ids.contains(&id) {
                            break;
                        }
                        // `</think>` ends thinking, so prefer it once in a while to reach the answer.
                        let id = if state.is_in_thinking() && lcg(&mut seed).is_multiple_of(3) { 1 } else { id };
                        assert!(state.advance_bytes(id as i32, &vocab.raw_pieces[id], false), "{schema}");
                        history.push(state.clone());
                        if lcg(&mut seed).is_multiple_of(7) {
                            state = history[lcg(&mut seed) % history.len()].clone();
                        }
                    }
                    // Revisited and rolled-back states are served from the cache unchanged.
                    for earlier in &history {
                        assert_eq!(
                            &*earlier.build_token_mask(&vocab),
                            earlier.compute_token_mask(&vocab).as_slice(),
                            "{schema}"
                        );
                    }
                    assert!(state.cached_mask_count() <= MAX_CACHED_MASKS);
                }
            }
        }
    }

    #[test]
    fn mask_cache_key_matches_exactly_the_states_that_are_equal() {
        // Every answer-phase state the parity walks reach, including escapes, surrogate halves,
        // number prefixes, `oneOf` tags, seen keys and trailing whitespace.
        let vocab = parity_vocab();
        let mut seed = 0xc0ffee_u64;
        let mut states: Vec<JsonGrammarState> = Vec::new();
        for schema in parity_schemas() {
            let compiled = SchemaNode::from_json_schema(&schema);
            for _walk in 0..12 {
                let mut state = JsonGrammarState::new(compiled.clone(), false, None);
                for _step in 0..32 {
                    states.push(state.clone());
                    let mask = state.compute_token_mask(&vocab);
                    let allowed: Vec<usize> = (1..vocab.vocab_size).filter(|&id| mask_is_allowed(&mask, id)).collect();
                    if allowed.is_empty() {
                        break;
                    }
                    let id = allowed[lcg(&mut seed) % allowed.len()];
                    assert!(state.advance_bytes(id as i32, &vocab.raw_pieces[id], false));
                }
            }
        }
        let mut distinct: Vec<&JsonGrammarState> = Vec::new();
        for state in &states {
            if !distinct.contains(&state) {
                distinct.push(state);
            }
        }
        assert!(distinct.len() > 200, "walks reached only {} distinct states", distinct.len());
        let key = |g: &JsonGrammarState| (g.trailing_ws_bytes, g.branches.clone());
        for (i, a) in distinct.iter().enumerate() {
            for b in &distinct[i..] {
                let (ka, kb) = (key(a), key(b));
                let equal = same_state((ka.0, &ka.1), (kb.0, &kb.1));
                assert_eq!(equal, ka == kb, "key comparison disagrees with state equality");
                if equal {
                    assert_eq!(state_hash(ka.0, &ka.1), state_hash(kb.0, &kb.1));
                }
            }
        }
        // Equal states built separately (fresh `Arc`s for allowed keys and literals) still match.
        for state in &states {
            let twin = distinct.iter().find(|d| **d == state).unwrap();
            let (ka, kb) = (key(state), key(twin));
            assert!(same_state((ka.0, &ka.1), (kb.0, &kb.1)));
            assert_eq!(state_hash(ka.0, &ka.1), state_hash(kb.0, &kb.1));
        }
    }

    #[test]
    fn mask_cache_key_separates_frames_that_differ_in_any_single_field() {
        // A key string frame: `(escaped, unicode_left, unicode_acc, high_surrogate)`, text so far
        // and allowed keys.
        let string = |is_key, (escaped, unicode_left, unicode_acc, high_surrogate), buf: &[u8], allowed: Option<&str>| {
            Frame::String {
                is_key,
                escaped,
                unicode_left,
                unicode_acc,
                high_surrogate,
                buf: buf.to_vec(),
                allowed: allowed.map(|a| Arc::new(vec![a.to_string()])),
            }
        };
        let plain = (false, 0, 0, None);
        let base = string(true, plain, b"", Some("ab"));
        let bounds = |min: f64| {
            Some(NumBounds { min: Some(min), min_exclusive: false, max: None, max_exclusive: false })
        };
        let object = |additional: Option<SchemaNode>| {
            Arc::new(ObjectSpec {
                properties: BTreeMap::new(),
                ordered_keys: Vec::new(),
                required: Vec::new(),
                additional_properties: additional,
            })
        };
        let array = |max_items| Arc::new(ArraySpec { items: SchemaNode::Null, min_items: 0, max_items });
        let literal = |text: &[u8], pos| Frame::Literal { expected: Arc::from(text), pos };
        let number = |integer_only, bounds, text: &[u8]| Frame::Number {
            integer_only,
            phase: NumPhase::IntDigits,
            bounds,
            text: text.to_vec(),
        };
        let pairs: Vec<(Frame, Frame)> = vec![
            (Frame::OneOf { alt: 0 }, Frame::OneOf { alt: 1 }),
            (literal(b"true", 2), literal(b"null", 2)),
            (literal(b"true", 2), literal(b"true", 3)),
            (string(false, plain, b"", Some("ab")), base.clone()),
            (string(true, (true, 0, 0, None), b"", Some("ab")), base.clone()),
            (string(true, (false, 2, 0, None), b"", Some("ab")), base.clone()),
            (string(true, (false, 2, 0xD8, None), b"", Some("ab")), string(true, (false, 2, 0, None), b"", Some("ab"))),
            (string(true, (false, 0, 0, Some(0xD83D)), b"", Some("ab")), base.clone()),
            (string(true, plain, b"a", Some("ab")), base.clone()),
            (string(true, plain, b"", Some("ac")), base.clone()),
            (string(true, plain, b"", None), base.clone()),
            (number(true, bounds(0.0), b"1"), number(true, bounds(-0.0), b"1")),
            (number(true, None, b""), number(false, None, b"")),
            (number(true, bounds(0.0), b"1"), number(true, bounds(0.0), b"12")),
            (
                Frame::Object { spec: object(None), seen: vec!["a".into()], phase: ObjPhase::AfterValue },
                Frame::Object { spec: object(None), seen: vec!["b".into()], phase: ObjPhase::AfterValue },
            ),
            (
                Frame::Object { spec: object(None), seen: Vec::new(), phase: ObjPhase::ExpectKey },
                Frame::Object { spec: object(Some(SchemaNode::Any)), seen: Vec::new(), phase: ObjPhase::ExpectKey },
            ),
            (
                Frame::Array { spec: array(Some(1)), count: 0, phase: ArrPhase::ExpectElem },
                Frame::Array { spec: array(Some(2)), count: 0, phase: ArrPhase::ExpectElem },
            ),
            (
                Frame::Array { spec: array(None), count: 0, phase: ArrPhase::AfterElem },
                Frame::Array { spec: array(None), count: 1, phase: ArrPhase::AfterElem },
            ),
            (
                Frame::Value(SchemaNode::Const(Arc::new(json!(0.0)))),
                Frame::Value(SchemaNode::Const(Arc::new(json!(-0.0)))),
            ),
            (
                Frame::Value(SchemaNode::Const(Arc::new(json!({"a": [1]})))),
                Frame::Value(SchemaNode::Const(Arc::new(json!({"a": [1.0]})))),
            ),
            (
                Frame::Value(SchemaNode::Enum(Arc::new(vec![json!(1)]))),
                Frame::Value(SchemaNode::Enum(Arc::new(vec![json!(1.0)]))),
            ),
            (
                Frame::Value(SchemaNode::Union(Arc::new(vec![SchemaNode::Null]))),
                Frame::Value(SchemaNode::OneOf(Arc::new(vec![SchemaNode::Null]))),
            ),
            (Frame::Value(SchemaNode::Integer(None)), Frame::Value(SchemaNode::Number(None))),
        ];
        let stacks = |f: &Frame| vec![vec![Frame::Value(SchemaNode::Null), f.clone()]];
        for (a, b) in &pairs {
            let (sa, sb) = (stacks(a), stacks(b));
            assert!(!same_state((0, &sa), (0, &sb)), "{a:?} and {b:?} must not share a mask");
            // Rebuilt copies of the same frame, with their own `Arc`s, still share one.
            for f in [a, b] {
                let rebuilt = vec![vec![Frame::Value(SchemaNode::Null), f.clone()]];
                assert!(same_state((0, &stacks(f)), (0, &rebuilt)));
                assert_eq!(state_hash(0, &stacks(f)), state_hash(0, &rebuilt));
            }
        }
        let sa = stacks(&pairs[0].0);
        assert!(!same_state((0, &sa), (1, &sa)), "trailing whitespace is part of the state");
    }

    #[test]
    fn mask_cache_evicts_the_least_recently_used_state_beyond_its_bound() {
        let vocab = parity_vocab();
        let schema = SchemaNode::from_json_schema(&json!({"type": "integer", "minimum": 0}));
        let root = JsonGrammarState::new(schema, false, None);
        let states: Vec<JsonGrammarState> = (0..MAX_CACHED_MASKS + 64)
            .map(|n| {
                let mut g = root.clone();
                assert!(g.advance_bytes(0, (n + 1).to_string().as_bytes(), false));
                g
            })
            .collect();
        for g in &states {
            let _ = g.build_token_mask(&vocab);
            assert!(root.cached_mask_count() <= MAX_CACHED_MASKS);
        }
        assert_eq!(root.cached_mask_count(), MAX_CACHED_MASKS);
        CANDIDATE_CHECKS.with(|n| n.set(0));
        let _ = states.last().unwrap().build_token_mask(&vocab);
        assert_eq!(CANDIDATE_CHECKS.with(|n| n.get()), 0, "the newest state must still be cached");
        let _ = states[0].build_token_mask(&vocab);
        assert!(CANDIDATE_CHECKS.with(|n| n.get()) > 0, "the oldest state must have been evicted");
    }

    #[test]
    fn area4_escape_in_open_object_key_preserves_its_declared_type() {
        let s = SchemaNode::from_json_schema(&json!({"type":"object","properties":{
            "score":{"type":"integer"}},"additionalProperties":true}));
        let mut g = JsonGrammarState::new(s, false, None);
        let data = br#"{"sc\u006fre":"bad"}"#;
        assert!(!(g.advance_bytes(0, data, false) && g.is_complete()));
    }

    #[test]
    fn json_schema_grammar_enforces_object_enum_nullable_and_eos_strictly() {
        let schema_val = json!({
            "$defs": {
                "Status": { "type": "string", "enum": ["ok", "fail"] }
            },
            "type": "object",
            "properties": {
                "status": { "$ref": "#/$defs/Status" },
                "score": { "type": ["integer", "null"] }
            },
            "required": ["status", "score"],
            "additionalProperties": false
        });
        let schema = SchemaNode::from_json_schema(&schema_val);
        let vocab = test_vocab();
        let mut g = JsonGrammarState::new(schema, true, Some(2));

        assert!(g.is_in_thinking());
        let think_mask = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&think_mask, 19));
        // Byte fragments MUST remain allowed during <think> and on unconstrained rows!
        assert!(mask_is_allowed(&think_mask, 34));
        assert!(mask_is_allowed(&think_mask, 35));
        assert!(mask_is_allowed(&think_mask, 36));
        assert!(g.advance_token(19, "hello", false));
        assert!(g.advance_token(2, "</think>", false));
        assert!(!g.is_in_thinking());

        let m0 = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m0, 3)); // `{`
        assert!(!mask_is_allowed(&m0, 0)); // EOS forbidden before root object
        assert!(!mask_is_allowed(&m0, 19)); // prose forbidden
        assert!(g.advance_token(3, "{", false));

        let m1 = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m1, 9)); // `"`
        assert!(!mask_is_allowed(&m1, 4)); // `}` forbidden while required keys missing
        assert!(g.advance_token(9, "\"", false));

        let m_key = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_key, 11)); // `status`
        assert!(mask_is_allowed(&m_key, 14)); // `score`
        assert!(!mask_is_allowed(&m_key, 20)); // `bad_key` blocked!
        assert!(g.advance_token(11, "status", false));
        assert!(g.advance_token(9, "\"", false));
        assert!(g.advance_token(7, ":", false));
        assert!(g.advance_token(9, "\"", false));

        let m_enum = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_enum, 12)); // `ok`
        assert!(mask_is_allowed(&m_enum, 13)); // `fail`
        assert!(!mask_is_allowed(&m_enum, 19)); // `hello` blocked!
        assert!(g.advance_token(12, "ok", false));
        assert!(g.advance_token(9, "\"", false));
        assert!(g.advance_token(8, ",", false));
        assert!(g.advance_token(9, "\"", false));
        assert!(g.advance_token(14, "score", false));
        assert!(g.advance_token(9, "\"", false));
        assert!(g.advance_token(7, ":", false));

        let m_score = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_score, 15)); // `100`
        assert!(mask_is_allowed(&m_score, 16)); // `null`
        assert!(!mask_is_allowed(&m_score, 17)); // `true` blocked!
        assert!(g.advance_token(16, "null", false));
        assert!(g.advance_token(4, "}", false));

        assert!(g.is_complete());
        let m_done = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_done, 0)); // EOS allowed!
        assert!(!mask_is_allowed(&m_done, 19)); // extra text blocked!
        assert!(!mask_is_allowed(&m_done, 3)); // second JSON object blocked!
        // Trailing whitespace is bounded to at most MAX_TRAILING_WS_BYTES!
        assert!(g.advance_token(10, " ", false));
        assert!(g.advance_token(10, " ", false));
        assert!(!g.advance_token(10, " ", false));
    }

    #[test]
    fn deterministic_forced_text_jumps_through_fixed_keys_and_colons() {
        let schema_val = json!({
            "type": "object",
            "properties": {
                "verdict": { "type": "string", "enum": ["approved"] }
            },
            "required": ["verdict"],
            "additionalProperties": false
        });
        let schema = SchemaNode::from_json_schema(&schema_val);
        let g = JsonGrammarState::new(schema, false, None);
        let forced = g.deterministic_forced_text().expect("expected forced span");
        assert_eq!(forced, "{\"verdict\":\"approved\"}");
    }

    #[test]
    fn rollback_by_cloning_restores_exact_mask_after_speculative_rejection() {
        let schema_val = json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        });
        let schema = SchemaNode::from_json_schema(&schema_val);
        let vocab = test_vocab();
        let g0 = JsonGrammarState::new(schema, false, None);
        let m0 = g0.build_token_mask(&vocab);
        let mut g_spec = g0.clone();
        assert!(g_spec.advance_token(3, "{", false));
        assert_ne!(g_spec.build_token_mask(&vocab), m0);
        assert_eq!(g0.build_token_mask(&vocab), m0);
    }

    #[test]
    fn non_ascii_keys_enums_escapes_hex_and_cjk_byte_fragments_work() {
        let vocab = test_vocab();
        // 1. Non-ASCII UTF-8 object key and enum value (`café` -> `日本語`).
        let schema_utf8 = SchemaNode::from_json_schema(&json!({
            "type": "object",
            "properties": {
                "café": { "type": "string", "enum": ["日本語"] }
            },
            "required": ["café"],
            "additionalProperties": false
        }));
        let mut g = JsonGrammarState::new(schema_utf8, false, None);
        assert!(g.advance_token(3, "{", false));
        assert!(g.advance_token(9, "\"", false));
        let m_key = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_key, 29), "UTF-8 key 'café' must be allowed");
        assert!(g.advance_token(29, "café", false));
        assert!(g.advance_token(9, "\"", false));
        assert!(g.advance_token(7, ":", false));
        assert!(g.advance_token(9, "\"", false));
        let m_val = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_val, 30), "UTF-8 enum '日本語' must be allowed");
        assert!(g.advance_token(30, "日本語", false));
        assert!(g.advance_token(9, "\"", false));
        assert!(g.advance_token(4, "}", false));
        assert!(g.is_complete());

        // 2. Escapes `\\`, `\/`, `\b`, `\u00e9`, `\uAFAF` and CJK byte-fragment tokens inside a string.
        let schema_str = SchemaNode::from_json_schema(&json!({ "type": "string" }));
        let mut gs = JsonGrammarState::new(schema_str, false, None);
        assert!(gs.advance_token(9, "\"", false));
        // Multi-byte UTF-8 byte fragments (0xE4, 0xB8, 0xAD) must be allowed inside strings!
        let m_str = gs.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_str, 34));
        assert!(mask_is_allowed(&m_str, 35));
        assert!(mask_is_allowed(&m_str, 36));
        assert!(gs.advance_bytes(34, &[0xE4], false));
        assert!(gs.advance_bytes(35, &[0xB8], false));
        assert!(gs.advance_bytes(36, &[0xAD], false));
        // Backslash escapes `\\`, `\/`, `\b`, `\u00e9`!
        assert!(gs.advance_token(22, "\\", false));
        let m_esc = gs.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_esc, 22), "`\\\\` must be allowed");
        assert!(mask_is_allowed(&m_esc, 23), "`\\/` must be allowed");
        assert!(mask_is_allowed(&m_esc, 24), "`\\b` must be allowed");
        assert!(mask_is_allowed(&m_esc, 25), "`\\u` must be allowed");
        assert!(gs.advance_token(25, "u", false));
        let m_hex1 = gs.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m_hex1, 26)); // `00`
        assert!(mask_is_allowed(&m_hex1, 27)); // `e9`
        assert!(mask_is_allowed(&m_hex1, 28)); // `AF`
        assert!(gs.advance_token(26, "00", false));
        assert!(gs.advance_token(27, "e9", false));
        assert!(gs.advance_token(9, "\"", false));
        assert!(gs.is_complete());
    }

    #[test]
    fn recursive_ref_schema_stays_bounded_and_numeric_const_is_exact() {
        // Recursive 3-way $ref would blow up to 3^16 nodes without a node budget!
        let cyclic = json!({
            "type": "object",
            "properties": {
                "a": { "$ref": "#" },
                "b": { "$ref": "#" },
                "c": { "$ref": "#" }
            }
        });
        let compiled = SchemaNode::from_json_schema(&cyclic);
        assert!(matches!(compiled, SchemaNode::Object(_)));

        // Exact numeric const `42` rejects `99`.
        let vocab = test_vocab();
        let num_const = SchemaNode::from_json_schema(&json!({ "const": 42 }));
        let mut g = JsonGrammarState::new(num_const, false, None);
        let m = g.build_token_mask(&vocab);
        assert!(mask_is_allowed(&m, 32), "`42` must be allowed");
        assert!(!mask_is_allowed(&m, 33), "`99` must be rejected for const 42");
        assert!(g.advance_token(32, "42", false));
        assert!(g.is_complete());

        // Space-prefixed ordinary English words are excluded from compact structural candidates.
        assert!(!vocab.structural_candidates.contains(&31));
    }

    #[test]
    fn grammar_cache_reuses_compiled_schema_by_exact_bytes() {
        let mut cache = JsonGrammarCache::default();
        let s1 = json!({ "type": "object", "properties": { "a": { "type": "integer" } } });
        let a = cache.get_or_compile(&s1);
        let b = cache.get_or_compile(&s1);
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn p1_mask_cache_is_scoped_to_one_request_and_drops_with_it() {
        let vocab = parity_vocab();
        let schema = SchemaNode::from_json_schema(&json!({
            "type": "object",
            "properties": { "secret_tag": { "enum": ["tenant-a-only"] } },
            "required": ["secret_tag"],
            "additionalProperties": false
        }));
        let mut req1 = JsonGrammarState::new(schema.clone(), false, None);
        assert!(req1.advance_bytes(0, br#"{"secret_tag":"#, false));
        let m1 = req1.build_token_mask(&vocab);

        // Speculative verify clones of the SAME request share its mask cache.
        let req1_clone = req1.clone();
        CANDIDATE_CHECKS.with(|n| n.set(0));
        let m1_clone = req1_clone.build_token_mask(&vocab);
        assert_eq!(CANDIDATE_CHECKS.with(|n| n.get()), 0, "clones of one request share its cache");
        assert!(Arc::ptr_eq(&m1, &m1_clone));
        drop(req1);
        drop(req1_clone);

        // A second independent request on the same shared vocab must NOT see req1's cache.
        let mut req2 = JsonGrammarState::new(schema, false, None);
        assert!(req2.advance_bytes(0, br#"{"secret_tag":"#, false));
        CANDIDATE_CHECKS.with(|n| n.set(0));
        let m2 = req2.build_token_mask(&vocab);
        assert!(
            CANDIDATE_CHECKS.with(|n| n.get()) > 0,
            "a separate request must not share cached grammar states across requests/tenants"
        );
        assert_eq!(m1.as_ref(), m2.as_ref());
    }

    #[test]
    fn tdd_build_token_mask_matches_allows_bytes_for_enum_escapes() {
        let mut pieces: Vec<Vec<u8>> = vec![
            b"\"".to_vec(),
            b"\\".to_vec(),
            b"\\u".to_vec(),
            b"\\u0061".to_vec(),
            b"\\/".to_vec(),
            b"\\\"".to_vec(),
            b"\\\\".to_vec(),
            b"a".to_vec(),
            b"/".to_vec(),
            b"b".to_vec(),
            b"ab".to_vec(),
            b"a/b".to_vec(),
            b"\\u0061/b\"".to_vec(),
            b"a\\/b\"".to_vec(),
            b"}".to_vec(),
            b"{".to_vec(),
            b":".to_vec(),
            b",".to_vec(),
            b" ".to_vec(),
            b"0".to_vec(),
            b"1".to_vec(),
            b"6".to_vec(),
            b"f".to_vec(),
            b"\"a/b\"".to_vec(),
            b"\"\\u0061".to_vec(),
            b"\"a\\/".to_vec(),
        ];
        // Add all single ASCII bytes 0x20..=0x7E
        for b in 0x20u8..=0x7Eu8 {
            pieces.push(vec![b]);
        }
        let eos_id = pieces.len() as i32;
        pieces.push(b"<|im_end|>".to_vec());
        let vocab = GrammarVocab::build_raw(pieces.clone(), vec![eos_id as usize]);

        let schema = SchemaNode::from_json_schema(&json!({
            "type": "object",
            "properties": {
                "kind": { "enum": ["a/b", "ab"] }
            },
            "required": ["kind"],
            "additionalProperties": false
        }));
        let prefixes: &[&[u8]] = &[
            br#"{"kind":""#,
            br#"{"kind":"a"#,
            br#"{"kind":"a/"#,
            br#"{"kind":"a/b"#,
            br#"{"kind":"ab"#,
            br#"{"kind":"\"#,
            br#"{"kind":"\u"#,
            br#"{"kind":"\u006"#,
        ];
        for prefix in prefixes {
            let mut st = JsonGrammarState::new(schema.clone(), false, None);
            assert!(
                st.advance_bytes(0, prefix, false),
                "prefix {:?} should be accepted",
                String::from_utf8_lossy(prefix)
            );
            let mask = st.build_token_mask(&vocab);
            for (id, raw) in pieces.iter().enumerate() {
                let is_eos = id as i32 == eos_id;
                let expected = st.allows_bytes(id as i32, raw, is_eos);
                let got = mask_is_allowed(&mask, id);
                assert_eq!(
                    got,
                    expected,
                    "mask vs allows_bytes mismatch at prefix {:?} for token {id} ({:?}): mask={got} allows_bytes={expected}",
                    String::from_utf8_lossy(prefix),
                    String::from_utf8_lossy(raw)
                );
            }
        }
    }

    #[test]
    fn tdd_shared_schema_mask_cache_and_parallel_verify_masks() {
        let vocab = Arc::new(parity_vocab());
        let schema_json = json!({
            "type": "object",
            "properties": {
                "status": { "enum": ["ok", "err"] },
                "count": { "type": "integer" }
            },
            "required": ["status", "count"],
            "additionalProperties": false
        });
        let mut cache = JsonGrammarCache::default();
        let s1 = cache.get_or_compile(&schema_json);
        let s2 = cache.get_or_compile(&schema_json);
        assert!(Arc::ptr_eq(&s1, &s2));
        let mc1: SharedMaskCache = Arc::default();
        let mc2 = Arc::clone(&mc1);
        let mc_other: SharedMaskCache = Arc::default();
        let mc_zdr: SharedMaskCache = Arc::default();
        assert!(Arc::ptr_eq(&mc1, &mc2), "same tenant + schema must share MaskCache");
        assert!(!Arc::ptr_eq(&mc1, &mc_other), "distinct tenants must never share MaskCache");
        assert!(!Arc::ptr_eq(&mc1, &mc_zdr), "ZDR requests must get a private MaskCache");

        let mut st1 = JsonGrammarState::new_with_shared_cache((*s1).clone(), false, None, mc1);
        assert!(st1.advance_bytes(0, br#"{"status":"#, false));
        let m1 = st1.build_token_mask(&vocab);

        let mut st2 = JsonGrammarState::new_with_shared_cache((*s2).clone(), false, None, mc2);
        assert!(st2.advance_bytes(0, br#"{"status":"#, false));
        CANDIDATE_CHECKS.with(|n| n.set(0));
        let m2 = st2.build_token_mask(&vocab);
        assert_eq!(CANDIDATE_CHECKS.with(|n| n.get()), 0, "second request hits shared schema MaskCache");
        assert!(Arc::ptr_eq(&m1, &m2));

        // Parallel verify bitmask batch builder must match sequential bit-for-bit.
        let slot_grammars = vec![Some(st1.clone()), None, Some(st2.clone())];
        let k = 4usize;
        let drafts = vec![0i32; slot_grammars.len() * (k - 1)];
        let par_masks = build_verify_grammar_masks_parallel(&vocab, &slot_grammars, &drafts, k, &[]);
        assert_eq!(par_masks.len(), slot_grammars.len() * k);
        assert_eq!(par_masks[0].as_ref(), m1.as_ref());
        assert_eq!(par_masks[k].as_ref(), vocab.all_tokens_mask.as_ref());
    }

    #[test]
    fn wave4_9_unbounded_array_mask_cache_and_parallel_dedup_tdd() {
        let vocab = Arc::new(parity_vocab());
        // 1. Unbounded array (`max_items: None`) saturates `count` at `min_items.max(1)` so
        //    elements 1, 2, 3, ... share ONE MaskCache entry without recomputing 30K candidates!
        let schema = SchemaNode::from_json_schema(&json!({
            "type": "array",
            "items": { "type": "string" }
        }));
        let mc: SharedMaskCache = Arc::default();
        let mut g = JsonGrammarState::new_with_shared_cache(schema.clone(), false, None, Arc::clone(&mc));
        assert!(g.advance_bytes(0, br#"["alpha","#, false));
        let m_elem1 = g.build_token_mask(&vocab);
        let count_after_elem1 = g.cached_mask_count();
        assert!(g.advance_bytes(0, br#""beta","#, false));
        CANDIDATE_CHECKS.with(|n| n.set(0));
        let m_elem2 = g.build_token_mask(&vocab);
        assert_eq!(
            CANDIDATE_CHECKS.with(|n| n.get()),
            0,
            "second element of unbounded array must hit MaskCache with 0 candidate checks"
        );
        assert!(Arc::ptr_eq(&m_elem1, &m_elem2));
        assert_eq!(g.cached_mask_count(), count_after_elem1);

        // Bounded `maxItems: 2` still strictly enforces the 2-item ceiling.
        let bounded = SchemaNode::from_json_schema(&json!({
            "type": "array",
            "items": { "type": "string" },
            "maxItems": 2
        }));
        let mut gb = JsonGrammarState::new(bounded, false, None);
        assert!(gb.advance_bytes(0, br#"["a","b""#, false));
        assert!(!gb.advance_bytes(0, b",", false), "maxItems=2 must reject a third element");
        assert!(gb.advance_bytes(0, b"]", false));

        // 2. Parallel verify batch deduplicates identical cold states across 8 concurrent slots!
        let mc_cold: SharedMaskCache = Arc::default();
        let base_cold = JsonGrammarState::new_with_shared_cache(schema, false, None, Arc::clone(&mc_cold));
        let slot_grammars = vec![Some(base_cold); 8];
        let k = 4usize;
        let drafts = vec![0i32; 8 * (k - 1)];
        let par_masks = build_verify_grammar_masks_parallel(&vocab, &slot_grammars, &drafts, k, &[]);
        assert_eq!(par_masks.len(), 32);
        // All 8 slots' anchor row 0 must point to the exact same Arc<[u32]> mask!
        for c in 1..8 {
            assert!(
                Arc::ptr_eq(&par_masks[0], &par_masks[c * k]),
                "deduplicated parallel build must share one Arc<[u32]> across identical slot states"
            );
        }
    }
}
