//! Multi-stream hard-constrained JSON Schema grammar engine and fast vocabulary bitmask compiler.
//!
//! Pure-Rust incremental JSON Schema pushdown automaton and pre-indexed vocabulary bitmask builder
//! designed for Perence's concurrent batched decode and speculative verification.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use serde_json::Value;

const MAX_COMPILE_DEPTH: usize = 12;
const MAX_COMPILE_NODES: usize = 2_048;
const MAX_ACTIVE_BRANCHES: usize = 64;
const MAX_TRAILING_WS_BYTES: usize = 2;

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
    pub additional_properties: bool,
}

/// Immutable compiled array schema shared via `Arc`.
#[derive(Debug, Clone, PartialEq)]
pub struct ArraySpec {
    pub items: SchemaNode,
    pub min_items: usize,
    pub max_items: Option<usize>,
}

/// Resolved, normalized JSON Schema node supporting `$ref`/`$defs`, union type arrays,
/// `properties`, `required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf`/`oneOf`,
/// and `allOf`.
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        enum_values: Option<Arc<Vec<String>>>,
    },
    Const(Arc<Value>),
    Enum(Arc<Vec<Value>>),
    Array(Arc<ArraySpec>),
    Object(Arc<ObjectSpec>),
    Union(Arc<Vec<SchemaNode>>),
}

impl SchemaNode {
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
            let mut addl = true;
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
                    addl &= spec.additional_properties;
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
                return Self::Union(Arc::new(compiled));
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
            "integer" => Self::Integer,
            "number" => Self::Number,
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
                let additional_properties = node
                    .get("additionalProperties")
                    .and_then(Value::as_bool)
                    .unwrap_or(properties.is_empty());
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
    /// Precomputed bitmask of tokens containing ONLY JSON whitespace (` `, `\t`, `\r`, `\n`) of
    /// length `<= MAX_TRAILING_WS_BYTES`.
    pub whitespace_mask: Vec<u32>,
    /// Precomputed bitmask of ALL vocabulary tokens `0..vocab_size` (used for unconstrained rows
    /// and rows still in `<think>`, so batching never drops any token from another request!).
    pub all_tokens_mask: Vec<u32>,
    /// Precomputed bitmask allowing only EOS tokens (used once the root JSON value is complete).
    pub eos_only_mask: Vec<u32>,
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
        let mut whitespace_mask = vec![0u32; mask_words];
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
                    mask_set(&mut whitespace_mask, id);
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
            whitespace_mask,
            all_tokens_mask,
            eos_only_mask,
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
        /// UTF-8 raw bytes accumulated inside a key or restricted string (never Latin-1 char cast).
        buf: Vec<u8>,
        allowed: Option<Arc<Vec<String>>>,
    },
    Number {
        integer_only: bool,
        phase: NumPhase,
    },
    Literal {
        expected: Arc<[u8]>,
        pos: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjPhase {
    StartOrEnd,
    ExpectKey,
    ExpectColon,
    AfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    StartOrEnd,
    ExpectElem,
    AfterElem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Per-slot incremental JSON Schema parser and constraint state.
///
/// Supports reasoning blocks (`<think>...</think>`): while `in_thinking` is true, all tokens are
/// permitted until `think_close_id` is observed; from the very next token onward, the automaton
/// strictly enforces the compiled JSON Schema until completion, then permits at most 2 trailing
/// whitespace bytes and EOS.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonGrammarState {
    in_thinking: bool,
    think_close_id: Option<i32>,
    trailing_ws_bytes: usize,
    /// Active parser branches (normally 1; >1 only when exploring a `Union` / `anyOf` prefix).
    branches: Vec<Vec<Frame>>,
}

impl JsonGrammarState {
    /// Creates a fresh per-slot grammar state for `schema`.
    pub fn new(schema: SchemaNode, start_in_thinking: bool, think_close_id: Option<i32>) -> Self {
        Self {
            in_thinking: start_in_thinking && think_close_id.is_some(),
            think_close_id,
            trailing_ws_bytes: 0,
            branches: vec![vec![Frame::Value(schema)]],
        }
    }

    pub fn is_in_thinking(&self) -> bool {
        self.in_thinking
    }

    /// Returns `true` when at least one branch has cleanly completed the root JSON value.
    pub fn is_complete(&self) -> bool {
        !self.in_thinking && self.branches.iter().any(|st| Self::stack_can_finish(st))
    }

    fn stack_can_finish(stack: &[Frame]) -> bool {
        match stack {
            [] => true,
            [Frame::Number { phase, .. }] => matches!(
                phase,
                NumPhase::LeadingZero
                    | NumPhase::IntDigits
                    | NumPhase::FracDigits
                    | NumPhase::ExpDigits
            ),
            _ => false,
        }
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
        let was_done = self.branches.len() == 1 && self.branches[0].is_empty();
        if was_done {
            let all_ws = bytes.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
            if all_ws && self.trailing_ws_bytes + bytes.len() <= MAX_TRAILING_WS_BYTES {
                self.trailing_ws_bytes += bytes.len();
                return true;
            }
            return false;
        }
        let mut next_branches = Vec::new();
        for stack in &self.branches {
            let mut cur = vec![stack.clone()];
            for &b in bytes {
                let mut stepped = Vec::new();
                for st in cur {
                    Self::step_byte(st, b, &mut stepped);
                }
                cur = stepped;
                if cur.is_empty() {
                    break;
                }
                if cur.len() > MAX_ACTIVE_BRANCHES {
                    cur.truncate(MAX_ACTIVE_BRANCHES);
                }
            }
            next_branches.extend(cur);
        }
        if next_branches.is_empty() {
            return false;
        }
        let mut dedup = Vec::with_capacity(next_branches.len());
        for st in next_branches {
            if !dedup.contains(&st) {
                dedup.push(st);
            }
        }
        self.branches = dedup;
        true
    }

    /// Tests whether a token's UTF-8 string piece is legal from the current state without mutating.
    pub fn allows_token(&self, token_id: i32, piece: &str, is_eos: bool) -> bool {
        self.allows_bytes(token_id, piece.as_bytes(), is_eos)
    }

    /// Tests whether a token's raw bytes are legal from the current state without mutating.
    pub fn allows_bytes(&self, _token_id: i32, bytes: &[u8], is_eos: bool) -> bool {
        if self.in_thinking {
            return true;
        }
        if is_eos {
            return self.is_complete();
        }
        if bytes.is_empty() {
            return false;
        }
        if self.branches.len() == 1 && self.branches[0].is_empty() {
            return bytes.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                && self.trailing_ws_bytes + bytes.len() <= MAX_TRAILING_WS_BYTES;
        }
        for stack in &self.branches {
            let mut cur = vec![stack.clone()];
            for &b in bytes {
                let mut stepped = Vec::new();
                for st in cur {
                    Self::step_byte(st, b, &mut stepped);
                }
                cur = stepped;
                if cur.is_empty() {
                    break;
                }
                if cur.len() > MAX_ACTIVE_BRANCHES {
                    cur.truncate(MAX_ACTIVE_BRANCHES);
                }
            }
            if !cur.is_empty() {
                return true;
            }
        }
        false
    }

    /// Computes a packed 32-bit allowed-token bitmask over `vocab`.
    pub fn build_token_mask(&self, vocab: &GrammarVocab) -> Vec<u32> {
        if self.in_thinking {
            return vocab.all_tokens_mask.clone();
        }
        // Complete with no further non-whitespace continuation possible.
        if self.branches.len() == 1 && self.branches[0].is_empty() {
            let mut mask = vocab.eos_only_mask.clone();
            if self.trailing_ws_bytes < MAX_TRAILING_WS_BYTES {
                for (w, &ws) in mask.iter_mut().zip(&vocab.whitespace_mask) {
                    *w |= ws;
                }
            }
            return mask;
        }
        // Fast path 1: ALL branches are inside a free-form (non-enum, non-key) JSON string, not
        // mid-escape (handles both single-branch strings and multi-branch `anyOf` object strings!).
        let all_free_string = !self.branches.is_empty()
            && self.branches.iter().all(|st| {
                matches!(
                    st.last(),
                    Some(Frame::String {
                        escaped: false,
                        unicode_left: 0,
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
        // Fast path 2: immediately after `\` inside a string -> check `escape_candidates`!
        let any_escaped = self.branches.iter().any(|st| {
            matches!(
                st.last(),
                Some(Frame::String {
                    escaped: true,
                    ..
                })
            )
        });
        if any_escaped {
            let mut mask = vec![0u32; vocab.mask_words];
            for &id in &vocab.escape_candidates {
                if self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                    mask_set(&mut mask, id);
                }
            }
            if mask.iter().any(|&w| w != 0) {
                return mask;
            }
        }
        // Fast path 3: inside `\uXXXX` -> check `hex_candidates`!
        let any_unicode = self.branches.iter().any(|st| {
            matches!(
                st.last(),
                Some(Frame::String {
                    unicode_left: 1..=4,
                    ..
                })
            )
        });
        if any_unicode {
            let mut mask = vec![0u32; vocab.mask_words];
            for &id in &vocab.hex_candidates {
                if self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                    mask_set(&mut mask, id);
                }
            }
            if mask.iter().any(|&w| w != 0) {
                return mask;
            }
        }
        // Fast path 4: Restricted string (object key or string enum) using O(matching) first-byte
        // bucket index instead of scanning 248K tokens!
        if self.branches.len() == 1
            && let Some(Frame::String {
                escaped: false,
                unicode_left: 0,
                buf,
                allowed: Some(allowed_list),
                ..
            }) = self.branches[0].last()
        {
            let mut mask = vec![0u32; vocab.mask_words];
            let mut next_bytes = [false; 256];
            let mut can_close = false;
            for cand in allowed_list.iter() {
                if let Some(rest) = cand.as_bytes().strip_prefix(buf.as_slice()) {
                    if rest.is_empty() {
                        can_close = true;
                    } else {
                        next_bytes[rest[0] as usize] = true;
                    }
                }
            }
            if can_close {
                next_bytes[b'"' as usize] = true;
            }
            for (b0, &ok) in next_bytes.iter().enumerate() {
                if !ok {
                    continue;
                }
                for &id in &vocab.by_first_byte[b0] {
                    if self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                        mask_set(&mut mask, id);
                    }
                }
            }
            if mask.iter().any(|&w| w != 0) {
                return mask;
            }
            return vocab.eos_only_mask.clone();
        }
        // Fast path 5: Inside an exact literal (e.g., `const` number/object/array/bool/null).
        if self.branches.len() == 1
            && let Some(Frame::Literal { expected, pos }) = self.branches[0].last()
            && *pos < expected.len()
        {
            let mut mask = vec![0u32; vocab.mask_words];
            let b0 = expected[*pos] as usize;
            for &id in &vocab.by_first_byte[b0] {
                if self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                    mask_set(&mut mask, id);
                }
            }
            if mask.iter().any(|&w| w != 0) {
                return mask;
            }
        }
        // General structural / scalar / mixed-union position:
        let mut mask = if self.is_complete() {
            vocab.eos_only_mask.clone()
        } else {
            vec![0u32; vocab.mask_words]
        };
        // If any union branch is inside a free-form string, include plain string + boundary tokens.
        if self.branches.iter().any(|st| {
            matches!(
                st.last(),
                Some(Frame::String {
                    escaped: false,
                    unicode_left: 0,
                    allowed: None,
                    ..
                })
            )
        }) {
            for (w, &ps) in mask.iter_mut().zip(&vocab.plain_string_mask) {
                *w |= ps;
            }
            for &id in &vocab.string_boundary_candidates {
                if self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                    mask_set(&mut mask, id);
                }
            }
        }
        for &id in &vocab.structural_candidates {
            if self.allows_bytes(id as i32, &vocab.raw_pieces[id], false) {
                mask_set(&mut mask, id);
            }
        }
        // Safety net: if a constrained literal/enum/key in a multi-branch union needs a token
        // outside `structural_candidates`, check only its required first-byte buckets.
        if mask.iter().all(|&w| w == 0) {
            for (id, raw) in vocab.raw_pieces.iter().enumerate() {
                if !raw.is_empty() && self.allows_bytes(id as i32, raw, false) {
                    mask_set(&mut mask, id);
                }
            }
            if mask.iter().all(|&w| w == 0) {
                return vocab.eos_only_mask.clone();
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
            Self::step_byte(sim.branches[0].clone(), next_byte, &mut next_stacks);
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
        let top = stack.last()?;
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
                    } else if !spec.additional_properties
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
                    } else if !spec.additional_properties && all_known_seen {
                        Some(b'}')
                    } else {
                        None
                    }
                }
            },
            Frame::String {
                escaped: false,
                unicode_left: 0,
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

    fn step_byte(mut stack: Vec<Frame>, b: u8, out: &mut Vec<Vec<Frame>>) {
        let Some(top) = stack.pop() else {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                out.push(stack);
            }
            return;
        };
        match top {
            Frame::Value(schema) => {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    stack.push(Frame::Value(schema));
                    out.push(stack);
                    return;
                }
                Self::enter_value(stack, schema, b, out);
            }
            Frame::Object { spec, seen, phase } => {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    stack.push(Frame::Object { spec, seen, phase });
                    out.push(stack);
                    return;
                }
                match phase {
                    ObjPhase::StartOrEnd => {
                        if b == b'}' {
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
                                stack.push(Frame::String {
                                    is_key: true,
                                    escaped: false,
                                    unicode_left: 0,
                                    buf: Vec::new(),
                                    allowed,
                                });
                                out.push(stack);
                            }
                        }
                    }
                    ObjPhase::ExpectKey => {
                        if b == b'"' {
                            let allowed = Self::allowed_object_keys(&spec, &seen);
                            if allowed.as_ref().is_none_or(|a| !a.is_empty()) {
                                stack.push(Frame::Object {
                                    spec,
                                    seen,
                                    phase: ObjPhase::ExpectColon,
                                });
                                stack.push(Frame::String {
                                    is_key: true,
                                    escaped: false,
                                    unicode_left: 0,
                                    buf: Vec::new(),
                                    allowed,
                                });
                                out.push(stack);
                            }
                        }
                    }
                    ObjPhase::ExpectColon => {
                        if b == b':' {
                            let val_schema = seen
                                .last()
                                .and_then(|k| spec.properties.get(k))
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
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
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
                            stack.push(Frame::Array {
                                spec,
                                count: count + 1,
                                phase: ArrPhase::AfterElem,
                            });
                            Self::enter_value(stack, item_schema, b, out);
                        }
                    }
                    ArrPhase::ExpectElem => {
                        if spec.max_items.is_none_or(|m| count < m) {
                            let item_schema = spec.items.clone();
                            stack.push(Frame::Array {
                                spec,
                                count: count + 1,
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
                mut buf,
                allowed,
            } => {
                if unicode_left > 0 {
                    if b.is_ascii_hexdigit() {
                        stack.push(Frame::String {
                            is_key,
                            escaped: false,
                            unicode_left: unicode_left - 1,
                            buf,
                            allowed,
                        });
                        out.push(stack);
                    }
                    return;
                }
                if escaped {
                    if b == b'u' {
                        stack.push(Frame::String {
                            is_key,
                            escaped: false,
                            unicode_left: 4,
                            buf,
                            allowed,
                        });
                        out.push(stack);
                    } else if matches!(
                        b,
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't'
                    ) {
                        stack.push(Frame::String {
                            is_key,
                            escaped: false,
                            unicode_left: 0,
                            buf,
                            allowed,
                        });
                        out.push(stack);
                    }
                    return;
                }
                if b == b'"' {
                    if let Some(ref allow) = allowed
                        && !allow.iter().any(|cand| cand.as_bytes() == buf.as_slice())
                    {
                        return;
                    }
                    if is_key
                        && let Some(Frame::Object { seen, .. }) = stack.last_mut()
                    {
                        seen.push(String::from_utf8_lossy(&buf).into_owned());
                    }
                    out.push(stack);
                } else if b == b'\\' {
                    if allowed.is_some() {
                        return;
                    }
                    stack.push(Frame::String {
                        is_key,
                        escaped: true,
                        unicode_left: 0,
                        buf,
                        allowed,
                    });
                    out.push(stack);
                } else if b >= 0x20 {
                    if let Some(ref allow) = allowed {
                        buf.push(b);
                        if !allow.iter().any(|cand| cand.as_bytes().starts_with(&buf)) {
                            return;
                        }
                    } else if is_key {
                        buf.push(b);
                    }
                    stack.push(Frame::String {
                        is_key,
                        escaped: false,
                        unicode_left: 0,
                        buf,
                        allowed,
                    });
                    out.push(stack);
                }
            }
            Frame::Number {
                integer_only,
                phase,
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
                    stack.push(Frame::Number {
                        integer_only,
                        phase: np,
                    });
                    out.push(stack);
                } else if matches!(
                    phase,
                    NumPhase::LeadingZero
                        | NumPhase::IntDigits
                        | NumPhase::FracDigits
                        | NumPhase::ExpDigits
                ) {
                    Self::step_byte(stack, b, out);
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

    fn allowed_object_keys(spec: &ObjectSpec, seen: &[String]) -> Option<Arc<Vec<String>>> {
        if spec.additional_properties {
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
                    SchemaNode::Number,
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
                        additional_properties: true,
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
            SchemaNode::Integer | SchemaNode::Number => {
                let integer_only = matches!(schema, SchemaNode::Integer);
                let phase = match b {
                    b'-' => Some(NumPhase::AfterMinus),
                    b'0' => Some(NumPhase::LeadingZero),
                    b'1'..=b'9' => Some(NumPhase::IntDigits),
                    _ => None,
                };
                if let Some(phase) = phase {
                    stack.push(Frame::Number {
                        integer_only,
                        phase,
                    });
                    out.push(stack);
                }
            }
            SchemaNode::String { enum_values } => {
                if b == b'"' {
                    stack.push(Frame::String {
                        is_key: false,
                        escaped: false,
                        unicode_left: 0,
                        buf: Vec::new(),
                        allowed: enum_values,
                    });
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
}
