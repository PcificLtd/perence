use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{Result, bail};
use serde_json::Value;
use zeroize::{Zeroize, Zeroizing};

use crate::server::ScrubJson;

pub type GrammarMask = Arc<Zeroizing<Vec<u64>>>;

pub const MASK_CACHE_CAPACITY: usize = 512;

const MAX_REGEX_NODES: usize = 2_048;
const MAX_REGEX_REPEAT: usize = 64;

struct GrammarSchema {
    value: Value,
    patterns: Vec<(Zeroizing<String>, RegexNfa)>,
    valid: bool,
}

impl GrammarSchema {
    fn new(schema: &Value) -> Self {
        let mut patterns = Vec::new();
        let valid = compile_schema(schema, &mut patterns);
        Self {
            value: schema.clone(),
            patterns,
            valid,
        }
    }

    fn regex(&self, pattern: &str) -> Result<&RegexNfa, ()> {
        self.patterns
            .iter()
            .find(|(name, _)| name.as_str() == pattern)
            .map(|(_, expression)| expression)
            .ok_or(())
    }

    fn status(&self, input: &[u8]) -> Result<Status, ()> {
        self.scan(input).map(|(status, _)| status)
    }

    fn scan(&self, input: &[u8]) -> Result<(Status, Continuation<'_>), ()> {
        if !self.valid {
            return Err(());
        }
        let mut parser = Parser {
            input,
            root: self,
            position: 0,
            next: Continuation::Check,
        };
        let status = parser.parse_root(&self.value, 0)?;
        Ok((status, parser.next))
    }

    fn complete(&self, input: &[u8], status: Status) -> bool {
        status == Status::Complete || root_number_complete_at_eof(self, input)
    }
}

impl Drop for GrammarSchema {
    fn drop(&mut self) {
        crate::contracts::scrub_json(&mut self.value);
    }
}

#[derive(Clone)]
pub struct GrammarState {
    schema: Arc<GrammarSchema>,
    prefix: Arc<Zeroizing<Vec<u8>>>,
    partition: u64,
    bypass_cache: bool,
}

impl std::fmt::Debug for GrammarState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarState")
            .field("prefix_bytes", &self.prefix.len())
            .field("bypass_cache", &self.bypass_cache)
            .finish_non_exhaustive()
    }
}

impl PartialEq for GrammarState {
    fn eq(&self, other: &Self) -> bool {
        self.partition == other.partition
            && (Arc::ptr_eq(&self.schema, &other.schema) || self.schema.value == other.schema.value)
            && (Arc::ptr_eq(&self.prefix, &other.prefix)
                || self.prefix.as_slice() == other.prefix.as_slice())
    }
}

impl Eq for GrammarState {}

impl Hash for GrammarState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.partition.hash(state);
        self.schema.value.hash(state);
        self.prefix.as_slice().hash(state);
    }
}

impl GrammarState {
    pub fn new(schema: &Value, prefix: &str) -> Self {
        Self::from_bytes(schema, prefix.as_bytes())
    }

    pub fn new_scoped(schema: &Value, prefix: &str, partition: u64, bypass_cache: bool) -> Self {
        Self {
            partition,
            bypass_cache,
            ..Self::from_bytes(schema, prefix.as_bytes())
        }
    }

    pub fn from_bytes(schema: &Value, prefix: &[u8]) -> Self {
        Self {
            schema: Arc::new(GrammarSchema::new(schema)),
            prefix: Arc::new(Zeroizing::new(prefix.to_vec())),
            partition: 0,
            bypass_cache: false,
        }
    }

    pub fn prefix(&self) -> &[u8] {
        &self.prefix
    }

    pub fn partition(&self) -> u64 {
        self.partition
    }

    pub fn bypass_cache(&self) -> bool {
        self.bypass_cache
    }

    pub fn schema(&self) -> Result<Value> {
        Ok(self.schema.value.clone())
    }

    pub fn is_complete(&self) -> bool {
        self.schema
            .status(&self.prefix)
            .is_ok_and(|status| self.schema.complete(&self.prefix, status))
    }

    pub(crate) fn advance_mut(&mut self, token_bytes: &[u8]) -> Result<()> {
        let Some(prefix) = Arc::get_mut(&mut self.prefix) else {
            *self = self.advance(token_bytes)?;
            return Ok(());
        };
        let start = prefix.len();
        crate::contracts::extend_sensitive(prefix, token_bytes);
        if self.schema.status(prefix).is_err() {
            prefix[start..].zeroize();
            prefix.truncate(start);
            bail!("token violates the JSON grammar state");
        }
        Ok(())
    }

    pub fn advance(&self, token_bytes: &[u8]) -> Result<Self> {
        let mut prefix = Zeroizing::new(Vec::with_capacity(self.prefix.len() + token_bytes.len()));
        prefix.extend_from_slice(&self.prefix);
        prefix.extend_from_slice(token_bytes);
        if self.schema.status(&prefix).is_err() {
            bail!("token violates the JSON grammar state");
        }
        Ok(Self {
            schema: Arc::clone(&self.schema),
            prefix: Arc::new(prefix),
            partition: self.partition,
            bypass_cache: self.bypass_cache,
        })
    }
}

#[derive(Debug, Clone)]
struct VocabTrieNode {
    edge_start: u32,
    edge_len: u16,
    token_ids_start: u32,
    token_ids_len: u16,
}

#[derive(Debug, Clone)]
struct StringBoundary {
    bytes: Box<[u8]>,
    chars: u32,
    complete_utf8: bool,
    node: usize,
}

#[derive(Debug, Clone)]
struct StringIndex {
    plain: Vec<u64>,
    lengths: Vec<(u32, u32)>,
    boundaries: Vec<StringBoundary>,
}

impl StringIndex {
    fn new(word_count: usize) -> Self {
        Self {
            plain: vec![0; word_count],
            lengths: Vec::new(),
            boundaries: Vec::new(),
        }
    }

    fn count_chars(bytes: &[u8]) -> Option<u32> {
        let (text, pending) = utf8_prefix(bytes).ok()?;
        Some(text.chars().count() as u32 + u32::from(pending))
    }

    fn fill(&self, words: &mut [u64], remaining: u64) {
        let split = self
            .lengths
            .partition_point(|&(chars, _)| u64::from(chars) <= remaining);
        if split < self.lengths.len() / 2 {
            for &(_, id) in &self.lengths[..split] {
                allow(words, id);
            }
        } else {
            words.copy_from_slice(&self.plain);
            for &(_, id) in &self.lengths[split..] {
                words[id as usize / 64] &= !(1u64 << (id % 64));
            }
        }
    }
}

fn allow(words: &mut [u64], id: u32) {
    words[id as usize / 64] |= 1u64 << (id % 64);
}

#[derive(Debug, Clone)]
struct VocabTrie {
    strings: StringIndex,
    longest_piece: usize,
    nodes: Vec<VocabTrieNode>,
    edges: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

impl VocabTrie {
    fn from_pieces<'a>(items: impl Iterator<Item = (u32, &'a [u8])>, word_count: usize) -> Self {
        #[derive(Default)]
        struct BuilderNode {
            children: Vec<(u8, usize)>,
            tokens: Vec<u32>,
        }
        let mut builder = vec![BuilderNode::default()];
        let mut longest_piece = 0;
        let mut strings = StringIndex::new(word_count);
        for (id, piece) in items {
            longest_piece = longest_piece.max(piece.len());
            if piece.is_empty() {
                continue;
            }
            let plain_len = piece
                .iter()
                .position(|&byte| byte < 0x20 || matches!(byte, b'"' | b'\\'))
                .unwrap_or(piece.len());
            if plain_len == piece.len()
                && let Some(chars) = StringIndex::count_chars(piece)
            {
                allow(&mut strings.plain, id);
                strings.lengths.push((chars, id));
            }
            let mut cursor = 0usize;
            for (offset, &byte) in piece.iter().enumerate() {
                let next = builder[cursor]
                    .children
                    .iter()
                    .find(|(edge, _)| *edge == byte)
                    .map(|(_, child)| *child);
                cursor = match next {
                    Some(child) => child,
                    None => {
                        let child = builder.len();
                        if offset == plain_len
                            && matches!(byte, b'"' | b'\\')
                            && let Some(chars) = StringIndex::count_chars(&piece[..offset])
                        {
                            strings.boundaries.push(StringBoundary {
                                bytes: piece[..=offset].into(),
                                chars,
                                complete_utf8: std::str::from_utf8(&piece[..offset]).is_ok(),
                                node: child,
                            });
                        }
                        builder.push(BuilderNode::default());
                        builder[cursor].children.push((byte, child));
                        child
                    }
                };
            }
            builder[cursor].tokens.push(id);
        }
        strings.lengths.sort_unstable_by_key(|&(chars, _)| chars);
        let mut nodes = Vec::with_capacity(builder.len());
        let mut edges = Vec::new();
        let mut tokens = Vec::new();
        for mut node in builder {
            node.children.sort_unstable_by_key(|(byte, _)| *byte);
            let edge_start = edges.len() as u32;
            let edge_len = node.children.len() as u16;
            for (byte, child) in node.children {
                edges.push((byte, child as u32));
            }
            let token_ids_start = tokens.len() as u32;
            let token_ids_len = node.tokens.len() as u16;
            tokens.extend(node.tokens);
            nodes.push(VocabTrieNode {
                edge_start,
                edge_len,
                token_ids_start,
                token_ids_len,
            });
        }
        Self {
            strings,
            longest_piece,
            nodes,
            edges,
            tokens,
        }
    }

    #[inline]
    fn edges(&self, node_idx: usize) -> &[(u8, u32)] {
        let node = &self.nodes[node_idx];
        let start = node.edge_start as usize;
        &self.edges[start..start + usize::from(node.edge_len)]
    }

    #[inline]
    fn node_tokens(&self, node_idx: usize) -> &[u32] {
        let node = &self.nodes[node_idx];
        let start = node.token_ids_start as usize;
        &self.tokens[start..start + usize::from(node.token_ids_len)]
    }
}

#[derive(Debug, Clone)]
pub struct GrammarVocab {
    trie: VocabTrie,
    vocab_size: usize,
    word_count: usize,
}

impl GrammarVocab {
    pub fn new(pieces: Vec<Vec<u8>>) -> Self {
        let vocab_size = pieces.len();
        Self::with_logical_size(pieces, vocab_size)
    }

    pub fn with_logical_size(pieces: Vec<Vec<u8>>, vocab_size: usize) -> Self {
        Self::from_pieces(
            pieces
                .iter()
                .enumerate()
                .map(|(id, piece)| (id as u32, piece.as_slice())),
            vocab_size,
        )
    }

    pub(crate) fn from_pieces<'a>(
        items: impl Iterator<Item = (u32, &'a [u8])>,
        vocab_size: usize,
    ) -> Self {
        let word_count = vocab_size.div_ceil(64);
        let trie = VocabTrie::from_pieces(
            items.filter(|(id, _)| (*id as usize) < vocab_size),
            word_count,
        );
        Self {
            trie,
            vocab_size,
            word_count,
        }
    }

    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaskBuilder<'a> {
    vocab: &'a GrammarVocab,
}

impl<'a> MaskBuilder<'a> {
    pub const fn new(vocab: &'a GrammarVocab) -> Self {
        Self { vocab }
    }

    pub fn build(&self, state: &GrammarState) -> GrammarMask {
        self.build_with_eos(state, &[])
    }

    pub fn build_with_eos(&self, state: &GrammarState, eos_token_ids: &[u32]) -> GrammarMask {
        self.build_mask(state, eos_token_ids, false)
    }

    pub(crate) fn build_for_sampling(
        &self,
        state: &GrammarState,
        eos_token_ids: &[u32],
    ) -> GrammarMask {
        self.build_mask(state, eos_token_ids, true)
    }

    fn build_mask(
        &self,
        state: &GrammarState,
        eos_token_ids: &[u32],
        stop_on_close: bool,
    ) -> GrammarMask {
        let mut words = Zeroizing::new(vec![0u64; self.vocab.word_count]);
        let schema = &state.schema;
        let Ok((status, next)) = schema.scan(&state.prefix) else {
            return Arc::new(words);
        };
        if stop_on_close && status == Status::Complete {
            let mut found = false;
            for &token in eos_token_ids {
                if (token as usize) < self.vocab.vocab_size {
                    allow(&mut words, token);
                    found = true;
                }
            }
            if found {
                return Arc::new(words);
            }
        }
        let trie = &self.vocab.trie;
        let capacity = state.prefix.len() + trie.longest_piece;
        let mut candidate = Zeroizing::new(Vec::with_capacity(capacity));
        candidate.extend_from_slice(&state.prefix);
        if let Continuation::String(run) = next {
            trie.strings.fill(&mut words, run.remaining);
            for boundary in &trie.strings.boundaries {
                if let Some(after) = run.consume(u64::from(boundary.chars)) {
                    let step = if boundary.complete_utf8 {
                        after.boundary(boundary.bytes[boundary.bytes.len() - 1])
                    } else {
                        Continuation::Check
                    };
                    candidate.extend_from_slice(&boundary.bytes);
                    self.visit(schema, boundary.node, &mut candidate, &mut words, step);
                    candidate.truncate(state.prefix.len());
                }
            }
        } else {
            self.visit(schema, 0, &mut candidate, &mut words, next);
        }
        let complete = !eos_token_ids.is_empty() && schema.complete(&state.prefix, status);
        for &token in eos_token_ids {
            if (token as usize) < self.vocab.vocab_size {
                if complete {
                    allow(&mut words, token);
                } else {
                    words[token as usize / 64] &= !(1u64 << (token % 64));
                }
            }
        }
        Arc::new(words)
    }

    fn visit<'s>(
        &self,
        schema: &'s GrammarSchema,
        node_idx: usize,
        candidate: &mut Vec<u8>,
        words: &mut [u64],
        mut next: Continuation<'s>,
    ) {
        if node_idx != 0 {
            next = match next {
                Continuation::Check => {
                    let Ok((_, cursor)) = schema.scan(candidate) else {
                        return;
                    };
                    cursor
                }
                Continuation::Restricted { value, start } => {
                    let Ok(cursor) = validate_string_prefix(schema, value, candidate, start) else {
                        return;
                    };
                    cursor
                }
                _ => next,
            };
        }
        let trie = &self.vocab.trie;
        for &id in trie.node_tokens(node_idx) {
            allow(words, id);
        }
        for &(byte, child) in trie.edges(node_idx) {
            if let Some(step) = next.step(byte) {
                candidate.push(byte);
                self.visit(schema, child as usize, candidate, words, step);
                candidate.pop();
            }
        }
    }
}

struct CacheSlot {
    state: Option<GrammarState>,
    mask: Option<GrammarMask>,
    ref_bit: AtomicBool,
}

impl CacheSlot {
    fn empty() -> Self {
        Self {
            state: None,
            mask: None,
            ref_bit: AtomicBool::new(false),
        }
    }
}

struct MaskCacheInner {
    index: HashMap<GrammarState, usize>,
    slots: Vec<CacheSlot>,
    clock_hand: usize,
    occupied: usize,
}

pub struct MaskCache {
    capacity: usize,
    inner: RwLock<MaskCacheInner>,
}

impl Default for MaskCache {
    fn default() -> Self {
        Self::new(MASK_CACHE_CAPACITY)
    }
}

impl MaskCache {
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.min(MASK_CACHE_CAPACITY);
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(CacheSlot::empty());
        }
        Self {
            capacity,
            inner: RwLock::new(MaskCacheInner {
                index: HashMap::with_capacity(capacity),
                slots,
                clock_hand: 0,
                occupied: 0,
            }),
        }
    }

    pub fn clear(&self) {
        if let Ok(mut inner) = self.inner.write() {
            for slot in &mut inner.slots {
                slot.state = None;
                slot.mask = None;
                slot.ref_bit.store(false, Ordering::Relaxed);
            }
            inner.index.clear();
            inner.clock_hand = 0;
            inner.occupied = 0;
        }
    }

    pub fn purge_partition(&self, partition: u64) -> usize {
        let Ok(mut inner) = self.inner.write() else {
            return 0;
        };
        let keys: Vec<GrammarState> = inner
            .index
            .keys()
            .filter(|state| state.partition == partition)
            .cloned()
            .collect();
        let mut removed = 0usize;
        for key in keys {
            if let Some(slot_idx) = inner.index.remove(&key) {
                let slot = &mut inner.slots[slot_idx];
                slot.state = None;
                slot.mask = None;
                slot.ref_bit.store(false, Ordering::Relaxed);
                inner.occupied = inner.occupied.saturating_sub(1);
                removed += 1;
            }
        }
        removed
    }

    pub fn get_or_build(
        &self,
        state: &GrammarState,
        build: impl FnOnce() -> GrammarMask,
    ) -> GrammarMask {
        if state.bypass_cache || self.capacity == 0 {
            return build();
        }
        if let Ok(inner) = self.inner.read()
            && let Some(&slot_idx) = inner.index.get(state)
        {
            let slot = &inner.slots[slot_idx];
            slot.ref_bit.store(true, Ordering::Relaxed);
            if let Some(mask) = slot.mask.as_ref() {
                return Arc::clone(mask);
            }
        }
        let mask = build();
        let Ok(mut inner) = self.inner.write() else {
            return mask;
        };
        if let Some(&slot_idx) = inner.index.get(state) {
            let slot = &inner.slots[slot_idx];
            slot.ref_bit.store(true, Ordering::Relaxed);
            if let Some(existing) = slot.mask.as_ref() {
                return Arc::clone(existing);
            }
        }
        let target = if inner.occupied < self.capacity {
            let mut found = None;
            for offset in 0..self.capacity {
                let idx = (inner.clock_hand + offset) % self.capacity;
                if inner.slots[idx].state.is_none() {
                    found = Some(idx);
                    break;
                }
            }
            let idx = found.unwrap_or(0);
            inner.occupied += 1;
            idx
        } else {
            let mut idx = inner.clock_hand % self.capacity;
            loop {
                if !inner.slots[idx].ref_bit.swap(false, Ordering::Relaxed) {
                    break;
                }
                idx = (idx + 1) % self.capacity;
            }
            if let Some(old_state) = inner.slots[idx].state.take() {
                inner.index.remove(&old_state);
            }
            inner.slots[idx].mask = None;
            idx
        };
        inner.clock_hand = (target + 1) % self.capacity;
        inner.slots[target].state = Some(state.clone());
        inner.slots[target].mask = Some(Arc::clone(&mask));
        inner.slots[target].ref_bit.store(false, Ordering::Relaxed);
        inner.index.insert(state.clone(), target);
        mask
    }

    pub fn contains(&self, state: &GrammarState) -> bool {
        self.inner
            .read()
            .is_ok_and(|inner| inner.index.contains_key(state))
    }

    pub fn len(&self) -> usize {
        self.inner.read().map_or(0, |inner| inner.occupied)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub fn mask_allows(mask: &[u64], token_id: usize) -> bool {
    mask.get(token_id / 64)
        .is_some_and(|word| word & (1u64 << (token_id % 64)) != 0)
}

pub fn validate_prefix(schema: &Value, prefix: &[u8]) -> bool {
    GrammarSchema::new(schema).status(prefix).is_ok()
}

fn compile_schema(schema: &Value, patterns: &mut Vec<(Zeroizing<String>, RegexNfa)>) -> bool {
    match schema {
        Value::Bool(_) => true,
        Value::Object(object) => object.iter().all(|(key, value)| match key.as_str() {
            "$schema" | "$id" | "title" | "description" | "default" | "examples" | "readOnly"
            | "writeOnly" | "deprecated" | "format" | "const" => true,
            "$ref" => value
                .as_str()
                .is_some_and(|reference| reference.starts_with('#')),
            "$defs" | "definitions" | "properties" => value.as_object().is_some_and(|entries| {
                entries
                    .values()
                    .all(|value| compile_schema(value, patterns))
            }),
            "additionalProperties" => compile_schema(value, patterns),
            "items" => !value.is_array() && compile_schema(value, patterns),
            "anyOf" | "oneOf" | "allOf" => value.as_array().is_some_and(|branches| {
                !branches.is_empty() && branches.iter().all(|value| compile_schema(value, patterns))
            }),
            "type" => {
                value.is_string()
                    || value.as_array().is_some_and(|types| {
                        !types.is_empty() && types.iter().all(Value::is_string)
                    })
            }
            "required" => value
                .as_array()
                .is_some_and(|required| required.iter().all(Value::is_string)),
            "enum" => value.as_array().is_some_and(|values| !values.is_empty()),
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
                value.as_f64().is_some()
            }
            "multipleOf" => value
                .as_f64()
                .is_some_and(|step| step.is_finite() && step > 0.0),
            "uniqueItems" => value.is_boolean(),
            "pattern" => value.as_str().is_some_and(|pattern| {
                if patterns.iter().any(|(key, _)| key.as_str() == pattern) {
                    return true;
                }
                match compile_regex(pattern) {
                    Ok(regex) => {
                        patterns.push((Zeroizing::new(pattern.to_owned()), regex));
                        true
                    }
                    Err(()) => false,
                }
            }),
            "minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties"
            | "maxProperties" => value.as_u64().is_some(),
            _ => false,
        }),
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Complete,
    Incomplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Object,
    Array,
    String,
    Number,
    Boolean,
    Null,
}

#[derive(Default)]
struct SeenKeys(HashSet<String>);

impl Drop for SeenKeys {
    fn drop(&mut self) {
        for mut key in self.0.drain() {
            key.zeroize();
        }
    }
}

#[derive(Clone, Copy)]
struct StringRun {
    remaining: u64,
    minimum: Option<u64>,
}

impl StringRun {
    fn boundary(self, byte: u8) -> Continuation<'static> {
        if byte == b'\\' {
            Continuation::Escape(self)
        } else if self.minimum == Some(0) {
            Continuation::Syntax(b",]}")
        } else {
            Continuation::Check
        }
    }

    fn consume(self, chars: u64) -> Option<Self> {
        Some(Self {
            remaining: self.remaining.checked_sub(chars)?,
            minimum: self.minimum.map(|n| n.saturating_sub(chars)),
        })
    }
}

#[derive(Clone, Copy)]
enum Continuation<'s> {
    Check,
    Syntax(&'static [u8]),
    Key([u64; 4]),
    Literal(u8),
    Number(bool),
    String(StringRun),
    Escape(StringRun),
    Restricted { value: &'s Value, start: usize },
}

impl Continuation<'_> {
    fn string(remaining: u64) -> Self {
        Self::String(StringRun {
            remaining,
            minimum: None,
        })
    }

    fn step(self, byte: u8) -> Option<Self> {
        match self {
            Self::Check => Some(Self::Check),
            Self::Syntax(_) if matches!(byte, b' ' | b'\n' | b'\r' | b'\t') => Some(self),
            Self::Syntax(starts) => starts.contains(&byte).then_some(Self::Check),
            Self::Key(mask) => mask_allows(&mask, usize::from(byte)).then_some(Self::Check),
            Self::Literal(expected) => (expected == byte).then_some(Self::Check),
            Self::Number(true) if byte.is_ascii_digit() => Some(self),
            Self::Number(_) => b"0123456789+-.eE,]} \n\r\t"
                .contains(&byte)
                .then_some(Self::Check),
            Self::String(run) if matches!(byte, b'"' | b'\\') => Some(run.boundary(byte)),
            Self::String(_) if !byte.is_ascii() => Some(Self::Check),
            Self::String(run) if byte >= 0x20 => run.consume(1).map(Self::String),
            Self::String(_) => None,
            Self::Escape(run) => match byte {
                b'u' => Some(Self::Check),
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    run.consume(1).map(Self::String)
                }
                _ => None,
            },
            Self::Restricted { .. } if matches!(byte, b'"' | b'\\') => Some(Self::Check),
            Self::Restricted { .. } => (byte >= 0x20).then_some(self),
        }
    }
}

static ANY: Value = Value::Bool(true);

struct Parser<'a, 's> {
    input: &'a [u8],
    root: &'s GrammarSchema,
    position: usize,
    next: Continuation<'s>,
}

impl<'s> Parser<'_, 's> {
    fn incomplete(&mut self, next: Continuation<'s>) -> Result<Status, ()> {
        self.next = next;
        Ok(Status::Incomplete)
    }

    fn parse_root(&mut self, schema: &'s Value, depth: usize) -> Result<Status, ()> {
        #[cfg(test)]
        tests::ROOT_PASSES.set(tests::ROOT_PASSES.get() + 1);
        let status = self.parse_value(schema, depth)?;
        self.skip_whitespace();
        if self.position != self.input.len() {
            return Err(());
        }
        if status == Status::Complete {
            self.next = Continuation::Syntax(b"");
        }
        Ok(status)
    }

    fn parse_value(&mut self, schema: &'s Value, depth: usize) -> Result<Status, ()> {
        if depth > 64 || schema == &Value::Bool(false) {
            return Err(());
        }
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            let resolved = resolve_reference(&self.root.value, reference)?;
            return self.parse_value(resolved, depth + 1);
        }
        let start = self.position;
        let status = self.parse_instance(schema, depth)?;
        for keyword in ["anyOf", "oneOf", "allOf"] {
            let Some(branches) = schema.get(keyword).and_then(Value::as_array) else {
                continue;
            };
            let all = keyword == "allOf";
            let mut matches = 0;
            let mut limit = all.then_some(u64::MAX);
            for branch in branches {
                let mut parser = Self {
                    input: self.input,
                    root: self.root,
                    position: start,
                    next: Continuation::Check,
                };
                if parser.parse_value(branch, depth + 1).is_err() {
                    if all {
                        return Err(());
                    }
                    continue;
                }
                matches += 1;
                let remaining = match parser.next {
                    Continuation::String(run) => Some(run.remaining),
                    _ => None,
                };
                limit = if all {
                    limit.min(remaining)
                } else {
                    limit.max(remaining)
                };
            }
            if matches == 0 || (keyword == "oneOf" && status == Status::Complete && matches != 1) {
                return Err(());
            }
            self.next = match (self.next, limit) {
                (Continuation::String(run), Some(limit)) if all || limit == u64::MAX => {
                    Continuation::string(run.remaining.min(limit))
                }
                _ => Continuation::Check,
            };
        }
        Ok(status)
    }

    fn parse_instance(&mut self, schema: &'s Value, depth: usize) -> Result<Status, ()> {
        self.skip_whitespace();
        if self.position == self.input.len() {
            return self.incomplete(Continuation::Syntax(br#""{[tfn-0123456789"#));
        }
        let kind = match self.input[self.position] {
            b'{' => Kind::Object,
            b'[' => Kind::Array,
            b'"' => Kind::String,
            b't' | b'f' => Kind::Boolean,
            b'n' => Kind::Null,
            b'-' | b'0'..=b'9' => Kind::Number,
            _ => return Err(()),
        };
        if !schema_accepts_kind(schema, kind) {
            return Err(());
        }
        let start = self.position;
        let status = match kind {
            Kind::Object => self.parse_object(schema, depth)?,
            Kind::Array => self.parse_array(schema, depth)?,
            Kind::String => {
                let status = self.parse_string(schema)?;
                if let Continuation::String(run) = &mut self.next
                    && schema.get("minLength").is_none()
                {
                    run.minimum = Some(0);
                }
                status
            }
            Kind::Number => {
                let status = self.parse_number()?;
                if status == Status::Incomplete {
                    self.next =
                        Continuation::Number(!matches!(&self.input[start..], b"-" | b"0" | b"-0"));
                }
                status
            }
            Kind::Boolean if self.input[self.position] == b't' => self.parse_literal(b"true")?,
            Kind::Boolean => self.parse_literal(b"false")?,
            Kind::Null => self.parse_literal(b"null")?,
        };
        if status == Status::Complete && kind != Kind::String {
            validate_complete(schema, &self.input[start..self.position])?;
        }
        Ok(status)
    }

    fn parse_object(&mut self, schema: &'s Value, depth: usize) -> Result<Status, ()> {
        self.position += 1;
        let mut seen = SeenKeys::default();
        let properties = schema.get("properties").and_then(Value::as_object);
        let additional = schema.get("additionalProperties").unwrap_or(&ANY);
        let closed = additional == &Value::Bool(false);
        let lookup = |key: &str| {
            properties
                .and_then(|fields| fields.get(key))
                .unwrap_or(additional)
        };
        let max = schema
            .get("maxProperties")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX);
        let min = schema
            .get("minProperties")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if min > max
            || (closed
                && min > 0
                && properties.map_or(0, |fields| {
                    fields
                        .values()
                        .filter(|v| **v != Value::Bool(false))
                        .count() as u64
                }) < min)
        {
            return Err(());
        }
        let mut missing = HashSet::new();
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for key in required {
                let name = key.as_str().ok_or(())?;
                if lookup(name) == &Value::Bool(false) {
                    return Err(());
                }
                if max != u64::MAX {
                    missing.insert(name);
                }
            }
            if missing.len() as u64 > max {
                return Err(());
            }
        }
        self.skip_whitespace();
        if self.position == self.input.len() {
            return self.incomplete(Continuation::Syntax(b"\"}"));
        }
        if self.input[self.position] == b'}' {
            self.position += 1;
            validate_object_complete(schema, &seen.0)?;
            return Ok(Status::Complete);
        }
        loop {
            if !object_can_continue(schema, &seen.0) {
                return Err(());
            }
            if self.position == self.input.len() {
                return self.incomplete(Continuation::Syntax(b"\""));
            }
            if self.input[self.position] != b'"' {
                return Err(());
            }
            let key_start = self.position;
            let required_only = (seen.0.len() + missing.len()) as u64 == max;
            if self.parse_string(&ANY)? == Status::Incomplete {
                if closed || required_only {
                    let prefix = &self.input[key_start + 1..];
                    let mut mask = [0; 4];
                    let escaped = prefix.contains(&b'\\');
                    let mut consider = |name: &str| {
                        if key_matches_prefix(name, prefix) {
                            if escaped {
                                mask.fill(u64::MAX);
                            } else if let Some(&byte) = name.as_bytes().get(prefix.len()) {
                                allow(&mut mask, u32::from(byte));
                                allow(&mut mask, u32::from(b'\\'));
                            } else {
                                allow(&mut mask, u32::from(b'"'));
                            }
                        }
                    };
                    if required_only {
                        for name in &missing {
                            consider(name);
                        }
                    } else if let Some(fields) = properties {
                        for (name, value) in fields {
                            if value != &Value::Bool(false) && !seen.0.contains(name) {
                                consider(name);
                            }
                        }
                    }
                    if mask == [0; 4] {
                        return Err(());
                    }
                    self.next = Continuation::Key(mask);
                }
                return Ok(Status::Incomplete);
            }
            let raw_key = &self.input[key_start + 1..self.position - 1];
            let mut key = decode_string(raw_key, true)?.text;
            if seen.0.contains(key.as_str())
                || !key_matches_prefix(&key, raw_key)
                || (!missing.remove(key.as_str()) && required_only)
            {
                return Err(());
            }
            let value_schema = lookup(&key);
            seen.0.insert(std::mem::take(&mut *key));
            if value_schema == &Value::Bool(false) {
                return Err(());
            }
            self.skip_whitespace();
            if self.position == self.input.len() {
                return self.incomplete(Continuation::Syntax(b":"));
            }
            if self.input[self.position] != b':' {
                return Err(());
            }
            self.position += 1;
            if self.parse_value(value_schema, depth + 1)? == Status::Incomplete {
                return Ok(Status::Incomplete);
            }
            self.skip_whitespace();
            if self.position == self.input.len() {
                return self.incomplete(Continuation::Syntax(b",]}"));
            }
            match self.input[self.position] {
                b',' => {
                    self.position += 1;
                    self.skip_whitespace();
                    if self.position == self.input.len() {
                        return if object_can_continue(schema, &seen.0) {
                            self.incomplete(Continuation::Syntax(b"\""))
                        } else {
                            Err(())
                        };
                    }
                }
                b'}' => {
                    self.position += 1;
                    validate_object_complete(schema, &seen.0)?;
                    return Ok(Status::Complete);
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_array(&mut self, schema: &'s Value, depth: usize) -> Result<Status, ()> {
        self.position += 1;
        let item_schema = schema.get("items").unwrap_or(&ANY);
        let unique = schema.get("uniqueItems").and_then(Value::as_bool) == Some(true);
        let mut seen_items: Vec<ScrubJson> = Vec::new();
        let mut count = 0usize;
        self.skip_whitespace();
        if self.position == self.input.len() {
            return self.incomplete(Continuation::Syntax(br#""]{[tfn-0123456789"#));
        }
        if self.input[self.position] == b']' {
            self.position += 1;
            validate_array_complete(schema, count)?;
            return Ok(Status::Complete);
        }
        loop {
            if !array_can_continue(schema, count) {
                return Err(());
            }
            let item_start = self.position;
            if self.parse_value(item_schema, depth + 1)? == Status::Incomplete {
                if unique && let Continuation::String(run) = &mut self.next {
                    run.minimum = None;
                }
                return Ok(Status::Incomplete);
            }
            if unique {
                let parsed =
                    ScrubJson::parse(&self.input[item_start..self.position]).map_err(|_| ())?;
                if seen_items.iter().any(|item| **item == *parsed) {
                    return Err(());
                }
                seen_items.push(parsed);
            }
            count += 1;
            self.skip_whitespace();
            if self.position == self.input.len() {
                return self.incomplete(Continuation::Syntax(b",]}"));
            }
            match self.input[self.position] {
                b',' => {
                    self.position += 1;
                    self.skip_whitespace();
                    if !array_can_continue(schema, count) {
                        return Err(());
                    }
                    if self.position == self.input.len() {
                        return self.incomplete(Continuation::Syntax(br#""{[tfn-0123456789"#));
                    }
                }
                b']' => {
                    self.position += 1;
                    validate_array_complete(schema, count)?;
                    return Ok(Status::Complete);
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_string(&mut self, schema: &'s Value) -> Result<Status, ()> {
        self.position += 1;
        let content_start = self.position;
        loop {
            if self.position == self.input.len() {
                self.next = validate_string_prefix(self.root, schema, self.input, content_start)?;
                return Ok(Status::Incomplete);
            }
            match self.input[self.position] {
                b'"' => {
                    let content = &self.input[content_start..self.position];
                    self.position += 1;
                    validate_string_complete(self.root, schema, content)?;
                    return Ok(Status::Complete);
                }
                b'\\' => {
                    self.position += 1;
                    if self.position == self.input.len() {
                        if date_format(schema) {
                            validate_date(&self.input[content_start..], false)?;
                        }
                        return Ok(Status::Incomplete);
                    }
                    match self.input[self.position] {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.position += 1;
                        }
                        b'u' => {
                            self.position += 1;
                            for _ in 0..4 {
                                if self.position == self.input.len() {
                                    if date_format(schema) {
                                        validate_date(&self.input[content_start..], false)?;
                                    }
                                    return Ok(Status::Incomplete);
                                }
                                if !self.input[self.position].is_ascii_hexdigit() {
                                    return Err(());
                                }
                                self.position += 1;
                            }
                        }
                        _ => return Err(()),
                    }
                }
                byte if byte < 0x20 => return Err(()),
                _ => self.position += 1,
            }
        }
    }

    fn parse_number(&mut self) -> Result<Status, ()> {
        if self.input[self.position] == b'-' {
            self.position += 1;
            if self.position == self.input.len() {
                return Ok(Status::Incomplete);
            }
        }
        match self.input[self.position] {
            b'0' => {
                self.position += 1;
                if self.position < self.input.len() && self.input[self.position].is_ascii_digit() {
                    return Err(());
                }
            }
            b'1'..=b'9' => {
                self.position += 1;
                while self.position < self.input.len() && self.input[self.position].is_ascii_digit()
                {
                    self.position += 1;
                }
            }
            _ => return Err(()),
        }
        if self.position < self.input.len() && self.input[self.position] == b'.' {
            self.position += 1;
            let fraction_start = self.position;
            while self.position < self.input.len() && self.input[self.position].is_ascii_digit() {
                self.position += 1;
            }
            if self.position == fraction_start {
                return if self.position == self.input.len() {
                    Ok(Status::Incomplete)
                } else {
                    Err(())
                };
            }
        }
        if self.position < self.input.len() && matches!(self.input[self.position], b'e' | b'E') {
            self.position += 1;
            if self.position < self.input.len() && matches!(self.input[self.position], b'+' | b'-')
            {
                self.position += 1;
            }
            let exponent_start = self.position;
            while self.position < self.input.len() && self.input[self.position].is_ascii_digit() {
                self.position += 1;
            }
            if self.position == exponent_start {
                return if self.position == self.input.len() {
                    Ok(Status::Incomplete)
                } else {
                    Err(())
                };
            }
        }
        Ok(if self.position == self.input.len() {
            Status::Incomplete
        } else {
            Status::Complete
        })
    }

    fn parse_literal(&mut self, literal: &[u8]) -> Result<Status, ()> {
        let remaining = &self.input[self.position..];
        if remaining.starts_with(literal) {
            self.position += literal.len();
            Ok(Status::Complete)
        } else if literal.starts_with(remaining) {
            self.position = self.input.len();
            self.incomplete(Continuation::Literal(literal[remaining.len()]))
        } else {
            Err(())
        }
    }

    fn skip_whitespace(&mut self) {
        while self.position < self.input.len()
            && matches!(self.input[self.position], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.position += 1;
        }
    }
}

fn schema_accepts_kind(schema: &Value, kind: Kind) -> bool {
    let Some(expected) = schema.get("type") else {
        return true;
    };
    let matches = |name: &str| {
        matches!(
            (name, kind),
            ("object", Kind::Object)
                | ("array", Kind::Array)
                | ("string", Kind::String)
                | ("boolean", Kind::Boolean)
                | ("null", Kind::Null)
                | ("number" | "integer", Kind::Number)
        )
    };
    expected
        .as_str()
        .map(matches)
        .or_else(|| {
            expected.as_array().map(|values| {
                values
                    .iter()
                    .any(|value| value.as_str().is_some_and(matches))
            })
        })
        .unwrap_or(false)
}

fn validate_complete(schema: &Value, raw: &[u8]) -> Result<(), ()> {
    let value = ScrubJson::parse(raw).map_err(|_| ())?;
    if let Some(expected) = schema.get("const")
        && &*value != expected
    {
        return Err(());
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array)
        && !values.contains(&value)
    {
        return Err(());
    }
    if let Some(number) = value.as_f64() {
        validate_number_bounds(schema, number)?;
        if let Some(step) = schema.get("multipleOf").and_then(Value::as_f64) {
            let ratio = number / step;
            if !ratio.is_finite() || (ratio - ratio.round()).abs() > 1e-9 * ratio.abs().max(1.0) {
                return Err(());
            }
        }
        if schema.get("type").and_then(Value::as_str) == Some("integer") && number.fract() != 0.0 {
            return Err(());
        }
    }
    Ok(())
}

fn validate_number_bounds(schema: &Value, number: f64) -> Result<(), ()> {
    let below = |key: &str, exclusive: bool| {
        schema
            .get(key)
            .and_then(Value::as_f64)
            .is_some_and(|bound| {
                if exclusive {
                    number <= bound
                } else {
                    number < bound
                }
            })
    };
    let above = |key: &str, exclusive: bool| {
        schema
            .get(key)
            .and_then(Value::as_f64)
            .is_some_and(|bound| {
                if exclusive {
                    number >= bound
                } else {
                    number > bound
                }
            })
    };
    if below("minimum", false)
        || below("exclusiveMinimum", true)
        || above("maximum", false)
        || above("exclusiveMaximum", true)
    {
        return Err(());
    }
    Ok(())
}

fn validate_object_complete(schema: &Value, seen: &HashSet<String>) -> Result<(), ()> {
    if let Some(required) = schema.get("required").and_then(Value::as_array)
        && required
            .iter()
            .any(|key| key.as_str().is_none_or(|key| !seen.contains(key)))
    {
        return Err(());
    }
    let count = seen.len() as u64;
    if schema
        .get("minProperties")
        .and_then(Value::as_u64)
        .is_some_and(|min| count < min)
        || schema
            .get("maxProperties")
            .and_then(Value::as_u64)
            .is_some_and(|max| count > max)
    {
        return Err(());
    }
    Ok(())
}

fn key_matches_prefix(name: &str, mut prefix: &[u8]) -> bool {
    if !prefix.contains(&b'\\') {
        return name.as_bytes().starts_with(prefix);
    }
    for ch in name.chars() {
        if prefix.is_empty() {
            return true;
        }
        if prefix[0] != b'\\' {
            let mut buf = [0; 4];
            let raw = ch.encode_utf8(&mut buf).as_bytes();
            if prefix.len() <= raw.len() {
                return raw.starts_with(prefix);
            }
            let Some(rest) = prefix.strip_prefix(raw) else {
                return false;
            };
            prefix = rest;
        } else if prefix.len() == 1 {
            return true;
        } else if prefix[1] == b'u' {
            for unit in ch.encode_utf16(&mut [0; 2]) {
                for (i, &byte) in prefix.iter().take(6).enumerate() {
                    let matches = match i {
                        0 => byte == b'\\',
                        1 => byte == b'u',
                        _ => {
                            (byte as char).to_digit(16)
                                == Some(u32::from(*unit >> (4 * (5 - i)) & 15))
                        }
                    };
                    if !matches {
                        return false;
                    }
                }
                if prefix.len() <= 6 {
                    return true;
                }
                prefix = &prefix[6..];
            }
        } else {
            let escape = match ch {
                '"' | '\\' | '/' => ch as u8,
                '\n' => b'n',
                '\t' => b't',
                '\r' => b'r',
                '\u{0008}' => b'b',
                '\u{000c}' => b'f',
                _ => return false,
            };
            if prefix[1] != escape {
                return false;
            }
            prefix = &prefix[2..];
        }
    }
    prefix.is_empty()
}

fn object_can_continue(schema: &Value, seen: &HashSet<String>) -> bool {
    if schema
        .get("maxProperties")
        .and_then(Value::as_u64)
        .is_some_and(|max| seen.len() as u64 >= max)
    {
        return false;
    }
    if schema.get("additionalProperties") != Some(&Value::Bool(false)) {
        return true;
    }
    schema
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|properties| {
            properties
                .iter()
                .any(|(key, value)| value != &Value::Bool(false) && !seen.contains(key))
        })
}

fn array_can_continue(schema: &Value, count: usize) -> bool {
    schema
        .get("maxItems")
        .and_then(Value::as_u64)
        .is_none_or(|max| (count as u64) < max)
}

fn validate_array_complete(schema: &Value, count: usize) -> Result<(), ()> {
    let count = count as u64;
    if schema
        .get("minItems")
        .and_then(Value::as_u64)
        .is_some_and(|min| count < min)
        || schema
            .get("maxItems")
            .and_then(Value::as_u64)
            .is_some_and(|max| count > max)
    {
        return Err(());
    }
    Ok(())
}

struct DecodedString {
    text: Zeroizing<String>,
    pending: usize,
}

impl DecodedString {
    fn len(&self) -> usize {
        self.text.chars().count() + self.pending
    }
}

fn decode_string(content: &[u8], complete: bool) -> Result<DecodedString, ()> {
    let mut decoded = DecodedString {
        text: Zeroizing::new(String::with_capacity(content.len())),
        pending: 0,
    };
    let mut index = 0usize;
    while index < content.len() {
        if content[index] != b'\\' {
            let start = index;
            while index < content.len() && content[index] != b'\\' {
                index += 1;
            }
            let bytes = &content[start..index];
            match std::str::from_utf8(bytes) {
                Ok(text) => decoded.text.push_str(text),
                Err(error)
                    if error.error_len().is_none() && !complete && index == content.len() =>
                {
                    let valid = error.valid_up_to();
                    if valid > 0 {
                        decoded
                            .text
                            .push_str(std::str::from_utf8(&bytes[..valid]).map_err(|_| ())?);
                    }
                    decoded.pending += 1;
                }
                Err(_) => return Err(()),
            }
            continue;
        }
        index += 1;
        if index == content.len() {
            if complete {
                return Err(());
            }
            decoded.pending += 1;
            break;
        }
        match content[index] {
            b'"' => {
                decoded.text.push('"');
                index += 1;
            }
            b'\\' => {
                decoded.text.push('\\');
                index += 1;
            }
            b'/' => {
                decoded.text.push('/');
                index += 1;
            }
            b'b' => {
                decoded.text.push('\u{0008}');
                index += 1;
            }
            b'f' => {
                decoded.text.push('\u{000c}');
                index += 1;
            }
            b'n' => {
                decoded.text.push('\n');
                index += 1;
            }
            b'r' => {
                decoded.text.push('\r');
                index += 1;
            }
            b't' => {
                decoded.text.push('\t');
                index += 1;
            }
            b'u' => {
                if content.len() - index < 5 {
                    if complete {
                        return Err(());
                    }
                    decoded.pending += 1;
                    break;
                }
                let high = parse_hex_code(&content[index + 1..index + 5])?;
                index += 5;
                if (0xD800..=0xDBFF).contains(&high) {
                    if index + 1 < content.len()
                        && content[index] == b'\\'
                        && content[index + 1] == b'u'
                    {
                        if content.len() - index < 6 {
                            if complete {
                                return Err(());
                            }
                            decoded.pending += 1;
                            break;
                        }
                        let low = parse_hex_code(&content[index + 2..index + 6])?;
                        if (0xDC00..=0xDFFF).contains(&low) {
                            let scalar = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00);
                            decoded.text.push(char::from_u32(scalar).ok_or(())?);
                            index += 6;
                        } else {
                            decoded.text.push(char::REPLACEMENT_CHARACTER);
                        }
                    } else if complete {
                        decoded.text.push(char::REPLACEMENT_CHARACTER);
                    } else {
                        decoded.pending += 1;
                    }
                } else if (0xDC00..=0xDFFF).contains(&high) {
                    decoded.text.push(char::REPLACEMENT_CHARACTER);
                } else {
                    decoded.text.push(char::from_u32(high).ok_or(())?);
                }
            }
            _ => return Err(()),
        }
    }
    Ok(decoded)
}

fn parse_hex_code(bytes: &[u8]) -> Result<u32, ()> {
    bytes.iter().try_fold(0u32, |value, byte| {
        let digit = (*byte as char).to_digit(16).ok_or(())?;
        Ok(value * 16 + digit)
    })
}

fn utf8_prefix(bytes: &[u8]) -> Result<(&str, bool), ()> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok((text, false)),
        Err(error) if error.error_len().is_none() => {
            let text = std::str::from_utf8(&bytes[..error.valid_up_to()]).map_err(|_| ())?;
            Ok((text, true))
        }
        Err(_) => Err(()),
    }
}

fn date_format(schema: &Value) -> bool {
    schema.get("format").and_then(Value::as_str) == Some("date")
}

fn validate_date(mut input: &[u8], complete: bool) -> Result<(), ()> {
    let mut year = 0u16;
    let mut month = 0;
    let mut day = 0;
    for position in 0..10 {
        let Some((&first, tail)) = input.split_first() else {
            return (!complete).then_some(()).ok_or(());
        };
        let separator = matches!(position, 4 | 7);
        let byte = if first == b'\\' {
            if input.len() < 6 {
                let sample = if separator { "-" } else { "0" };
                return (!complete && key_matches_prefix(sample, input))
                    .then_some(())
                    .ok_or(());
            }
            if input[1] != b'u' {
                return Err(());
            }
            let byte = u8::try_from(parse_hex_code(&input[2..6])?).map_err(|_| ())?;
            input = &input[6..];
            byte
        } else {
            input = tail;
            first
        };
        if separator && byte == b'-' {
            continue;
        }
        if !byte.is_ascii_digit() {
            return Err(());
        }
        let digit = byte - b'0';
        match position {
            0..=3 => year = year * 10 + u16::from(digit),
            5 if digit <= 1 => month = digit * 10,
            6 if (1..=12).contains(&(month + digit)) => month += digit,
            8 if digit <= 3 && (month != 2 || digit < 3) => day = digit * 10,
            9 => {
                let leap = year.is_multiple_of(4)
                    && (!year.is_multiple_of(100) || year.is_multiple_of(400));
                let days = match month {
                    2 => 28 + u8::from(leap),
                    4 | 6 | 9 | 11 => 30,
                    _ => 31,
                };
                if !(1..=days).contains(&(day + digit)) {
                    return Err(());
                }
            }
            _ => return Err(()),
        }
    }
    input.is_empty().then_some(()).ok_or(())
}

fn validate_string_prefix<'s>(
    root: &GrammarSchema,
    schema: &'s Value,
    input: &[u8],
    start: usize,
) -> Result<Continuation<'s>, ()> {
    let content = &input[start..];
    let constant = schema.get("const");
    if constant.is_some_and(|value| !value.is_string()) {
        return Err(());
    }
    let choices = schema.get("enum");
    let pattern = schema.get("pattern");
    let date = date_format(schema);
    if date {
        validate_date(content, false)?;
    }
    let plain = !date && constant.is_none() && choices.is_none() && pattern.is_none();
    let maximum = schema.get("maxLength").and_then(Value::as_u64);
    let minimum = schema.get("minLength").and_then(Value::as_u64);
    if plain && maximum.is_none() && minimum.is_none() && content.is_ascii() {
        return Ok(Continuation::string(u64::MAX));
    }
    let decoded;
    let (text, pending, complete_utf8) = if content.contains(&b'\\') {
        decoded = decode_string(content, false)?;
        (
            decoded.text.as_str(),
            decoded.pending,
            decoded.pending == 0 || std::str::from_utf8(content).is_ok(),
        )
    } else {
        let (text, partial) = utf8_prefix(content)?;
        (text, usize::from(partial), !partial)
    };
    let matches = |expected: &str| {
        expected.starts_with(text) && (pending == 0 || expected.len() > text.len())
    };
    if constant
        .and_then(Value::as_str)
        .is_some_and(|expected| !matches(expected))
        || choices.and_then(Value::as_array).is_some_and(|values| {
            !values
                .iter()
                .any(|value| value.as_str().is_some_and(matches))
        })
    {
        return Err(());
    }
    let remaining = match maximum {
        Some(max) => max
            .checked_sub((text.chars().count() + pending) as u64)
            .ok_or(())?,
        None => u64::MAX,
    };
    if let Some(pattern) = pattern.and_then(Value::as_str)
        && !root.regex(pattern)?.matches(text, false, pending > 0)
    {
        return Err(());
    }
    if plain && complete_utf8 {
        return Ok(Continuation::String(StringRun {
            remaining,
            minimum: minimum
                .filter(|_| pending == 0)
                .map(|n| n.saturating_sub(text.chars().count() as u64)),
        }));
    }
    Ok(Continuation::Restricted {
        value: schema,
        start,
    })
}

fn validate_string_complete(
    root: &GrammarSchema,
    schema: &Value,
    content: &[u8],
) -> Result<(), ()> {
    if date_format(schema) {
        validate_date(content, true)?;
    }
    let decoded = decode_string(content, true)?;
    let length = decoded.len();
    if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
        let nfa = root.regex(pattern)?;
        if !nfa.matches(decoded.text.as_str(), true, false) {
            return Err(());
        }
    }
    let text = Some(decoded.text.as_str());
    if schema
        .get("const")
        .is_some_and(|value| value.as_str() != text)
        || schema
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|values| !values.iter().any(|value| value.as_str() == text))
    {
        return Err(());
    }
    if schema
        .get("minLength")
        .and_then(Value::as_u64)
        .is_some_and(|min| (length as u64) < min)
    {
        return Err(());
    }
    if schema
        .get("maxLength")
        .and_then(Value::as_u64)
        .is_some_and(|max| length as u64 > max)
    {
        return Err(());
    }
    Ok(())
}

fn resolve_reference<'a>(root: &'a Value, reference: &str) -> Result<&'a Value, ()> {
    let pointer = reference.strip_prefix('#').ok_or(())?;
    root.pointer(pointer).ok_or(())
}

#[derive(Clone)]
enum CharMatcher {
    Any,
    Literal(char),
    Digit,
    NonDigit,
    Word,
    NonWord,
    Space,
    NonSpace,
    Class {
        negated: bool,
        ranges: Zeroizing<Vec<(char, char)>>,
    },
}

impl Drop for CharMatcher {
    fn drop(&mut self) {
        if let Self::Literal(chr) = self {
            chr.zeroize();
        }
    }
}

impl CharMatcher {
    fn matches(&self, ch: char) -> bool {
        match self {
            Self::Any => ch != '\n' && ch != '\r',
            Self::Literal(expected) => ch == *expected,
            Self::Digit => ch.is_ascii_digit(),
            Self::NonDigit => !ch.is_ascii_digit(),
            Self::Word => ch.is_ascii_alphanumeric() || ch == '_',
            Self::NonWord => !(ch.is_ascii_alphanumeric() || ch == '_'),
            Self::Space => ch.is_whitespace(),
            Self::NonSpace => !ch.is_whitespace(),
            Self::Class { negated, ranges } => {
                let hit = ranges.iter().any(|(lo, hi)| (*lo..=*hi).contains(&ch));
                if *negated { !hit } else { hit }
            }
        }
    }
}

#[derive(Clone)]
enum NfaState {
    Match,
    EndAnchor(usize),
    Char(CharMatcher, usize),
    Split(usize, usize),
    Epsilon(usize),
}

struct RegexNfa {
    states: Vec<NfaState>,
    start: usize,
    anchored_start: bool,
}

fn root_number_complete_at_eof(root: &GrammarSchema, input: &[u8]) -> bool {
    if !matches!(
        input.iter().find(|byte| !byte.is_ascii_whitespace()),
        Some(b'-' | b'0'..=b'9')
    ) {
        return false;
    }
    let mut terminated = Zeroizing::new(Vec::with_capacity(input.len() + 1));
    terminated.extend_from_slice(input);
    terminated.push(b' ');
    root.status(&terminated) == Ok(Status::Complete)
}

impl RegexNfa {
    fn matches(&self, text: &str, complete: bool, allow_partial: bool) -> bool {
        let mut current = vec![false; self.states.len()];
        let mut next = vec![false; self.states.len()];
        let mut stack = Vec::new();
        self.add_epsilon(self.start, &mut current, &mut stack);
        let mut matched_anywhere = self.has_accept(&current, true);
        let mut matched_unanchored_end = self.has_accept(&current, false);
        for ch in text.chars() {
            if !self.anchored_start {
                self.add_epsilon(self.start, &mut current, &mut stack);
            }
            next.fill(false);
            let mut alive = false;
            for (idx, active) in current.iter().copied().enumerate() {
                if !active {
                    continue;
                }
                if let NfaState::Char(matcher, target) = &self.states[idx]
                    && matcher.matches(ch)
                {
                    self.add_epsilon(*target, &mut next, &mut stack);
                    alive = true;
                }
            }
            std::mem::swap(&mut current, &mut next);
            if self.has_accept(&current, false) {
                matched_anywhere = true;
                matched_unanchored_end = true;
            }
            if !complete && !alive && !matched_unanchored_end && self.anchored_start {
                return false;
            }
        }
        if complete {
            return self.has_accept(&current, true) || (!self.anchored_start && matched_anywhere);
        }
        if matched_unanchored_end || !self.anchored_start {
            return true;
        }
        let can_consume_more = current
            .iter()
            .enumerate()
            .any(|(idx, &active)| active && matches!(self.states[idx], NfaState::Char(_, _)));
        if allow_partial {
            return can_consume_more;
        }
        can_consume_more || self.has_accept(&current, true)
    }

    fn add_epsilon(&self, start: usize, set: &mut [bool], stack: &mut Vec<usize>) {
        stack.push(start);
        while let Some(idx) = stack.pop() {
            if set[idx] {
                continue;
            }
            set[idx] = true;
            match self.states[idx] {
                NfaState::Split(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                NfaState::Epsilon(target) => stack.push(target),
                _ => {}
            }
        }
    }

    fn has_accept(&self, set: &[bool], at_end: bool) -> bool {
        let mut stack = Vec::new();
        for (idx, &active) in set.iter().enumerate() {
            if !active {
                continue;
            }
            match self.states[idx] {
                NfaState::Match => return true,
                NfaState::EndAnchor(target) if at_end => stack.push(target),
                _ => {}
            }
        }
        let mut visited = vec![false; self.states.len()];
        while let Some(idx) = stack.pop() {
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            match self.states[idx] {
                NfaState::Match => return true,
                NfaState::Split(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                NfaState::Epsilon(target) => stack.push(target),
                NfaState::EndAnchor(target) if at_end => stack.push(target),
                _ => {}
            }
        }
        false
    }
}

struct RegexCompiler {
    chars: Zeroizing<Vec<char>>,
    pos: usize,
    states: Vec<NfaState>,
}

fn compile_regex(pattern: &str) -> Result<RegexNfa, ()> {
    let mut chars = Zeroizing::new(Vec::with_capacity(pattern.chars().count()));
    chars.extend(pattern.chars());
    let mut compiler = RegexCompiler {
        chars,
        pos: 0,
        states: Vec::new(),
    };
    let anchored_start = if compiler.peek() == Some('^') {
        compiler.pos += 1;
        true
    } else {
        false
    };
    let (start, end) = compiler.parse_alt(0)?;
    if compiler.pos != compiler.chars.len() {
        return Err(());
    }
    let accept = compiler.push(NfaState::Match)?;
    compiler.patch(end, accept);
    Ok(RegexNfa {
        states: compiler.states,
        start,
        anchored_start,
    })
}

impl RegexCompiler {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn push(&mut self, state: NfaState) -> Result<usize, ()> {
        if self.states.len() >= MAX_REGEX_NODES {
            return Err(());
        }
        let id = self.states.len();
        self.states.push(state);
        Ok(id)
    }

    fn patch(&mut self, state: usize, target: usize) {
        match &mut self.states[state] {
            NfaState::Epsilon(out) | NfaState::EndAnchor(out) | NfaState::Char(_, out) => {
                *out = target;
            }
            NfaState::Split(_, _) | NfaState::Match => {}
        }
    }

    fn parse_alt(&mut self, depth: usize) -> Result<(usize, usize), ()> {
        if depth > 32 {
            return Err(());
        }
        let (mut left_start, mut left_end) = self.parse_concat(depth + 1)?;
        while self.peek() == Some('|') {
            self.pos += 1;
            let (right_start, right_end) = self.parse_concat(depth + 1)?;
            let split = self.push(NfaState::Split(left_start, right_start))?;
            let join = self.push(NfaState::Epsilon(0))?;
            self.patch(left_end, join);
            self.patch(right_end, join);
            left_start = split;
            left_end = join;
        }
        Ok((left_start, left_end))
    }

    fn parse_concat(&mut self, depth: usize) -> Result<(usize, usize), ()> {
        let mut head: Option<(usize, usize)> = None;
        while let Some(ch) = self.peek() {
            if matches!(ch, '|' | ')') {
                break;
            }
            let atom = self.parse_quantified(depth)?;
            head = Some(match head {
                None => atom,
                Some((start, end)) => {
                    self.patch(end, atom.0);
                    (start, atom.1)
                }
            });
        }
        match head {
            Some(pair) => Ok(pair),
            None => {
                let eps = self.push(NfaState::Epsilon(0))?;
                Ok((eps, eps))
            }
        }
    }

    fn parse_quantified(&mut self, depth: usize) -> Result<(usize, usize), ()> {
        let atom_start_pos = self.pos;
        let (start, end) = self.parse_atom(depth)?;
        let atom_end_pos = self.pos;
        match self.peek() {
            Some('*') => {
                self.pos += 1;
                let join = self.push(NfaState::Epsilon(0))?;
                let split = self.push(NfaState::Split(start, join))?;
                self.patch(end, split);
                Ok((split, join))
            }
            Some('+') => {
                self.pos += 1;
                let join = self.push(NfaState::Epsilon(0))?;
                let split = self.push(NfaState::Split(start, join))?;
                self.patch(end, split);
                Ok((start, join))
            }
            Some('?') => {
                self.pos += 1;
                let join = self.push(NfaState::Epsilon(0))?;
                let split = self.push(NfaState::Split(start, join))?;
                self.patch(end, join);
                Ok((split, join))
            }
            Some('{') => {
                let saved = self.pos;
                if let Ok((min, max)) = self.parse_brace_bounds() {
                    if min > MAX_REGEX_REPEAT || max.is_some_and(|m| m > MAX_REGEX_REPEAT) {
                        return Err(());
                    }
                    let slice = Zeroizing::new(self.chars[atom_start_pos..atom_end_pos].to_vec());
                    let mut out_start = None;
                    let mut out_end = None;
                    let link_pair = |states: &mut Vec<NfaState>,
                                     pair: (usize, usize),
                                     s: &mut Option<usize>,
                                     e: &mut Option<usize>| {
                        if let Some(prev_end) = *e {
                            match &mut states[prev_end] {
                                NfaState::Char(_, next)
                                | NfaState::Epsilon(next)
                                | NfaState::EndAnchor(next) => *next = pair.0,
                                NfaState::Split(_, _) | NfaState::Match => {}
                            }
                        } else {
                            *s = Some(pair.0);
                        }
                        *e = Some(pair.1);
                    };
                    if min > 0 {
                        link_pair(&mut self.states, (start, end), &mut out_start, &mut out_end);
                        for _ in 1..min {
                            let clone = self.recompile_slice(&slice, depth)?;
                            link_pair(&mut self.states, clone, &mut out_start, &mut out_end);
                        }
                    } else if max == Some(0) {
                        let eps = self.push(NfaState::Epsilon(0))?;
                        return Ok((eps, eps));
                    }
                    match max {
                        None => {
                            let loop_atom = if min == 0 {
                                (start, end)
                            } else {
                                self.recompile_slice(&slice, depth)?
                            };
                            let join = self.push(NfaState::Epsilon(0))?;
                            let split = self.push(NfaState::Split(loop_atom.0, join))?;
                            self.patch(loop_atom.1, split);
                            link_pair(
                                &mut self.states,
                                (split, join),
                                &mut out_start,
                                &mut out_end,
                            );
                        }
                        Some(hi) => {
                            let extras = hi.saturating_sub(min);
                            for idx in 0..extras {
                                let opt_atom = if min == 0 && idx == 0 {
                                    (start, end)
                                } else {
                                    self.recompile_slice(&slice, depth)?
                                };
                                let join = self.push(NfaState::Epsilon(0))?;
                                let split = self.push(NfaState::Split(opt_atom.0, join))?;
                                self.patch(opt_atom.1, join);
                                link_pair(
                                    &mut self.states,
                                    (split, join),
                                    &mut out_start,
                                    &mut out_end,
                                );
                            }
                        }
                    }
                    if let (Some(s), Some(e)) = (out_start, out_end) {
                        return Ok((s, e));
                    }
                    let eps = self.push(NfaState::Epsilon(0))?;
                    Ok((eps, eps))
                } else {
                    self.pos = saved;
                    Ok((start, end))
                }
            }
            _ => Ok((start, end)),
        }
    }

    fn recompile_slice(&mut self, slice: &[char], depth: usize) -> Result<(usize, usize), ()> {
        let saved_chars = std::mem::replace(&mut self.chars, Zeroizing::new(slice.to_vec()));
        let saved_pos = std::mem::replace(&mut self.pos, 0);
        let result = self.parse_atom(depth + 1);
        self.chars = saved_chars;
        self.pos = saved_pos;
        result
    }

    fn parse_brace_bounds(&mut self) -> Result<(usize, Option<usize>), ()> {
        self.pos += 1;
        let min = self.parse_digits()?;
        match self.peek() {
            Some('}') => {
                self.pos += 1;
                Ok((min, Some(min)))
            }
            Some(',') => {
                self.pos += 1;
                if self.peek() == Some('}') {
                    self.pos += 1;
                    Ok((min, None))
                } else {
                    let max = self.parse_digits()?;
                    if self.peek() != Some('}') || max < min {
                        return Err(());
                    }
                    self.pos += 1;
                    Ok((min, Some(max)))
                }
            }
            _ => Err(()),
        }
    }

    fn parse_digits(&mut self) -> Result<usize, ()> {
        let start = self.pos;
        let mut value = 0usize;
        while let Some(ch) = self.peek()
            && ch.is_ascii_digit()
        {
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add((ch as u8 - b'0') as usize))
                .ok_or(())?;
            self.pos += 1;
        }
        if self.pos == start {
            return Err(());
        }
        Ok(value)
    }

    fn parse_atom(&mut self, depth: usize) -> Result<(usize, usize), ()> {
        let ch = self.peek().ok_or(())?;
        match ch {
            '(' => {
                self.pos += 1;
                if self.peek() == Some('?') {
                    self.pos += 1;
                    if self.peek() != Some(':') {
                        return Err(());
                    }
                    self.pos += 1;
                }
                let inner = self.parse_alt(depth + 1)?;
                if self.peek() != Some(')') {
                    return Err(());
                }
                self.pos += 1;
                Ok(inner)
            }
            '$' => {
                self.pos += 1;
                let node = self.push(NfaState::EndAnchor(0))?;
                Ok((node, node))
            }
            '.' => {
                self.pos += 1;
                let node = self.push(NfaState::Char(CharMatcher::Any, 0))?;
                Ok((node, node))
            }
            '[' => {
                let matcher = self.parse_class()?;
                let node = self.push(NfaState::Char(matcher, 0))?;
                Ok((node, node))
            }
            '\\' => {
                let matcher = self.parse_escape()?;
                let node = self.push(NfaState::Char(matcher, 0))?;
                Ok((node, node))
            }
            '^' => {
                self.pos += 1;
                let eps = self.push(NfaState::Epsilon(0))?;
                Ok((eps, eps))
            }
            other => {
                self.pos += 1;
                let node = self.push(NfaState::Char(CharMatcher::Literal(other), 0))?;
                Ok((node, node))
            }
        }
    }

    fn parse_escape(&mut self) -> Result<CharMatcher, ()> {
        self.pos += 1;
        let ch = self.peek().ok_or(())?;
        self.pos += 1;
        Ok(match ch {
            'd' => CharMatcher::Digit,
            'D' => CharMatcher::NonDigit,
            'w' => CharMatcher::Word,
            'W' => CharMatcher::NonWord,
            's' => CharMatcher::Space,
            'S' => CharMatcher::NonSpace,
            'n' => CharMatcher::Literal('\n'),
            'r' => CharMatcher::Literal('\r'),
            't' => CharMatcher::Literal('\t'),
            '0'..='9' => return Err(()),
            other => CharMatcher::Literal(other),
        })
    }

    fn parse_class(&mut self) -> Result<CharMatcher, ()> {
        self.pos += 1;
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Zeroizing::new(Vec::new());
        while let Some(ch) = self.peek() {
            if ch == ']' && !ranges.is_empty() {
                self.pos += 1;
                return Ok(CharMatcher::Class { negated, ranges });
            }
            crate::contracts::reserve_sensitive(&mut ranges, 4);
            let first = if ch == '\\' {
                self.pos += 1;
                let esc = self.peek().ok_or(())?;
                self.pos += 1;
                match esc {
                    'd' => {
                        ranges.push(('0', '9'));
                        continue;
                    }
                    'w' => {
                        ranges.push(('0', '9'));
                        ranges.push(('A', 'Z'));
                        ranges.push(('a', 'z'));
                        ranges.push(('_', '_'));
                        continue;
                    }
                    's' => {
                        for ws in [' ', '\t', '\r', '\n'] {
                            ranges.push((ws, ws));
                        }
                        continue;
                    }
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                }
            } else {
                self.pos += 1;
                ch
            };
            if self.peek() == Some('-')
                && self
                    .chars
                    .get(self.pos + 1)
                    .is_some_and(|next| *next != ']')
            {
                self.pos += 1;
                let end = self.parse_class_char()?;
                if end < first {
                    return Err(());
                }
                ranges.push((first, end));
            } else {
                ranges.push((first, first));
            }
        }
        Err(())
    }

    fn parse_class_char(&mut self) -> Result<char, ()> {
        let ch = self.peek().ok_or(())?;
        self.pos += 1;
        if ch != '\\' {
            return Ok(ch);
        }
        let esc = self.peek().ok_or(())?;
        self.pos += 1;
        Ok(match esc {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            other => other,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::cell::Cell;

    thread_local! {
        pub(super) static ROOT_PASSES: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn date_format_checks_the_gregorian_calendar_only_when_requested() {
        let date = json!({"type":"string", "format":"date"});
        for year in [
            0, 1, 4, 100, 400, 1582, 1900, 1999, 2000, 2024, 2100, 2400, 9999,
        ] {
            let leap = [0, 4, 400, 2000, 2024, 2400].contains(&year);
            let months = [
                31,
                if leap { 29 } else { 28 },
                31,
                30,
                31,
                30,
                31,
                31,
                30,
                31,
                30,
                31,
            ];
            for (index, days) in months.into_iter().enumerate() {
                for day in [0, 1, days, days + 1] {
                    let doc = format!(r#""{year:04}-{:02}-{day:02}""#, index + 1);
                    let state = GrammarState::new(&date, &doc);
                    assert_eq!(state.is_complete(), (1..=days).contains(&day), "{doc}");
                }
            }
        }
        for doc in [
            r#""100-01-01""#,
            r#""12345-01-01""#,
            r#""2031-1-01""#,
            r#""1990-00-01""#,
            r#""2012-13-10""#,
            r#""2012-01-1""#,
            r#""1999-12-31T07:00Z""#,
            r#""2023/03/17""#,
            r#""２０２０-12-12""#,
        ] {
            assert!(!GrammarState::new(&date, doc).is_complete(), "{doc}");
            assert!(
                GrammarState::new(&json!({"type":"string"}), doc).is_complete(),
                "{doc}"
            );
            assert!(
                GrammarState::new(&json!({"format":"custom"}), doc).is_complete(),
                "{doc}"
            );
        }
        assert!(GrammarState::new(&json!({"format":"date"}), "null").is_complete());
    }

    #[test]
    fn date_masks_prune_impossible_prefixes_and_keep_escaped_digits() {
        let date = json!({"properties":{"when":{"type":"string","format":"date"}}});
        let doc = r#"{"when":"1\u0039\u0039\u0036\u002D02-\u0032\u0039"}"#;
        for end in 0..=doc.len() {
            assert!(validate_prefix(&date, &doc.as_bytes()[..end]), "{end}");
        }
        assert!(GrammarState::new(&date, doc).is_complete());
        let start = GrammarState::new(&date, r#"{"when":"1900-02-"#);
        let pieces = [
            ("0", true),
            ("00", false),
            ("2", true),
            ("3", false),
            ("4", false),
            ("28", true),
            ("29", false),
            (r#"28"}"#, true),
            (r#"29"}"#, false),
            (r#"2\u0038"}"#, true),
            (r#"2\u0039"#, false),
            (r#"\u003"#, true),
            (r#"\u002"#, false),
            (r#"\uD8"#, false),
            (r#"28\"#, false),
            ("28 ", false),
            (r#"""#, false),
            (r#"あ"#, false),
        ];
        let vocab = GrammarVocab::new(pieces.iter().map(|(v, _)| v.as_bytes().to_vec()).collect());
        let mask = MaskBuilder::new(&vocab).build_for_sampling(&start, &[]);
        for (id, (piece, accepts)) in pieces.into_iter().enumerate() {
            assert_eq!(mask_allows(&mask, id), accepts, "{piece}");
            assert_eq!(start.advance(piece.as_bytes()).is_ok(), accepts, "{piece}");
        }
        for impossible in [
            r#"{"when":"0010-2"#,
            r#"{"when":"0010-11-31"#,
            r#"{"when":"0010-00"#,
            r#"{"when":"1234\u003"#,
        ] {
            assert!(
                !validate_prefix(&date, impossible.as_bytes()),
                "{impossible}"
            );
        }
    }

    #[test]
    fn required_keys_reserve_the_last_available_properties() {
        let schema = json!({"properties":{"id":true,"tag":true,"tag𝄞":true,"notes":true},
            "required":["id","tag𝄞"],"maxProperties":2,"additionalProperties":false});
        let state = GrammarState::new(&schema, r#"{"\u0069d":0,""#);
        let vocab = GrammarVocab::new(
            ["tag", "tag𝄞", r#"tag\uD834\uDD1E":0}"#, "n", "i", "tag\""]
                .map(|piece| piece.as_bytes().to_vec())
                .into(),
        );
        let mask = MaskBuilder::new(&vocab).build(&state);
        for (id, allowed) in [true, true, true, false, false, false]
            .into_iter()
            .enumerate()
        {
            assert_eq!(mask_allows(&mask, id), allowed, "piece {id}");
        }
        assert!(!validate_prefix(&schema, br#"{"id":0,"tag""#));
        assert!(validate_prefix(&schema, br#"{"tag\uD834\uDD1E":1,"id":0}"#));
    }

    #[test]
    fn impossible_property_sets_block_only_objects() {
        for schema in [
            json!({"additionalProperties":false, "required":["x"]}),
            json!({"properties":{"x":false}, "required":["x"]}),
            json!({"required":["x","y"], "maxProperties":1}),
            json!({"additionalProperties":false, "properties":{"x":true,"y":false}, "minProperties":2}),
        ] {
            assert!(!validate_prefix(&schema, b"{"), "{schema}");
            assert!(validate_prefix(&schema, b"null"));
        }
    }

    #[test]
    fn an_unpaired_surrogate_cannot_close_as_a_replacement_key() {
        let schema = json!({"additionalProperties":false, "properties":{"�":true,"𝄞":true}});
        assert!(validate_prefix(&schema, br#"{"\uD834"#));
        assert!(!validate_prefix(&schema, br#"{"\uD834""#));
        assert!(validate_prefix(
            &schema,
            br#"{"\uFFFD":1,"\uD834\uDD1E":2}"#
        ));
    }

    #[test]
    fn closed_object_key_prefixes_cannot_enter_dead_ends() {
        let schema = json!({"type":"object","additionalProperties":false,
            "properties":{"reasons":{"type":"array"},"result":{},"verdict":{},"disabled":false}});
        let state = GrammarState::new(&schema, r#"{"rea"#);
        let vocab = GrammarVocab::new(
            [
                r#"soning"#,
                r#"sons":["one"],"rea"#,
                r#"sons":["one"],"res"#,
                "so",
                "sons",
                r#"sons."#,
                r#"sons":["item"]}"#,
                r#"sons":["one"],"d"#,
            ]
            .into_iter()
            .map(|p| p.as_bytes().to_vec())
            .collect(),
        );
        let mask = MaskBuilder::new(&vocab).build(&state);
        for (index, allowed) in [false, false, true, true, true, false, true, false]
            .into_iter()
            .enumerate()
        {
            assert_eq!(mask_allows(&mask, index), allowed, "piece {index}");
        }
        for invalid in [
            r#"{"reasoning"#,
            r#"{"reasons":["x"],"reas"#,
            r#"{"... " "#,
            r#"{"d"#,
        ] {
            assert!(!validate_prefix(&schema, invalid.as_bytes()), "{invalid}");
        }
        assert!(validate_prefix(
            &json!({"type":"object"}),
            br#"{"reasoning"#
        ));
        let branches = json!({"anyOf":[schema,{"type":"object","additionalProperties":false,"properties":{"other":true}}]});
        assert!(validate_prefix(&branches, br#"{"ot"#));
        assert!(!validate_prefix(&branches, br#"{"reaS"#));
    }

    #[test]
    fn closed_keys_preserve_exact_partial_utf8_and_escape_paths() {
        let schema = json!({"additionalProperties":false,"properties":{"résumé":true,"𝄞":true,"a\"b\\c\n":true,"":true}});
        for doc in [
            r#"{"résumé":1}"#,
            r#"{"r\u00e9sum\u00E9":1}"#,
            r#"{"𝄞":1}"#,
            r#"{"\ud834\uDD1E":1}"#,
            r#"{"a\"b\\c\n":1}"#,
            r#"{"a\u0022b\u005cc\u000a":1}"#,
            r#"{"":1}"#,
        ] {
            for end in 0..=doc.len() {
                assert!(
                    validate_prefix(&schema, &doc.as_bytes()[..end]),
                    "{doc} offset {end}"
                );
            }
        }
        for bad in [
            br#"{"r\u00f"#.as_slice(),
            br#"{"\uD835"#,
            br#"{"\uD834\uDE"#,
            br#"{"r\\"#,
            r#"{"résumé\"#.as_bytes(),
            b"{\"r\xc4",
            b"{\"\xf1",
        ] {
            assert!(!validate_prefix(&schema, bad), "{bad:?}");
        }
    }
    #[test]
    fn composed_schemas_enforce_siblings_and_each_other() {
        for keyword in ["anyOf", "oneOf", "allOf"] {
            let schema = json!({"type":"object", "required":["x"], (keyword):[{"required":["y"]}]});
            assert!(!validate_prefix(&schema, b"t"), "{keyword}");
            assert!(!GrammarState::new(&schema, r#"{"y":1}"#).is_complete());
            assert!(!GrammarState::new(&schema, r#"{"x":1}"#).is_complete());
            assert!(GrammarState::new(&schema, r#"{"x":1,"y":2}"#).is_complete());
            let schema = json!({"maxLength":1, (keyword):[{"type":"string"}]});
            let state = GrammarState::new(&schema, r#""a"#);
            let vocab = GrammarVocab::new(vec![b"b".to_vec(), b"\"".to_vec()]);
            let mask = MaskBuilder::new(&vocab).build(&state);
            assert!(!mask_allows(&mask, 0));
            assert!(mask_allows(&mask, 1));
        }
        let schema = json!({"type":"string", "allOf":[{"const":"ab"}]});
        let state = GrammarState::new(&schema, r#""a"#);
        let vocab = GrammarVocab::new(vec![b"b".to_vec(), b"c".to_vec()]);
        let mask = MaskBuilder::new(&vocab).build(&state);
        assert!(mask_allows(&mask, 0));
        assert!(!mask_allows(&mask, 1));
        let schema = json!({"anyOf":[{"minimum":1}], "oneOf":[{"maximum":2},{"minimum":4}], "allOf":[{"maximum":5}]});
        for (number, valid) in [
            ("0", false),
            ("2", true),
            ("3", false),
            ("5", true),
            ("6", false),
        ] {
            assert_eq!(GrammarState::new(&schema, number).is_complete(), valid);
        }
    }

    #[test]
    fn unique_items_compare_values_independent_of_object_key_order() {
        let schema = json!({"uniqueItems":true});
        assert!(!validate_prefix(
            &schema,
            br#"[{"a":1,"b":2},{"b":2,"a":1}]"#
        ));
        assert!(!validate_prefix(
            &schema,
            br#"[[{"x":1,"y":2}],[{"y":2,"x":1}]]"#
        ));
        assert!(validate_prefix(
            &schema,
            br#"[{"a":1,"b":2},{"b":1,"a":2}]"#
        ));
        assert!(validate_prefix(&schema, b"[[1,2],[2,1]]"));
    }

    #[test]
    fn ordinary_text_numbers_and_spaces_do_not_reparse_the_document_per_byte() {
        for (prefix, pieces) in [
            (
                r#"{"title":"words "#,
                (0..1024).map(|i| format!("word{i}")).collect::<Vec<_>>(),
            ),
            (
                r#"{"values":[1,2,3,4"#,
                (0..1024).map(|i| i.to_string()).collect(),
            ),
            (
                r#"{"values":[1,2,3]"#,
                (1..128).map(|i| " ".repeat(i)).collect(),
            ),
        ] {
            let state = GrammarState::new_scoped(&json!(true), prefix, 19, true);
            let vocab = GrammarVocab::new(pieces.into_iter().map(String::into_bytes).collect());
            ROOT_PASSES.set(0);
            let mask = MaskBuilder::new(&vocab).build(&state);
            assert_eq!(
                mask.iter()
                    .map(|word| word.count_ones() as usize)
                    .sum::<usize>(),
                vocab.vocab_size()
            );
            let passes = ROOT_PASSES.get();
            assert!(passes <= 2, "{passes} root parses for {prefix}");
        }
    }

    #[test]
    fn grammar_cache_shares_one_immutable_copy_and_releases_it_on_purge() {
        let cache = MaskCache::new(4);
        let schema = json!({"type":"string"});
        let state = GrammarState::new_scoped(&schema, r#""transcript"#, 75, false);
        let mask = || Arc::new(Zeroizing::new(vec![1]));
        cache.get_or_build(&state, mask);
        let address = state.prefix().as_ptr();
        let retained = Arc::downgrade(&state.prefix);
        let next = state.advance(b"s").unwrap();
        assert_eq!(state.prefix(), br#""transcript"#);
        assert_eq!(next.prefix(), br#""transcripts"#);
        {
            let inner = cache.inner.read().unwrap();
            let (key, index) = inner.index.get_key_value(&state).unwrap();
            assert_eq!(key.prefix().as_ptr(), address);
            assert_eq!(
                inner.slots[*index]
                    .state
                    .as_ref()
                    .unwrap()
                    .prefix()
                    .as_ptr(),
                address
            );
        }
        let private = GrammarState::new_scoped(&schema, r#""other"#, 75, true);
        cache.get_or_build(&private, mask);
        assert_eq!(cache.len(), 1);
        assert!(!cache.contains(&private));
        drop(state);
        assert!(retained.upgrade().is_some());
        assert_eq!(cache.purge_partition(76), 0);
        assert_eq!(cache.purge_partition(75), 1);
        assert!(cache.is_empty());
        assert!(retained.upgrade().is_none());
        assert_eq!(next.prefix(), br#""transcripts"#);
    }

    #[test]
    fn minimum_string_lengths_do_not_reparse_a_document_for_every_quoted_token() {
        let schema = json!({"items":{"type":"string","minLength":5,"maxLength":9}});
        let pieces = (0..1024)
            .map(|n| format!(r#"p{n:04}""#))
            .chain(
                [
                    r#"""#,
                    r#"x""#,
                    r#"雪""#,
                    r#"\n""#,
                    r#"\u0051""#,
                    r#"n\"""#,
                    r#"x\uD812\uDCAF""#,
                ]
                .map(str::to_owned),
            )
            .collect::<Vec<_>>();
        let vocab = GrammarVocab::new(pieces.iter().map(|p| p.as_bytes().to_vec()).collect());
        for prefix in [
            r#"[""#,
            r#"["ab"#,
            r#"["雪éxx"#,
            r#"["x\nx\t"#,
            r#"["\uD834\uDD1Eabc"#,
            r#"["abcde"#,
        ] {
            let state = GrammarState::new(&schema, prefix);
            ROOT_PASSES.set(0);
            let mask = MaskBuilder::new(&vocab).build(&state);
            let passes = ROOT_PASSES.get();
            assert!(passes < 50, "{passes} root parses for {prefix}");
            for (id, piece) in pieces.iter().enumerate() {
                assert_eq!(
                    mask_allows(&mask, id),
                    state.advance(piece.as_bytes()).is_ok(),
                    "{prefix} {piece}"
                );
            }
        }
    }

    #[test]
    fn closed_keys_skip_impossible_first_bytes_before_reparsing_the_document() {
        let schema = json!({"type":"object","additionalProperties":false,
            "properties":{"greeting":{"type":"string"},"greeted":true,"gone":true,"résumé":true,"雪":true}});
        let pieces = (0..=255u8)
            .map(|b| vec![b])
            .chain(
                [r#"\u0067"#, r#"\u0072"#, r#"\u96ea"#, r#"é"#, r#"ing":"#]
                    .map(|p| p.as_bytes().to_vec()),
            )
            .collect::<Vec<_>>();
        let vocab = GrammarVocab::new(pieces.clone());
        for prefix in [
            r#"{"greeting":"hello", ""#,
            r#"{"greet"#,
            r#"{"r"#,
            r#"{"gone"#,
        ] {
            let state = GrammarState::new(&schema, prefix);
            ROOT_PASSES.set(0);
            let mask = MaskBuilder::new(&vocab).build(&state);
            let passes = ROOT_PASSES.get();
            assert!(passes < 40, "{passes} root parses for {prefix}");
            for (id, piece) in pieces.iter().enumerate() {
                assert_eq!(
                    mask_allows(&mask, id),
                    state.advance(piece).is_ok(),
                    "{prefix} {piece:?}"
                );
            }
        }
    }

    #[test]
    fn strings_only_recheck_the_document_across_structural_boundaries() {
        let plain = json!({"items": {"type":"string"}});
        let intersection =
            json!({"allOf":[{"items":{"type":"string"}},{"items":{"maxLength":10}}]});
        let restricted = json!({"items":{"enum":["abcd","abbc","abb"]}});
        let text = (0..500).map(|i| format!("a{i}")).collect::<Vec<_>>();
        let edges = (0..500)
            .flat_map(|i| [format!(r#"{i}""#), format!(r#"{i}\n"#)])
            .collect::<Vec<_>>();
        for (schema, pieces) in [
            (&plain, &edges),
            (&intersection, &text),
            (&restricted, &text),
        ] {
            let state = GrammarState::new_scoped(schema, r#"["a"#, 12, true);
            let vocab = GrammarVocab::new(
                pieces
                    .iter()
                    .map(|piece| piece.as_bytes().to_owned())
                    .collect(),
            );
            ROOT_PASSES.set(0);
            let mask = MaskBuilder::new(&vocab).build(&state);
            let passes = ROOT_PASSES.get();
            assert!(passes <= 2, "{passes} root parses for {schema}");
            for (id, piece) in pieces.iter().enumerate() {
                assert_eq!(
                    mask_allows(&mask, id),
                    state.advance(piece.as_bytes()).is_ok()
                );
            }
        }
    }

    #[test]
    fn an_open_unicode_escape_pair_keeps_the_character_budget_for_ordinary_text() {
        let schema = json!({"maxLength":2});
        let state = GrammarState::new_scoped(&schema, r#""\uD83D"#, 23, true);
        let (_, next) = state.schema.scan(state.prefix()).unwrap();
        assert!(matches!(
            next,
            Continuation::String(StringRun { remaining: 1, .. })
        ));
        let pieces = [
            r#"\uDE00a"#,
            r#"\uDE00ab"#,
            "ab",
            "z",
            "é",
            r#"\n"#,
            r#"\n\""#,
            r#"\u"#,
        ];
        let vocab = GrammarVocab::new(
            pieces
                .iter()
                .map(|piece| piece.as_bytes().to_owned())
                .collect(),
        );
        let mask = MaskBuilder::new(&vocab).build(&state);
        for (id, piece) in pieces.iter().enumerate() {
            assert_eq!(
                mask_allows(&mask, id),
                state.advance(piece.as_bytes()).is_ok()
            );
        }
    }

    #[test]
    fn every_piece_matches_stepwise_validation_across_string_and_structure_boundaries() {
        let mut pieces = (0..=255).map(|byte| vec![byte]).collect::<Vec<_>>();
        pieces.extend(
            [
                b"".as_slice(),
                b" ",
                b"  \n",
                b"\r\n:",
                b" \t{",
                b"\"\n",
                b"\\",
                b"\\na",
                b"\\uD83D",
                b"\\uDE00",
                b"\\u0000a",
                b"\\u00",
                b"\xc2\\",
                b"\xc0\\",
                b"\x80\x80",
                b"\xf0\x9f",
                b"\x80\\n",
                "𝄞".as_bytes(),
                "é".as_bytes(),
                b"abc",
                b".\",",
                b"\\\"hi",
                b"1e-03",
                b"01",
                b"1256",
                b".3,",
                b"5.0] ",
                b"e+",
                b"E3",
                b" 1",
                b"00",
                b"true",
                b"true}",
                b"false ",
                b"null",
                br#""}"#,
                br#""]}"#,
                br#"",""#,
                br#"","x""#,
                br#""ab""#,
                br#"":[]"#,
                br#"x":1"#,
                br#"a":""#,
                br#"\"","#,
                br#"{"x""#,
                br#"[],""#,
                br#"{"#,
                br#"{"a""#,
                br#"x":[]"#,
                br#"a":{}"#,
                br#"true,""#,
                b" //",
                b"</s>",
            ]
            .into_iter()
            .map(<[u8]>::to_vec),
        );
        let vocab = GrammarVocab::new(pieces.clone());
        let builder = MaskBuilder::new(&vocab);
        let cases: Vec<(Value, &[u8])> = vec![
            (json!(true), b""),
            (json!(true), br#"{"a":1,""#),
            (json!(true), br#"{"a":1,"a"#),
            (json!(true), b"\"\\"),
            (json!(true), br#""\u01"#),
            (json!(true), br#""\uD83D"#),
            (json!(true), b"\"a\xf0\x9f"),
            (json!(true), b"\"a\xe0"),
            (json!(true), b"\"a\xed"),
            (json!(true), b"\"a\xf4"),
            (json!(true), b"\"a\xc2\\"),
            (json!(true), b"\"a\xc2\\u00"),
            (json!(true), b"\"a\xff"),
            (json!({"maxLength":2,"minLength":1}), br#""\uD83D"#),
            (json!({"maxLength":1}), b"\"x"),
            (json!({"maxLength":1}), b"\""),
            (json!({"enum":["ab","abc","x"]}), b"\"a"),
            (json!({"pattern":"^[a-z]+$"}), b"\"a"),
            (
                json!({"$defs":{"s":{"type":"string"}},"items":{"$ref":"#/$defs/s"}}),
                br#"["word"#,
            ),
            (json!({"uniqueItems":true,"maxItems":2}), br#"["x",""#),
            (json!({"items":{"type":"integer","minimum":10}}), b"[1"),
            (json!({"type":"number","maximum":15}), b"1"),
            (json!({"type":"number","minimum":10}), b"0"),
            (json!({"type":"number"}), b"-"),
            (json!({"type":"number"}), b"-0."),
            (json!({"type":"number"}), b"-0.1e"),
            (json!({"type":"number"}), b"-0.1e-"),
            (json!({"type":"number"}), b"-0.1e-2"),
            (
                json!({"anyOf":[{"type":"string"},{"const":"ab"}]}),
                br#""a"#,
            ),
            (
                json!({"oneOf":[{"type":"string"},{"const":"ab"}]}),
                br#""a"#,
            ),
            (
                json!({"allOf":[{"type":"string"},{"maxLength":2}]}),
                br#""a"#,
            ),
            (
                json!({"type":"object","additionalProperties":false,"properties":{"x":{"type":"array"}}}),
                br#"{"x"#,
            ),
            (
                json!({"type":"object","additionalProperties":false,"properties":{"x":{"type":"array"}}}),
                br#"{"x":"#,
            ),
            (json!({"type":"array","maxItems":0}), b"["),
            (json!({"type":"object","maxProperties":0}), b"{"),
            (json!(true), b"[true, null,"),
            (json!(true), b"true "),
            (json!(false), b""),
        ];
        for (schema, prefix) in cases {
            let state = GrammarState::from_bytes(&schema, prefix);
            let eos = pieces.len() - 1;
            let mask = builder.build_with_eos(&state, &[eos as u32, u32::MAX]);
            for (id, piece) in pieces.iter().enumerate() {
                let expected = if id == eos {
                    state.is_complete()
                } else {
                    !piece.is_empty()
                        && state.schema.status(prefix).is_ok()
                        && (1..=piece.len()).all(|end| state.advance(&piece[..end]).is_ok())
                };
                assert_eq!(
                    mask_allows(&mask, id),
                    expected,
                    "{schema} {prefix:?} {piece:?}"
                );
            }
        }
    }
}
