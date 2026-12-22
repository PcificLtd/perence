mod official;

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;
use zeroize::{Zeroize, Zeroizing};

use crate::contracts::{extend_sensitive, reserve_sensitive};

use crate::model_config::VOCAB;

const DEFAULT_SPECIAL_TOKENS: usize = 1_000;
const PARALLEL_THRESHOLD_BYTES: usize = 16 * 1024;
const PARALLEL_TARGET_CHUNK_BYTES: usize = 8 * 1024;
const MAX_PARALLEL_CHUNKS: usize = 8;
const NONE_NODE: usize = usize::MAX;
const NO_TRIE_NODE: u32 = u32::MAX;

#[derive(Default)]
struct BpeScratch {
    prev: Vec<usize>,
    next: Vec<usize>,
    start: Vec<usize>,
    end: Vec<usize>,
    alive: Vec<bool>,
    version: Vec<u32>,
    heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>>,
}

thread_local! {
    static BPE_SCRATCH: RefCell<BpeScratch> = RefCell::new(BpeScratch::default());
}

#[derive(Debug, Deserialize)]
struct TekkenJson {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialToken>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    #[serde(default)]
    version: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken {
    rank: u32,
    token_str: String,
    is_control: Option<bool>,
}

const MODEL_CONTROLS: &[(u32, &str)] = &[
    (1, "<s>"),
    (2, "</s>"),
    (3, "[INST]"),
    (4, "[/INST]"),
    (5, "[AVAILABLE_TOOLS]"),
    (6, "[/AVAILABLE_TOOLS]"),
    (7, "[TOOL_RESULTS]"),
    (8, "[/TOOL_RESULTS]"),
    (9, "[TOOL_CALLS]"),
    (crate::contracts::V15_IMG, "[IMG]"),
    (11, "<pad>"),
    (crate::contracts::V15_IMG_BREAK, "[IMG_BREAK]"),
    (crate::contracts::V15_IMG_END, "[IMG_END]"),
    (14, "[PREFIX]"),
    (15, "[MIDDLE]"),
    (16, "[SUFFIX]"),
    (17, "[SYSTEM_PROMPT]"),
    (18, "[/SYSTEM_PROMPT]"),
    (32, "[ARGS]"),
    (34, "[THINK]"),
    (35, "[/THINK]"),
    (36, "[MODEL_SETTINGS]"),
    (37, "[/MODEL_SETTINGS]"),
];

#[derive(Debug, Clone)]
struct TrieNode {
    edges: Vec<(u8, u32)>,
    token_id: Option<u32>,
}

#[derive(Debug, Clone)]
struct SpecialTrie {
    roots: [u32; 256],
    nodes: Vec<TrieNode>,
    has_newline_special: bool,
}

impl Default for SpecialTrie {
    fn default() -> Self {
        Self {
            roots: [NO_TRIE_NODE; 256],
            nodes: Vec::new(),
            has_newline_special: false,
        }
    }
}

impl SpecialTrie {
    fn insert(&mut self, bytes: &[u8], token_id: u32) {
        if bytes.is_empty() {
            return;
        }
        if bytes.iter().any(|b| matches!(*b, b'\r' | b'\n')) {
            self.has_newline_special = true;
        }
        let first = bytes[0] as usize;
        let mut node_idx = self.roots[first];
        if node_idx == NO_TRIE_NODE {
            node_idx = self.nodes.len() as u32;
            self.nodes.push(TrieNode {
                edges: Vec::new(),
                token_id: None,
            });
            self.roots[first] = node_idx;
        }
        for &byte in &bytes[1..] {
            let next = self.nodes[node_idx as usize]
                .edges
                .iter()
                .find(|(edge, _)| *edge == byte)
                .map(|(_, child)| *child);
            node_idx = match next {
                Some(child) => child,
                None => {
                    let child = self.nodes.len() as u32;
                    self.nodes.push(TrieNode {
                        edges: Vec::new(),
                        token_id: None,
                    });
                    self.nodes[node_idx as usize].edges.push((byte, child));
                    child
                }
            };
        }
        self.nodes[node_idx as usize].token_id = Some(token_id);
    }

    #[inline]
    fn longest_match(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let &first = bytes.first()?;
        let mut node_idx = self.roots[first as usize];
        if node_idx == NO_TRIE_NODE {
            return None;
        }
        let mut best = self.nodes[node_idx as usize].token_id.map(|id| (1, id));
        let mut pos = 1usize;
        while pos < bytes.len() {
            let byte = bytes[pos];
            let next = self.nodes[node_idx as usize]
                .edges
                .iter()
                .find(|(edge, _)| *edge == byte)
                .map(|(_, child)| *child);
            let Some(child) = next else {
                break;
            };
            node_idx = child;
            pos += 1;
            if let Some(id) = self.nodes[node_idx as usize].token_id {
                best = Some((pos, id));
            }
        }
        best
    }
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    official: Option<std::sync::Arc<official::Official>>,
    vocab_size: usize,
    num_special: u32,
    byte_fallback_mode: bool,
    digit_group: usize,
    ranks: HashMap<Vec<u8>, u32>,
    token_bytes: HashMap<u32, Vec<u8>>,
    byte_ranks: [u32; 256],
    special_trie: SpecialTrie,
    special_ids: HashMap<String, u32>,
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read tekken.json at {}", path.display()))?;
        let mut tokenizer = Self::from_json_str(&raw)?;
        if tokenizer.vocab_size() == VOCAB {
            tokenizer.official = Some(std::sync::Arc::new(official::Official::new(path)));
        }
        Ok(tokenizer)
    }

    pub fn prepare_serving(&self, private: bool, cpus: usize, available: u64) -> Result<()> {
        if let Some(official) = &self.official {
            official.warm(private, cpus, available)?;
        }
        Ok(())
    }

    pub(crate) fn has_settings(&self) -> bool {
        self.special_token_id("[MODEL_SETTINGS]").is_some()
    }

    pub(crate) async fn request_permit(
        &self,
        body: &serde_json::Value,
        private: bool,
    ) -> Result<Option<tokio::sync::OwnedSemaphorePermit>> {
        match &self.official {
            None => Ok(None),
            Some(official) => Ok(Some(official.permit(body, private).await?)),
        }
    }

    pub(crate) fn uses_official(&self) -> bool {
        self.official.is_some()
    }

    pub(crate) fn official_ids(
        &self,
        frame: &[u8],
        body: &serde_json::Value,
        private: bool,
    ) -> Result<Vec<u32>> {
        self.official
            .as_ref()
            .context("missing official tokenizer")?
            .encode(frame, body, private)
    }

    pub(crate) fn append_literal(&self, text: &str, output: &mut Vec<u32>) {
        self.encode_normal(text, output);
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let parsed: TekkenJson = serde_json::from_str(raw).context("parse tekken.json")?;
        let num_special = parsed.config.default_num_special_tokens;
        ensure!(
            num_special < parsed.config.default_vocab_size,
            "special-token count exceeds vocabulary"
        );
        ensure!(
            parsed.config.default_vocab_size <= VOCAB,
            "vocabulary exceeds Flash422b capacity"
        );
        if parsed.config.default_vocab_size == VOCAB {
            ensure!(
                parsed.config.version.as_deref() == Some("v15")
                    && num_special == DEFAULT_SPECIAL_TOKENS
                    && parsed.vocab.len() == VOCAB - DEFAULT_SPECIAL_TOKENS,
                "expected the full Mistral v15 tokenizer"
            );
            for &(id, name) in MODEL_CONTROLS {
                ensure!(
                    parsed.special_tokens.iter().any(|token| {
                        token.rank == id
                            && token.token_str == name
                            && token.is_control == Some(!matches!(id, 34 | 35))
                    }),
                    "unexpected Mistral control token {name}"
                );
            }
        }
        let pattern = parsed.config.pattern.as_str();
        let version_ok = parsed
            .config
            .version
            .as_deref()
            .is_none_or(|ver| ver.starts_with('v') || ver.starts_with("n4-"));
        ensure!(
            version_ok && pattern.contains("\\p{L}") && pattern.contains("\\p{N}"),
            "unsupported Tekken pretokenization pattern"
        );
        let digit_group = if pattern.contains("\\p{N}{1,3}") {
            3
        } else if pattern.contains("\\p{N}{1,2}") {
            2
        } else {
            1
        };
        let max_bpe = parsed.config.default_vocab_size - num_special;
        let mut tokenizer = Self {
            official: None,
            vocab_size: parsed.config.default_vocab_size,
            num_special: num_special as u32,
            byte_fallback_mode: false,
            digit_group,
            ranks: HashMap::with_capacity(parsed.vocab.len()),
            token_bytes: HashMap::with_capacity(parsed.vocab.len() + num_special),
            byte_ranks: [u32::MAX; 256],
            special_trie: SpecialTrie::default(),
            special_ids: HashMap::with_capacity(parsed.special_tokens.len()),
        };

        for entry in parsed.vocab {
            let rank = entry.rank as usize;
            ensure!(rank < max_bpe, "BPE rank {rank} exceeds vocabulary");
            let bytes = STANDARD
                .decode(entry.token_bytes)
                .with_context(|| format!("decode base64 token rank {rank}"))?;
            ensure!(!bytes.is_empty(), "empty token at rank {rank}");
            ensure!(
                !tokenizer
                    .token_bytes
                    .contains_key(&(num_special as u32 + entry.rank)),
                "duplicate token rank {rank}"
            );
            if bytes.len() == 1 {
                let byte = bytes[0] as usize;
                ensure!(
                    tokenizer.byte_ranks[byte] == u32::MAX,
                    "duplicate byte token {}",
                    bytes[0]
                );
                tokenizer.byte_ranks[byte] = entry.rank;
            }
            tokenizer.ranks.entry(bytes.clone()).or_insert(entry.rank);
            tokenizer
                .token_bytes
                .insert(num_special as u32 + entry.rank, bytes);
        }
        ensure!(
            tokenizer.byte_ranks.iter().all(|rank| *rank != u32::MAX),
            "Tekken vocabulary is missing byte-level fallback tokens"
        );

        for special in parsed.special_tokens {
            let rank = special.rank as usize;
            ensure!(rank < num_special, "special-token rank exceeds vocabulary");
            ensure!(!special.token_str.is_empty(), "empty special token");
            let id = special.rank;
            ensure!(
                !tokenizer.token_bytes.contains_key(&id),
                "duplicate special-token rank {rank}"
            );
            tokenizer
                .special_trie
                .insert(special.token_str.as_bytes(), id);
            ensure!(
                tokenizer
                    .special_ids
                    .insert(special.token_str.clone(), id)
                    .is_none(),
                "duplicate special-token name"
            );
            tokenizer
                .token_bytes
                .insert(id, special.token_str.into_bytes());
        }
        Ok(tokenizer)
    }

    pub fn byte_fallback() -> Self {
        let mut ranks = HashMap::with_capacity(256);
        let mut token_bytes = HashMap::with_capacity(256);
        let mut byte_ranks = [0u32; 256];
        for byte in 0u8..=255 {
            let rank = u32::from(byte);
            let id = DEFAULT_SPECIAL_TOKENS as u32 + rank;
            byte_ranks[byte as usize] = rank;
            ranks.insert(vec![byte], rank);
            token_bytes.insert(id, vec![byte]);
        }
        Self {
            official: None,
            vocab_size: VOCAB,
            num_special: DEFAULT_SPECIAL_TOKENS as u32,
            byte_fallback_mode: true,
            digit_group: 1,
            ranks,
            token_bytes,
            byte_ranks,
            special_trie: SpecialTrie::default(),
            special_ids: HashMap::new(),
        }
    }

    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_ids.get(token).copied()
    }

    pub fn image_token_id(&self) -> Option<u32> {
        self.special_token_id("[IMG]")
    }

    pub fn think_start_id(&self) -> Option<u32> {
        self.special_token_id("[THINK]")
    }

    pub fn think_end_id(&self) -> Option<u32> {
        self.special_token_id("[/THINK]")
    }

    pub fn tool_calls_id(&self) -> Option<u32> {
        self.special_token_id("[TOOL_CALLS]")
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        for name in ["</s>", "<|endoftext|>"] {
            if let Some(id) = self.special_token_id(name)
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        ids
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.byte_fallback_mode {
            let mut output = Vec::with_capacity(text.len());
            for byte in text.as_bytes() {
                output.push(self.num_special + self.byte_ranks[*byte as usize]);
            }
            return output;
        }
        if text.len() >= PARALLEL_THRESHOLD_BYTES && !self.special_trie.has_newline_special {
            let boundaries = self.safe_split_boundaries(text);
            if boundaries.len() > 2 {
                let chunks: Vec<Zeroizing<Vec<u32>>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = boundaries
                        .windows(2)
                        .map(|span| {
                            let slice = &text[span[0]..span[1]];
                            scope.spawn(move || {
                                let mut out =
                                    Zeroizing::new(Vec::with_capacity(slice.len().div_ceil(3)));
                                self.encode_segment(slice, &mut out);
                                out
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| handle.join().unwrap_or_default())
                        .collect()
                });
                let total: usize = chunks.iter().map(|chunk| chunk.len()).sum();
                let mut output = Vec::with_capacity(total);
                for chunk in chunks {
                    output.extend_from_slice(&chunk);
                }
                return output;
            }
        }
        let mut output = Vec::with_capacity(text.len().div_ceil(3));
        self.encode_segment(text, &mut output);
        output
    }

    fn safe_split_boundaries(&self, text: &str) -> Vec<usize> {
        let bytes = text.as_bytes();
        let mut bounds = vec![0usize];
        let mut next_target = PARALLEL_TARGET_CHUNK_BYTES;
        let mut pos = next_target.min(bytes.len());
        while bounds.len() < MAX_PARALLEL_CHUNKS && pos < bytes.len() {
            let mut found = None;
            for idx in pos..bytes.len() {
                let prev = bytes[idx - 1];
                let cur = bytes[idx];
                if matches!(prev, b'\r' | b'\n')
                    && !matches!(cur, b'\r' | b'\n')
                    && text.is_char_boundary(idx)
                    && text[idx..]
                        .chars()
                        .next()
                        .is_some_and(|ch| !ch.is_whitespace())
                    && self.special_trie.roots[cur as usize] == NO_TRIE_NODE
                {
                    found = Some(idx);
                    break;
                }
            }
            let Some(boundary) = found else {
                break;
            };
            bounds.push(boundary);
            next_target = boundary.saturating_add(PARALLEL_TARGET_CHUNK_BYTES);
            pos = next_target;
        }
        bounds.push(bytes.len());
        bounds
    }

    fn encode_segment(&self, text: &str, output: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let mut normal_start = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            if self.special_trie.roots[bytes[pos] as usize] != NO_TRIE_NODE
                && let Some((len, id)) = self.special_trie.longest_match(&bytes[pos..])
            {
                self.encode_normal(&text[normal_start..pos], output);
                reserve_sensitive(output, 1);
                output.push(id);
                pos += len;
                normal_start = pos;
                continue;
            }
            pos += 1;
        }
        self.encode_normal(&text[normal_start..], output);
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Zeroizing::new(Vec::new());
        for id in ids {
            let piece = self
                .decode_token_bytes(*id)
                .ok_or_else(|| anyhow::anyhow!("unknown token id {id}"))?;
            extend_sensitive(&mut bytes, piece);
        }
        String::from_utf8(std::mem::take(&mut *bytes)).map_err(|error| {
            error.into_bytes().zeroize();
            anyhow::anyhow!("token sequence is not valid UTF-8")
        })
    }

    pub fn decode_token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.token_bytes.get(&id).map(Vec::as_slice)
    }

    pub(crate) fn text_pieces(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.token_pieces()
            .filter(|(id, _)| *id >= self.num_special)
    }

    pub fn token_pieces(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.token_bytes
            .iter()
            .map(|(id, piece)| (*id, piece.as_slice()))
    }

    fn encode_normal(&self, text: &str, output: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut memo: HashMap<&[u8], (usize, usize)> = HashMap::new();
        let mut memo_tokens = Zeroizing::new(Vec::<u32>::new());
        for piece in PretokenIter::new(text, self.digit_group) {
            let bytes = piece.as_bytes();
            if let Some(rank) = self.ranks.get(bytes) {
                reserve_sensitive(output, 1);
                output.push(self.num_special + *rank);
            } else if let Some(&(start, end)) = memo.get(bytes) {
                extend_sensitive(output, &memo_tokens[start..end]);
            } else {
                let before = output.len();
                reserve_sensitive(output, bytes.len());
                self.bpe_encode_piece(bytes, output);
                if bytes.len() <= 128 && memo.len() < 4_096 {
                    let start = memo_tokens.len();
                    extend_sensitive(&mut memo_tokens, &output[before..]);
                    memo.insert(bytes, (start, memo_tokens.len()));
                }
            }
        }
    }

    fn bpe_encode_piece(&self, piece: &[u8], output: &mut Vec<u32>) {
        let len = piece.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            output.push(self.num_special + self.byte_ranks[piece[0] as usize]);
            return;
        }
        BPE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let BpeScratch {
                prev,
                next,
                start,
                end,
                alive,
                version,
                heap,
            } = &mut *scratch;
            prev.clear();
            next.clear();
            start.clear();
            end.clear();
            alive.clear();
            version.clear();
            heap.clear();
            prev.reserve(len);
            next.reserve(len);
            start.reserve(len);
            end.reserve(len);
            alive.resize(len, true);
            version.resize(len, 0);
            for index in 0..len {
                prev.push(if index == 0 { NONE_NODE } else { index - 1 });
                next.push(if index + 1 == len {
                    NONE_NODE
                } else {
                    index + 1
                });
                start.push(index);
                end.push(index + 1);
            }
            for index in 0..len - 1 {
                if let Some(&rank) = self.ranks.get(&piece[start[index]..end[index + 1]]) {
                    heap.push(Reverse((rank, index, 0, 0)));
                }
            }
            while let Some(Reverse((_, left, vl, vr))) = heap.pop() {
                if !alive[left] || version[left] != vl {
                    continue;
                }
                let right = next[left];
                if right == NONE_NODE || !alive[right] || version[right] != vr {
                    continue;
                }
                end[left] = end[right];
                alive[right] = false;
                let after = next[right];
                next[left] = after;
                if after != NONE_NODE {
                    prev[after] = left;
                }
                version[left] = version[left].wrapping_add(1);
                let before = prev[left];
                if before != NONE_NODE
                    && alive[before]
                    && let Some(&rank) = self.ranks.get(&piece[start[before]..end[left]])
                {
                    heap.push(Reverse((rank, before, version[before], version[left])));
                }
                if after != NONE_NODE
                    && alive[after]
                    && let Some(&rank) = self.ranks.get(&piece[start[left]..end[after]])
                {
                    heap.push(Reverse((rank, left, version[left], version[after])));
                }
            }
            let mut cursor = 0usize;
            while cursor != NONE_NODE {
                let bytes = &piece[start[cursor]..end[cursor]];
                if let Some(&rank) = self.ranks.get(bytes) {
                    output.push(self.num_special + rank);
                } else {
                    for byte in bytes {
                        output.push(self.num_special + self.byte_ranks[*byte as usize]);
                    }
                }
                cursor = next[cursor];
            }
        });
    }
}

pub fn decode_token_incremental(
    tokenizer: &Tokenizer,
    pending: &mut Vec<u8>,
    id: u32,
) -> Result<String> {
    let bytes = tokenizer
        .decode_token_bytes(id)
        .ok_or_else(|| anyhow::anyhow!("unknown token id {id}"))?;
    extend_sensitive(pending, bytes);
    let mut output = String::new();
    drain_utf8_lossy(pending, &mut output);
    Ok(output)
}

fn drain_utf8_lossy(pending: &mut Vec<u8>, output: &mut String) {
    let mut offset = 0usize;
    while offset < pending.len() {
        match std::str::from_utf8(&pending[offset..]) {
            Ok(valid) => {
                output.push_str(valid);
                offset = pending.len();
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if valid > 0 {
                    let prefix =
                        std::str::from_utf8(&pending[offset..offset + valid]).expect("valid UTF-8");
                    output.push_str(prefix);
                    offset += valid;
                }
                match error.error_len() {
                    Some(bad_len) => {
                        output.push(char::REPLACEMENT_CHARACTER);
                        offset += bad_len;
                    }
                    None => break,
                }
            }
        }
    }
    if offset > 0 {
        let retained = pending.len() - offset;
        pending.copy_within(offset.., 0);
        pending[retained..].zeroize();
        pending.truncate(retained);
    }
}

struct PretokenIter<'a> {
    text: &'a str,
    pos: usize,
    digit_group: usize,
}

impl<'a> PretokenIter<'a> {
    fn new(text: &'a str, digit_group: usize) -> Self {
        Self {
            text,
            pos: 0,
            digit_group: digit_group.max(1),
        }
    }

    #[inline]
    fn peek(&self, offset: usize) -> Option<(usize, char)> {
        if offset >= self.text.len() {
            return None;
        }
        let ch = self.text[offset..].chars().next()?;
        Some((offset + ch.len_utf8(), ch))
    }

    fn consume_letters(&self, mut cursor: usize) -> usize {
        while let Some((next, ch)) = self.peek(cursor) {
            if is_letter(ch) {
                cursor = next;
            } else {
                break;
            }
        }
        cursor
    }

    fn consume_other_and_newlines(&self, mut cursor: usize) -> usize {
        while let Some((next, ch)) = self.peek(cursor) {
            if is_other(ch) {
                cursor = next;
            } else {
                break;
            }
        }
        while let Some((next, ch)) = self.peek(cursor) {
            if matches!(ch, '\r' | '\n') {
                cursor = next;
            } else {
                break;
            }
        }
        cursor
    }
}

impl<'a> Iterator for PretokenIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let start = self.pos;
        let (first_end, ch) = self.peek(start)?;
        let end = if is_letter(ch) {
            self.consume_letters(first_end)
        } else if ch.is_numeric() {
            let mut cursor = first_end;
            let mut count = 1usize;
            while count < self.digit_group
                && let Some((next, digit)) = self.peek(cursor)
                && digit.is_numeric()
            {
                cursor = next;
                count += 1;
            }
            cursor
        } else if ch.is_whitespace() {
            let mut cursor = first_end;
            let mut last_ws_start = start;
            let mut last_ws_char = ch;
            while let Some((next, ws)) = self.peek(cursor) {
                if ws.is_whitespace() {
                    last_ws_start = cursor;
                    last_ws_char = ws;
                    cursor = next;
                } else {
                    break;
                }
            }
            if let Some((after_next, next_ch)) = self.peek(cursor)
                && !matches!(last_ws_char, '\r' | '\n')
                && (is_letter(next_ch) || is_other(next_ch))
            {
                if last_ws_start > start {
                    last_ws_start
                } else if is_letter(next_ch) {
                    self.consume_letters(after_next)
                } else {
                    self.consume_other_and_newlines(after_next)
                }
            } else {
                cursor
            }
        } else if let Some((second_end, next_ch)) = self.peek(first_end)
            && is_letter(next_ch)
        {
            self.consume_letters(second_end)
        } else {
            self.consume_other_and_newlines(first_end)
        };
        self.pos = end;
        Some(&self.text[start..end])
    }
}

#[inline]
fn is_letter(ch: char) -> bool {
    ch.is_alphabetic() || is_combining_mark(ch)
}

#[inline]
fn is_other(ch: char) -> bool {
    !is_letter(ch) && !ch.is_numeric() && !ch.is_whitespace()
}

#[inline]
fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0300..=0x036f
            | 0x0483..=0x0489
            | 0x0591..=0x05bd
            | 0x05bf
            | 0x05c1..=0x05c2
            | 0x05c4..=0x05c5
            | 0x05c7
            | 0x0610..=0x061a
            | 0x064b..=0x065f
            | 0x0670
            | 0x06d6..=0x06dc
            | 0x06df..=0x06e4
            | 0x06e7..=0x06e8
            | 0x06ea..=0x06ed
            | 0x0711
            | 0x0730..=0x074a
            | 0x07a6..=0x07b0
            | 0x0900..=0x0903
            | 0x093a..=0x094f
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983
            | 0x09bc
            | 0x09be..=0x09cd
            | 0x09d7
            | 0x09e2..=0x09e3
            | 0x0a01..=0x0a03
            | 0x0a3c
            | 0x0a3e..=0x0a51
            | 0x0a70..=0x0a71
            | 0x0a81..=0x0a83
            | 0x0abc
            | 0x0abe..=0x0acd
            | 0x0ae2..=0x0ae3
            | 0x0b01..=0x0b03
            | 0x0b3c
            | 0x0b3e..=0x0b57
            | 0x0b62..=0x0b63
            | 0x0b82
            | 0x0bbe..=0x0bcd
            | 0x0bd7
            | 0x0c00..=0x0c04
            | 0x0c3e..=0x0c56
            | 0x0c62..=0x0c63
            | 0x0c81..=0x0c83
            | 0x0cbc
            | 0x0cbe..=0x0cd6
            | 0x0ce2..=0x0ce3
            | 0x0d00..=0x0d03
            | 0x0d3b..=0x0d4d
            | 0x0d57
            | 0x0d62..=0x0d63
            | 0x0e31
            | 0x0e34..=0x0e3a
            | 0x0e47..=0x0e4e
            | 0x0eb1
            | 0x0eb4..=0x0ebc
            | 0x0ec8..=0x0ecd
            | 0x0f18..=0x0f19
            | 0x0f35
            | 0x0f37
            | 0x0f39
            | 0x0f3e..=0x0f3f
            | 0x0f71..=0x0f84
            | 0x0f86..=0x0f87
            | 0x0f8d..=0x0fbc
            | 0x0fc6
            | 0x102b..=0x103e
            | 0x1056..=0x1059
            | 0x105e..=0x1060
            | 0x1062..=0x1064
            | 0x1067..=0x106d
            | 0x1071..=0x1074
            | 0x1082..=0x108d
            | 0x108f
            | 0x1ab0..=0x1aff
            | 0x1dc0..=0x1dff
            | 0x20d0..=0x20ff
            | 0x302a..=0x302f
            | 0x3099..=0x309a
            | 0xfe00..=0xfe0f
            | 0xfe20..=0xfe2f
    )
}
