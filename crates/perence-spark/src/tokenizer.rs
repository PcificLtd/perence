use std::borrow::Borrow;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use serde_json::Value;

pub const BASE_VOCAB_SIZE: usize = 199_998;
pub const NUM_ADDED_SPECIAL_TOKENS: usize = 60;
pub const TOTAL_VOCAB_SIZE: usize = 200_058;
pub const DEFAULT_PARALLEL_WORKERS: usize = 8;

pub const INKLING_PAT_STR: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub const MESSAGE_USER_ID: u32 = 200_000;
pub const CONTENT_MODEL_END_SAMPLING_ID: u32 = 200_006;
pub const CONTENT_THINKING_ID: u32 = 200_008;
pub const END_MESSAGE_ID: u32 = 200_010;
pub const IMAGE_TOKEN_ID: u32 = 200_054;
pub const EOS_TOKEN_ID: u32 = CONTENT_MODEL_END_SAMPLING_ID;

fn is_safe_newline_split(bytes: &[u8], i: usize) -> bool {
    i > 0
        && i < bytes.len()
        && bytes[i - 1] == b'\n'
        && !bytes[i].is_ascii_whitespace()
        && bytes[i] != b'/'
}

fn is_safe_space_split(bytes: &[u8], i: usize) -> bool {
    i > 0
        && i + 1 < bytes.len()
        && bytes[i] == b' '
        && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'.')
        && bytes[i + 1].is_ascii_graphic()
}

pub(crate) fn split_ordinary_chunks(text: &str, max_chunks: usize) -> Vec<&str> {
    if text.is_empty() || max_chunks <= 1 {
        return vec![text];
    }
    let bytes = text.as_bytes();
    let len = bytes.len();
    let target = len.div_ceil(max_chunks).max(4096);
    let mut chunks = Vec::with_capacity(max_chunks);
    let mut start = 0usize;
    while start < len && chunks.len() + 1 < max_chunks {
        let seek = start.saturating_add(target);
        if seek >= len {
            break;
        }
        let mut split = None;
        let mut i = seek;
        while i < len {
            if is_safe_newline_split(bytes, i) {
                split = Some(i);
                break;
            }
            i += 1;
        }
        let Some(pos) = split else { break };
        chunks.push(&text[start..pos]);
        start = pos;
    }
    if start < len {
        chunks.push(&text[start..]);
    }
    if chunks.len() <= 1 && len >= 16_384 {
        let mut ws_chunks = Vec::with_capacity(max_chunks);
        let mut ws_start = 0usize;
        while ws_start < len && ws_chunks.len() + 1 < max_chunks {
            let seek = ws_start.saturating_add(target);
            if seek + 1 >= len {
                break;
            }
            let mut split = None;
            let mut i = seek.max(ws_start + 1);
            while i + 1 < len {
                if is_safe_space_split(bytes, i) {
                    split = Some(i);
                    break;
                }
                i += 1;
            }
            let Some(pos) = split else { break };
            ws_chunks.push(&text[ws_start..pos]);
            ws_start = pos;
        }
        if ws_start < len {
            ws_chunks.push(&text[ws_start..]);
        }
        if ws_chunks.len() > 1 {
            return ws_chunks;
        }
    }
    chunks
}

fn byte_level_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1..=0xAC);
    bs.extend(0xAE..=0xFF);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (idx, &b) in bs.iter().enumerate() {
        let c = char::from_u32(cs[idx]).expect("byte-level codepoint is valid char");
        byte_to_char[b as usize] = c;
        char_to_byte.insert(c, b);
    }
    (byte_to_char, char_to_byte)
}

fn bytelevel_token_to_bytes(token: &str, char_to_byte: &HashMap<char, u8>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(token.len());
    for c in token.chars() {
        match char_to_byte.get(&c) {
            Some(&b) => out.push(b),
            None => bail!("char {c:?} is not in the byte-level alphabet"),
        }
    }
    Ok(out)
}

fn extract_regex_pattern(root: &Value) -> String {
    fn pattern_of(node: &Value) -> Option<String> {
        match node.get("pattern") {
            Some(Value::Object(obj)) => obj
                .get("Regex")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        }
    }
    if let Some(pre) = root.get("pre_tokenizer") {
        if let Some(p) = pre.get("pretokenizers").and_then(Value::as_array) {
            for item in p {
                if item.get("type").and_then(Value::as_str) == Some("Split")
                    && let Some(pat) = pattern_of(item)
                {
                    return pat;
                }
            }
        }
        if pre.get("type").and_then(Value::as_str) == Some("Split")
            && let Some(pat) = pattern_of(pre)
        {
            return pat;
        }
    }
    INKLING_PAT_STR.to_string()
}

#[derive(Debug)]
pub struct InklingTokenizer {
    pat: Regex,
    mergeable_ranks: HashMap<Vec<u8>, u32>,
    concat_ranks: Option<HashMap<Vec<u8>, u32>>,
    special_tokens: HashMap<String, u32>,
    special_by_first_byte: Box<[Vec<(String, u32)>; 256]>,
    id_to_bytes: Vec<Vec<u8>>,
    is_special: Vec<bool>,
}

impl InklingTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read tokenizer.json: {}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(json_str: &str) -> Result<Self> {
        let root: Value =
            serde_json::from_str(json_str).context("failed to parse tokenizer.json")?;
        Self::from_json_value(&root)
    }

    fn from_json_value(root: &Value) -> Result<Self> {
        if let Some(normalizer) = root.get("normalizer")
            && !normalizer.is_null()
        {
            bail!("unsupported normalizer {normalizer:?}: expected null for Inkling 2 Mini");
        }
        let model = root
            .get("model")
            .context("tokenizer.json missing `model` object")?;
        if model.get("type").and_then(Value::as_str) != Some("BPE") {
            bail!("expected model type BPE, got {:?}", model.get("type"));
        }
        let ignore_merges = model
            .get("ignore_merges")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let (_byte_to_char, char_to_byte) = byte_level_tables();
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .context("model.vocab missing or not an object")?;
        let mut mergeable_ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut max_id: u32 = 0;
        for (token, id_value) in vocab_obj {
            let id = id_value
                .as_u64()
                .context("vocab id is not an unsigned integer")?;
            let id = u32::try_from(id).context("vocab id overflows u32")?;
            let bytes = bytelevel_token_to_bytes(token, &char_to_byte)
                .with_context(|| format!("vocab token {token:?}"))?;
            mergeable_ranks.insert(bytes, id);
            max_id = max_id.max(id);
        }
        if mergeable_ranks.is_empty() {
            bail!("model.vocab is empty");
        }

        let mut concat_ranks: Option<HashMap<Vec<u8>, u32>> = None;
        if !ignore_merges && let Some(merges) = model.get("merges").and_then(Value::as_array) {
            let mut map: HashMap<Vec<u8>, u32> = HashMap::with_capacity(merges.len());
            for (idx, entry) in merges.iter().enumerate() {
                let (a, b): (&str, &str) = match entry {
                    Value::Array(pair) if pair.len() == 2 => (
                        pair[0].as_str().context("merge left is not a string")?,
                        pair[1].as_str().context("merge right is not a string")?,
                    ),
                    Value::String(s) => {
                        s.split_once(' ').context("merge string has no separator")?
                    }
                    _ => bail!("merge entry {idx} is neither a pair nor a string"),
                };
                let mut concat = bytelevel_token_to_bytes(a, &char_to_byte)?;
                concat.extend_from_slice(&bytelevel_token_to_bytes(b, &char_to_byte)?);
                map.entry(concat).or_insert(idx as u32);
            }
            if !map.is_empty() {
                concat_ranks = Some(map);
            }
        }

        let mut specials_by_id: HashMap<u32, String> = HashMap::new();
        if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
            for entry in added {
                let id = entry
                    .get("id")
                    .and_then(Value::as_u64)
                    .context("added token missing integer `id`")?;
                let id = u32::try_from(id).context("added token id overflows u32")?;
                let content = entry
                    .get("content")
                    .and_then(Value::as_str)
                    .context("added token missing string `content`")?
                    .to_string();
                specials_by_id.insert(id, content);
                max_id = max_id.max(id);
            }
        }

        let pattern = extract_regex_pattern(root);
        let pat =
            Regex::new(&pattern).with_context(|| format!("failed to compile regex {pattern:?}"))?;
        Self::build(mergeable_ranks, concat_ranks, specials_by_id, max_id, pat)
    }

    pub fn from_in_memory(
        mergeable_ranks: HashMap<Vec<u8>, u32>,
        specials_by_id: HashMap<u32, String>,
    ) -> Result<Self> {
        if mergeable_ranks.is_empty() {
            bail!("mergeable_ranks is empty");
        }
        let max_id = mergeable_ranks
            .values()
            .copied()
            .max()
            .unwrap_or(0)
            .max(specials_by_id.keys().copied().max().unwrap_or(0));
        let pat = Regex::new(INKLING_PAT_STR).context("failed to compile Inkling regex")?;
        Self::build(mergeable_ranks, None, specials_by_id, max_id, pat)
    }

    fn build(
        mergeable_ranks: HashMap<Vec<u8>, u32>,
        concat_ranks: Option<HashMap<Vec<u8>, u32>>,
        specials_by_id: HashMap<u32, String>,
        max_id: u32,
        pat: Regex,
    ) -> Result<Self> {
        let vocab_len = (max_id as usize) + 1;
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); vocab_len];
        for (bytes, &id) in &mergeable_ranks {
            id_to_bytes[id as usize] = bytes.clone();
        }
        let mut is_special = vec![false; vocab_len];
        let mut special_tokens: HashMap<String, u32> = HashMap::new();
        for (id, content) in &specials_by_id {
            id_to_bytes[*id as usize] = content.as_bytes().to_vec();
            is_special[*id as usize] = true;
            special_tokens.insert(content.clone(), *id);
        }
        let mut buckets: Vec<Vec<(String, u32)>> = vec![Vec::new(); 256];
        for (token, &id) in &special_tokens {
            if let Some(&first) = token.as_bytes().first() {
                buckets[first as usize].push((token.clone(), id));
            }
        }
        for bucket in &mut buckets {
            bucket.sort_by(|a, b| {
                Reverse(a.0.len())
                    .cmp(&Reverse(b.0.len()))
                    .then_with(|| a.0.cmp(&b.0))
            });
        }
        let special_by_first_byte: Box<[Vec<(String, u32)>; 256]> = buckets
            .into_boxed_slice()
            .try_into()
            .expect("exact 256-entry first-byte table");
        Ok(Self {
            pat,
            mergeable_ranks,
            concat_ranks,
            special_tokens,
            special_by_first_byte,
            id_to_bytes,
            is_special,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    pub fn num_base_tokens(&self) -> usize {
        self.mergeable_ranks.len()
    }

    pub fn special_tokens(&self) -> &HashMap<String, u32> {
        &self.special_tokens
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_tokens.get(token).copied()
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    pub fn eos_token_id(&self) -> u32 {
        self.special_token_id("<|content_model_end_sampling|>")
            .unwrap_or(EOS_TOKEN_ID)
    }

    fn rank_of(&self, piece: &[u8]) -> Option<usize> {
        match &self.concat_ranks {
            Some(map) => map.get(piece).map(|&r| r as usize),
            None => self.mergeable_ranks.get(piece).map(|&r| r as usize),
        }
    }

    pub fn byte_pair_encode(&self, piece: &[u8]) -> Vec<u32> {
        if piece.is_empty() {
            return Vec::new();
        }
        if let Some(&rank) = self.mergeable_ranks.get(piece) {
            return vec![rank];
        }
        let mut parts: Vec<(usize, usize)> = (0..=piece.len()).map(|i| (i, usize::MAX)).collect();
        let get_rank = |parts: &[(usize, usize)], start_idx: usize, skip: usize| -> Option<usize> {
            if start_idx + skip + 2 < parts.len() {
                self.rank_of(&piece[parts[start_idx].0..parts[start_idx + skip + 2].0])
            } else {
                None
            }
        };
        for i in 0..parts.len().saturating_sub(2) {
            if let Some(rank) = get_rank(&parts, i, 0) {
                parts[i].1 = rank;
            }
        }
        while parts.len() > 2 {
            let mut min_rank = (usize::MAX, 0usize);
            for (i, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
                if rank < min_rank.0 {
                    min_rank = (rank, i);
                }
            }
            if min_rank.0 == usize::MAX {
                break;
            }
            let i = min_rank.1;
            parts[i].1 = get_rank(&parts, i, 1).unwrap_or(usize::MAX);
            if i > 0 {
                parts[i - 1].1 = get_rank(&parts, i - 1, 1).unwrap_or(usize::MAX);
            }
            parts.remove(i + 1);
        }
        let mut out = Vec::with_capacity(parts.len().saturating_sub(1));
        for w in parts.windows(2) {
            let sub = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.mergeable_ranks.get(sub) {
                out.push(rank);
            } else {
                for &b in sub {
                    let single = [b];
                    if let Some(&rank) = self.mergeable_ranks.get(&single[..]) {
                        out.push(rank);
                    }
                }
            }
        }
        out
    }

    fn encode_ordinary_sequential_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        for matched in self.pat.find_iter(text).flatten() {
            let piece = matched.as_str().as_bytes();
            if let Some(&rank) = self.mergeable_ranks.get(piece) {
                out.push(rank);
            } else {
                out.extend(self.byte_pair_encode(piece));
            }
        }
    }

    fn encode_ordinary_into(&self, text: &str, max_workers: usize, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if max_workers > 1 && text.len() >= 4096 {
            let chunks = split_ordinary_chunks(text, max_workers);
            if chunks.len() > 1 {
                let parts: Vec<Vec<u32>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = chunks
                        .into_iter()
                        .map(|chunk| {
                            scope.spawn(move || {
                                let mut local = Vec::with_capacity(chunk.len() / 3 + 16);
                                self.encode_ordinary_sequential_into(chunk, &mut local);
                                local
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("tokenizer worker panicked"))
                        .collect()
                });
                let total: usize = parts.iter().map(Vec::len).sum();
                out.reserve(total);
                for part in parts {
                    out.extend_from_slice(&part);
                }
                return;
            }
        }
        self.encode_ordinary_sequential_into(text, out);
    }

    fn encode_internal(&self, text: &str, allow_special: bool, max_workers: usize) -> Vec<u32> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_ordinary_into(text, max_workers, &mut out);
            return out;
        }
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            let bucket = &self.special_by_first_byte[bytes[pos] as usize];
            let mut matched: Option<(usize, u32)> = None;
            if !bucket.is_empty() {
                let tail = &bytes[pos..];
                for (tok_str, tok_id) in bucket {
                    if tail.starts_with(tok_str.as_bytes()) {
                        matched = Some((tok_str.len(), *tok_id));
                        break;
                    }
                }
            }
            if let Some((tok_len, tok_id)) = matched {
                if pos > plain_start {
                    self.encode_ordinary_into(&text[plain_start..pos], max_workers, &mut out);
                }
                out.push(tok_id);
                pos += tok_len;
                plain_start = pos;
            } else {
                pos += 1;
            }
        }
        if plain_start < bytes.len() {
            self.encode_ordinary_into(&text[plain_start..], max_workers, &mut out);
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_internal(text, true, 1)
    }

    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.encode_internal(text, false, 1)
    }

    pub fn encode_parallel(&self, text: &str, max_workers: usize) -> Vec<u32> {
        self.encode_internal(text, true, max_workers.max(1))
    }

    pub fn decode_single_token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.id_to_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .filter(|b| !b.is_empty() || self.is_special_token(id))
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(bytes) = self.id_to_bytes.get(id as usize) {
                out.extend_from_slice(bytes);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        if !skip_special_tokens {
            return String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned();
        }
        let mut bytes = Vec::new();
        for &id in ids {
            if self.is_special_token(id) {
                continue;
            }
            if let Some(piece) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn incremental_decoder(&self) -> IncrementalTokenDecoder<&Self> {
        IncrementalTokenDecoder::new(self)
    }
}

#[derive(Debug)]
pub struct IncrementalTokenDecoder<T: Borrow<InklingTokenizer>> {
    tokenizer: T,
    pending: Vec<u8>,
    skip_special_tokens: bool,
}

impl<T: Borrow<InklingTokenizer>> IncrementalTokenDecoder<T> {
    pub fn new(tokenizer: T) -> Self {
        Self {
            tokenizer,
            pending: Vec::new(),
            skip_special_tokens: false,
        }
    }

    pub fn with_skip_special(tokenizer: T, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            pending: Vec::new(),
            skip_special_tokens,
        }
    }

    pub fn push_token(&mut self, id: u32) -> String {
        let tok = self.tokenizer.borrow();
        if self.skip_special_tokens && tok.is_special_token(id) {
            return String::new();
        }
        let Some(bytes) = tok.decode_single_token_bytes(id) else {
            return String::new();
        };
        let owned = bytes.to_vec();
        self.push_bytes(&owned)
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let prefix = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid_up_to guarantees a valid prefix");
                        out.push_str(prefix);
                        self.pending.drain(..valid_up_to);
                        continue;
                    }
                    if let Some(error_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..error_len);
                        continue;
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn test_tokenizer() -> InklingTokenizer {
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        for b in 0u8..=255 {
            ranks.insert(vec![b], u32::from(b));
        }
        let merges: &[(&[u8], u32)] = &[
            (b"he", 256),
            (b"ll", 257),
            (b"lo", 258),
            (b"hel", 259),
            (b"hell", 260),
            (b"hello", 261),
            (b" world", 262),
            (b" wo", 263),
            (b"wor", 264),
            (b"world", 265),
            (b"'s", 266),
            (b"ab", 267),
            (b"bc", 268),
            (b"abc", 269),
            (b"hi", 270),
        ];
        for &(bytes, id) in merges {
            ranks.insert(bytes.to_vec(), id);
        }
        let mut specials: HashMap<u32, String> = HashMap::new();
        specials.insert(MESSAGE_USER_ID, "<|message_user|>".to_string());
        specials.insert(CONTENT_THINKING_ID, "<|content_thinking|>".to_string());
        specials.insert(END_MESSAGE_ID, "<|end_message|>".to_string());
        InklingTokenizer::from_in_memory(ranks, specials).expect("build test tokenizer")
    }

    #[test]
    fn synthetic_encode_decode_roundtrip_and_bpe_priority() {
        let tok = test_tokenizer();
        let ids = tok.encode("hello world");
        assert_eq!(ids, vec![261, 262]);
        assert_eq!(tok.decode(&ids, false), "hello world");
        assert_eq!(tok.encode("hello's"), vec![261, 266]);
        assert_eq!(tok.encode("123"), vec![49, 50, 51]);
        assert_eq!(tok.encode("abc"), vec![269]);
        let text = "Hello \u{4e16}\u{754c} \u{1f980}\nLine 2!";
        assert_eq!(tok.decode(&tok.encode(text), false), text);
        assert_eq!(tok.decode(&tok.encode(text), true), text);
    }

    #[test]
    fn special_splitting_longest_match_and_skip_decode() {
        let tok = test_tokenizer();
        let ids = tok.encode("<|message_user|>hi<|end_message|>");
        assert_eq!(ids, vec![MESSAGE_USER_ID, 270, END_MESSAGE_ID]);
        assert_eq!(tok.decode(&ids, false), "<|message_user|>hi<|end_message|>");
        assert_eq!(tok.decode(&ids, true), "hi");
        let ordinary = tok.encode_ordinary("<|message_user|>");
        assert!(!ordinary.contains(&MESSAGE_USER_ID));
        assert_eq!(tok.decode(&ordinary, false), "<|message_user|>");
    }

    #[test]
    fn incremental_decoder_buffers_split_multibyte_sequences() {
        let tok = Arc::new(test_tokenizer());
        let mut dec = IncrementalTokenDecoder::new(Arc::clone(&tok));
        let sample = "Hi\u{1f980}\u{4e2d}!";
        let ids = tok.encode(sample);
        let mut emitted = String::new();
        let mut saw_pending = false;
        for id in ids {
            let chunk = dec.push_token(id);
            if dec.has_pending() {
                saw_pending = true;
            }
            assert!(!chunk.contains('\u{FFFD}'));
            emitted.push_str(&chunk);
        }
        emitted.push_str(&dec.finish());
        assert!(saw_pending);
        assert_eq!(emitted, sample);
        let mut trunc = tok.incremental_decoder();
        assert_eq!(trunc.push_token(0xE4), "");
        assert_eq!(trunc.push_token(0xB8), "");
        assert_eq!(trunc.finish(), "\u{FFFD}");
        let mut skip_dec = IncrementalTokenDecoder::with_skip_special(Arc::clone(&tok), true);
        assert_eq!(skip_dec.push_token(MESSAGE_USER_ID), "");
    }

    #[test]
    fn parallel_encoding_is_bit_exact_with_sequential() {
        let tok = test_tokenizer();
        let block = "hello world\n  indented 12345 caf\u{e9} line.\n\nTrailing   \nlast line";
        let mut big = String::with_capacity(80_000);
        for i in 0..400 {
            big.push_str(&format!("[row-{i}] {block}\n"));
        }
        big.push_str("tail");
        let chunks = split_ordinary_chunks(&big, 8);
        assert!(
            chunks.len() >= 4,
            "expected >=4 chunks, got {}",
            chunks.len()
        );
        assert_eq!(chunks.concat(), big);
        assert_eq!(tok.encode_parallel(&big, 8), tok.encode(&big));
        assert_eq!(tok.encode_parallel(&big, 2), tok.encode(&big));
        let mut single = String::with_capacity(64_000);
        for i in 0..600 {
            if i > 0 {
                single.push(' ');
            }
            single.push_str(&format!(
                "clause {i} isn't slow, it's 100% verified (caf\u{e9}) done."
            ));
        }
        assert!(!single.contains('\n'));
        let chunks = split_ordinary_chunks(&single, 8);
        assert!(
            chunks.len() >= 4,
            "expected >=4 space chunks, got {}",
            chunks.len()
        );
        assert_eq!(chunks.concat(), single);
        assert_eq!(tok.encode_parallel(&single, 8), tok.encode(&single));
    }

    #[test]
    fn from_json_file_parses_synthetic_tokenizer_json() {
        let (byte_to_char, _char_to_byte) = byte_level_tables();
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            vocab.insert(
                byte_to_char[b as usize].to_string(),
                serde_json::json!(u32::from(b)),
            );
        }
        vocab.insert("hello".to_string(), serde_json::json!(256));
        let doc = serde_json::json!({
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "byte_fallback": false,
                "vocab": vocab,
                "merges": [],
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": INKLING_PAT_STR}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
                ],
            },
            "added_tokens": [
                {"id": 257, "content": "<|message_user|>", "special": true},
            ],
            "normalizer": null,
        });
        let tmp =
            std::env::temp_dir().join(format!("inkling_tok_test_{}.json", std::process::id()));
        fs::write(&tmp, serde_json::to_string(&doc).unwrap()).unwrap();
        let tok = InklingTokenizer::from_file(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(tok.num_base_tokens(), 257);
        assert_eq!(tok.vocab_size(), 258);
        assert_eq!(tok.encode("<|message_user|>hello"), vec![257, 256]);
        assert_eq!(tok.decode(&[257, 256], false), "<|message_user|>hello");
        assert_eq!(tok.decode(&[257, 256], true), "hello");
    }

    fn golden_tokenizer_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("PERENCE_INKLING_TOKENIZER_JSON") {
            let path = std::path::PathBuf::from(p);
            if path.exists() {
                return Some(path);
            }
        }
        for candidate in [
            "/home/maximillan/models/sparkinkling/thinkingmachines--Inkling-2-Mini/tokenizer.json",
            "tokenizer.json",
        ] {
            let path = std::path::PathBuf::from(candidate);
            if path.exists() {
                return Some(path);
            }
        }
        None
    }

    #[test]
    fn golden_parity_with_huggingface_tokenizers() {
        let Some(path) = golden_tokenizer_path() else {
            eprintln!("skipping golden tokenizer parity: tokenizer.json not found");
            return;
        };
        let tok = InklingTokenizer::from_file(&path).expect("load real tokenizer.json");
        assert_eq!(tok.num_base_tokens(), BASE_VOCAB_SIZE);
        assert_eq!(tok.vocab_size(), TOTAL_VOCAB_SIZE);
        assert_eq!(tok.special_tokens().len(), NUM_ADDED_SPECIAL_TOKENS);
        assert_eq!(tok.eos_token_id(), EOS_TOKEN_ID);

        let cases: Vec<(&str, Vec<u32>)> = vec![
            ("Hello, world!", vec![32269, 11, 150770, 0]),
            (
                "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n",
                vec![
                    1719, 220, 46389, 7, 77, 8, 25, 198, 149862, 150003, 149934, 197012, 220, 16,
                    25, 198, 149860, 149862, 150583, 149934, 198, 149862, 150583, 220, 46389, 7,
                    77, 12, 16, 8, 196986, 220, 46389, 7, 77, 12, 17, 8, 198,
                ],
            ),
            (
                "{\"key\": \"value\", \"number\": 12345, \"items\": [1, 2, 3], \"nested\": {\"a\": true}}",
                vec![
                    90, 1, 1277, 1, 25, 196980, 1786, 1, 11, 196980, 1158, 1, 25, 220, 70904,
                    68358, 11, 196980, 70681, 1, 25, 196989, 16, 11, 220, 17, 11, 220, 18, 60, 11,
                    196980, 112324, 1, 25, 196983, 1, 64, 1, 25, 150302, 92, 92,
                ],
            ),
            (
                "Unicode: caf\u{e9} na\u{ef}ve r\u{e9}sum\u{e9} \u{3a9}\u{3bc}\u{3ad}\u{3b3}\u{3b1} \u{41f}\u{440}\u{438}\u{432}\u{435}\u{442} \u{4f60}\u{597d}\u{4e16}\u{754c} \u{3053}\u{3093}\u{306b}\u{3061}\u{306f} emoji \u{1f600}\u{1f980}\u{1f680} \u{f1} \u{fc} \u{e9} \u{e8}",
                vec![
                    1090, 115904, 25, 162389, 149946, 5169, 290, 150182, 118188, 176424, 70700,
                    121716, 152570, 68399, 220, 11739, 23643, 110174, 220, 116200, 2369, 144765,
                    220, 40688, 220, 110689, 117292, 108185, 155662, 151293, 150005, 150174,
                ],
            ),
            (
                "<|message_user|>Hello<|content_text|>Hi there<|end_message|>",
                vec![200000, 32269, 200004, 4896, 150102, 200010],
            ),
            (
                "<|message_model|><|content_thinking|>Let me think...<|end_message|><|content_text|>Answer<|content_model_end_sampling|>",
                vec![
                    200001, 200008, 2918, 149991, 150634, 145038, 200010, 200004, 3256, 200006,
                ],
            ),
            (
                "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}<|end_message|>",
                vec![
                    200001, 832, 62, 30847, 200049, 90, 1, 930, 1, 25, 1, 832, 62, 30847, 1, 11, 1,
                    70747, 1, 25, 90, 1, 2958, 1, 25, 1, 146151, 1, 92, 92, 200010,
                ],
            ),
            ("<|unused_200054|>", vec![200054]),
            (
                "Don't can't it's we're I'll you'd I'm 1234567",
                vec![
                    3158, 6, 83, 149951, 6, 83, 149921, 6, 82, 149961, 6, 261, 149904, 6, 359,
                    149941, 6, 67, 149904, 6, 76, 220, 70904, 81554, 22,
                ],
            ),
            (
                "1234567890 !@#$%^&*()_+-=[]{}|;:,.<>?/~ \t\r\n  spaces   ",
                vec![
                    70904, 81554, 91927, 15, 196999, 31, 2, 3, 4, 61, 5, 9, 68078, 62, 10, 145043,
                    69231, 70044, 91, 26, 25, 11, 13, 27, 29, 30, 14, 93, 220, 197, 68247, 220,
                    156465, 149862,
                ],
            ),
        ];
        for (text, expected) in &cases {
            assert_eq!(&tok.encode(text), expected, "encode mismatch for {text:?}");
            assert_eq!(
                tok.decode(expected, false),
                *text,
                "decode mismatch for {text:?}"
            );
            assert_eq!(
                tok.encode_parallel(text, DEFAULT_PARALLEL_WORKERS),
                *expected,
                "parallel mismatch for {text:?}"
            );
        }
        assert_eq!(tok.decode(&cases[4].1, true), "HelloHi there");
        assert_eq!(tok.decode(&cases[5].1, true), "Let me think...Answer");
        assert_eq!(tok.decode(&[IMAGE_TOKEN_ID], true), "");

        let long = "The quick brown fox jumps over the lazy dog 12345. ".repeat(300);
        let ids = tok.encode(&long);
        assert_eq!(ids.len(), 4501);
        assert_eq!(
            &ids[..20],
            &[
                371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 220,
                70904, 68358, 13, 149917, 157021, 161319, 220, 32329
            ]
        );
        assert_eq!(
            &ids[ids.len() - 20..],
            &[
                220, 70904, 68358, 13, 149917, 157021, 161319, 220, 32329, 160581, 82, 150053,
                149876, 161703, 153350, 220, 70904, 68358, 13, 220
            ]
        );
        assert_eq!(tok.decode(&ids, false), long);
        assert_eq!(tok.encode_parallel(&long, DEFAULT_PARALLEL_WORKERS), ids);
    }
}
