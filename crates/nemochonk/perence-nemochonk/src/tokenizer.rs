use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use fancy_regex::Regex;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct TekkenJson<'a> {
    #[serde(borrow)]
    config: TekkenConfig<'a>,
    #[serde(borrow)]
    vocab: Vec<TekkenVocabEntry<'a>>,
    #[serde(borrow)]
    special_tokens: Vec<TekkenSpecialToken<'a>>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig<'a> {
    #[serde(borrow)]
    pattern: Cow<'a, str>,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry<'a> {
    rank: u32,
    #[serde(borrow)]
    token_bytes: Cow<'a, str>,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken<'a> {
    rank: u32,
    #[serde(borrow)]
    token_str: Cow<'a, str>,
    #[serde(default)]
    is_control: bool,
}

pub struct TekkenTokenizer {
    pattern: Regex,
    num_special_tokens: u32,
    vocab_size: usize,
    encoder: HashMap<Box<[u8]>, u32>,
    decoder_data: Vec<u8>,
    decoder_spans: Vec<(u32, u32)>,
    special_by_id: Vec<Option<(String, bool)>>,
    special_by_str: HashMap<String, u32>,
}

impl TekkenTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read(path.as_ref())
            .with_context(|| format!("read tekken.json at {}", path.as_ref().display()))?;
        Self::from_json_bytes(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        Self::from_json_bytes(raw.as_bytes())
    }

    pub fn from_json_bytes(raw: &[u8]) -> Result<Self> {
        let parsed: TekkenJson<'_> = serde_json::from_slice(raw).context("parse tekken.json")?;
        let num_special = parsed.config.default_num_special_tokens;
        let max_bpe = parsed.config.default_vocab_size.saturating_sub(num_special);
        let pattern = Regex::new(&parsed.config.pattern).context("compile tekken regex")?;

        let mut encoder = HashMap::with_capacity(max_bpe);
        let mut decoder_data = Vec::with_capacity(max_bpe.saturating_mul(6));
        let mut decoder_spans = vec![(0u32, 0u32); max_bpe];
        let mut scratch = Vec::with_capacity(64);
        for entry in parsed.vocab {
            let r = entry.rank as usize;
            if r >= max_bpe {
                continue;
            }
            scratch.clear();
            STANDARD
                .decode_vec(entry.token_bytes.as_bytes(), &mut scratch)
                .with_context(|| format!("base64 decode rank {r}"))?;
            let off = u32::try_from(decoder_data.len()).context("tokenizer decoder arena overflow")?;
            let len = u32::try_from(scratch.len()).context("tokenizer token length overflow")?;
            decoder_data.extend_from_slice(&scratch);
            decoder_spans[r] = (off, len);
            encoder.insert(Box::<[u8]>::from(scratch.as_slice()), entry.rank);
        }

        let mut special_by_id = vec![None; num_special];
        let mut special_by_str = HashMap::with_capacity(parsed.special_tokens.len());
        for st in parsed.special_tokens {
            let id = st.rank as usize;
            if id < num_special {
                let s = st.token_str.into_owned();
                special_by_str.insert(s.clone(), st.rank);
                special_by_id[id] = Some((s, st.is_control));
            }
        }

        Ok(Self {
            pattern,
            num_special_tokens: num_special as u32,
            vocab_size: parsed.config.default_vocab_size,
            encoder,
            decoder_data,
            decoder_spans,
            special_by_id,
            special_by_str,
        })
    }

    pub fn synthetic_for_test() -> Self {
        let num_special = 1000usize;
        let mut encoder = HashMap::with_capacity(256);
        let mut decoder_data = Vec::with_capacity(256);
        let mut decoder_spans = vec![(0u32, 0u32); 256];
        for b in 0u8..=255u8 {
            encoder.insert(Box::<[u8]>::from(&[b][..]), u32::from(b));
            decoder_spans[b as usize] = (decoder_data.len() as u32, 1);
            decoder_data.push(b);
        }
        let mut special_by_id = vec![None; num_special];
        let mut special_by_str = HashMap::new();
        for &(id, s, ctrl) in &[
            (0u32, "<unk>", true),
            (1, "<s>", true),
            (2, "</s>", true),
            (3, "[INST]", true),
            (4, "[/INST]", true),
            (5, "[AVAILABLE_TOOLS]", true),
            (6, "[/AVAILABLE_TOOLS]", true),
            (7, "[TOOL_RESULTS]", true),
            (8, "[/TOOL_RESULTS]", true),
            (9, "[TOOL_CALLS]", true),
            (11, "<pad>", true),
            (17, "[SYSTEM_PROMPT]", true),
            (18, "[/SYSTEM_PROMPT]", true),
            (32, "[ARGS]", true),
            (33, "[CALL_ID]", true),
            (34, "[THINK]", false),
            (35, "[/THINK]", false),
            (36, "[MODEL_SETTINGS]", true),
            (37, "[/MODEL_SETTINGS]", true),
        ] {
            special_by_id[id as usize] = Some((s.to_string(), ctrl));
            special_by_str.insert(s.to_string(), id);
        }
        Self {
            pattern: Regex::new(r"\s+|\S+").unwrap(),
            num_special_tokens: num_special as u32,
            vocab_size: 262_144,
            encoder,
            decoder_data,
            decoder_spans,
            special_by_id,
            special_by_str,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.special_by_str.get(token).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        id < self.num_special_tokens
    }

    pub fn special_str(&self, id: u32) -> Option<(&str, bool)> {
        self.special_by_id
            .get(id as usize)
            .and_then(|o| o.as_ref())
            .map(|(s, c)| (s.as_str(), *c))
    }

    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_ordinary_into(text, &mut out);
        out
    }

    pub fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if text.len() <= 4096 {
            self.encode_ordinary_chunk(text, out);
            return;
        }
        let bytes = text.as_bytes();
        let mut start = 0usize;
        while start < bytes.len() {
            let mut end = (start + 4096).min(bytes.len());
            if end < bytes.len() {
                let mut found = None;
                let scan_lim = (end + 4096).min(bytes.len());
                for i in end..scan_lim.saturating_sub(1) {
                    if bytes[i] == b'\n' && bytes[i + 1].is_ascii_alphanumeric() {
                        found = Some(i + 1);
                        break;
                    }
                }
                end = match found {
                    Some(split) => split,
                    None => {
                        let mut sp = bytes.len();
                        for i in end..bytes.len().saturating_sub(1) {
                            if bytes[i] == b' ' && bytes[i + 1].is_ascii_alphanumeric() {
                                sp = i;
                                break;
                            }
                        }
                        sp
                    }
                };
            }
            self.encode_ordinary_chunk(&text[start..end], out);
            start = end;
        }
    }

    fn encode_ordinary_chunk(&self, text: &str, out: &mut Vec<u32>) {
        let mut pos = 0usize;
        while pos < text.len() {
            match self.pattern.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        self.bpe_encode_piece(&text.as_bytes()[pos..m.start()], out);
                    }
                    let piece = &text.as_bytes()[m.start()..m.end()];
                    if let Some(&rank) = self.encoder.get(piece) {
                        out.push(self.num_special_tokens + rank);
                    } else {
                        self.bpe_encode_piece(piece, out);
                    }
                    pos = m.end();
                }
                _ => {
                    self.bpe_encode_piece(&text.as_bytes()[pos..], out);
                    break;
                }
            }
        }
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(self.num_special_tokens + rank);
            }
            return;
        }
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 2 <= piece.len() {
                self.encoder
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, rank)) in parts.iter().enumerate() {
                if rank < min_rank {
                    min_rank = rank;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            if min_idx + 2 < parts.len() {
                let slice = &piece[parts[min_idx].0..parts[min_idx + 2].0];
                parts[min_idx].1 = self.encoder.get(slice).copied().unwrap_or(u32::MAX);
            } else {
                parts[min_idx].1 = u32::MAX;
            }
            if min_idx > 0 && min_idx + 1 < parts.len() {
                let slice = &piece[parts[min_idx - 1].0..parts[min_idx + 1].0];
                parts[min_idx - 1].1 = self.encoder.get(slice).copied().unwrap_or(u32::MAX);
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push(self.num_special_tokens + rank);
            } else {
                for &b in slice {
                    if let Some(&r) = self.encoder.get(&[b][..]) {
                        out.push(self.num_special_tokens + r);
                    }
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_control: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.push_token_bytes(id, skip_control, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn push_token_bytes(&self, id: u32, skip_control: bool, buf: &mut Vec<u8>) {
        if id < self.num_special_tokens {
            if let Some((s, is_ctrl)) = self.special_str(id)
                && (!skip_control || !is_ctrl)
            {
                buf.extend_from_slice(s.as_bytes());
            }
        } else {
            let rank = (id - self.num_special_tokens) as usize;
            if let Some(&(off, len)) = self.decoder_spans.get(rank)
                && len > 0
            {
                let start = off as usize;
                let end = start + len as usize;
                buf.extend_from_slice(&self.decoder_data[start..end]);
            }
        }
    }
}

#[derive(Debug, Default)]
pub struct StreamingUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamingUtf8Decoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        let mut out = String::new();
        self.push_into(bytes, &mut out);
        out
    }

    pub fn push_into(&mut self, bytes: &[u8], out: &mut String) {
        if bytes.is_empty() {
            return;
        }
        if self.pending.is_empty()
            && let Ok(s) = std::str::from_utf8(bytes)
        {
            out.push_str(s);
            return;
        }
        self.pending.extend_from_slice(bytes);
        self.drain_valid_into(out);
    }

    pub fn flush(&mut self) -> String {
        let mut out = String::new();
        self.flush_into(&mut out);
        out
    }

    pub fn flush_into(&mut self, out: &mut String) {
        if self.pending.is_empty() {
            return;
        }
        out.push_str(&String::from_utf8_lossy(&self.pending));
        self.pending.clear();
    }

    fn drain_valid_into(&mut self, out: &mut String) {
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(std::str::from_utf8(&self.pending[..valid_up_to]).unwrap());
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid_up_to + err_len);
                    } else {
                        self.pending.drain(..valid_up_to);
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_tokenizer_roundtrips_utf8_and_specials() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let ids = tok.encode_ordinary("Hello, world! 🚀");
        assert_eq!(tok.decode(&ids, true), "Hello, world! 🚀");
        assert_eq!(tok.special_id("[THINK]"), Some(34));
        assert_eq!(tok.special_id("[/THINK]"), Some(35));
        assert_eq!(tok.special_id("[MODEL_SETTINGS]"), Some(36));
    }

    #[test]
    fn streaming_utf8_decoder_handles_split_multibyte_emoji() {
        let mut dec = StreamingUtf8Decoder::default();
        let rocket = "🚀".as_bytes();
        assert_eq!(dec.push(&rocket[..2]), "");
        assert_eq!(dec.push(&rocket[2..]), "🚀");
    }

    #[test]
    fn chunked_encode_matches_unchunked_on_long_multiline_text() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let mut s = String::new();
        for i in 0..400 {
            s.push_str(&format!("Clause {i}: alpha beta gamma 123456.\n\nSection/{i}\n"));
        }
        let chunked = tok.encode_ordinary(&s);
        let mut unchunked = Vec::new();
        tok.encode_ordinary_chunk(&s, &mut unchunked);
        assert_eq!(chunked, unchunked);
    }

    #[test]
    fn from_json_str_uses_flat_arena_and_roundtrips_sparse_ranks() {
        let json = r#"{
            "config": {
                "pattern": "\\s+|\\S+",
                "default_vocab_size": 1008,
                "default_num_special_tokens": 1000
            },
            "vocab": [
                {"rank": 0, "token_bytes": "aGk="},
                {"rank": 3, "token_bytes": "IPCfmoA="},
                {"rank": 10, "token_bytes": "b3Zlcg=="}
            ],
            "special_tokens": [
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 34, "token_str": "[THINK]", "is_control": false}
            ]
        }"#;
        let tok = TekkenTokenizer::from_json_str(json).unwrap();
        assert_eq!(tok.vocab_size(), 1008);
        assert_eq!(tok.special_str(1), Some(("<s>", true)));
        assert_eq!(tok.special_str(34), Some(("[THINK]", false)));
        let mut ids = Vec::new();
        tok.encode_ordinary_into("hi", &mut ids);
        assert_eq!(ids, vec![1000]);
        assert_eq!(tok.decode(&[1000, 1003, 1001, 1010], true), "hi 🚀");
        let mut raw = Vec::new();
        tok.push_token_bytes(1003, true, &mut raw);
        assert_eq!(raw, " 🚀".as_bytes());
    }

    #[test]
    fn streaming_utf8_push_into_handles_ascii_split_and_invalid_bytes() {
        let mut dec = StreamingUtf8Decoder::default();
        let mut out = String::new();
        dec.push_into(b"hello ", &mut out);
        assert_eq!(out, "hello ");

        let rocket = "🚀".as_bytes();
        dec.push_into(&[b'A', rocket[0], rocket[1]], &mut out);
        assert_eq!(out, "hello A");
        dec.push_into(&rocket[2..], &mut out);
        assert_eq!(out, "hello A🚀");

        dec.push_into(&[0xFF, b'Z'], &mut out);
        assert_eq!(out, "hello A🚀\u{FFFD}Z");

        dec.push_into(&rocket[..2], &mut out);
        dec.flush_into(&mut out);
        assert_eq!(out, "hello A🚀\u{FFFD}Z\u{FFFD}");
    }
}
