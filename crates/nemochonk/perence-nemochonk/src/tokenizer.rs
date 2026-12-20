use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use fancy_regex::Regex;
use serde::Deserialize;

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
    #[serde(default)]
    is_control: bool,
}

pub struct TekkenTokenizer {
    pattern: Regex,
    num_special_tokens: u32,
    vocab_size: usize,
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_by_id: Vec<Option<(String, bool)>>,
    special_by_str: HashMap<String, u32>,
}

impl TekkenTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("read tekken.json at {}", path.as_ref().display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let parsed: TekkenJson = serde_json::from_str(raw).context("parse tekken.json")?;
        let num_special = parsed.config.default_num_special_tokens;
        let max_bpe = parsed.config.default_vocab_size.saturating_sub(num_special);
        let pattern = Regex::new(&parsed.config.pattern).context("compile tekken regex")?;

        let mut encoder = HashMap::with_capacity(max_bpe);
        let mut decoder = vec![Vec::new(); max_bpe];
        for entry in parsed.vocab {
            let r = entry.rank as usize;
            if r >= max_bpe {
                continue;
            }
            let bytes = STANDARD
                .decode(&entry.token_bytes)
                .with_context(|| format!("base64 decode rank {r}"))?;
            encoder.insert(bytes.clone(), entry.rank);
            decoder[r] = bytes;
        }

        let mut special_by_id = vec![None; num_special];
        let mut special_by_str = HashMap::with_capacity(parsed.special_tokens.len());
        for st in parsed.special_tokens {
            let id = st.rank as usize;
            if id < num_special {
                special_by_str.insert(st.token_str.clone(), st.rank);
                special_by_id[id] = Some((st.token_str, st.is_control));
            }
        }

        Ok(Self {
            pattern,
            num_special_tokens: num_special as u32,
            vocab_size: parsed.config.default_vocab_size,
            encoder,
            decoder,
            special_by_id,
            special_by_str,
        })
    }

    pub fn synthetic_for_test() -> Self {
        let num_special = 1000usize;
        let mut encoder = HashMap::with_capacity(256);
        let mut decoder = vec![Vec::new(); 256];
        for b in 0u8..=255u8 {
            encoder.insert(vec![b], u32::from(b));
            decoder[b as usize] = vec![b];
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
            decoder,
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
        if text.len() <= 4096 {
            self.encode_ordinary_chunk(text, &mut out);
            return out;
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
            self.encode_ordinary_chunk(&text[start..end], &mut out);
            start = end;
        }
        out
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
            if id < self.num_special_tokens {
                if let Some((s, is_ctrl)) = self.special_str(id)
                    && (!skip_control || !is_ctrl)
                {
                    bytes.extend_from_slice(s.as_bytes());
                }
            } else {
                let rank = (id - self.num_special_tokens) as usize;
                if let Some(b) = self.decoder.get(rank) {
                    bytes.extend_from_slice(b);
                }
            }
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
            if let Some(b) = self.decoder.get(rank) {
                buf.extend_from_slice(b);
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
        self.pending.extend_from_slice(bytes);
        self.drain_valid()
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(std::str::from_utf8(&self.pending[..valid_up_to]).unwrap());
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    self.pending.drain(..valid_up_to + err_len);
                    out.push_str(&self.drain_valid());
                } else {
                    self.pending.drain(..valid_up_to);
                }
                out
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
}
