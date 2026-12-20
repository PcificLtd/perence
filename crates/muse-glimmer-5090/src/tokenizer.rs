use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::host_caps::detect_effective_cpus;

#[inline]
pub fn fast_hash_bytes_portable(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h ^= w;
        h = h.wrapping_mul(0x0100_0000_01b3).rotate_left(29);
    }
    for &b in chunks.remainder() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_mix_bytes(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_set1_epi64x(0x9e37_79b9_7f4a_7c15u64 as i64);
        let mul = _mm256_set1_epi64x(0xbf58_476d_1ce4_e5b9u64 as i64);
        let chunks = bytes.chunks_exact(32);
        let rem = chunks.remainder();
        for c in chunks {
            let v = _mm256_loadu_si256(c.as_ptr() as *const __m256i);
            acc = _mm256_xor_si256(acc, v);
            let hi = _mm256_srli_epi64(acc, 30);
            acc = _mm256_xor_si256(acc, hi);
            acc = _mm256_add_epi64(acc, _mm256_slli_epi64(acc, 13));
            acc = _mm256_xor_si256(acc, mul);
        }
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        let mut h = lanes[0]
            ^ lanes[1].rotate_left(17)
            ^ lanes[2].rotate_left(31)
            ^ lanes[3].rotate_left(47);
        if !rem.is_empty() {
            h ^= fast_hash_bytes_portable(rem);
        }
        h
    }
}

#[inline]
pub fn fast_hash_bytes_runtime(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 256 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { avx2_mix_bytes(bytes) };
        }
    }
    fast_hash_bytes_portable(bytes)
}

#[inline]
pub fn fnv_mix_u32(mut h: u64, v: u32) -> u64 {
    h ^= v as u64;
    h.wrapping_mul(0x0000_0100_0000_01b3)
}

pub fn adaptive_tokenize_workers(input_len: usize) -> usize {
    if input_len < 65_536 {
        return 1;
    }
    let cores = detect_effective_cpus();
    if cores < 4 {
        return 1;
    }
    (cores / 2).clamp(1, 24)
}

const STABLE_CHUNK_BYTES: usize = 4_096;

pub fn split_prefix_stable_ranges(text: &str) -> Vec<(usize, usize)> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut seg_start = 0usize;
    let mut scan = 0usize;
    while let Some(rel) = text[scan..].find("<|start|>") {
        let abs = scan + rel;
        if abs > seg_start {
            push_stable_segment_ranges(bytes, seg_start, abs, &mut ranges);
            seg_start = abs;
        }
        scan = abs + 9;
    }
    if seg_start < bytes.len() {
        push_stable_segment_ranges(bytes, seg_start, bytes.len(), &mut ranges);
    }
    ranges
}

fn push_stable_segment_ranges(
    bytes: &[u8],
    seg_start: usize,
    seg_end: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let mut cur = seg_start;
    while seg_end - cur > STABLE_CHUNK_BYTES {
        let search_from = (cur + STABLE_CHUNK_BYTES).max(cur + 1);
        let mut split_at = None;
        for p in search_from..seg_end {
            let next_b = bytes[p];
            if bytes[p - 1] == b'\n'
                && (next_b & 0xC0) != 0x80
                && !matches!(next_b, b'\n' | b'\r' | b'/' | 0x0B | 0x0C)
            {
                split_at = Some(p);
                break;
            }
        }
        match split_at {
            Some(p) if p > cur && p < seg_end => {
                out.push((cur, p));
                cur = p;
            }
            _ => break,
        }
    }
    if cur < seg_end {
        out.push((cur, seg_end));
    }
}

fn chunk_cache_key(bytes: &[u8]) -> u64 {
    fast_hash_bytes_runtime(bytes) ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[inline]
fn is_uni_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_uni_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_uni_upper_or_other_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_lowercase()
}

#[inline]
fn is_uni_lower_or_other_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_uppercase()
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    let u = c as u32;
    (0x0300..=0x036F).contains(&u)
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
}

#[inline]
fn is_upper_class(c: char) -> bool {
    is_uni_upper_or_other_letter(c) || is_combining_mark(c)
}

#[inline]
fn is_lower_class(c: char) -> bool {
    is_uni_lower_or_other_letter(c) || is_combining_mark(c)
}

fn match_contraction_suffix(s: &str) -> usize {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return 0;
    }
    let c1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if (c1 == b'r' && c2 == b'e') || (c1 == b'v' && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
            return 3;
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return 2;
    }
    0
}

fn next_pretok_end(s: &str) -> usize {
    let mut chars = s.char_indices();
    let Some((_, c0)) = chars.next() else {
        return 0;
    };

    if c0 != '\r' && c0 != '\n' && !is_uni_letter(c0) && !is_uni_number(c0) {
        let after_opt = c0.len_utf8();
        if let Some(end) = match_word_branch(&s[after_opt..], true) {
            return after_opt + end;
        }
    }
    if let Some(end) = match_word_branch(s, false) {
        return end;
    }
    if is_uni_number(c0) {
        let mut end = c0.len_utf8();
        for (cnt, (_, c)) in (1usize..).zip(s[end..].char_indices()) {
            if cnt >= 3 || !is_uni_number(c) {
                break;
            }
            end += c.len_utf8();
        }
        return end;
    }
    if c0 == ' ' {
        let after_sp = 1usize;
        if let Some((_, c1)) = s[after_sp..].char_indices().next()
            && !c1.is_whitespace()
            && !is_uni_letter(c1)
            && !is_uni_number(c1)
        {
            let mut end = after_sp;
            for (idx, c) in s[after_sp..].char_indices() {
                if c.is_whitespace() || is_uni_letter(c) || is_uni_number(c) {
                    break;
                }
                end = after_sp + idx + c.len_utf8();
            }
            let trail_start = end;
            for (idx, c) in s[trail_start..].char_indices() {
                if c == '\r' || c == '\n' || c == '/' {
                    end = trail_start + idx + c.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
    } else if !c0.is_whitespace() && !is_uni_letter(c0) && !is_uni_number(c0) {
        let mut end = c0.len_utf8();
        for (idx, c) in s[end..].char_indices() {
            if c.is_whitespace() || is_uni_letter(c) || is_uni_number(c) {
                break;
            }
            end = c0.len_utf8() + idx + c.len_utf8();
        }
        let trail_start = end;
        for (idx, c) in s[trail_start..].char_indices() {
            if c == '\r' || c == '\n' || c == '/' {
                end = trail_start + idx + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }
    if c0.is_whitespace() {
        let mut end = 0usize;
        let mut saw_nl = false;
        let mut last_nl_end = 0usize;
        for (idx, c) in s.char_indices() {
            if !c.is_whitespace() {
                break;
            }
            end = idx + c.len_utf8();
            if c == '\r' || c == '\n' {
                saw_nl = true;
                last_nl_end = end;
            } else if saw_nl {
                return last_nl_end;
            }
        }
        if saw_nl {
            return last_nl_end;
        }
        if end < s.len() {
            let mut ws_end_prev = 0usize;
            for (idx, c) in s.char_indices() {
                if !c.is_whitespace() {
                    break;
                }
                if idx + c.len_utf8() == end {
                    return if ws_end_prev > 0 { ws_end_prev } else { end };
                }
                ws_end_prev = idx + c.len_utf8();
            }
        }
        return end;
    }
    c0.len_utf8()
}

fn match_word_branch(s: &str, opt_prefix_used: bool) -> Option<usize> {
    let mut upper_end = 0usize;
    let mut upper_stack = [0usize; 32];
    let mut n_stack = 0usize;
    let mut upper_overflow: Vec<usize> = Vec::new();
    for (idx, c) in s.char_indices() {
        if is_upper_class(c) {
            upper_end = idx + c.len_utf8();
            if n_stack < upper_stack.len() {
                upper_stack[n_stack] = upper_end;
                n_stack += 1;
            } else {
                upper_overflow.push(upper_end);
            }
        } else {
            break;
        }
    }
    let mut best_b1: Option<usize> = None;
    let starts = std::iter::once(0usize)
        .chain(upper_stack[..n_stack].iter().copied())
        .chain(upper_overflow.iter().copied());
    for start_l in starts {
        let tail = &s[start_l..];
        let mut l_end = 0usize;
        for (idx, c) in tail.char_indices() {
            if is_lower_class(c) {
                l_end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        if l_end > 0 {
            let mut tot = start_l + l_end;
            tot += match_contraction_suffix(&s[tot..]);
            if best_b1.is_none_or(|b| tot > b) {
                best_b1 = Some(tot);
            }
            if start_l == 0 && !opt_prefix_used {
                break;
            }
            if best_b1.is_some() {
                break;
            }
        }
    }
    if best_b1.is_some() {
        return best_b1;
    }
    if upper_end > 0 {
        let mut l_end = 0usize;
        for (idx, c) in s[upper_end..].char_indices() {
            if is_lower_class(c) {
                l_end = idx + c.len_utf8();
            } else {
                break;
            }
        }
        let mut tot = upper_end + l_end;
        tot += match_contraction_suffix(&s[tot..]);
        return Some(tot);
    }
    None
}

fn build_byte_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xAC {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFF {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

#[derive(Clone, Copy)]
struct EncSlot {
    hash: u64,
    arena_off: u32,
    arena_len: u32,
    token_id: u32,
}

impl Default for EncSlot {
    fn default() -> Self {
        Self {
            hash: 0,
            arena_off: 0,
            arena_len: 0,
            token_id: u32::MAX,
        }
    }
}

pub struct MuseTokenizer {
    vocab_arena: Vec<u8>,
    enc_table: Vec<EncSlot>,
    enc_mask: usize,
    merges: HashMap<(u32, u32), (u32, u32)>,
    decoder_spans: Vec<(u32, u32)>,
    specials: Vec<(String, u32)>,
    byte_tokens: [u32; 256],
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

impl MuseTokenizer {
    pub fn from_tokenizer_json(path: impl AsRef<Path>) -> Result<Self> {
        let raw = fs::read(path.as_ref())
            .with_context(|| format!("read tokenizer.json at {}", path.as_ref().display()))?;
        let root: Value = serde_json::from_slice(&raw).context("parse tokenizer.json")?;
        let (byte_to_unicode, unicode_to_byte) = build_byte_to_unicode();

        let vocab_obj = root
            .pointer("/model/vocab")
            .and_then(|v| v.as_object())
            .context("missing model.vocab in tokenizer.json")?;

        let mut max_id = 0usize;
        for v in vocab_obj.values() {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        let added = root
            .get("added_tokens")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        for tok in &added {
            if let Some(id) = tok.get("id").and_then(|v| v.as_u64()) {
                max_id = max_id.max(id as usize);
            }
        }

        let cap = ((vocab_obj.len() + added.len()) * 2)
            .next_power_of_two()
            .max(1024);
        let mut enc_table = vec![EncSlot::default(); cap];
        let enc_mask = cap - 1;
        let mut vocab_arena = Vec::with_capacity(4 * 1024 * 1024);
        let mut decoder_spans = vec![(0u32, 0u32); max_id + 1];
        let mut id_by_str: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());

        let insert_slot = |arena: &mut Vec<u8>, table: &mut [EncSlot], s: &str, id: u32| {
            let bytes = s.as_bytes();
            let off = arena.len() as u32;
            arena.extend_from_slice(bytes);
            let h = fast_hash_bytes_portable(bytes);
            let mut idx = (h as usize) & enc_mask;
            while table[idx].token_id != u32::MAX {
                idx = (idx + 1) & enc_mask;
            }
            table[idx] = EncSlot {
                hash: h,
                arena_off: off,
                arena_len: bytes.len() as u32,
                token_id: id,
            };
            (off, bytes.len() as u32)
        };

        let mut byte_tokens = [0u32; 256];
        for (tok_str, id_val) in vocab_obj {
            let Some(id_u64) = id_val.as_u64() else {
                continue;
            };
            let id = id_u64 as u32;
            let decoded_bytes: Vec<u8> = tok_str
                .chars()
                .filter_map(|ch| unicode_to_byte.get(&ch).copied())
                .collect();
            let is_pure_bytelevel =
                decoded_bytes.len() == tok_str.chars().count() && !tok_str.is_empty();
            let store_bytes = if is_pure_bytelevel {
                decoded_bytes.as_slice()
            } else {
                tok_str.as_bytes()
            };
            let off = vocab_arena.len() as u32;
            vocab_arena.extend_from_slice(store_bytes);
            decoder_spans[id as usize] = (off, store_bytes.len() as u32);
            if is_pure_bytelevel && decoded_bytes.len() == 1 {
                byte_tokens[decoded_bytes[0] as usize] = id;
            }
            let raw_b = tok_str.as_bytes();
            let h = fast_hash_bytes_portable(raw_b);
            let mut idx = (h as usize) & enc_mask;
            while enc_table[idx].token_id != u32::MAX {
                idx = (idx + 1) & enc_mask;
            }
            let raw_off = if is_pure_bytelevel {
                let o = vocab_arena.len() as u32;
                vocab_arena.extend_from_slice(raw_b);
                o
            } else {
                off
            };
            enc_table[idx] = EncSlot {
                hash: h,
                arena_off: raw_off,
                arena_len: raw_b.len() as u32,
                token_id: id,
            };
            id_by_str.insert(tok_str.clone(), id);
        }

        let mut specials = Vec::new();
        for tok in &added {
            let Some(id_u64) = tok.get("id").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(content) = tok.get("content").and_then(|v| v.as_str()) else {
                continue;
            };
            let id = id_u64 as u32;
            let (off, len) = insert_slot(&mut vocab_arena, &mut enc_table, content, id);
            decoder_spans[id as usize] = (off, len);
            if tok.get("special").and_then(|v| v.as_bool()).unwrap_or(true)
                || content.starts_with("<|")
            {
                specials.push((content.to_string(), id));
            }
        }
        specials.sort_by_key(|b| std::cmp::Reverse(b.0.len()));

        let mut merges = HashMap::new();
        if let Some(merge_arr) = root.pointer("/model/merges").and_then(|v| v.as_array()) {
            merges.reserve(merge_arr.len());
            for (rank, m) in merge_arr.iter().enumerate() {
                let pair = if let Some(s) = m.as_str() {
                    s.split_once(' ')
                } else if let Some(a) = m.as_array()
                    && a.len() == 2
                {
                    match (a[0].as_str(), a[1].as_str()) {
                        (Some(x), Some(y)) => Some((x, y)),
                        _ => None,
                    }
                } else {
                    None
                };
                let Some((l_str, r_str)) = pair else {
                    continue;
                };
                if let (Some(&lid), Some(&rid)) = (id_by_str.get(l_str), id_by_str.get(r_str)) {
                    let merged = format!("{l_str}{r_str}");
                    if let Some(&mid) = id_by_str.get(&merged) {
                        merges.insert((lid, rid), (rank as u32, mid));
                    }
                }
            }
        }

        if vocab_arena.is_empty() {
            bail!("tokenizer.json produced empty vocab arena");
        }
        Ok(Self {
            vocab_arena,
            enc_table,
            enc_mask,
            merges,
            decoder_spans,
            specials,
            byte_tokens,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    pub fn byte_fallback_for_test() -> Self {
        let (byte_to_unicode, unicode_to_byte) = build_byte_to_unicode();
        let mut vocab_arena = Vec::new();
        let mut decoder_spans = vec![(0u32, 0u32); 202_048];
        let mut byte_tokens = [0u32; 256];
        for b in 0u8..=255 {
            let off = vocab_arena.len() as u32;
            vocab_arena.push(b);
            decoder_spans[b as usize] = (off, 1);
            byte_tokens[b as usize] = b as u32;
        }
        Self {
            vocab_arena,
            enc_table: vec![EncSlot::default(); 64],
            enc_mask: 63,
            merges: HashMap::new(),
            decoder_spans,
            specials: vec![
                ("<|begin_of_text|>".to_string(), 200_000),
                ("<|end_of_text|>".to_string(), 200_001),
                ("<|eom|>".to_string(), 200_007),
                ("<|eot|>".to_string(), 200_008),
                ("<|start|>".to_string(), 200_022),
                ("<|message|>".to_string(), 200_023),
                ("<|video|>".to_string(), 200_091),
                ("<|patch|>".to_string(), 200_092),
            ],
            byte_tokens,
            byte_to_unicode,
            unicode_to_byte,
        }
    }

    #[inline]
    fn lookup_raw(&self, key: &[u8]) -> Option<u32> {
        let h = fast_hash_bytes_portable(key);
        let mut idx = (h as usize) & self.enc_mask;
        loop {
            let slot = self.enc_table[idx];
            if slot.token_id == u32::MAX {
                return None;
            }
            if slot.hash == h && slot.arena_len as usize == key.len() {
                let s = slot.arena_off as usize;
                if &self.vocab_arena[s..s + key.len()] == key {
                    return Some(slot.token_id);
                }
            }
            idx = (idx + 1) & self.enc_mask;
        }
    }

    fn encode_bpe_piece(&self, piece: &str, mapped: &mut String, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        mapped.clear();
        mapped.reserve(piece.len() * 2);
        for &b in piece.as_bytes() {
            mapped.push(self.byte_to_unicode[b as usize]);
        }
        if let Some(id) = self.lookup_raw(mapped.as_bytes()) {
            out.push(id);
            return;
        }
        let mut ids: Vec<u32> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_tokens[b as usize])
            .collect();
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_mid = 0u32;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, mid)) = self.merges.get(&(ids[i], ids[i + 1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pos = i;
                    best_mid = mid;
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_mid;
            ids.remove(best_pos + 1);
        }
        out.extend_from_slice(&ids);
    }

    fn encode_plain_segment(&self, seg: &str, out: &mut Vec<u32>) {
        let mut mapped = String::with_capacity(64);
        let mut i = 0usize;
        while i < seg.len() {
            let step = next_pretok_end(&seg[i..]).max(1);
            let next = (i + step).min(seg.len());
            self.encode_bpe_piece(&seg[i..next], &mut mapped, out);
            i = next;
        }
    }

    pub fn pretokenize_pieces<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces = Vec::new();
        let mut i = 0usize;
        while i < text.len() {
            let step = next_pretok_end(&text[i..]).max(1);
            let next = (i + step).min(text.len());
            pieces.push(&text[i..next]);
            i = next;
        }
        pieces
    }

    fn encode_chunk(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut pos = 0usize;
        while pos < text.len() {
            if let Some(rel) = text[pos..].find("<|") {
                if rel > 0 {
                    self.encode_plain_segment(&text[pos..pos + rel], &mut out);
                }
                let abs = pos + rel;
                let mut matched = None;
                for (tok, id) in &self.specials {
                    if text[abs..].starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
                if let Some((len, id)) = matched {
                    out.push(id);
                    pos = abs + len;
                    continue;
                }
                self.encode_plain_segment(&text[abs..abs + 2], &mut out);
                pos = abs + 2;
            } else {
                self.encode_plain_segment(&text[pos..], &mut out);
                break;
            }
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let ranges = split_prefix_stable_ranges(text);
        if ranges.is_empty() {
            return Vec::new();
        }
        if ranges.len() == 1 || adaptive_tokenize_workers(text.len()) <= 1 {
            let mut out = Vec::with_capacity(text.len() / 3 + 4);
            for (a, b) in ranges {
                out.extend_from_slice(&self.encode_chunk(&text[a..b]));
            }
            return out;
        }
        let workers = adaptive_tokenize_workers(text.len()).min(ranges.len());
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); ranges.len()];
        std::thread::scope(|s| {
            let batch = ranges.len().div_ceil(workers);
            let mut chunks_iter = parts.chunks_mut(batch);
            let mut handles = Vec::new();
            for (wi, part_slice) in (&mut chunks_iter).enumerate() {
                let start_i = wi * batch;
                let r_slice = &ranges[start_i..start_i + part_slice.len()];
                handles.push(s.spawn(move || {
                    for (slot, &(a, b)) in part_slice.iter_mut().zip(r_slice.iter()) {
                        *slot = self.encode_chunk(&text[a..b]);
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let mut out = Vec::with_capacity(total);
        for p in parts {
            out.extend_from_slice(&p);
        }
        out
    }

    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        if let Some(&(off, len)) = self.decoder_spans.get(id as usize) {
            let s = off as usize;
            &self.vocab_arena[s..s + len as usize]
        } else {
            &[]
        }
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            raw.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    pub fn unicode_to_byte_len(&self) -> usize {
        self.unicode_to_byte.len()
    }
}

pub struct TokenChunkCache {
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
    order: VecDeque<u64>,
    map: HashMap<u64, (usize, Vec<u32>)>,
}

impl TokenChunkCache {
    pub fn global() -> &'static RwLock<Self> {
        static CACHE: OnceLock<RwLock<TokenChunkCache>> = OnceLock::new();
        CACHE.get_or_init(|| {
            RwLock::new(Self {
                max_entries: 4096,
                max_bytes: 128 * 1024 * 1024,
                used_bytes: 0,
                order: VecDeque::with_capacity(4096),
                map: HashMap::with_capacity(4096),
            })
        })
    }

    pub fn lookup(&self, hash: u64) -> Option<Vec<u32>> {
        self.map.get(&hash).map(|(_, ids)| ids.clone())
    }

    pub fn insert(&mut self, hash: u64, ids: Vec<u32>) {
        let bytes = ids.len() * 4;
        if bytes > self.max_bytes {
            return;
        }
        if let Some((old_b, _)) = self.map.remove(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(old_b);
            self.order.retain(|x| *x != hash);
        }
        while self.order.len() >= self.max_entries || self.used_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some((ob, _)) = self.map.remove(&old) {
                self.used_bytes = self.used_bytes.saturating_sub(ob);
            }
        }
        self.used_bytes += bytes;
        self.order.push_back(hash);
        self.map.insert(hash, (bytes, ids));
    }

    pub fn encode_cached(tok: &MuseTokenizer, text: &str) -> Vec<u32> {
        let ranges = split_prefix_stable_ranges(text);
        if ranges.is_empty() {
            return Vec::new();
        }
        let mut parts: Vec<Option<Vec<u32>>> = vec![None; ranges.len()];
        let mut keys: Vec<u64> = Vec::with_capacity(ranges.len());
        let mut misses: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut miss_bytes = 0usize;
        {
            let guard = Self::global().read().unwrap();
            for (idx, &(a, b)) in ranges.iter().enumerate() {
                let slice_bytes = &text.as_bytes()[a..b];
                let k = chunk_cache_key(slice_bytes);
                keys.push(k);
                if let Some(hit) = guard.lookup(k) {
                    parts[idx] = Some(hit);
                } else {
                    miss_bytes += b - a;
                    misses.push((idx, a, b, k));
                }
            }
        }
        if !misses.is_empty() {
            let workers = adaptive_tokenize_workers(miss_bytes).min(misses.len());
            let encoded: Vec<(usize, u64, Vec<u32>)> = if workers <= 1 {
                misses
                    .iter()
                    .map(|&(idx, a, b, k)| (idx, k, tok.encode_chunk(&text[a..b])))
                    .collect()
            } else {
                let mut out_enc: Vec<(usize, u64, Vec<u32>)> = Vec::with_capacity(misses.len());
                std::thread::scope(|s| {
                    let batch = misses.len().div_ceil(workers);
                    let mut handles = Vec::new();
                    for chunk in misses.chunks(batch) {
                        handles.push(s.spawn(move || {
                            chunk
                                .iter()
                                .map(|&(idx, a, b, k)| (idx, k, tok.encode_chunk(&text[a..b])))
                                .collect::<Vec<_>>()
                        }));
                    }
                    for h in handles {
                        if let Ok(mut v) = h.join() {
                            out_enc.append(&mut v);
                        }
                    }
                });
                out_enc
            };
            let mut guard = Self::global().write().unwrap();
            for (idx, k, ids) in encoded {
                guard.insert(k, ids.clone());
                parts[idx] = Some(ids);
            }
        }
        let total: usize = parts
            .iter()
            .map(|p| p.as_ref().map_or(0, Vec::len))
            .sum();
        let mut out = Vec::with_capacity(total);
        for p in parts.into_iter().flatten() {
            out.extend_from_slice(&p);
        }
        out
    }
}
