//! Per-slot suffix (n-gram lookup) drafter.
//!
//! Structured output (JSON, tool calls, code edits) repeats spans that already appeared earlier
//! in the same request. Matching the stream's current suffix against its own history proposes
//! those continuations as extra speculative drafts at near-zero cost. State is strictly one
//! slot's own token stream: nothing is shared between requests, and `clear` wipes it.

use std::collections::HashMap;

/// Longest suffix order measured when ranking a match.
pub const MAX_SUFFIX_ORDER: usize = 16;
/// Shortest suffix order that may produce a proposal.
pub const MIN_SUFFIX_ORDER: usize = 3;
/// Order of the second, more selective index.
pub const LONG_INDEX_ORDER: usize = 6;
/// Most recent occurrences of a gram examined per lookup, bounding `propose` cost.
pub const MAX_CANDIDATES: usize = 32;
/// Suffix order at which a disagreeing suffix may override low-confidence DFlash2 drafts.
pub const STRONG_OVERRIDE_ORDER: usize = 6;
/// DFlash2 confidence below which a strong suffix match overrides it.
pub const LOW_DFLASH2_CONFIDENCE: f32 = 0.5;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct SuffixProposal {
    pub tokens: Vec<i32>,
    /// Matched suffix length (0 when there is no proposal), capped at `MAX_SUFFIX_ORDER`.
    pub match_order: usize,
    /// `match_order / 8`, capped at 1.0.
    pub confidence: f32,
}

#[derive(Debug, Clone, Default)]
pub struct SuffixDrafter {
    tokens: Vec<i32>,
    /// Gram hash -> end positions `p` with `tokens[p - n..p]` equal to the gram.
    short_index: HashMap<u64, Vec<u32>>,
    long_index: HashMap<u64, Vec<u32>>,
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Appends prompt or accepted tokens, indexing the 3-gram and 6-gram ending at each one.
    pub fn ingest_tokens(&mut self, tokens: &[i32]) {
        for &token in tokens {
            self.tokens.push(token);
            let end = self.tokens.len();
            for (order, index) in [
                (MIN_SUFFIX_ORDER, &mut self.short_index),
                (LONG_INDEX_ORDER, &mut self.long_index),
            ] {
                if end >= order {
                    let key = gram_hash(&self.tokens[end - order..]);
                    index.entry(key).or_default().push(end as u32);
                }
            }
        }
    }

    /// Continuation of the longest earlier occurrence of the stream's suffix, at most
    /// `max_drafts` tokens. The selective 6-gram index is tried first; the 3-gram index only
    /// when no candidate reaches order 6. Ties prefer the longer, then the more recent,
    /// continuation.
    pub fn propose(&self, max_drafts: usize) -> SuffixProposal {
        self.propose_after(&[], max_drafts)
    }

    /// Continuation of the longest earlier occurrence of `[self.tokens, extra_tail]`, at most
    /// `max_drafts` tokens, without mutating the drafter. Used when the drafter holds
    /// `history[..len - 1]` and `extra_tail` supplies `[cur_tok, drafts...]`.
    pub fn propose_after(&self, extra_tail: &[i32], max_drafts: usize) -> SuffixProposal {
        let len = self.tokens.len();
        let total = len + extra_tail.len();
        if max_drafts == 0 || len < MIN_SUFFIX_ORDER {
            return SuffixProposal::default();
        }
        let tok_at = |idx: usize| -> i32 {
            if idx < len {
                self.tokens[idx]
            } else {
                extra_tail[idx - len]
            }
        };
        let mut best: Option<(usize, usize)> = None; // (order, end position)
        for (order, index) in [
            (LONG_INDEX_ORDER, &self.long_index),
            (MIN_SUFFIX_ORDER, &self.short_index),
        ] {
            if best.is_some_and(|(o, _)| o >= LONG_INDEX_ORDER) || total < order {
                continue;
            }
            let key = (total - order..total).fold(0xcbf2_9ce4_8422_2325u64, |h, idx| {
                (h ^ u64::from(tok_at(idx) as u32)).wrapping_mul(0x0100_0000_01b3)
            });
            let Some(ends) = index.get(&key) else {
                continue;
            };
            for &end in ends.iter().rev().take(MAX_CANDIDATES) {
                let end = end as usize;
                if end >= len {
                    continue; // no historical continuation inside `self.tokens`
                }
                let matched = (1..=MAX_SUFFIX_ORDER.min(end).min(total))
                    .take_while(|&k| self.tokens[end - k] == tok_at(total - k))
                    .count();
                if matched < MIN_SUFFIX_ORDER {
                    continue; // hash collision or shorter than the gram
                }
                let span = |(o, e): (usize, usize)| (o, max_drafts.min(len - e));
                if best.is_none_or(|b| span((matched, end)) > span(b)) {
                    best = Some((matched, end));
                }
            }
        }
        match best {
            Some((match_order, end)) => SuffixProposal {
                tokens: self.tokens[end..len.min(end + max_drafts)].to_vec(),
                match_order,
                confidence: (match_order as f32 / 8.0).min(1.0),
            },
            None => SuffixProposal::default(),
        }
    }

    /// Zeroes the token buffer before dropping it so a released slot keeps no user tokens.
    pub fn clear(&mut self) {
        self.tokens.fill(0);
        std::hint::black_box(&self.tokens);
        self.tokens.clear();
        self.short_index.clear();
        self.long_index.clear();
    }
}

/// FNV-1a over the gram's tokens; collisions are rejected by `match_order`.
fn gram_hash(gram: &[i32]) -> u64 {
    gram.iter().fold(0xcbf2_9ce4_8422_2325, |h, &t| {
        (h ^ u64::from(t as u32)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Extends or (rarely) overrides DFlash2's drafts with a suffix proposal, returning at most
/// `max_k - 1` draft tokens.
pub fn merge_suffix_and_dflash2_drafts(
    dflash2_ids: &[i32],
    dflash2_conf: &[f32],
    suffix: &SuffixProposal,
    max_k: usize,
) -> Vec<i32> {
    let limit = max_k.saturating_sub(1);
    let dflash2 = &dflash2_ids[..dflash2_ids.len().min(limit)];
    let agreed = dflash2
        .iter()
        .zip(&suffix.tokens)
        .take_while(|(a, b)| a == b)
        .count();
    let extends = agreed == dflash2.len() && suffix.tokens.len() > dflash2.len();
    let overrides = agreed < dflash2.len()
        && suffix.match_order >= STRONG_OVERRIDE_ORDER
        && dflash2_conf
            .get(agreed)
            .is_some_and(|&c| c < LOW_DFLASH2_CONFIDENCE);
    if suffix.match_order >= MIN_SUFFIX_ORDER && (extends || overrides) {
        suffix.tokens[..suffix.tokens.len().min(limit)].to_vec()
    } else {
        dflash2.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn bytes(text: &str) -> Vec<i32> {
        text.bytes().map(i32::from).collect()
    }

    fn drafter(tokens: &[i32]) -> SuffixDrafter {
        let mut d = SuffixDrafter::new();
        d.ingest_tokens(tokens);
        d
    }

    #[test]
    fn longest_match_beats_more_recent_short_match() {
        // Suffix [1..=8] occurred at the start (order 8, continues 50..); its last three
        // tokens [6, 7, 8] occurred more recently after different context (order 3, continues 70..).
        let mut stream = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53, 99, 90, 91, 92, 6, 7, 8,
        ];
        stream.extend([70, 71, 72, 1, 2, 3, 4, 5, 6, 7, 8]);
        let p = drafter(&stream).propose(4);
        assert_eq!(p.match_order, 8);
        assert_eq!(p.tokens, vec![50, 51, 52, 53]);
        assert_eq!(p.confidence, 1.0);
    }

    #[test]
    fn tool_call_json_stream_proposes_eleven_tokens() {
        let d = drafter(&bytes(
            r#"{"tool":"read_file","args":{"path":"src/main.rs"}}
{"tool":"read_file","args":{"path":""#,
        ));
        let p = d.propose(11);
        assert_eq!(p.tokens, bytes("src/main.rs"));
        assert_eq!(p.match_order, MAX_SUFFIX_ORDER);
        assert_eq!(
            d.propose(64).tokens,
            bytes(r#"src/main.rs"}}"#)
                .iter()
                .chain(&[10])
                .chain(&bytes(r#"{"tool":"read_file","args":{"path":""#))
                .copied()
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn code_edit_stream_prefers_longest_context() {
        // `self.` appears often; only the full `let n = self.` context predicts `pages`.
        let d = drafter(&bytes(
            "let n = self.pages.len();\nlet m = self.slots.len();\nlet k = self.free.len();\nlet n = self.",
        ));
        let p = d.propose(11);
        assert_eq!(p.tokens, bytes("pages.len()"));
        assert_eq!(p.match_order, "let n = self.".len());
    }

    #[test]
    fn respects_min_order_and_returns_empty_without_match() {
        let empty = SuffixProposal::default();
        assert_eq!(SuffixDrafter::new().propose(11), empty);
        assert_eq!(drafter(&[1, 2, 3, 4, 5, 6]).propose(11), empty);
        // Only a 2-token suffix [5, 6] repeats: below MIN_SUFFIX_ORDER.
        assert_eq!(drafter(&[1, 5, 6, 9, 2, 5, 6]).propose(11), empty);
        // A 3-token suffix repeats: accepted at exactly MIN_SUFFIX_ORDER.
        let p = drafter(&[1, 5, 6, 7, 9, 2, 5, 6, 7]).propose(11);
        assert_eq!((p.match_order, p.tokens.clone()), (3, vec![9, 2, 5, 6, 7]));
        assert_eq!(p.confidence, 3.0 / 8.0);
        assert!(
            drafter(&[1, 5, 6, 7, 9, 2, 5, 6, 7])
                .propose(0)
                .tokens
                .is_empty()
        );
    }

    #[test]
    fn caps_proposal_at_max_drafts() {
        let stream: Vec<i32> = (0..40).map(|i| i % 13).collect();
        let p = drafter(&stream).propose(11);
        assert_eq!(p.tokens.len(), 11);
        assert_eq!(p.match_order, MAX_SUFFIX_ORDER);
        assert_eq!(p.tokens, (40..51).map(|i| i % 13).collect::<Vec<_>>());
    }

    #[test]
    fn incremental_ingest_matches_bulk_ingest() {
        let stream = bytes(r#"[{"id":1,"ok":true},{"id":2,"ok":true},{"id":3,"ok""#);
        let mut inc = SuffixDrafter::new();
        for t in &stream {
            inc.ingest_tokens(std::slice::from_ref(t));
        }
        assert_eq!(inc.propose(11), drafter(&stream).propose(11));
        assert_eq!(inc.propose(11).tokens, bytes(r#":true},{"id"#));
    }

    #[test]
    fn clear_wipes_all_state() {
        let mut d = drafter(&bytes(r#"{"a":1,"b":2}{"a":1,"b""#));
        assert!(!d.propose(4).tokens.is_empty());
        d.clear();
        assert!(d.is_empty() && d.tokens.is_empty());
        assert!(d.short_index.is_empty() && d.long_index.is_empty());
        assert_eq!(d.propose(11), SuffixProposal::default());
        // A cleared drafter never proposes from the previous request's tokens.
        d.ingest_tokens(&bytes(r#"{"a""#));
        assert!(d.propose(11).tokens.is_empty());
    }

    fn dflash() -> (Vec<i32>, Vec<f32>) {
        ((10..17).collect(), vec![0.9; 7])
    }

    fn suffix(tokens: Vec<i32>, match_order: usize) -> SuffixProposal {
        SuffixProposal {
            tokens,
            match_order,
            confidence: (match_order as f32 / 8.0).min(1.0),
        }
    }

    #[test]
    fn merge_extends_dflash2_with_agreeing_suffix() {
        let (ids, conf) = dflash();
        let s = suffix((10..21).collect(), 5);
        assert_eq!(
            merge_suffix_and_dflash2_drafts(&ids, &conf, &s, 12),
            (10..21).collect::<Vec<_>>()
        );
        // Capped at max_k - 1.
        assert_eq!(
            merge_suffix_and_dflash2_drafts(&ids, &conf, &s, 10),
            (10..19).collect::<Vec<_>>()
        );
        assert_eq!(
            merge_suffix_and_dflash2_drafts(&ids, &conf, &s, 6),
            (10..15).collect::<Vec<_>>()
        );
    }

    #[test]
    fn merge_preserves_dflash2_without_strong_suffix() {
        let (ids, conf) = dflash();
        let keep = |s: &SuffixProposal| merge_suffix_and_dflash2_drafts(&ids, &conf, s, 12);
        assert_eq!(keep(&SuffixProposal::default()), ids);
        // Agreeing but shorter: nothing to add.
        assert_eq!(keep(&suffix(vec![10, 11, 12], 4)), ids);
        // Disagrees with confident DFlash2, even on a long match.
        let mut diverging: Vec<i32> = vec![10, 11, 99];
        diverging.extend(100..108);
        assert_eq!(keep(&suffix(diverging.clone(), 4)), ids);
        assert_eq!(keep(&suffix(diverging, 9)), ids);
    }

    #[test]
    fn merge_overrides_low_confidence_dflash2_on_long_exact_match() {
        let (ids, mut conf) = dflash();
        conf[2] = 0.2; // DFlash2 is unsure exactly where the suffix disagrees
        let mut diverging: Vec<i32> = vec![10, 11, 99];
        diverging.extend(100..108);
        let s = suffix(diverging.clone(), STRONG_OVERRIDE_ORDER);
        assert_eq!(
            merge_suffix_and_dflash2_drafts(&ids, &conf, &s, 12),
            diverging
        );
        // A short match never overrides.
        let s = suffix(diverging, STRONG_OVERRIDE_ORDER - 1);
        assert_eq!(merge_suffix_and_dflash2_drafts(&ids, &conf, &s, 12), ids);
    }

    #[test]
    fn propose_after_matches_fed_token_without_off_by_one() {
        // SlotDraftState::sync holds `history[..len-1]` while `cur_tok` is the fed token.
        // History is [1, 2, 3, 4, 5, 99, 100, 101, 1, 2, 3, 4, 5] with cur_tok = 5.
        let mut d = SuffixDrafter::new();
        d.ingest_tokens(&[1, 2, 3, 4, 5, 99, 100, 101, 1, 2, 3, 4]);
        let p = d.propose_after(&[5], 4);
        assert_eq!(p.match_order, 5);
        assert_eq!(p.tokens, vec![99, 100, 101, 1]);

        // Extending past `[cur_tok, draft0]` continues from `100`.
        let p2 = d.propose_after(&[5, 99], 3);
        assert_eq!(p2.match_order, 6);
        assert_eq!(p2.tokens, vec![100, 101, 1]);
    }

    #[test]
    fn thirty_two_slots_propose_eleven_in_under_five_ms() {
        // 4,096-token tool-call prompts with per-slot varying arguments.
        let mut state: u32 = 0x9e37_79b9;
        let slots: Vec<SuffixDrafter> = (0..32)
            .map(|_| {
                let mut stream = Vec::with_capacity(4_096);
                while stream.len() < 4_096 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    stream.extend(bytes(r#"{"tool":"edit","args":{"line":"#));
                    stream.extend(bytes(&(state % 997).to_string()));
                    stream.extend(bytes(r#","path":"src/lib.rs"}}"#));
                }
                stream.truncate(4_096);
                drafter(&stream)
            })
            .collect();
        let start = Instant::now();
        let proposed: usize = slots.iter().map(|d| d.propose(11).tokens.len()).sum();
        let elapsed = start.elapsed();
        assert!(proposed > 0);
        assert!(
            elapsed.as_micros() < 5_000,
            "32 x propose(11) took {elapsed:?}"
        );
    }
}
