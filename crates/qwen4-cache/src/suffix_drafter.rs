use std::collections::HashMap;

pub const MAX_SUFFIX_ORDER: usize = 16;
pub const MIN_SUFFIX_ORDER: usize = 3;
pub const LONG_INDEX_ORDER: usize = 6;
pub const MAX_CANDIDATES: usize = 32;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct SuffixProposal {
    pub tokens: Vec<i32>,
    pub match_order: usize,
    pub confidence: f32,
}

#[derive(Debug, Clone, Default)]
pub struct SuffixDrafter {
    tokens: Vec<i32>,
    short_index: HashMap<u64, u32>,
    long_index: HashMap<u64, u32>,
    previous: Vec<[u32; 2]>,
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

    pub fn ingest_tokens(&mut self, tokens: &[i32]) {
        self.tokens.reserve(tokens.len());
        self.previous.reserve(tokens.len());
        for &token in tokens {
            self.tokens.push(token);
            let end = self.tokens.len();
            let mut links = [0; 2];
            for (chain, order, index) in [
                (0, MIN_SUFFIX_ORDER, &mut self.short_index),
                (1, LONG_INDEX_ORDER, &mut self.long_index),
            ] {
                if end >= order {
                    let key = gram_hash(&self.tokens[end - order..]);
                    links[chain] = index.insert(key, end as u32).unwrap_or(0);
                }
            }
            self.previous.push(links);
        }
    }

    pub fn propose(&self, max_drafts: usize) -> SuffixProposal {
        self.propose_after(&[], max_drafts)
    }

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
        let mut best: Option<(usize, usize)> = None;
        for (chain, order, index) in [
            (1, LONG_INDEX_ORDER, &self.long_index),
            (0, MIN_SUFFIX_ORDER, &self.short_index),
        ] {
            if best.is_some_and(|(o, _)| o >= LONG_INDEX_ORDER) || total < order {
                continue;
            }
            let key = (total - order..total).fold(0xcbf2_9ce4_8422_2325u64, |h, idx| {
                (h ^ u64::from(tok_at(idx) as u32)).wrapping_mul(0x0100_0000_01b3)
            });
            let mut next = index.get(&key).copied().unwrap_or(0);
            for _ in 0..MAX_CANDIDATES {
                if next == 0 {
                    break;
                }
                let end = next as usize;
                next = self.previous[end - 1][chain];
                if end >= len {
                    continue;
                }
                let matched = (1..=MAX_SUFFIX_ORDER.min(end).min(total))
                    .take_while(|&k| self.tokens[end - k] == tok_at(total - k))
                    .count();
                if matched < MIN_SUFFIX_ORDER {
                    continue;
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

    pub fn clear(&mut self) {
        self.tokens.fill(0);
        std::hint::black_box(&self.tokens);
        self.tokens.clear();
        self.previous.fill([0; 2]);
        std::hint::black_box(&self.previous);
        self.previous.clear();
        self.short_index.clear();
        self.long_index.clear();
    }
}

fn gram_hash(gram: &[i32]) -> u64 {
    gram.iter().fold(0xcbf2_9ce4_8422_2325, |h, &t| {
        (h ^ u64::from(t as u32)).wrapping_mul(0x0100_0000_01b3)
    })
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
    fn suffix_indexes_keep_one_position_per_key_and_forget_cleared_content() {
        let unique: Vec<i32> = (0..8192).collect();
        let mut d = drafter(&unique);
        for index in [&d.short_index, &d.long_index] {
            assert!(index.len() > 8100);
            assert_eq!(std::mem::size_of_val(index.values().next().unwrap()), 4);
        }
        for round in 0..8 {
            d.clear();
            let fresh = [0, 1, 2, -1 - round, 0, 1, 2];
            d.ingest_tokens(&fresh);
            assert_eq!(d.propose(1).tokens, [-1 - round]);
            assert_eq!(d.propose_after(&[10, 11, 12], 8), SuffixProposal::default());
            assert_eq!(d.len(), fresh.len());
        }
    }

    fn reverse_scan(tokens: &[i32], extra: &[i32], cap: usize) -> SuffixProposal {
        let mut best = SuffixProposal::default();
        let query = [tokens, extra].concat();
        for order in [LONG_INDEX_ORDER, MIN_SUFFIX_ORDER] {
            if cap == 0 || query.len() < order || best.match_order >= LONG_INDEX_ORDER {
                continue;
            }
            let key = gram_hash(&query[query.len() - order..]);
            let candidates = (order..=tokens.len())
                .rev()
                .filter(|&end| gram_hash(&tokens[end - order..end]) == key)
                .take(MAX_CANDIDATES);
            for end in candidates {
                if end == tokens.len() {
                    continue;
                }
                let matched = tokens[..end]
                    .iter()
                    .rev()
                    .zip(query.iter().rev())
                    .take(MAX_SUFFIX_ORDER)
                    .take_while(|(a, b)| a == b)
                    .count();
                let n = cap.min(tokens.len() - end);
                if matched >= MIN_SUFFIX_ORDER
                    && (matched, n) > (best.match_order, best.tokens.len())
                {
                    best = SuffixProposal {
                        tokens: tokens[end..end + n].to_vec(),
                        match_order: matched,
                        confidence: (matched as f32 / 8.0).min(1.0),
                    };
                }
            }
        }
        best
    }

    #[test]
    fn suffix_candidates_match_bounded_reverse_scan_on_repeated_and_varied_inputs() {
        let mut seed = 0x2498_0201u32;
        let varied: Vec<i32> = (0..1536)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed % 7) as i32 - 3
            })
            .collect();
        let code = bytes(include_str!("paged_slot_pool.rs"));
        let mut d = SuffixDrafter::new();
        for source in [&[4; 320][..], &code[..1536], &varied] {
            d.clear();
            for chunk in source.chunks(31) {
                d.ingest_tokens(chunk);
                let prefix = &source[..d.len()];
                for extra in [&[][..], &[4, 4, 4], &prefix[3..10]] {
                    for cap in [0, 1, 11, 64] {
                        assert_eq!(
                            d.propose_after(extra, cap),
                            reverse_scan(prefix, extra, cap)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn longest_match_beats_more_recent_short_match() {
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
        assert_eq!(drafter(&[1, 5, 6, 9, 2, 5, 6]).propose(11), empty);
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
        d.ingest_tokens(&bytes(r#"{"a""#));
        assert!(d.propose(11).tokens.is_empty());
    }

    #[test]
    fn propose_after_matches_fed_token_without_off_by_one() {
        let mut d = SuffixDrafter::new();
        d.ingest_tokens(&[1, 2, 3, 4, 5, 99, 100, 101, 1, 2, 3, 4]);
        let p = d.propose_after(&[5], 4);
        assert_eq!(p.match_order, 5);
        assert_eq!(p.tokens, vec![99, 100, 101, 1]);

        let p2 = d.propose_after(&[5, 99], 3);
        assert_eq!(p2.match_order, 6);
        assert_eq!(p2.tokens, vec![100, 101, 1]);
    }

    #[test]
    fn thirty_two_slots_propose_eleven_in_under_five_ms() {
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
