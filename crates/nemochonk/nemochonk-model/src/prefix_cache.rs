pub const MAX_CACHED_PREFIX_TOKENS: usize = 1_048_576;

#[inline]
pub fn fnv1a_tokens(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Debug, Clone)]
pub struct PrefixEntry<M> {
    pub hash: u64,
    pub prefix_len: usize,
    pub tokens: Vec<u32>,
    pub pages: Vec<i32>,
    pub meta: M,
    pub last_used: u64,
}

#[derive(Debug, Clone)]
pub struct PrefixMatch<M> {
    pub index: usize,
    pub prefix_len: usize,
    pub pages: Vec<i32>,
    pub has_partial_tail: bool,
    pub meta: M,
}

#[derive(Debug, Clone)]
pub struct PrefixIndex<M> {
    page_tokens: usize,
    clock: u64,
    entries: Vec<Option<PrefixEntry<M>>>,
}

impl<M: Copy> PrefixIndex<M> {
    pub fn new(max_slots: usize, page_tokens: usize) -> Self {
        assert!(page_tokens > 0, "page_tokens must be positive");
        Self {
            page_tokens,
            clock: 0,
            entries: (0..max_slots).map(|_| None).collect(),
        }
    }

    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|e| e.is_none())
    }

    pub fn find_longest_match(&mut self, prompt_tokens: &[u32]) -> Option<PrefixMatch<M>> {
        if prompt_tokens.len() <= 1 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, entry_opt) in self.entries.iter().enumerate() {
            if let Some(entry) = entry_opt
                && entry.prefix_len < prompt_tokens.len()
                && entry.prefix_len > best_len
            {
                let cand = &prompt_tokens[..entry.prefix_len];
                if cand.first() == entry.tokens.first()
                    && cand.last() == entry.tokens.last()
                    && cand[cand.len() / 2] == entry.tokens[entry.tokens.len() / 2]
                    && cand == entry.tokens.as_slice()
                    && fnv1a_tokens(cand) == entry.hash
                {
                    best_len = entry.prefix_len;
                    best_idx = Some(idx);
                }
            }
        }
        let idx = best_idx?;
        self.clock += 1;
        let entry = self.entries[idx].as_mut()?;
        entry.last_used = self.clock;
        Some(PrefixMatch {
            index: idx,
            prefix_len: entry.prefix_len,
            pages: entry.pages.clone(),
            has_partial_tail: !entry.prefix_len.is_multiple_of(self.page_tokens),
            meta: entry.meta,
        })
    }

    pub fn save(
        &mut self,
        seq_len: usize,
        prompt_tokens: &[u32],
        pages: Vec<i32>,
        meta_fn: impl FnOnce(usize) -> M,
    ) -> Option<(usize, Option<PrefixEntry<M>>)> {
        if self.entries.is_empty()
            || seq_len == 0
            || seq_len > MAX_CACHED_PREFIX_TOKENS
            || prompt_tokens.len() < seq_len
            || pages.len() != seq_len.div_ceil(self.page_tokens)
        {
            return None;
        }
        let prefix = &prompt_tokens[..seq_len];
        let hash = fnv1a_tokens(prefix);
        for entry in self.entries.iter_mut().flatten() {
            if entry.prefix_len == seq_len
                && entry.hash == hash
                && entry.tokens.as_slice() == prefix
            {
                self.clock += 1;
                entry.last_used = self.clock;
                return None;
            }
        }
        let victim = if let Some(empty) = self.entries.iter().position(|c| c.is_none()) {
            empty
        } else {
            self.entries
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.as_ref().map(|x| x.last_used).unwrap_or(0))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        let evicted = self.entries[victim].take();
        self.clock += 1;
        let meta = meta_fn(victim);
        self.entries[victim] = Some(PrefixEntry {
            hash,
            prefix_len: seq_len,
            tokens: prefix.to_vec(),
            pages,
            meta,
            last_used: self.clock,
        });
        Some((victim, evicted))
    }

    pub fn state_digest_with(&self, mut hash_meta: impl FnMut(M) -> u64) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h, self.page_tokens as u64);
        mix(&mut h, self.clock);
        mix(&mut h, self.entries.len() as u64);
        for (idx, entry_opt) in self.entries.iter().enumerate() {
            mix(&mut h, idx as u64);
            match entry_opt {
                None => mix(&mut h, 0),
                Some(entry) => {
                    mix(&mut h, 1);
                    mix(&mut h, entry.hash);
                    mix(&mut h, entry.prefix_len as u64);
                    mix(&mut h, entry.last_used);
                    mix(&mut h, hash_meta(entry.meta));
                    mix(&mut h, entry.pages.len() as u64);
                    for &p in &entry.pages {
                        mix(&mut h, p as u32 as u64);
                    }
                }
            }
        }
        h
    }

    #[cfg(test)]
    fn force_hash_for_test(&mut self, slot: usize, hash: u64) {
        if let Some(entry) = self.entries[slot].as_mut() {
            entry.hash = hash;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_token_equality_defeats_hash_collision() {
        let mut idx = PrefixIndex::new(4, 64);
        let a: Vec<u32> = (0..64).collect();
        let mut b: Vec<u32> = (0..64).collect();
        b[17] = 9999;
        let mut prompt_b = b.clone();
        prompt_b.push(42);

        let saved = idx.save(64, &a, vec![10], |s| s);
        assert!(saved.is_some());
        idx.force_hash_for_test(0, fnv1a_tokens(&b));
        assert!(
            idx.find_longest_match(&prompt_b).is_none(),
            "hash collision must never return a mismatched prefix"
        );
    }

    #[test]
    fn supports_non_64_aligned_prefixes_with_partial_tail_flag_and_strict_less() {
        let mut idx = PrefixIndex::new(4, 64);
        let tok95: Vec<u32> = (0..95).collect();
        let (slot, evicted) = idx.save(95, &tok95, vec![1, 2], |s| s).unwrap();
        assert_eq!(slot, 0);
        assert!(evicted.is_none());

        assert!(idx.find_longest_match(&tok95).is_none());

        let mut tok96 = tok95.clone();
        tok96.push(123);
        let m = idx.find_longest_match(&tok96).expect("95-token prefix must hit");
        assert_eq!(m.prefix_len, 95);
        assert_eq!(m.pages, vec![1, 2]);
        assert!(m.has_partial_tail);
        assert_eq!(m.meta, 0);
    }

    #[test]
    fn lru_eviction_and_1m_cap_work() {
        let mut idx = PrefixIndex::new(2, 64);
        let p1: Vec<u32> = (0..64).collect();
        let p2: Vec<u32> = (100..164).collect();
        let p3: Vec<u32> = (200..264).collect();
        idx.save(64, &p1, vec![1], |s| s).unwrap();
        idx.save(64, &p2, vec![2], |s| s).unwrap();

        let mut q1 = p1.clone();
        q1.push(1);
        assert!(idx.find_longest_match(&q1).is_some());

        let (victim, evicted) = idx.save(64, &p3, vec![3], |s| s).unwrap();
        assert_eq!(victim, 1);
        assert_eq!(evicted.unwrap().pages, vec![2]);

        let p64k: Vec<u32> = (0..65_536u32).collect();
        let p64k_pages = vec![7i32; p64k.len().div_ceil(64)];
        assert!(
            idx.save(p64k.len(), &p64k, p64k_pages, |s| s).is_some(),
            "64K coding-session prefix must be cacheable for 2x1M sessions"
        );
        let mut q64k = p64k;
        q64k.push(999);
        let m64k = idx.find_longest_match(&q64k).expect("64K prefix must hit");
        assert_eq!(m64k.prefix_len, 65_536);

        let huge: Vec<u32> = (0..MAX_CACHED_PREFIX_TOKENS as u32 + 64).collect();
        let huge_pages = vec![0i32; huge.len().div_ceil(64)];
        assert!(idx.save(huge.len(), &huge, huge_pages, |s| s).is_none());
    }

    #[test]
    fn midpoint_mismatch_rejects_shared_ends_prefix() {
        let mut idx = PrefixIndex::new(2, 64);
        let p: Vec<u32> = (0..128).collect();
        idx.save(128, &p, vec![1, 2], |s| s).unwrap();
        let mut q = p;
        q[64] = 999_999;
        q.push(5);
        assert!(idx.find_longest_match(&q).is_none());
    }

    #[test]
    fn find_longest_match_returns_longest_valid_and_skips_corrupted_longer_hash() {
        let mut idx = PrefixIndex::new(4, 64);
        let p128: Vec<u32> = (0..128).collect();
        idx.save(64, &p128[..64], vec![1], |s| s).unwrap();
        let (slot128, _) = idx.save(128, &p128, vec![1, 2], |s| s).unwrap();
        idx.force_hash_for_test(slot128, 0xdead_beef);

        let mut query = p128.clone();
        query.push(999);
        let m = idx.find_longest_match(&query).expect("64-tok fallback must hit");
        assert_eq!(m.prefix_len, 64);
        assert_eq!(m.pages, vec![1]);
    }

    #[test]
    fn find_longest_match_distinguishes_shared_prefix_tails() {
        let mut idx = PrefixIndex::new(8, 64);
        let base: Vec<u32> = (0..512).collect();
        let mut variants = Vec::new();
        for v in 0..4u32 {
            let mut p = base.clone();
            p.extend(0..512);
            p[1023] = 50_000 + v;
            idx.save(1024, &p, vec![v as i32; 16], |s| s).unwrap();
            variants.push(p);
        }
        for (v, p) in variants.iter().enumerate() {
            let mut q = p.clone();
            q.push(7);
            let m = idx.find_longest_match(&q).expect("variant must hit");
            assert_eq!(m.prefix_len, 1024);
            assert_eq!(m.meta, v);
        }
        let mut miss = base;
        miss.extend(0..512);
        miss[1023] = 99_999;
        miss.push(7);
        assert!(idx.find_longest_match(&miss).is_none());
        assert_eq!(idx.len(), 4);
    }

    #[test]
    fn state_digest_tracks_saves_hits_and_evictions() {
        let mut a = PrefixIndex::new(2, 64);
        let mut b = PrefixIndex::new(2, 64);
        assert_eq!(a.state_digest_with(|m| m as u64), b.state_digest_with(|m| m as u64));

        let p1: Vec<u32> = (0..64).collect();
        let p2: Vec<u32> = (64..128).collect();
        let p3: Vec<u32> = (128..192).collect();
        a.save(64, &p1, vec![10], |s| s).unwrap();
        assert_ne!(a.state_digest_with(|m| m as u64), b.state_digest_with(|m| m as u64));
        b.save(64, &p1, vec![10], |s| s).unwrap();
        assert_eq!(a.state_digest_with(|m| m as u64), b.state_digest_with(|m| m as u64));

        let mut q1 = p1.clone();
        q1.push(9);
        a.find_longest_match(&q1).unwrap();
        assert_ne!(a.state_digest_with(|m| m as u64), b.state_digest_with(|m| m as u64));
        b.find_longest_match(&q1).unwrap();
        assert_eq!(a.state_digest_with(|m| m as u64), b.state_digest_with(|m| m as u64));

        a.save(64, &p2, vec![11], |s| s).unwrap();
        b.save(64, &p2, vec![11], |s| s).unwrap();
        a.save(64, &p3, vec![12], |s| s).unwrap();
        b.save(64, &p3, vec![12], |s| s).unwrap();
        assert_eq!(a.state_digest_with(|m| m as u64), b.state_digest_with(|m| m as u64));
    }
}
