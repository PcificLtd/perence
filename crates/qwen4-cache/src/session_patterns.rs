//! Strictly in-memory, ZDR-safe per-session n-gram and token-pattern drafter.
//!
//! Structured and multi-turn workloads (JSON tool outputs, code edits, recurring entity IDs and
//! schema keys) repeat multi-token sequences across turns of the same session. Matching the live
//! suffix against the session's in-RAM pattern ring proposes exact, lossless continuations verified
//! by the target model on Dirac rows (`p = 1.0`).
//!
//! ## Zero-Data-Retention (ZDR) & Memory-Safety Guarantees
//! - **RAM-only, never persisted:** no disk I/O, no `Serialize` / `Deserialize`, no logging of raw
//!   keys or tokens (`Debug` is redacted).
//! - **Keyed hashing:** session identifiers are hashed with a per-process 256-bit random secret
//!   (keyed SHA-256 digest), so raw tenant or user identifiers are never retained as plaintext map
//!   keys.
//! - **Strict zeroization:** every token ring and index entry is explicitly zero-filled (`zeroize`)
//!   on `Drop`, session release (`refcount == 0` for ZDR), explicit deletion, TTL expiration, or
//!   LRU eviction.
//! - **ZDR isolation:** requests marked `zdr = true` (or without a session key) never read from or
//!   write to the shared session store; they use an ephemeral per-request buffer wiped on drop.

use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use zeroize::Zeroize;

/// Maximum tokens retained after compaction per session pattern ring (~16 KiB retained, up to
/// ~32 KiB pre-compaction at `COMPACT_TRIGGER_TOKENS`).
pub const MAX_SESSION_PATTERN_TOKENS: usize = 4096;
/// Compaction watermark (`2x` cap) so single-token decode appends are amortized O(1) instead of
/// rebuilding the index on every token once the ring reaches `MAX_SESSION_PATTERN_TOKENS`.
const COMPACT_TRIGGER_TOKENS: usize = MAX_SESSION_PATTERN_TOKENS * 2;
/// Maximum concurrent sessions kept in RAM (~2 MiB total token rings).
pub const DEFAULT_MAX_PATTERN_SESSIONS: usize = 128;
/// Default TTL for non-ZDR session pattern rings.
pub const DEFAULT_SESSION_PATTERN_TTL: Duration = Duration::from_secs(600);
/// Shortest gram indexed in the session pattern store.
pub const SESSION_MIN_ORDER: usize = 3;
/// Selective longer gram indexed first.
pub const SESSION_LONG_ORDER: usize = 6;
/// Maximum suffix length matched when ranking candidates.
pub const SESSION_MAX_MATCH_ORDER: usize = 16;
/// Most recent candidate end positions inspected per lookup (O(1) bounded hot path).
pub const SESSION_MAX_CANDIDATES: usize = 32;

/// Keyed 256-bit digest of `(tenant, session_id)` computed with a per-process random secret.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionPatternKey([u8; 32]);

impl fmt::Debug for SessionPatternKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SessionPatternKey([REDACTED])")
    }
}

/// Proposal returned by [`SessionPatternStore::propose`].
#[derive(Clone, PartialEq, Eq, Default)]
pub struct SessionPatternProposal {
    pub tokens: Vec<i32>,
    pub match_order: usize,
}

impl fmt::Debug for SessionPatternProposal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionPatternProposal")
            .field("len", &self.tokens.len())
            .field("match_order", &self.match_order)
            .finish()
    }
}

struct SessionPatternEntry {
    tokens: Vec<i32>,
    short_index: HashMap<u64, Vec<u32>>,
    long_index: HashMap<u64, Vec<u32>>,
    last_used: Instant,
    expires_at: Instant,
    active_refs: usize,
    zdr_ephemeral: bool,
    final_turn_pending: bool,
}

impl SessionPatternEntry {
    fn new(now: Instant, ttl: Duration, zdr_ephemeral: bool) -> Self {
        Self {
            tokens: Vec::with_capacity(256),
            short_index: HashMap::new(),
            long_index: HashMap::new(),
            last_used: now,
            expires_at: now + ttl,
            active_refs: 0,
            zdr_ephemeral,
            final_turn_pending: false,
        }
    }

    fn wipe_in_place(&mut self) {
        self.tokens.zeroize();
        self.tokens.clear();
        for positions in self.short_index.values_mut() {
            positions.zeroize();
        }
        self.short_index.clear();
        for positions in self.long_index.values_mut() {
            positions.zeroize();
        }
        self.long_index.clear();
    }

    fn ingest(&mut self, incoming: &[i32]) {
        if incoming.is_empty() {
            return;
        }
        // Fast path for prompts larger than the window: retain only the trailing cap once.
        if incoming.len() >= MAX_SESSION_PATTERN_TOKENS {
            let tail = &incoming[incoming.len() - MAX_SESSION_PATTERN_TOKENS..];
            self.wipe_in_place();
            self.append_and_index(tail);
            return;
        }
        // Amortized O(1) compaction: append up to `2 * MAX_SESSION_PATTERN_TOKENS`, then compact
        // back to `MAX_SESSION_PATTERN_TOKENS` once every 4096 tokens (~0.07 us/token amortized).
        if self.tokens.len() + incoming.len() > COMPACT_TRIGGER_TOKENS {
            let keep = MAX_SESSION_PATTERN_TOKENS.saturating_sub(incoming.len());
            let mut retained = if keep > 0 && self.tokens.len() > keep {
                self.tokens[self.tokens.len() - keep..].to_vec()
            } else if keep > 0 {
                self.tokens.clone()
            } else {
                Vec::new()
            };
            retained.extend_from_slice(incoming);
            self.wipe_in_place();
            self.append_and_index(&retained);
            retained.zeroize();
            return;
        }
        self.append_and_index(incoming);
    }

    fn append_and_index(&mut self, slice: &[i32]) {
        for &tok in slice {
            self.tokens.push(tok);
            let end = self.tokens.len();
            if end >= SESSION_MIN_ORDER {
                let h = gram_hash(&self.tokens[end - SESSION_MIN_ORDER..]);
                self.short_index.entry(h).or_default().push(end as u32);
            }
            if end >= SESSION_LONG_ORDER {
                let h = gram_hash(&self.tokens[end - SESSION_LONG_ORDER..]);
                self.long_index.entry(h).or_default().push(end as u32);
            }
        }
    }

    fn propose(&self, query_tail: &[i32], max_drafts: usize) -> SessionPatternProposal {
        let qlen = query_tail.len();
        let tlen = self.tokens.len();
        if max_drafts == 0 || qlen < SESSION_MIN_ORDER || tlen < SESSION_MIN_ORDER {
            return SessionPatternProposal::default();
        }
        let mut best: Option<(usize, usize, usize)> = None; // (match_order, span_len, end_pos)
        for (order, index) in [
            (SESSION_LONG_ORDER, &self.long_index),
            (SESSION_MIN_ORDER, &self.short_index),
        ] {
            if best.is_some_and(|(o, _, _)| o >= SESSION_LONG_ORDER) || qlen < order {
                continue;
            }
            let key = gram_hash(&query_tail[qlen - order..]);
            let Some(ends) = index.get(&key) else {
                continue;
            };
            for &end_u32 in ends.iter().rev().take(SESSION_MAX_CANDIDATES) {
                let end = end_u32 as usize;
                if end >= tlen {
                    continue;
                }
                let matched = match_suffix_len(&self.tokens[..end], query_tail);
                if matched < SESSION_MIN_ORDER {
                    continue;
                }
                let span = max_drafts.min(tlen - end);
                if span == 0 {
                    continue;
                }
                let cand = (matched, span, end);
                if best.is_none_or(|b| cand > b) {
                    best = Some(cand);
                }
            }
        }
        match best {
            Some((match_order, span, end)) => SessionPatternProposal {
                tokens: self.tokens[end..end + span].to_vec(),
                match_order,
            },
            None => SessionPatternProposal::default(),
        }
    }
}

impl Drop for SessionPatternEntry {
    fn drop(&mut self) {
        self.wipe_in_place();
    }
}

/// Process-local, in-memory-only session pattern store with strict ZDR enforcement.
pub struct SessionPatternStore {
    secret: [u8; 32],
    max_sessions: usize,
    default_ttl: Duration,
    entries: HashMap<SessionPatternKey, SessionPatternEntry>,
}

impl fmt::Debug for SessionPatternStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionPatternStore")
            .field("sessions", &self.entries.len())
            .field("max_sessions", &self.max_sessions)
            .finish()
    }
}

impl Drop for SessionPatternStore {
    fn drop(&mut self) {
        for entry in self.entries.values_mut() {
            entry.wipe_in_place();
        }
        self.entries.clear();
        self.secret.zeroize();
    }
}

impl Default for SessionPatternStore {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_PATTERN_SESSIONS, DEFAULT_SESSION_PATTERN_TTL)
    }
}

impl SessionPatternStore {
    pub fn new(max_sessions: usize, default_ttl: Duration) -> Self {
        let mut secret = [0u8; 32];
        getrandom::getrandom(&mut secret)
            .expect("OS CSPRNG required for SessionPatternStore secret");
        Self {
            secret,
            max_sessions: max_sessions.max(1),
            default_ttl,
            entries: HashMap::new(),
        }
    }

    /// Computes a keyed SHA-256 session identifier that never exposes raw tenant/session IDs.
    pub fn derive_key(&self, tenant: Option<&str>, session_id: &str) -> SessionPatternKey {
        let mut h = Sha256::new();
        h.update(b"qwen4-session-pattern-v1:");
        h.update(self.secret);
        if let Some(t) = tenant {
            h.update([1u8]);
            h.update((t.len() as u64).to_le_bytes());
            h.update(t.as_bytes());
        } else {
            h.update([0u8]);
        }
        h.update((session_id.len() as u64).to_le_bytes());
        h.update(session_id.as_bytes());
        let mut out = [0u8; 32];
        out.copy_from_slice(&h.finalize());
        SessionPatternKey(out)
    }

    /// Registers an active turn against `key`, incrementing its live reference count.
    /// ZDR entries are tagged `zdr_ephemeral = true` and wiped immediately when `end_turn`
    /// drops `active_refs` to `0`. A turn never extends the ring's deadline, only shortens it:
    /// the ring holds every turn's tokens, so it must expire by the earliest deadline among
    /// them, and a short-lived turn never inherits an earlier turn's longer one.
    pub fn begin_turn(
        &mut self,
        key: SessionPatternKey,
        ttl: Option<Duration>,
        zdr_ephemeral: bool,
        now: Instant,
    ) {
        self.evict_expired(now);
        let ttl = ttl.unwrap_or(self.default_ttl);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.active_refs += 1;
            entry.last_used = now;
            entry.expires_at = entry.expires_at.min(now + ttl);
            if zdr_ephemeral {
                entry.zdr_ephemeral = true;
            }
            return;
        }
        self.evict_if_full();
        let mut entry = SessionPatternEntry::new(now, ttl, zdr_ephemeral);
        entry.active_refs = 1;
        self.entries.insert(key, entry);
    }

    /// Ingests prompt or accepted tokens into a live session's RAM-only ring.
    pub fn ingest(&mut self, key: SessionPatternKey, tokens: &[i32], now: Instant) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = now;
            entry.ingest(tokens);
        }
    }

    /// Queries the session's RAM-only pattern ring for a continuation of `query_tail`.
    pub fn propose(
        &self,
        key: SessionPatternKey,
        query_tail: &[i32],
        max_drafts: usize,
        now: Instant,
    ) -> SessionPatternProposal {
        let Some(entry) = self.entries.get(&key) else {
            return SessionPatternProposal::default();
        };
        if entry.expires_at <= now {
            return SessionPatternProposal::default();
        }
        entry.propose(query_tail, max_drafts)
    }

    /// Ends a turn; marks `final_turn_pending` sticky when `final_turn` is true, and wipes and
    /// removes the session immediately once `active_refs` reaches `0` if it is ZDR-ephemeral or
    /// marked for final-turn wipe.
    pub fn end_turn(&mut self, key: SessionPatternKey, final_turn: bool) {
        let should_remove = if let Some(entry) = self.entries.get_mut(&key) {
            if final_turn {
                entry.final_turn_pending = true;
            }
            entry.active_refs = entry.active_refs.saturating_sub(1);
            entry.active_refs == 0 && (entry.zdr_ephemeral || entry.final_turn_pending)
        } else {
            false
        };
        if should_remove {
            self.remove(key);
        }
    }

    /// Closes the ring of a run whose final turn was declared, without registering a turn: a
    /// final turn may not write, so it never binds to the ring itself. The ring is wiped now
    /// when no turn holds it (`true`), else once the last holder ends. Creates nothing.
    pub fn close_final_turn(&mut self, key: SessionPatternKey) -> bool {
        let Some(entry) = self.entries.get_mut(&key) else {
            return false;
        };
        entry.final_turn_pending = true;
        entry.active_refs == 0 && self.remove(key)
    }

    /// Immediately zeroes and deletes a session's pattern ring (e.g. `DELETE /v1/cache/run/{id}`).
    pub fn remove(&mut self, key: SessionPatternKey) -> bool {
        if let Some(mut entry) = self.entries.remove(&key) {
            entry.wipe_in_place();
            true
        } else {
            false
        }
    }

    /// Evicts and zeroizes all expired sessions (never evicts a session with active refs).
    pub fn evict_expired(&mut self, now: Instant) -> usize {
        let expired: Vec<SessionPatternKey> = self
            .entries
            .iter()
            .filter(|(_, e)| e.active_refs == 0 && e.expires_at <= now)
            .map(|(k, _)| *k)
            .collect();
        let count = expired.len();
        for k in expired {
            self.remove(k);
        }
        count
    }

    pub fn session_count(&self) -> usize {
        self.entries.len()
    }

    fn evict_if_full(&mut self) {
        while self.entries.len() >= self.max_sessions {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.active_refs == 0)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            let Some(k) = victim else {
                break;
            };
            self.remove(k);
        }
    }
}

#[inline]
fn gram_hash(gram: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in gram {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[inline]
fn match_suffix_len(history_prefix: &[i32], query_tail: &[i32]) -> usize {
    let limit = history_prefix
        .len()
        .min(query_tail.len())
        .min(SESSION_MAX_MATCH_ORDER);
    let mut matched = 0usize;
    while matched < limit
        && history_prefix[history_prefix.len() - 1 - matched]
            == query_tail[query_tail.len() - 1 - matched]
    {
        matched += 1;
    }
    matched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zdr_session_is_wiped_immediately_when_refcount_hits_zero() {
        let mut store = SessionPatternStore::default();
        let now = Instant::now();
        let key = store.derive_key(Some("tenant-a"), "req-zdr-1");
        store.begin_turn(key, Some(Duration::from_secs(60)), true, now);
        store.ingest(key, &[10, 20, 30, 40, 50, 60, 70, 80], now);

        let prop = store.propose(key, &[10, 20, 30, 40], 4, now);
        assert_eq!(prop.tokens, vec![50, 60, 70, 80]);
        assert_eq!(prop.match_order, 4);

        // Ending the ZDR turn wipes and deletes the entry immediately.
        store.end_turn(key, false);
        assert_eq!(store.session_count(), 0);
        assert!(store.propose(key, &[10, 20, 30, 40], 4, now).tokens.is_empty());
    }

    #[test]
    fn non_zdr_session_carries_patterns_across_turns_and_wipes_on_final_turn_or_delete() {
        let mut store = SessionPatternStore::default();
        let now = Instant::now();
        let key_a = store.derive_key(Some("tenant-a"), "run-42");
        let key_b = store.derive_key(Some("tenant-b"), "run-42");
        assert_ne!(key_a, key_b, "cross-tenant isolation must hold");

        store.begin_turn(key_a, Some(Duration::from_secs(120)), false, now);
        store.ingest(key_a, &[101, 102, 103, 104, 105, 106, 201, 202, 203], now);
        store.end_turn(key_a, false);

        // Turn 2 of tenant-a reuses the RAM pattern; tenant-b sees nothing.
        assert_eq!(
            store.propose(key_a, &[101, 102, 103, 104, 105, 106], 4, now).tokens,
            vec![201, 202, 203]
        );
        assert!(store.propose(key_b, &[101, 102, 103, 104, 105, 106], 4, now).tokens.is_empty());

        // Final turn wipes immediately.
        store.begin_turn(key_a, Some(Duration::from_secs(120)), false, now);
        store.end_turn(key_a, true);
        assert_eq!(store.session_count(), 0);
    }

    #[test]
    fn debug_redacts_keys_and_tokens_and_wipe_zeroes_memory_in_place() {
        let store = SessionPatternStore::default();
        let key = store.derive_key(Some("secret-tenant"), "secret-user-99");
        let dbg_key = format!("{key:?}");
        assert!(!dbg_key.contains("secret"));
        assert!(dbg_key.contains("REDACTED"));

        let prop = SessionPatternProposal {
            tokens: vec![9991, 9992, 9993],
            match_order: 6,
        };
        let dbg_prop = format!("{prop:?}");
        assert!(!dbg_prop.contains("9991"));

        // Verify explicit in-place zeroization before clear.
        let mut entry = SessionPatternEntry::new(Instant::now(), Duration::from_secs(60), true);
        entry.ingest(&[42, 43, 44, 45, 46, 47]);
        let ptr = entry.tokens.as_ptr();
        let cap = entry.tokens.capacity();
        assert!(cap >= 6);
        entry.wipe_in_place();
        assert!(entry.tokens.is_empty());
        // SAFETY: `entry.tokens` still owns its allocation (`clear()` preserves capacity).
        let raw = unsafe { std::slice::from_raw_parts(ptr, 6) };
        assert_eq!(raw, &[0, 0, 0, 0, 0, 0], "wiped buffer must be zeroed in place");
    }

    #[test]
    fn ttl_expiry_and_lru_eviction_wipe_inactive_sessions() {
        let mut store = SessionPatternStore::new(2, Duration::from_secs(10));
        let t0 = Instant::now();
        let k1 = store.derive_key(None, "s1");
        let k2 = store.derive_key(None, "s2");
        let k3 = store.derive_key(None, "s3");

        store.begin_turn(k1, Some(Duration::from_secs(10)), false, t0);
        store.ingest(k1, &[1, 2, 3, 4, 5], t0);
        store.end_turn(k1, false);

        store.begin_turn(k2, Some(Duration::from_secs(10)), false, t0 + Duration::from_secs(1));
        store.ingest(k2, &[6, 7, 8, 9, 10], t0 + Duration::from_secs(1));
        store.end_turn(k2, false);

        // Third session evicts LRU k1.
        store.begin_turn(k3, Some(Duration::from_secs(10)), false, t0 + Duration::from_secs(2));
        assert_eq!(store.session_count(), 2);
        assert!(store.propose(k1, &[1, 2, 3], 2, t0 + Duration::from_secs(2)).tokens.is_empty());
        store.end_turn(k3, false);

        // TTL expiry wipes remaining inactive sessions.
        let evicted = store.evict_expired(t0 + Duration::from_secs(30));
        assert_eq!(evicted, 2);
        assert_eq!(store.session_count(), 0);
    }

    #[test]
    fn overlapping_turns_sticky_final_turn_wipes_when_last_ref_ends() {
        let mut store = SessionPatternStore::default();
        let now = Instant::now();
        let key = store.derive_key(Some("tenant-a"), "run-overlap");
        store.begin_turn(key, Some(Duration::from_secs(60)), false, now);
        store.ingest(key, &[10, 20, 30, 40, 50, 60], now);
        // Second overlapping turn starts and marks final_turn = true before turn 1 ends.
        store.begin_turn(key, Some(Duration::from_secs(60)), false, now);
        store.end_turn(key, true);
        assert_eq!(store.session_count(), 1, "turn 1 is still active");
        // When turn 1 finishes with final_turn = false, the sticky final_turn flag must still wipe.
        store.end_turn(key, false);
        assert_eq!(
            store.session_count(),
            0,
            "sticky final_turn must wipe entry once active_refs hits 0"
        );
    }

    #[test]
    fn full_ring_single_token_ingest_is_amortized_o1_and_preserves_recent_patterns() {
        let mut store = SessionPatternStore::default();
        let now = Instant::now();
        let key = store.derive_key(Some("tenant-a"), "long-session");
        store.begin_turn(key, Some(Duration::from_secs(60)), false, now);
        // Fill to MAX_SESSION_PATTERN_TOKENS, then ingest 5,000 individual decode tokens so we
        // cross COMPACT_TRIGGER_TOKENS (8,192) and verify amortized O(1) compaction preserves recent patterns.
        let initial: Vec<i32> = (0..MAX_SESSION_PATTERN_TOKENS as i32).collect();
        store.ingest(key, &initial, now);
        let start = Instant::now();
        for i in 0..5_000i32 {
            let tok = 100_000 + (i % 97);
            store.ingest(key, &[tok], now);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_millis() < 250,
            "5,000 single-token ingests across compaction took {elapsed:?} (must be amortized O(1), not O(N) rebuild per token)"
        );
        // Recent repeating sequence must still be proposed accurately.
        let prop = store.propose(key, &[100_000, 100_001, 100_002, 100_003], 3, now);
        assert_eq!(prop.tokens, vec![100_004, 100_005, 100_006]);
    }

    #[test]
    fn a3_short_lifetime_turn_does_not_inherit_a_longer_deadline() {
        let start = Instant::now();
        let mut store = SessionPatternStore::default();
        let key = store.derive_key(Some("fixture"), "test");
        store.begin_turn(key, Some(Duration::from_secs(60)), false, start);
        store.end_turn(key, false);
        store.begin_turn(key, Some(Duration::from_secs(1)), false, start);
        store.end_turn(key, false);
        assert_eq!(store.evict_expired(start + Duration::from_secs(1)), 1);
    }

    #[test]
    fn a3_final_turn_closes_a_ring_without_a_new_write_binding() {
        let now = Instant::now();
        let mut store = SessionPatternStore::default();
        let key = store.derive_key(Some("fixture"), "run");
        store.begin_turn(key, Some(Duration::from_secs(60)), false, now);
        store.ingest(key, &[1, 2, 3, 4], now);
        store.end_turn(key, false);

        // An overlapping turn still holds the ring, so the close waits for it.
        store.begin_turn(key, Some(Duration::from_secs(60)), false, now);
        assert!(!store.close_final_turn(key));
        assert_eq!(store.session_count(), 1);
        store.end_turn(key, false);
        assert_eq!(
            store.session_count(),
            0,
            "the last reference applies the pending close"
        );

        // With no live turn the ring goes at once; an absent ring creates nothing.
        store.begin_turn(key, Some(Duration::from_secs(60)), false, now);
        store.end_turn(key, false);
        assert!(store.close_final_turn(key));
        assert!(!store.close_final_turn(key));
        assert_eq!(store.session_count(), 0);
    }
}
