
use qwen4_core::KvCacheDType;
use qwen4_weights::EngramCachePolicy;

use crate::qwen4_vision::PreprocessedImage;
use super::config_and_types::*;
use super::scheduler::*;
use super::spec_and_grammar::*;


/// Bounded LRU cache of static, non-secret system+tool prefix continuation states (full GDN SSM,
/// conv, PLE, and KV rows at the Auto-L1 system boundary). Never stores user or customer turns,
/// preserving strict ZDR isolation while skipping redundant Turn-1 prefill compute.
#[derive(Debug)]
pub(in crate::gpu_engine) struct StaticPrefixEntry<T> {
    pub(in crate::gpu_engine) tenant_id: Option<String>,
    pub(in crate::gpu_engine) key: (usize, u64),
    pub(in crate::gpu_engine) tokens: Vec<i32>,
    pub(in crate::gpu_engine) value: T,
    pub(in crate::gpu_engine) expires_at: std::time::Instant,
    pub(in crate::gpu_engine) last_used: u64,
    /// Per-run claims (`run_id`, `expires_at`) so `DELETE /v1/cache/run/{id}` purges static
    /// prefix entries created/claimed exclusively by deleted runs.
    pub(in crate::gpu_engine) run_claims: Vec<(String, std::time::Instant)>,
}

#[derive(Debug)]
pub struct StaticPrefixStateCache<T> {
    pub(in crate::gpu_engine) cap: usize,
    pub(in crate::gpu_engine) tick: u64,
    pub(in crate::gpu_engine) entries: Vec<StaticPrefixEntry<T>>,
}

impl<T> StaticPrefixStateCache<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            tick: 0,
            entries: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(in crate::gpu_engine) fn key(tokens: &[i32]) -> (usize, u64) {
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        (tokens.len(), qwen4_cache::fnv1a64_bytes(&bytes))
    }

    /// Drops every expired entry (and lapsed per-run claims) so idle VRAM/RAM is reclaimed.
    pub fn prune_expired(&mut self, now: std::time::Instant) -> usize {
        let before = self.entries.len();
        self.entries.retain_mut(|e| {
            e.run_claims.retain(|(_, exp)| *exp > now);
            e.expires_at > now
        });
        before - self.entries.len()
    }

    /// Releases `run_id`'s claim on entries owned by `tenant_id`, removing entries that were
    /// created by run-scoped requests once all their run claims are deleted.
    pub fn release_run(&mut self, tenant_id: &str, run_id: &str) -> usize {
        let before = self.entries.len();
        self.entries.retain_mut(|e| {
            if e.tenant_id.as_deref().unwrap_or("") != tenant_id {
                return true;
            }
            if e.run_claims.is_empty() {
                return true;
            }
            let had_run = e.run_claims.iter().any(|(r, _)| r == run_id);
            if !had_run {
                return true;
            }
            e.run_claims.retain(|(r, _)| r != run_id);
            !e.run_claims.is_empty()
        });
        before - self.entries.len()
    }

    pub fn insert(
        &mut self,
        tenant_id: Option<&str>,
        prefix_tokens: &[i32],
        value: T,
        now: std::time::Instant,
        ttl_secs: u64,
    ) {
        self.insert_with_run(tenant_id, None, prefix_tokens, value, now, ttl_secs);
    }

    pub fn insert_with_run(
        &mut self,
        tenant_id: Option<&str>,
        run_id: Option<&str>,
        prefix_tokens: &[i32],
        value: T,
        now: std::time::Instant,
        ttl_secs: u64,
    ) {
        if prefix_tokens.is_empty() || ttl_secs == 0 {
            return;
        }
        self.prune_expired(now);
        self.tick = self.tick.wrapping_add(1);
        let k = Self::key(prefix_tokens);
        let expires_at = now + std::time::Duration::from_secs(ttl_secs);
        if let Some(slot) = self.entries.iter_mut().find(|e| {
            e.tenant_id.as_deref() == tenant_id
                && e.key == k
                && e.tokens.as_slice() == prefix_tokens
        }) {
            slot.value = value;
            slot.expires_at = slot.expires_at.max(expires_at);
            slot.last_used = self.tick;
            if let Some(rid) = run_id {
                if let Some(c) = slot.run_claims.iter_mut().find(|(r, _)| r == rid) {
                    c.1 = c.1.max(expires_at);
                } else {
                    slot.run_claims.push((rid.to_string(), expires_at));
                }
            } else {
                // Unscoped/shared static prefix claim survives individual run deletions.
                slot.run_claims.clear();
            }
            return;
        }
        if self.entries.len() >= self.cap
            && let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
        {
            self.entries.swap_remove(evict_idx);
        }
        self.entries.push(StaticPrefixEntry {
            tenant_id: tenant_id.map(ToString::to_string),
            key: k,
            tokens: prefix_tokens.to_vec(),
            value,
            expires_at,
            last_used: self.tick,
            run_claims: run_id
                .map(|r| vec![(r.to_string(), expires_at)])
                .unwrap_or_default(),
        });
    }

    pub fn contains(
        &self,
        tenant_id: Option<&str>,
        prefix_tokens: &[i32],
        now: std::time::Instant,
    ) -> bool {
        if prefix_tokens.is_empty() {
            return false;
        }
        let k = Self::key(prefix_tokens);
        self.entries.iter().any(|e| {
            e.expires_at > now
                && e.tenant_id.as_deref() == tenant_id
                && e.key == k
                && e.tokens.as_slice() == prefix_tokens
        })
    }

    /// The deepest live entry of `tenant_id` whose exact tokens lead `prompt_tokens` and end at
    /// or before `prefix_len`. An earlier, shorter boundary (for example a system prompt cached
    /// before another system block was appended to it) still matches, so its prefill is
    /// skipped; the caller restores the depth the returned state carries.
    pub fn lookup_prefix(
        &mut self,
        tenant_id: Option<&str>,
        prompt_tokens: &[i32],
        prefix_len: usize,
        now: std::time::Instant,
    ) -> Option<&T> {
        if prefix_len == 0 || prompt_tokens.len() <= prefix_len {
            return None;
        }
        self.prune_expired(now);
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let len = e.tokens.len();
                e.expires_at > now
                    && e.tenant_id.as_deref() == tenant_id
                    && len <= prefix_len
                    && e.tokens.as_slice() == &prompt_tokens[..len]
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;
        self.entries[idx].last_used = tick;
        Some(&self.entries[idx].value)
    }

    /// Longest live cached prefix up to and including `prompt_tokens.len()`, used by prefill-only
    /// paths (`/v1/ws/prefill`) that do not need a trailing unprefilled token for `tok0` logits.
    pub fn lookup_prefix_inclusive(
        &mut self,
        tenant_id: Option<&str>,
        prompt_tokens: &[i32],
        now: std::time::Instant,
    ) -> Option<&T> {
        if prompt_tokens.is_empty() {
            return None;
        }
        self.prune_expired(now);
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let len = e.tokens.len();
                e.expires_at > now
                    && e.tenant_id.as_deref() == tenant_id
                    && len <= prompt_tokens.len()
                    && e.tokens.as_slice() == &prompt_tokens[..len]
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;
        self.entries[idx].last_used = tick;
        Some(&self.entries[idx].value)
    }

    /// Iterates over every unexpired shared entry (entries without per-run deletion claims) so
    /// graceful hibernation can persist warm tenant static prefixes to `--state-dir`.
    pub fn iter_unexpired_shared(
        &self,
        now: std::time::Instant,
    ) -> impl Iterator<Item = (Option<&str>, &[i32], &T)> {
        self.entries.iter().filter_map(move |e| {
            (e.expires_at > now && e.run_claims.is_empty())
                .then_some((e.tenant_id.as_deref(), e.tokens.as_slice(), &e.value))
        })
    }
}

/// Minimum newly prefilled draft tokens before capturing a 16-token-aligned checkpoint into
/// `unified_radix_cache` (`1` exact FP8 KV page instead of waiting for `64` tokens).
pub const WS_DRAFT_RADIX_CHECKPOINT_MIN_TOKENS: usize = qwen4_core::DEFAULT_PAGE_SIZE;

#[derive(Debug)]
pub(in crate::gpu_engine) struct DraftResidentEntry<T> {
    pub(in crate::gpu_engine) tenant_id: Option<String>,
    pub(in crate::gpu_engine) run_id: Option<String>,
    pub(in crate::gpu_engine) session_id: String,
    pub(in crate::gpu_engine) tokens: Vec<i32>,
    pub(in crate::gpu_engine) state: T,
    pub(in crate::gpu_engine) expires_at: std::time::Instant,
    pub(in crate::gpu_engine) last_used: u64,
}

/// Multi-tenant LRU registry of live typing drafts keyed by `(tenant_id, session_id)`.
///
/// Prevents concurrent typing users or interleaved `Generate` batches from wiping an active
/// WebSocket session's draft state when `live_single_prefix` is reused by another caller. Under
/// capacity pressure, the least-recently-used draft is evicted and returned so callers can spill
/// or drop it cleanly without touching active decoding slots.
#[derive(Debug)]
pub struct DraftResidentPool<T> {
    pub(in crate::gpu_engine) cap: usize,
    pub(in crate::gpu_engine) tick: u64,
    pub(in crate::gpu_engine) entries: Vec<DraftResidentEntry<T>>,
}

impl<T> DraftResidentPool<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            tick: 0,
            entries: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn prune_expired(&mut self, now: std::time::Instant) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| e.expires_at > now);
        before - self.entries.len()
    }

    /// Removes every draft entry belonging to `(tenant_id, run_id)` on `DELETE /v1/cache/run/{id}`.
    pub fn release_run(&mut self, tenant_id: &str, run_id: &str) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| {
            !(e.tenant_id.as_deref().unwrap_or("__generic__") == tenant_id
                && e.run_id.as_deref() == Some(run_id))
        });
        before - self.entries.len()
    }

    /// Inserts or updates `(tenant_id, session_id)` in place without a run claim.
    pub fn upsert(
        &mut self,
        tenant_id: Option<&str>,
        session_id: &str,
        tokens: &[i32],
        state: T,
        now: std::time::Instant,
        ttl_secs: u64,
    ) -> Option<T> {
        self.upsert_with_run((tenant_id, None, session_id), tokens, state, now, ttl_secs)
    }

    /// Inserts or updates `(tenant_id, run_id, session_id)` in place, retaining an optional
    /// `run_id` deletion claim so `DELETE /v1/cache/run/{id}` purges private draft checkpoints.
    pub fn upsert_with_run(
        &mut self,
        (tenant_id, run_id, session_id): (Option<&str>, Option<&str>, &str),
        tokens: &[i32],
        state: T,
        now: std::time::Instant,
        ttl_secs: u64,
    ) -> Option<T> {
        if tokens.is_empty() || session_id.is_empty() || ttl_secs == 0 {
            return None;
        }
        self.prune_expired(now);
        self.tick = self.tick.wrapping_add(1);
        let expires_at = now + std::time::Duration::from_secs(ttl_secs);
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.tenant_id.as_deref() == tenant_id && e.session_id == session_id)
        {
            slot.run_id = run_id.map(str::to_string);
            slot.tokens.clear();
            slot.tokens.extend_from_slice(tokens);
            slot.state = state;
            slot.expires_at = expires_at;
            slot.last_used = self.tick;
            return None;
        }
        let evicted = if self.entries.len() >= self.cap {
            let evict_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(idx, _)| idx);
            evict_idx.map(|idx| self.entries.swap_remove(idx).state)
        } else {
            None
        };
        self.entries.push(DraftResidentEntry {
            tenant_id: tenant_id.map(str::to_string),
            run_id: run_id.map(str::to_string),
            session_id: session_id.to_string(),
            tokens: tokens.to_vec(),
            state,
            expires_at,
            last_used: self.tick,
        });
        evicted
    }

    /// Returns `(matched_depth, &state)` if `(tenant_id, session_id)` holds a live exact prefix of
    /// `tokens` (strict tenant isolation: different tenants never match each other's sessions).
    pub fn lookup_longest_prefix(
        &self,
        tenant_id: Option<&str>,
        session_id: &str,
        tokens: &[i32],
        now: std::time::Instant,
    ) -> Option<(usize, &T)> {
        let entry = self.entries.iter().find(|e| {
            e.expires_at > now
                && e.tenant_id.as_deref() == tenant_id
                && e.session_id == session_id
                && !e.tokens.is_empty()
                && e.tokens.len() <= tokens.len()
                && tokens.starts_with(&e.tokens)
        })?;
        Some((entry.tokens.len(), &entry.state))
    }

    /// Looks up the longest strict resident draft prefix across active sessions belonging to
    /// `tenant_id` so concurrent `commit` requests promote their exact draft checkpoint without
    /// ever bleeding across tenants.
    pub fn lookup_longest_for_tenant(
        &self,
        tenant_id: Option<&str>,
        tokens: &[i32],
        now: std::time::Instant,
    ) -> Option<(usize, &T)> {
        self.entries
            .iter()
            .filter(|e| {
                e.expires_at > now
                    && e.tenant_id.as_deref() == tenant_id
                    && !e.tokens.is_empty()
                    && e.tokens.len() < tokens.len()
                    && tokens.starts_with(&e.tokens)
            })
            .max_by_key(|e| e.tokens.len())
            .map(|e| (e.tokens.len(), &e.state))
    }

    /// Promotes a resident draft on `commit` (Enter), removing it from the pool and returning its
    /// saved state if it is a strict prefix of `tokens`.
    pub fn promote_and_take(
        &mut self,
        tenant_id: Option<&str>,
        session_id: &str,
        tokens: &[i32],
        now: std::time::Instant,
    ) -> Option<T> {
        self.prune_expired(now);
        let idx = self.entries.iter().position(|e| {
            e.expires_at > now
                && e.tenant_id.as_deref() == tenant_id
                && e.session_id == session_id
                && !e.tokens.is_empty()
                && e.tokens.len() < tokens.len()
                && tokens.starts_with(&e.tokens)
        })?;
        Some(self.entries.swap_remove(idx).state)
    }

    pub fn evict_session(&mut self, tenant_id: Option<&str>, session_id: &str) -> bool {
        if let Some(idx) = self
            .entries
            .iter()
            .position(|e| e.tenant_id.as_deref() == tenant_id && e.session_id == session_id)
        {
            self.entries.swap_remove(idx);
            true
        } else {
            false
        }
    }
}

/// Unified GPU-resident hybrid radix prefix cache over 16-token FP8 KV CoW pages + GPU SSM
/// checkpoint slots for all non-ZDR, non-blind traffic (generic OpenAI multi-turn requests and
/// tool-contract sessions alike), backed by [`qwen4_cache::radix::HybridRadixTree`].
///
/// Each tenant gets its own isolated radix tree so prefixes never cross tenant boundaries. Each
/// checkpoint carries per-run claims and a TTL deadline so `DELETE /v1/cache/run/{id}` and expiry
/// sweeps reclaim GPU SSM checkpoint slots and KV page pins cleanly.
#[derive(Debug)]
pub struct UnifiedPrefixRadixCache<S> {
    pub(in crate::gpu_engine) page_size: usize,
    pub(in crate::gpu_engine) max_nodes_per_tenant: usize,
    pub(in crate::gpu_engine) max_ssm_checkpoints: usize,
    pub(in crate::gpu_engine) trees: std::collections::HashMap<Option<String>, qwen4_cache::radix::HybridRadixTree>,
    pub(in crate::gpu_engine) checkpoints: std::collections::HashMap<u32, UnifiedRadixCheckpoint<S>>,
    pub(in crate::gpu_engine) next_ssm_id: u32,
    pub(in crate::gpu_engine) tick: u64,
    pub(in crate::gpu_engine) hits: u64,
    pub(in crate::gpu_engine) misses: u64,
}

#[derive(Debug)]
pub struct UnifiedRadixCheckpoint<S> {
    pub tenant_id: Option<String>,
    pub prefix_tokens: Vec<i32>,
    pub kv_pages: Vec<u32>,
    pub ssm_slot_data: S,
    pub expires_at: std::time::Instant,
    pub last_used: u64,
    pub run_claims: Vec<(String, std::time::Instant)>,
}

#[derive(Debug, Clone)]
pub struct UnifiedRadixHit<'a, S> {
    pub matched_tokens: usize,
    pub ssm_checkpoint_id: u32,
    pub kv_pages: &'a [u32],
    pub ssm_slot_data: &'a S,
}

impl<S> UnifiedPrefixRadixCache<S> {
    pub fn new(page_size: usize, max_nodes_per_tenant: usize, max_ssm_checkpoints: usize) -> Self {
        Self {
            page_size: page_size.max(1),
            max_nodes_per_tenant: max_nodes_per_tenant.max(16),
            max_ssm_checkpoints: max_ssm_checkpoints.max(1),
            trees: std::collections::HashMap::new(),
            checkpoints: std::collections::HashMap::new(),
            next_ssm_id: 1,
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.checkpoints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.checkpoints.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Inserts a 16-token-aligned prefix (full KV page list + GPU SSM checkpoint handle) into
    /// `tenant_id`'s radix tree. Returns any LRU-evicted checkpoint data so the caller can free
    /// its GPU pages/slot.
    pub fn insert(
        &mut self,
        scope: (Option<&str>, Option<&str>),
        prompt_tokens: &[i32],
        kv_pages: Vec<u32>,
        ssm_slot_data: S,
        now: std::time::Instant,
        ttl_secs: u64,
    ) -> Option<(u32, UnifiedRadixCheckpoint<S>)> {
        let (tenant_id, run_id) = scope;
        let aligned_len = (prompt_tokens.len() / self.page_size) * self.page_size;
        let expected_pages = aligned_len / self.page_size;
        if aligned_len == 0 || kv_pages.len() < expected_pages || ttl_secs == 0 {
            return None;
        }
        let mut evicted = None;
        if self.checkpoints.len() >= self.max_ssm_checkpoints {
            let expired_id = self
                .checkpoints
                .iter()
                .find(|(_, c)| c.expires_at <= now)
                .map(|(&id, _)| id);
            let victim = expired_id.or_else(|| {
                self.checkpoints
                    .iter()
                    .min_by_key(|(_, c)| c.last_used)
                    .map(|(&id, _)| id)
            });
            if let Some(vid) = victim {
                evicted = self.checkpoints.remove(&vid).map(|c| (vid, c));
            }
        }

        let ssm_id = self.next_ssm_id;
        self.next_ssm_id = self.next_ssm_id.wrapping_add(1).max(1);
        self.tick = self.tick.wrapping_add(1);
        let expires_at = now + std::time::Duration::from_secs(ttl_secs);
        let prefix_tokens = prompt_tokens[..aligned_len].to_vec();
        let aligned_pages = kv_pages[..expected_pages].to_vec();

        let page_ids: Vec<qwen4_cache::kv_pool::KvPageId> = aligned_pages
            .iter()
            .map(|&p| qwen4_cache::kv_pool::KvPageId(p))
            .collect();
        let token_u32: Vec<u32> = prefix_tokens.iter().map(|&t| t as u32).collect();
        let page_hashes = qwen4_cache::radix::compute_page_hashes(&token_u32, self.page_size);
        let tree = self
            .trees
            .entry(tenant_id.map(str::to_string))
            .or_insert_with(|| {
                qwen4_cache::radix::HybridRadixTree::new(
                    self.page_size,
                    self.page_size * self.max_nodes_per_tenant.clamp(1, 128),
                )
                .expect("valid HybridRadixTree config")
            });
        // Register the prefix path in the radix tree so longest-prefix lookup is O(prefix pages).
        let _ = tree.insert_prefix_metadata_only(
            &page_hashes,
            &page_ids,
            Some(qwen4_cache::ssm_pool::SsmSlotId(ssm_id)),
        );

        self.checkpoints.insert(
            ssm_id,
            UnifiedRadixCheckpoint {
                tenant_id: tenant_id.map(str::to_string),
                prefix_tokens,
                kv_pages: aligned_pages,
                ssm_slot_data,
                expires_at,
                last_used: self.tick,
                run_claims: run_id
                    .map(|r| vec![(r.to_string(), expires_at)])
                    .unwrap_or_default(),
            },
        );
        evicted
    }

    /// Finds the longest live, exact-token-verified cached prefix strictly shorter than
    /// `prompt_tokens.len()` for `tenant_id`.
    pub fn lookup_longest(
        &mut self,
        tenant_id: Option<&str>,
        prompt_tokens: &[i32],
        now: std::time::Instant,
    ) -> Option<UnifiedRadixHit<'_, S>> {
        self.lookup_longest_inner(tenant_id, prompt_tokens, now, false)
    }

    /// Finds the longest live, exact-token-verified cached prefix up to and including
    /// `prompt_tokens.len()` for `tenant_id` (used by prefill-only paths such as `/v1/ws/prefill`).
    pub fn lookup_longest_inclusive(
        &mut self,
        tenant_id: Option<&str>,
        prompt_tokens: &[i32],
        now: std::time::Instant,
    ) -> Option<UnifiedRadixHit<'_, S>> {
        self.lookup_longest_inner(tenant_id, prompt_tokens, now, true)
    }

    pub(in crate::gpu_engine) fn lookup_longest_inner(
        &mut self,
        tenant_id: Option<&str>,
        prompt_tokens: &[i32],
        now: std::time::Instant,
        allow_exact: bool,
    ) -> Option<UnifiedRadixHit<'_, S>> {
        let min_len = if allow_exact {
            self.page_size
        } else {
            self.page_size + 1
        };
        if prompt_tokens.len() < min_len {
            self.misses += 1;
            return None;
        }
        let max_prefix = if allow_exact {
            prompt_tokens.len()
        } else {
            prompt_tokens.len() - 1
        };
        let token_u32: Vec<u32> = prompt_tokens[..max_prefix]
            .iter()
            .map(|&t| t as u32)
            .collect();
        let page_hashes = qwen4_cache::radix::compute_page_hashes(&token_u32, self.page_size);
        let tenant_key = tenant_id.map(str::to_string);
        let candidate_id = self
            .trees
            .get_mut(&tenant_key)
            .and_then(|tree| {
                let m = tree.match_prefix(&page_hashes);
                m.ssm_checkpoint.map(|s| s.0)
            })
            .filter(|id| {
                self.checkpoints.get(id).is_some_and(|c| {
                    c.expires_at > now
                        && c.prefix_tokens.len() <= max_prefix
                        && c.prefix_tokens.as_slice() == &prompt_tokens[..c.prefix_tokens.len()]
                })
            })
            .or_else(|| {
                // Fallback scan among this tenant's live checkpoints if a deeper branch was
                // evicted from the radix tree while a shorter ancestor checkpoint is still live.
                self.checkpoints
                    .iter()
                    .filter(|(_, c)| {
                        c.tenant_id.as_deref() == tenant_id
                            && c.expires_at > now
                            && c.prefix_tokens.len() <= max_prefix
                            && c.prefix_tokens.as_slice() == &prompt_tokens[..c.prefix_tokens.len()]
                    })
                    .max_by_key(|(_, c)| c.prefix_tokens.len())
                    .map(|(&id, _)| id)
            });

        let Some(id) = candidate_id else {
            self.misses += 1;
            return None;
        };
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let ckpt = self.checkpoints.get_mut(&id)?;
        ckpt.last_used = tick;
        self.hits += 1;
        Some(UnifiedRadixHit {
            matched_tokens: ckpt.prefix_tokens.len(),
            ssm_checkpoint_id: id,
            kv_pages: &ckpt.kv_pages,
            ssm_slot_data: &ckpt.ssm_slot_data,
        })
    }

    pub fn prune_expired(&mut self, now: std::time::Instant) -> Vec<(u32, UnifiedRadixCheckpoint<S>)> {
        let doomed: Vec<u32> = self
            .checkpoints
            .iter_mut()
            .filter_map(|(&id, c)| {
                c.run_claims.retain(|(_, exp)| *exp > now);
                (c.expires_at <= now).then_some(id)
            })
            .collect();
        doomed
            .into_iter()
            .filter_map(|id| self.checkpoints.remove(&id).map(|c| (id, c)))
            .collect()
    }

    pub fn release_run(
        &mut self,
        tenant_id: &str,
        run_id: &str,
    ) -> Vec<(u32, UnifiedRadixCheckpoint<S>)> {
        let doomed: Vec<u32> = self
            .checkpoints
            .iter_mut()
            .filter_map(|(&id, c)| {
                if c.tenant_id.as_deref().unwrap_or("") != tenant_id || c.run_claims.is_empty() {
                    return None;
                }
                if !c.run_claims.iter().any(|(r, _)| r == run_id) {
                    return None;
                }
                c.run_claims.retain(|(r, _)| r != run_id);
                c.run_claims.is_empty().then_some(id)
            })
            .collect();
        doomed
            .into_iter()
            .filter_map(|id| self.checkpoints.remove(&id).map(|c| (id, c)))
            .collect()
    }
}

/// [`plan_concurrent_slot_capacity_with_limits`] with the speculative pool reserved first: when
/// `spec` is wanted and it fits ([`concurrent_spec_pool_fits`]), its bytes leave
/// `free_vram_bytes` before the KV pages are sized, and the plan must still hold
/// [`CONCURRENT_SPEC_MIN_KV_PAGES`]; otherwise the plan is exactly the non-speculative one.
pub fn plan_concurrent_pool_with_spec(
    free_vram_bytes: usize,
    kv_dtype: KvCacheDType,
    ssm_slot_bytes: usize,
    max_slots: usize,
    target_kv_pages: usize,
    spec: Option<SpecLmHead>,
) -> Option<(SlotCapacityPlan, Option<ConcurrentSpecPlan>)> {
    plan_concurrent_pool_with_spec_for_ctx(
        free_vram_bytes,
        kv_dtype,
        ssm_slot_bytes,
        max_slots,
        target_kv_pages,
        CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN,
        spec,
    )
}

/// Context-aware [`plan_concurrent_pool_with_spec`] reserving page tables for `max_seq_len`
/// (including `1_048_576`-token contexts) and letting `target_kv_pages` scale above
/// [`DYNAMIC_SPEC_KV_PAGE_CAP`] (`49,152`) on high-VRAM GPUs.
pub fn plan_concurrent_pool_with_spec_for_ctx(
    free_vram_bytes: usize,
    kv_dtype: KvCacheDType,
    ssm_slot_bytes: usize,
    max_slots: usize,
    target_kv_pages: usize,
    max_seq_len: usize,
    spec: Option<SpecLmHead>,
) -> Option<(SlotCapacityPlan, Option<ConcurrentSpecPlan>)> {
    let max_spec = max_slots
        .clamp(2, qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS)
        .min(MAX_CONCURRENT_SPEC_SLOTS);
    if let Some(SpecLmHead { vocab_size, fused: fused_lmhead }) = spec {
        let mut candidates = Vec::with_capacity(3);
        candidates.push(max_spec);
        if max_spec > 32 {
            candidates.push(32);
        }
        if max_spec > 16 {
            candidates.push(16);
        }
        for spec_slots in candidates {
            if concurrent_spec_pool_fits(free_vram_bytes, kv_dtype, spec_slots, vocab_size, fused_lmhead) {
                let reserved = concurrent_spec_pool_bytes_with(spec_slots, vocab_size, fused_lmhead);
                let effective_kv_cap = target_kv_pages.max(DYNAMIC_SPEC_KV_PAGE_CAP);
                if let Some(plan) = plan_concurrent_slot_capacity_for_ctx(
                    free_vram_bytes - reserved,
                    kv_dtype,
                    ssm_slot_bytes,
                    max_slots,
                    effective_kv_cap,
                    max_seq_len,
                )
                .filter(|p| p.kv_pages >= CONCURRENT_SPEC_MIN_KV_PAGES)
                {
                    let spec_slots = spec_slots.min(plan.slots);
                    return Some((
                        plan,
                        Some(ConcurrentSpecPlan {
                            spec_slots,
                            spec_bytes: concurrent_spec_pool_bytes_with(spec_slots, vocab_size, fused_lmhead),
                        }),
                    ));
                }
            }
        }
    }
    plan_concurrent_slot_capacity_for_ctx(
        free_vram_bytes,
        kv_dtype,
        ssm_slot_bytes,
        max_slots,
        target_kv_pages,
        max_seq_len,
    )
    .map(|plan| (plan, None))
}

/// Up to [`DFLASH2_CTX_SHORTLIST_CAP`] conversation-local token ids (recent prompt and anchor
/// tokens of the active slots that the static shortlist lacks) appended to the DFlash2 shortlist.
/// A released slot's tokens leave the table at once (strict ZDR: nothing outlives a request).
#[derive(Debug, Default)]
pub struct DynamicShortlistAppendix {
    pub(in crate::gpu_engine) base: std::collections::HashSet<i32>,
    pub(in crate::gpu_engine) base_len: usize,
    /// Per slot: unique non-base tokens, latest first, at most the cap.
    pub(in crate::gpu_engine) slots: std::collections::BTreeMap<usize, Vec<i32>>,
    pub(in crate::gpu_engine) table: Vec<i32>,
    pub(in crate::gpu_engine) dirty: bool,
}

impl VisionCachePolicy {
    /// A contract's tenant, run and TTL; otherwise the generic request's. Blind runs and ZDR
    /// requests are strictly isolated from plaintext vision caches (`allow_read = false`,
    /// `write_ttl_secs = None`), and a final turn stores nothing.
    pub fn for_request(ext: &GenerateRequestExt) -> Self {
        let is_blind = ext.blind_cache_key.is_some();
        let may_write = !is_blind && !ext.final_turn;
        match ext.contract.as_ref() {
            Some(c) => {
                let allow_read = !is_blind && !c.zdr;
                Self {
                    tenant: allow_read.then(|| c.tenant_id.clone()).flatten(),
                    run_id: allow_read.then(|| c.run_id.clone()).flatten(),
                    allow_read,
                    write_ttl_secs: (may_write && !c.zdr && c.cache_ttl_secs > 0)
                        .then_some(c.cache_ttl_secs),
                    run_generation: c.run_generation,
                }
            }
            None => {
                let allow_read = !is_blind;
                Self {
                    tenant: allow_read.then(|| ext.generic_prefix_cache_tenant.clone()).flatten(),
                    run_id: allow_read.then(|| ext.generic_run_id.clone()).flatten(),
                    allow_read,
                    write_ttl_secs: ext
                        .generic_prefix_cache_ttl_secs
                        .filter(|&t| may_write && ext.generic_prefix_cache_write && t > 0),
                    run_generation: ext.run_generation,
                }
            }
        }
    }

    /// `POST /v1/prewarm`: the contract's owner and TTL, or the shared scope under the default
    /// ephemeral TTL without one.
    pub fn for_prewarm(contract: Option<&crate::tool_routing::RequestContract>) -> Self {
        Self::for_prewarm_scoped(
            contract,
            contract.and_then(|c| c.tenant_id.as_deref()),
            contract.and_then(|c| c.run_id.as_deref()),
            contract.map(|c| c.cache_ttl_secs),
            contract.map_or_else(qwen4_cache::RunGeneration::default, |c| c.run_generation),
            false,
        )
    }

    /// Scoped `POST /v1/prewarm`: preserves `tenant_id` / `run_id` / `ttl_secs` even when
    /// `contract` is `None` (generic prewarm), and refuses plaintext writes for ZDR or blind keys.
    pub fn for_prewarm_scoped(
        contract: Option<&crate::tool_routing::RequestContract>,
        tenant_id: Option<&str>,
        run_id: Option<&str>,
        ttl_secs: Option<u64>,
        run_generation: qwen4_cache::RunGeneration,
        blind_key_present: bool,
    ) -> Self {
        let zdr = contract.is_some_and(|c| c.zdr);
        if zdr || blind_key_present {
            return Self {
                tenant: None,
                run_id: None,
                allow_read: false,
                write_ttl_secs: None,
                run_generation,
            };
        }
        let eff_tenant = contract
            .and_then(|c| c.tenant_id.as_deref())
            .or(tenant_id)
            .map(str::to_string);
        let eff_run = contract
            .and_then(|c| c.run_id.as_deref())
            .or(run_id)
            .map(str::to_string);
        let eff_ttl = match contract {
            Some(c) => (c.cache_ttl_secs > 0).then_some(c.cache_ttl_secs),
            None => ttl_secs
                .filter(|&t| t > 0)
                .or(Some(crate::tool_routing::MAX_EPHEMERAL_CACHE_TTL_SECS)),
        };
        Self {
            tenant: eff_tenant,
            run_id: eff_run,
            allow_read: true,
            write_ttl_secs: eff_ttl,
            run_generation,
        }
    }

    /// `false` when this policy names a `(tenant, run_id)` that was deleted after admission.
    pub fn admitted_by(&self, fence: &qwen4_cache::RunDeletionFence) -> bool {
        match (self.tenant.as_deref(), self.run_id.as_deref()) {
            (Some(t), Some(r)) => fence.admits(t, r, self.run_generation),
            _ => true,
        }
    }
}

/// Key of an image embedding in the host store. A tenant only sees its own scope, and
/// anonymous requests only the shared scope, so a `perence-sha256:` reference can never probe
/// whether another tenant uploaded an image.
pub fn vision_cache_key(
    tenant: Option<&str>,
    sha256: &[u8; 32],
) -> qwen4_cache::ttl_session_cache::VisionCacheKey {
    use qwen4_cache::ttl_session_cache::{VisionCacheKey, VisionScope};
    VisionCacheKey {
        scope: tenant.map_or(VisionScope::Shared, |t| VisionScope::Tenant(t.to_string())),
        preprocess_version: VISION_PREPROCESS_VERSION,
        raw_image_sha256: *sha256,
    }
}

/// Runs deleted through `DELETE /v1/cache/run/{id}` whose GPU-side state the GPU worker still
/// has to release: device image claims and automatic prefix pins. The HTTP task records each
/// deletion here before answering, and the worker drains it before its next lookup.
#[derive(Debug, Default)]
pub struct PendingRunDeletions {
    pub(in crate::gpu_engine) prefix_pins: Vec<(String, String)>,
    pub(in crate::gpu_engine) device_images: Vec<(String, String)>,
    pub(in crate::gpu_engine) static_prefixes: Vec<(String, String)>,
}

impl PendingRunDeletions {
    pub fn record(&mut self, tenant_id: &str, run_id: &str) {
        let run = (tenant_id.to_string(), run_id.to_string());
        self.prefix_pins.push(run.clone());
        self.device_images.push(run.clone());
        self.static_prefixes.push(run);
    }

    /// `(tenant, run)` pairs whose automatic prefix pin claims are still to be dropped.
    pub fn take_prefix_pins(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.prefix_pins)
    }

    /// `(tenant, run)` pairs whose device image claims are still to be dropped.
    pub fn take_device_images(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.device_images)
    }

    /// `(tenant, run)` pairs whose static-prefix / unified-radix claims are still to be dropped.
    pub fn take_static_prefixes(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.static_prefixes)
    }

    /// Total pending deletion claims waiting to be drained from GPU/prefix state.
    pub fn pending_len(&self) -> usize {
        self.prefix_pins.len() + self.device_images.len() + self.static_prefixes.len()
    }
}

/// Lock-free JSON payload for `GET /debug/kernel-coverage`, reporting per-kernel launch counts,
/// grid CTA ranges (`min_grid_ctas`, `max_grid_ctas`), runtime performance-invariant health
/// counters, and a profiler-vs-live symbol parity self-check.
pub fn kernel_coverage_snapshot_json() -> serde_json::Value {
    let cov = qwen4_kernels::global_kernel_coverage();
    let entries = cov.snapshot();
    let health = cov.health_snapshot();
    let total = entries.len();
    let launched = entries.iter().filter(|e| e.launches > 0).count();
    let zero_hit = total.saturating_sub(launched);
    let effective_eager = health
        .eager_decode_steps
        .saturating_add(health.masked_eager_decode_steps);
    let total_decode = health
        .graphed_decode_steps
        .saturating_add(effective_eager);
    let eager_decode_ratio = if total_decode > 0 {
        effective_eager as f64 / total_decode as f64
    } else {
        0.0
    };
    let top_moe_launched = entries
        .iter()
        .find(|e| e.launches > 0 && e.name.contains("moe_") && e.name.contains("down"))
        .map(|e| e.name.clone());
    let top_lmhead_launched = entries
        .iter()
        .find(|e| {
            e.launches > 0 && (e.name.contains("lmhead_") || e.name.contains("shortlist_lmhead"))
        })
        .map(|e| e.name.clone());
    let profiler_known_moe = [
        "moe_w4a4_tma_down_reduce_rtx5090_sm120a",
        "moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a",
        "moe_w4a4_tma_down_reduce_m16_v34_sm120",
        "moe_w4a4_tma_down_reduce_v34_sm120",
        "moe_nvfp4_down_atomic_v32_sm120",
        "moe_nvfp4_down_shared_gated_reduce_v14_sm120",
        "moe_nvfp4_down_shared_reduce_v14_sm120",
        "moe_nvfp4_down_reduce_bf16slot_v32_sm120",
        "moe_nvfp4_down_reduce_l2_staged_v13_sm120",
        "moe_nvfp4_down_reduce_l2_batched_sm120",
        "moe_nvfp4_w4a4_down_tc_v26_sm120",
    ];
    let profiler_known_lmhead = [
        "dflash2_shortlist_lmhead_w4a4_v33_sm120",
        "dflash2_shortlist_lmhead_dynlen_v29_sm120",
        "lmhead_nvfp4_w4a4_topk32_v30_sm120",
        "lmhead_nvfp4_w4a4_topk32_v29_sm120",
        "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120",
        "lmhead_nvfp4_topk_b16_v30_sm120",
        "gemv_nvfp4_lmhead_topk_b4_sm120",
        "gemv_nvfp4_lmhead_topk_b2_sm120",
        "gemv_nvfp4_lmhead_topk_batched_sm120",
        "gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120",
        "gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120",
    ];
    let moe_parity_ok = top_moe_launched
        .as_deref()
        .is_none_or(|n| profiler_known_moe.contains(&n));
    let lmhead_parity_ok = top_lmhead_launched
        .as_deref()
        .is_none_or(|n| profiler_known_lmhead.contains(&n));
    let kernels_json: Vec<serde_json::Value> = entries
        .iter()
        .map(|e| {
            serde_json::json!({
                "name": e.name,
                "launches": e.launches,
                "min_grid_ctas": e.min_grid_ctas,
                "max_grid_ctas": e.max_grid_ctas,
            })
        })
        .collect();
    serde_json::json!({
        "summary": {
            "loaded": total,
            "launched": launched,
            "zero_hit": zero_hit,
        },
        "health": {
            "graphed_decode_steps": health.graphed_decode_steps,
            "eager_decode_steps": health.eager_decode_steps,
            "masked_eager_decode_steps": health.masked_eager_decode_steps,
            "eager_decode_ratio": eager_decode_ratio,
            "cu_ctx_set_limit_calls": health.cu_ctx_set_limit_calls,
            "cu_ctx_set_limit_during_dual_stream": health.cu_ctx_set_limit_during_dual_stream,
            "l2_persist_bytes_during_prefill_b64": health.l2_persist_bytes_during_prefill_b64,
            "l2_persist_bytes_during_c1_decode": health.l2_persist_bytes_during_c1_decode,
            "l2_persist_releases": health.l2_persist_releases,
            "l2_persist_restores": health.l2_persist_restores,
            "active_kv_pages": health.active_kv_pages,
            "active_ssm_slots": health.active_ssm_slots,
            "pending_deletion_queue_len": health.pending_deletion_queue_len,
            "zdr_unscrubbed_exits": health.zdr_unscrubbed_exits,
        },
        "profiler_parity": {
            "top_moe_launched": top_moe_launched,
            "top_lmhead_launched": top_lmhead_launched,
            "moe_parity_ok": moe_parity_ok,
            "lmhead_parity_ok": lmhead_parity_ok,
        },
        "kernels": kernels_json,
    })
}

/// The run-scoped caches the HTTP task reaches without the checkpoint store's lock: the host
/// image store (claimed by the HTTP image probe) and the GPU-side deletion queue.
#[derive(Debug, Clone)]
pub struct RunScopedCacheHandles {
    pub vision: std::sync::Arc<std::sync::Mutex<qwen4_cache::ttl_session_cache::VisionCacheStore>>,
    pub run_deletions: std::sync::Arc<std::sync::Mutex<PendingRunDeletions>>,
}

/// Locks a run-scoped cache, recovering it from a poisoned lock.
pub fn lock_run_scoped<T>(lock: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// L2 conversation checkpoints + L3 pre-decode vision cache + RAM-only session pattern store,
/// all honoring client TTL, explicit run deletion, and ZDR.
#[derive(Debug)]
pub struct EngineSessionCaches {
    pub(in crate::gpu_engine) checkpoints: qwen4_cache::ttl_session_cache::ConversationCheckpointStore,
    pub(in crate::gpu_engine) run_scoped: RunScopedCacheHandles,
    pub(in crate::gpu_engine) session_patterns: std::sync::Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>>,
    pub(in crate::gpu_engine) draft_ring_purges: std::sync::Arc<Dflash2RingPurgeQueue>,
    /// Run deletions and tombstones, shared with the blind cache and the HTTP layer.
    pub(in crate::gpu_engine) run_fence: std::sync::Arc<qwen4_cache::RunDeletionFence>,
    pub(in crate::gpu_engine) weights_fingerprint: u64,
}

impl EngineSessionCaches {
    pub fn new(
        checkpoint_config: qwen4_cache::ttl_session_cache::CheckpointStoreConfig,
        vision_budget_bytes: usize,
        weights_fingerprint: u64,
    ) -> Result<Self, qwen4_cache::ttl_session_cache::SessionCacheError> {
        let max_ttl = checkpoint_config.max_ttl;
        Ok(Self {
            checkpoints: qwen4_cache::ttl_session_cache::ConversationCheckpointStore::new(
                checkpoint_config,
            )?,
            run_scoped: RunScopedCacheHandles {
                vision: std::sync::Arc::new(std::sync::Mutex::new(
                    qwen4_cache::ttl_session_cache::VisionCacheStore::new(
                        vision_budget_bytes,
                        max_ttl,
                    ),
                )),
                run_deletions: std::sync::Arc::default(),
            },
            session_patterns: std::sync::Arc::new(std::sync::Mutex::new(
                qwen4_cache::SessionPatternStore::default(),
            )),
            draft_ring_purges: std::sync::Arc::default(),
            // Every cache write lives at most `MAX_EPHEMERAL_CACHE_TTL_SECS`, so a tombstone that
            // long outlives anything a deleted run could have left behind.
            run_fence: std::sync::Arc::new(qwen4_cache::RunDeletionFence::new(
                std::time::Duration::from_secs(crate::tool_routing::MAX_EPHEMERAL_CACHE_TTL_SECS),
            )),
            weights_fingerprint,
        })
    }

    /// Shared queue of deleted runs whose DFlash2 ring snapshots the GPU worker must purge.
    pub fn draft_ring_purges(&self) -> std::sync::Arc<Dflash2RingPurgeQueue> {
        std::sync::Arc::clone(&self.draft_ring_purges)
    }

    /// The run deletion fence every run-keyed store of this engine commits through.
    pub fn run_fence(&self) -> std::sync::Arc<qwen4_cache::RunDeletionFence> {
        std::sync::Arc::clone(&self.run_fence)
    }

    /// Shared handle to the RAM-only session pattern store (dedicated lock so decode hot paths
    /// never wait behind checkpoint SSD I/O, while `evict_run` and `evict_expired` wipe it).
    pub fn session_patterns(
        &self,
    ) -> std::sync::Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>> {
        std::sync::Arc::clone(&self.session_patterns)
    }

    /// ZDR wins; otherwise the client TTL (`0` retains nothing).
    pub fn retention_policy(
        contract: &crate::tool_routing::RequestContract,
    ) -> qwen4_cache::ttl_session_cache::CacheRetentionPolicy {
        qwen4_cache::ttl_session_cache::CacheRetentionPolicy::from_client(
            contract.zdr,
            Some(std::time::Duration::from_secs(contract.cache_ttl_secs)),
        )
    }

    /// Handles to the host image store and the GPU-side run deletion queue, which have locks of
    /// their own so the HTTP task never waits behind checkpoint I/O.
    pub fn run_scoped_handles(&self) -> RunScopedCacheHandles {
        self.run_scoped.clone()
    }

    /// `true` when a live BF16 embedding for this raw-image hash exists in the caller's scope.
    pub fn lookup_vision_hash(&mut self, tenant: Option<&str>, sha256: &[u8; 32]) -> bool {
        self.lookup_vision(tenant, sha256).is_some()
    }

    /// Returns the cached `(grid_t, grid_h, grid_w)` when a live BF16 embedding for this
    /// raw-image hash exists in the caller's scope, allowing `perence-sha256:` hash-only refs
    /// to size their `<|image_pad|>` span without re-uploading bytes.
    pub fn lookup_vision_grid(
        &mut self,
        tenant: Option<&str>,
        sha256: &[u8; 32],
    ) -> Option<(usize, usize, usize)> {
        self.lookup_vision(tenant, sha256).map(|emb| {
            (
                emb.grid_thw[0] as usize,
                emb.grid_thw[1] as usize,
                emb.grid_thw[2] as usize,
            )
        })
    }

    pub fn lookup_vision(
        &mut self,
        tenant: Option<&str>,
        sha256: &[u8; 32],
    ) -> Option<std::sync::Arc<qwen4_cache::ttl_session_cache::VisionEmbedding>> {
        lock_run_scoped(&self.run_scoped.vision).lookup_by_hash(
            &vision_cache_key(tenant, sha256),
            std::time::SystemTime::now(),
        )
    }

    /// Stores an embedding in `policy`'s tenant scope, claimed by its run until its TTL; a
    /// policy that may not write stores nothing (`SkippedZeroDataRetention`).
    pub fn put_vision(
        &mut self,
        policy: &VisionCachePolicy,
        sha256: &[u8; 32],
        embedding: qwen4_cache::ttl_session_cache::VisionEmbedding,
    ) -> Result<
        qwen4_cache::ttl_session_cache::PutOutcome,
        qwen4_cache::ttl_session_cache::SessionCacheError,
    > {
        use qwen4_cache::ttl_session_cache::{CacheRetentionPolicy, PutOutcome};
        let retention = policy.write_ttl_secs.map_or(CacheRetentionPolicy::ZeroDataRetention, |t| {
            CacheRetentionPolicy::from_client(false, Some(std::time::Duration::from_secs(t)))
        });
        let mut vision = lock_run_scoped(&self.run_scoped.vision);
        if !policy.admitted_by(&self.run_fence) {
            return Ok(PutOutcome::SkippedDeletedRun);
        }
        vision.put(
            vision_cache_key(policy.tenant.as_deref(), sha256),
            policy.run_id.as_deref(),
            retention,
            embedding,
            std::time::SystemTime::now(),
        )
    }

    pub(in crate::gpu_engine) fn checkpoint_ids(
        contract: &crate::tool_routing::RequestContract,
    ) -> Option<(&str, &str)> {
        Some((contract.tenant_id.as_deref()?, contract.run_id.as_deref()?))
    }

    /// Stores the state after `depth` prompt tokens. `None` when the request carries no
    /// `run_id` / `tenant_id` to key it; ZDR returns `SkippedZeroDataRetention` with zero bytes
    /// written, and a run deleted after the contract's admission `SkippedDeletedRun`.
    /// `mrope_positions` is empty for text-only `(i, i, i)` positions.
    pub fn save_checkpoint(
        &mut self,
        contract: &crate::tool_routing::RequestContract,
        tokens: &[i32],
        image_hashes: &[(usize, [u8; 32])],
        mrope_positions: &[[i32; 3]],
        depth: usize,
        payload: &[u8],
    ) -> Result<
        Option<qwen4_cache::ttl_session_cache::PutOutcome>,
        qwen4_cache::ttl_session_cache::SessionCacheError,
    > {
        use qwen4_cache::ttl_session_cache::{CheckpointPut, PrefixKeyInput, PutOutcome};
        let policy = Self::retention_policy(contract);
        if policy.clamped_ttl(std::time::Duration::MAX).is_none() {
            return Ok(Some(PutOutcome::SkippedZeroDataRetention));
        }
        let Some((tenant_id, run_id)) = Self::checkpoint_ids(contract) else {
            return Ok(None);
        };
        let prefix = PrefixKeyInput {
            tenant_salt: tenant_id.as_bytes(),
            weights_fingerprint: self.weights_fingerprint,
            token_ids: tokens,
            image_hashes,
            mrope_positions,
        };
        self.checkpoints
            .put_checkpoint(
                policy,
                CheckpointPut {
                    tenant_id,
                    run_id,
                    prefix: &prefix,
                    depth,
                    payload,
                    deletion_fence: Some((&*self.run_fence, contract.run_generation)),
                },
                std::time::SystemTime::now(),
            )
            .map(Some)
    }

    /// Lock-free I/O variant of [`Self::save_checkpoint`]: inserts into the RAM index under lock
    /// and returns any LRU overflow entries to spill via [`ConversationCheckpointStore::execute_ssd_spill`]
    /// completely outside the mutex.
    pub fn save_checkpoint_no_io(
        &mut self,
        contract: &crate::tool_routing::RequestContract,
        tokens: &[i32],
        image_hashes: &[(usize, [u8; 32])],
        mrope_positions: &[[i32; 3]],
        depth: usize,
        payload: &[u8],
    ) -> Result<
        (
            Option<qwen4_cache::ttl_session_cache::PutOutcome>,
            Vec<qwen4_cache::ttl_session_cache::PendingSsdSpill>,
        ),
        qwen4_cache::ttl_session_cache::SessionCacheError,
    > {
        use qwen4_cache::ttl_session_cache::{CheckpointPut, PrefixKeyInput, PutOutcome};
        let policy = Self::retention_policy(contract);
        if policy.clamped_ttl(std::time::Duration::MAX).is_none() {
            return Ok((Some(PutOutcome::SkippedZeroDataRetention), Vec::new()));
        }
        let Some((tenant_id, run_id)) = Self::checkpoint_ids(contract) else {
            return Ok((None, Vec::new()));
        };
        let prefix = PrefixKeyInput {
            tenant_salt: tenant_id.as_bytes(),
            weights_fingerprint: self.weights_fingerprint,
            token_ids: tokens,
            image_hashes,
            mrope_positions,
        };
        let (outcome, spills) = self.checkpoints.put_checkpoint_no_io(
            policy,
            CheckpointPut {
                tenant_id,
                run_id,
                prefix: &prefix,
                depth,
                payload,
                deletion_fence: Some((&*self.run_fence, contract.run_generation)),
            },
            std::time::SystemTime::now(),
        )?;
        Ok((Some(outcome), spills))
    }

    /// Inserts a pre-hashed, `Arc`-backed checkpoint prepared off-lock via
    /// [`ConversationCheckpointStore::prepare_checkpoint_off_lock`]. Holds the `session_caches`
    /// mutex only for O(1) RAM map bookkeeping (`< 10 us` even for 300 MiB 40K checkpoints).
    pub fn save_preencoded_checkpoint_no_io(
        &mut self,
        contract: &crate::tool_routing::RequestContract,
        depth: usize,
        prepared: qwen4_cache::ttl_session_cache::PreencodedCheckpoint,
    ) -> Result<
        (
            Option<qwen4_cache::ttl_session_cache::PutOutcome>,
            Vec<qwen4_cache::ttl_session_cache::PendingSsdSpill>,
        ),
        qwen4_cache::ttl_session_cache::SessionCacheError,
    > {
        use qwen4_cache::ttl_session_cache::{PreencodedCheckpointPut, PutOutcome};
        let policy = Self::retention_policy(contract);
        if policy.clamped_ttl(std::time::Duration::MAX).is_none() {
            return Ok((Some(PutOutcome::SkippedZeroDataRetention), Vec::new()));
        }
        let Some((tenant_id, run_id)) = Self::checkpoint_ids(contract) else {
            return Ok((None, Vec::new()));
        };
        let (outcome, spills) = self.checkpoints.put_preencoded_checkpoint_no_io(
            policy,
            PreencodedCheckpointPut {
                tenant_id,
                run_id,
                depth,
                pre: prepared,
                deletion_fence: Some((&*self.run_fence, contract.run_generation)),
            },
            std::time::SystemTime::now(),
        )?;
        Ok((Some(outcome), spills))
    }

    pub fn commit_ssd_spill(
        &mut self,
        completed: qwen4_cache::ttl_session_cache::CompletedSsdSpill,
    ) -> Result<bool, qwen4_cache::ttl_session_cache::SessionCacheError> {
        self.checkpoints.commit_ssd_spill(completed)
    }

    pub fn abort_ssd_spill(
        &mut self,
        spill: &qwen4_cache::ttl_session_cache::PendingSsdSpill,
    ) -> Result<(), qwen4_cache::ttl_session_cache::SessionCacheError> {
        self.checkpoints.abort_ssd_spill(spill)
    }

    /// Lock-free I/O variant of [`Self::restore_checkpoint`]: returns RAM hits immediately and
    /// SSD hits as [`qwen4_cache::ttl_session_cache::LookupStep::NeedSsdRead`] so disk reads and
    /// CRC32C+AAD verification run outside the `session_caches` mutex.
    pub fn restore_checkpoint_no_io(
        &mut self,
        contract: &crate::tool_routing::RequestContract,
        tokens: &[i32],
        image_hashes: &[(usize, [u8; 32])],
        mrope_positions: &[[i32; 3]],
    ) -> Result<
        Option<qwen4_cache::ttl_session_cache::LookupStep>,
        qwen4_cache::ttl_session_cache::SessionCacheError,
    > {
        if contract.zdr {
            return Ok(None);
        }
        let Some((tenant_id, run_id)) = Self::checkpoint_ids(contract) else {
            return Ok(None);
        };
        let prefix = qwen4_cache::ttl_session_cache::PrefixKeyInput {
            tenant_salt: tenant_id.as_bytes(),
            weights_fingerprint: self.weights_fingerprint,
            token_ids: tokens,
            image_hashes,
            mrope_positions,
        };
        self.checkpoints
            .lookup_best_no_io(tenant_id, run_id, &prefix, std::time::SystemTime::now())
    }

    /// Deepest live checkpoint matching this prompt, from the run itself or the tenant's static
    /// prefix; never consulted under ZDR.
    pub fn restore_checkpoint(
        &mut self,
        contract: &crate::tool_routing::RequestContract,
        tokens: &[i32],
        image_hashes: &[(usize, [u8; 32])],
        mrope_positions: &[[i32; 3]],
    ) -> Result<
        Option<qwen4_cache::ttl_session_cache::CheckpointHit>,
        qwen4_cache::ttl_session_cache::SessionCacheError,
    > {
        if contract.zdr {
            return Ok(None);
        }
        let Some((tenant_id, run_id)) = Self::checkpoint_ids(contract) else {
            return Ok(None);
        };
        let prefix = qwen4_cache::ttl_session_cache::PrefixKeyInput {
            tenant_salt: tenant_id.as_bytes(),
            weights_fingerprint: self.weights_fingerprint,
            token_ids: tokens,
            image_hashes,
            mrope_positions,
        };
        self.checkpoints
            .lookup_best_for_request(tenant_id, run_id, &prefix, std::time::SystemTime::now())
    }

    /// Depth [`Self::restore_checkpoint`] would restore, decided from the index alone: no
    /// checkpoint file is opened. `None` under ZDR, without ids, or without a match.
    pub fn checkpoint_depth(
        &self,
        contract: &crate::tool_routing::RequestContract,
        tokens: &[i32],
        image_hashes: &[(usize, [u8; 32])],
        mrope_positions: &[[i32; 3]],
    ) -> Option<usize> {
        if contract.zdr {
            return None;
        }
        let (tenant_id, run_id) = Self::checkpoint_ids(contract)?;
        let prefix = qwen4_cache::ttl_session_cache::PrefixKeyInput {
            tenant_salt: tenant_id.as_bytes(),
            weights_fingerprint: self.weights_fingerprint,
            token_ids: tokens,
            image_hashes,
            mrope_positions,
        };
        self.checkpoints
            .deepest_depth_for_request(tenant_id, run_id, &prefix, std::time::SystemTime::now())
            .ok()
            .flatten()
    }

    /// Removes every plaintext checkpoint and RAM-only session pattern ring of
    /// `(tenant_id, run_id)` and queues its DFlash2 ring snapshots for the GPU worker to purge;
    /// returns how many checkpoints were removed.
    pub fn evict_run(
        &mut self,
        tenant_id: &str,
        run_id: &str,
    ) -> Result<usize, qwen4_cache::ttl_session_cache::SessionCacheError> {
        self.draft_ring_purges.push(tenant_id, run_id);
        {
            let mut patterns = self
                .session_patterns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let k = patterns.derive_key(Some(tenant_id), run_id);
            patterns.remove(k);
            if tenant_id.is_empty() {
                let k_none = patterns.derive_key(None, run_id);
                patterns.remove(k_none);
            }
        }
        self.checkpoints.evict_run(tenant_id, run_id)
    }

    /// Drops expired checkpoints, vision embeddings, and RAM-only session pattern rings; returns
    /// how many entries were removed.
    pub fn evict_expired(
        &mut self,
    ) -> Result<usize, qwen4_cache::ttl_session_cache::SessionCacheError> {
        let now = std::time::SystemTime::now();
        let pat_evicted = self
            .session_patterns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_expired(std::time::Instant::now());
        let vision_evicted = lock_run_scoped(&self.run_scoped.vision).evict_expired(now);
        Ok(self.checkpoints.evict_expired(now)? + vision_evicted + pat_evicted)
    }

    pub fn checkpoint_ram_bytes(&self) -> usize {
        self.checkpoints.ram_bytes()
    }

    pub fn checkpoint_ssd_bytes(&self) -> usize {
        self.checkpoints.ssd_bytes()
    }

    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    pub fn vision_bytes(&self) -> usize {
        lock_run_scoped(&self.run_scoped.vision).bytes_used()
    }
}

/// Default RAM budget of the blind encrypted L2 cache; `QWEN4_BLIND_CACHE_MIB` overrides it.
pub const DEFAULT_BLIND_CACHE_BYTES: usize = 1024 * 1024 * 1024;
/// Each blind run keeps at least 2 sealed L2 checkpoint slots so a retry or post-cue save never
/// overwrites the earlier turn-boundary checkpoint; `open_checkpoint` opens the deepest matching
/// prefix across all slots.
pub(in crate::gpu_engine) const BLIND_CHECKPOINT_SLOTS: [&str; 2] = ["l2-checkpoint-0", "l2-checkpoint-1"];
/// Length of the prefix key sealed in front of each blind checkpoint payload.
pub(in crate::gpu_engine) const BLIND_PREFIX_KEY_BYTES: usize = 32;

/// `QWEN4_BLIND_CACHE_MIB` in bytes; unset or unparsable means [`DEFAULT_BLIND_CACHE_BYTES`].
pub fn blind_cache_bytes_from_env(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_BLIND_CACHE_BYTES, |mib| mib.saturating_mul(1024 * 1024))
}

/// `true` when a request may store an L2 checkpoint: [`should_save_session_checkpoint`] and
/// not the final turn.
pub fn session_checkpoint_save_allowed(ext: &GenerateRequestExt) -> bool {
    should_save_session_checkpoint(ext.contract.as_ref()) && !ext.final_turn
}

/// Next 1D text RoPE position: strictly after every 3D mRoPE position (`0` when empty).
pub fn mrope_next_pos(pos_t: &[i32], pos_h: &[i32], pos_w: &[i32]) -> i32 {
    pos_t
        .iter()
        .zip(pos_h)
        .zip(pos_w)
        .map(|((&t, &h), &w)| t.max(h).max(w))
        .max()
        .unwrap_or(-1)
        + 1
}

/// Shortest L2 checkpoint worth sealing at a turn boundary: a shorter one saves less prefill
/// than its capture sync costs.
pub const MIN_SESSION_CHECKPOINT_TOKENS: usize = 32;

/// Depth of the L2 checkpoint a prompt can seal so the next turn of the conversation hits it:
/// right after the prompt's last `<|im_end|>`. Everything behind it is the generation cue
/// (`\n<|im_start|>assistant\n<think>` plus `</think>` with effort off), which the next turn
/// renders differently (the historical reply replaces the cue), so a checkpoint of the whole
/// prompt never matches the next turn. Every chat template turn ends with `<|im_end|>`, so the
/// tokens up to it are byte-identical in the next turn. `None` without an `<|im_end|>`, when
/// the boundary is the prompt's end, or when the checkpoint is shorter than
/// [`MIN_SESSION_CHECKPOINT_TOKENS`].
pub fn safe_session_checkpoint_depth(prompt_tokens: &[i32]) -> Option<usize> {
    let idx = prompt_tokens
        .iter()
        .rposition(|&t| t == crate::qwen4_tokenizer::IM_END_ID)?;
    let depth = idx + 1;
    (depth >= MIN_SESSION_CHECKPOINT_TOKENS && depth < prompt_tokens.len()).then_some(depth)
}

/// Shared by the engine (seal / open around prefill) and the HTTP task (run deletion, stats),
/// so `DELETE /v1/cache/run/{id}` never queues behind a GPU batch.
pub type SharedBlindCache = std::sync::Arc<EngineBlindCache>;

/// Counters exposed in `/debug/profile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlindCacheStats {
    pub active_runs: usize,
    pub bytes: usize,
    pub hits: u64,
    pub seals: u64,
    pub deletes: u64,
}

impl BlindCacheStats {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "blind_cache_active_runs": self.active_runs,
            "blind_cache_bytes": self.bytes,
            "blind_cache_hits": self.hits,
            "blind_cache_seals": self.seals,
            "blind_cache_deletes": self.deletes,
        })
    }
}

/// L2 checkpoints of `x-perence-cache-key` requests, held only as two-factor ciphertext in RAM
/// ([`qwen4_cache::ConcurrentEphemeralRunCache`]): the client key plus a server erase secret per
/// object. Encryption and decryption run lock-free in parallel across 256 KiB chunks so an in-flight
/// seal never stalls opens or deletes on the GPU thread.
///
/// The sealed plaintext is the checkpoint's prefix key followed by the session payload, so a
/// restore matches tokens, image hashes and M-RoPE positions exactly as the plaintext store's
/// key does. Nothing here touches disk or the plaintext [`EngineSessionCaches`].
#[derive(Debug)]
pub struct EngineBlindCache {
    pub(in crate::gpu_engine) cache: qwen4_cache::ConcurrentEphemeralRunCache,
    /// The engine's run deletion fence (see [`EngineSessionCaches::run_fence`]).
    pub(in crate::gpu_engine) run_fence: std::sync::Arc<qwen4_cache::RunDeletionFence>,
    pub(in crate::gpu_engine) weights_fingerprint: u64,
    /// Per-`(tenant_id, run_id)` monotonic seal counter so each run alternates across the 2
    /// checkpoint slots independently of other runs or concurrent seals.
    pub(in crate::gpu_engine) run_slot_counters: std::sync::Mutex<std::collections::HashMap<(String, String), usize>>,
    pub(in crate::gpu_engine) hits: std::sync::atomic::AtomicU64,
    pub(in crate::gpu_engine) seals: std::sync::atomic::AtomicU64,
    pub(in crate::gpu_engine) deletes: std::sync::atomic::AtomicU64,
}

/// The prompt a blind checkpoint is keyed by: tokens, `(position, raw image SHA-256)` pairs,
/// and per-token M-RoPE positions (empty for text-only `(i, i, i)`).
#[derive(Debug, Clone, Copy)]
pub struct BlindPrefix<'a> {
    pub tokens: &'a [i32],
    pub image_hashes: &'a [(usize, [u8; 32])],
    pub mrope_positions: &'a [[i32; 3]],
}

/// Overwrites a plaintext staging buffer with volatile writes before it is freed.
pub(in crate::gpu_engine) struct WipeOnDrop(pub(in crate::gpu_engine) Vec<u8>);

impl Drop for WipeOnDrop {
    fn drop(&mut self) {
        for byte in self.0.iter_mut() {
            // SAFETY: `byte` is a valid, aligned, exclusive reference into the live buffer. A
            // volatile write cannot be removed as a dead store before the free.
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl EngineBlindCache {
    /// RAM-only cache of `max_bytes`; erase secrets get best-effort `mlock` + `MADV_DONTDUMP`.
    /// Seals commit through `run_fence`, the fence the engine's other run-keyed stores share.
    pub fn new(
        max_bytes: usize,
        weights_fingerprint: u64,
        run_fence: std::sync::Arc<qwen4_cache::RunDeletionFence>,
    ) -> Self {
        Self {
            cache: qwen4_cache::ConcurrentEphemeralRunCache::new(
                qwen4_cache::EphemeralRunCacheConfig {
                    max_bytes,
                    memory_protection: qwen4_cache::MemoryProtectionMode::BestEffort,
                },
            ),
            run_fence,
            weights_fingerprint,
            run_slot_counters: std::sync::Mutex::new(std::collections::HashMap::new()),
            hits: std::sync::atomic::AtomicU64::new(0),
            seals: std::sync::atomic::AtomicU64::new(0),
            deletes: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Budget from `QWEN4_BLIND_CACHE_MIB` (see [`blind_cache_bytes_from_env`]).
    pub fn from_env(
        weights_fingerprint: u64,
        run_fence: std::sync::Arc<qwen4_cache::RunDeletionFence>,
    ) -> Self {
        let raw = std::env::var("QWEN4_BLIND_CACHE_MIB").ok();
        Self::new(
            blind_cache_bytes_from_env(raw.as_deref()),
            weights_fingerprint,
            run_fence,
        )
    }

    pub fn stats(&self) -> BlindCacheStats {
        BlindCacheStats {
            active_runs: self.cache.run_count(),
            bytes: self.cache.bytes_used(),
            hits: self.hits.load(std::sync::atomic::Ordering::Relaxed),
            seals: self.seals.load(std::sync::atomic::Ordering::Relaxed),
            deletes: self.deletes.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Binds every sealed object to the tenant, run, tool, release and loaded weights.
    pub(in crate::gpu_engine) fn binding<'a>(
        contract: &'a crate::tool_routing::RequestContract,
        manifest_sha256: [u8; 32],
    ) -> Result<qwen4_cache::RunBinding<'a>, qwen4_cache::BlindCacheError> {
        let (tenant_id, run_id) = EngineSessionCaches::checkpoint_ids(contract).ok_or_else(|| {
            qwen4_cache::BlindCacheError::InvalidInput("tenant_id and run_id are required".into())
        })?;
        Ok(qwen4_cache::RunBinding {
            tenant_id,
            run_id,
            tool: contract.tool.as_tool_id(),
            release: &contract.release,
            manifest_sha256,
        })
    }

    pub(in crate::gpu_engine) fn manifest_sha256(&self) -> [u8; 32] {
        let mut seed = b"perence.blind.l2.v1\0".to_vec();
        seed.extend_from_slice(&self.weights_fingerprint.to_le_bytes());
        qwen4_cache::ttl_session_cache::sha256(&seed)
    }

    /// The plaintext store's prefix key at `depth` (tenant-salted, weights-bound).
    pub(in crate::gpu_engine) fn prefix_key(
        &self,
        tenant_id: &str,
        prefix: BlindPrefix<'_>,
        depth: usize,
    ) -> Option<[u8; BLIND_PREFIX_KEY_BYTES]> {
        let prefix = qwen4_cache::ttl_session_cache::PrefixKeyInput {
            tenant_salt: tenant_id.as_bytes(),
            weights_fingerprint: self.weights_fingerprint,
            token_ids: prefix.tokens,
            image_hashes: prefix.image_hashes,
            mrope_positions: prefix.mrope_positions,
        };
        prefix.keys_at(&[depth]).ok()?[0].map(|k| k.0)
    }

    /// Seals the session `payload` captured after all of `prefix.tokens`. ZDR or a zero TTL
    /// seals nothing, and a run deleted after the contract's admission is refused as closed.
    /// The plaintext staging copy is wiped before returning.
    pub fn seal_checkpoint(
        &self,
        client_key: &crate::tool_routing::BlindCacheKey,
        contract: &crate::tool_routing::RequestContract,
        turn: Option<u64>,
        prefix: BlindPrefix<'_>,
        payload: &[u8],
        now_unix: u64,
    ) -> Result<qwen4_cache::SealOutcome, qwen4_cache::BlindCacheError> {
        if contract.zdr || contract.cache_ttl_secs == 0 {
            return Ok(qwen4_cache::SealOutcome::SkippedZeroTtl);
        }
        let binding = Self::binding(contract, self.manifest_sha256())?;
        let key = self
            .prefix_key(binding.tenant_id, prefix, prefix.tokens.len())
            .ok_or_else(|| {
                qwen4_cache::BlindCacheError::InvalidInput("invalid checkpoint prefix".into())
            })?;
        let mut staging = WipeOnDrop(Vec::with_capacity(BLIND_PREFIX_KEY_BYTES + payload.len()));
        staging.0.extend_from_slice(&key);
        staging.0.extend_from_slice(payload);
        let slot_idx = {
            let mut counters = self
                .run_slot_counters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let run_key = (binding.tenant_id.to_owned(), binding.run_id.to_owned());
            let next = counters.entry(run_key).or_insert(0);
            let idx = *next % BLIND_CHECKPOINT_SLOTS.len();
            *next = next.wrapping_add(1);
            idx
        };
        let object_id = BLIND_CHECKPOINT_SLOTS[slot_idx];
        let outcome = self.cache.seal_object(
            client_key.as_bytes(),
            qwen4_cache::SealRequest {
                binding,
                kind: qwen4_cache::ObjectKind::KvSsmCheckpoint,
                object_id,
                ttl_secs: contract.cache_ttl_secs,
                turn,
                now_unix,
                deletion_fence: Some((&*self.run_fence, contract.run_generation)),
            },
            &staging.0,
        )?;
        if matches!(outcome, qwen4_cache::SealOutcome::Sealed { .. }) {
            self.seals
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(outcome)
    }

    /// Opens the deepest matching checkpoint across the run's sealed slots when it covers a prefix
    /// of this request (tokens, images and positions). A wrong key, another tenant, a closed or
    /// expired run, failed authentication, or a prefix mismatch is an error that callers treat as
    /// a cold miss; decrypted buffers zeroize themselves on drop.
    pub fn open_checkpoint(
        &self,
        client_key: &crate::tool_routing::BlindCacheKey,
        contract: &crate::tool_routing::RequestContract,
        turn: Option<u64>,
        prefix: BlindPrefix<'_>,
        now_unix: u64,
    ) -> Result<qwen4_cache::FrozenToolState, qwen4_cache::BlindCacheError> {
        if contract.zdr {
            return Err(qwen4_cache::BlindCacheError::NotFound);
        }
        let binding = Self::binding(contract, self.manifest_sha256())?;
        let mut best: Option<qwen4_cache::FrozenToolState> = None;
        let mut last_err: Option<qwen4_cache::BlindCacheError> = None;
        for object_id in BLIND_CHECKPOINT_SLOTS {
            let plaintext = match self.cache.open_object(
                client_key.as_bytes(),
                qwen4_cache::OpenRequest {
                    binding,
                    kind: qwen4_cache::ObjectKind::KvSsmCheckpoint,
                    object_id,
                    turn,
                    now_unix,
                },
            ) {
                Ok(p) => p,
                Err(
                    err @ (qwen4_cache::BlindCacheError::NotFound
                    | qwen4_cache::BlindCacheError::ObjectExpired),
                ) => {
                    last_err.get_or_insert(err);
                    continue;
                }
                Err(err) => return Err(err),
            };
            let (sealed_key, payload) = plaintext
                .split_first_chunk::<BLIND_PREFIX_KEY_BYTES>()
                .ok_or(qwen4_cache::BlindCacheError::IntegrityFailure)?;
            let state = decode_session_payload(payload)
                .map_err(|_| qwen4_cache::BlindCacheError::IntegrityFailure)?
                .with_zeroize_on_drop();
            let depth = state.header().prompt_token_len;
            let request_key = self.prefix_key(binding.tenant_id, prefix, depth);
            if request_key.as_ref() != Some(sealed_key) || !state.matches_prefix(prefix.tokens) {
                last_err.get_or_insert(qwen4_cache::BlindCacheError::NotFound);
                continue;
            }
            if best
                .as_ref()
                .is_none_or(|cur| depth > cur.header().prompt_token_len)
            {
                best = Some(state);
            }
        }
        if let Some(state) = best {
            self.hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(state)
        } else {
            Err(last_err.unwrap_or(qwen4_cache::BlindCacheError::NotFound))
        }
    }

    /// Zeroizes the run's erase secrets (its ciphertext becomes undecryptable) and tombstones
    /// it. `false` when the run does not exist or belongs to another tenant.
    pub fn delete_run(&self, tenant_id: &str, run_id: &str) -> bool {
        self.run_slot_counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(tenant_id.to_owned(), run_id.to_owned()));
        let deleted = self.cache.delete_run(tenant_id, run_id);
        if deleted {
            self.deletes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        deleted
    }

    /// Closes a blind run once its declared final turn ends, only when `client_key` proves
    /// ownership of the run: a key that failed to open it is no evidence. `true` when a run was
    /// closed.
    pub fn close_run_after_final_turn(
        &self,
        contract: Option<&crate::tool_routing::RequestContract>,
        client_key: Option<&crate::tool_routing::BlindCacheKey>,
        final_turn: bool,
    ) -> bool {
        let ids = contract.and_then(EngineSessionCaches::checkpoint_ids);
        let (true, Some(key), Some((tenant_id, run_id))) = (final_turn, client_key, ids) else {
            return false;
        };
        let closed = self
            .cache
            .close_run(key.as_bytes(), tenant_id, run_id)
            .is_ok();
        if closed {
            self.run_slot_counters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&(tenant_id.to_owned(), run_id.to_owned()));
            self.deletes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        closed
    }

    /// Erases runs past their deadline; returns how many.
    pub fn evict_expired(&self, now_unix: u64) -> usize {
        self.cache.evict_expired(now_unix)
    }
}

/// What happened to the plaintext L2 checkpoints of a deleted run.
#[derive(Debug)]
pub enum CheckpointEviction {
    /// Evicted inline; the count removed.
    Evicted(usize),
    /// The store was busy (a save or lookup held it), so a background thread evicts the run
    /// once it is free. The run's tombstone already blocks every read meanwhile, and its
    /// deletion generation every write.
    Deferred(std::thread::JoinHandle<()>),
    /// A spill file could not be unlinked. It stays recorded and is retried by the next
    /// deletion of the run or expiry sweep.
    Failed(String),
}

/// Exit guard of a request that declared `x-perence-final-turn: true`. Armed once the request
/// is accepted, it closes the run when the request ends on any path (completion, client
/// disconnect, worker error, failed write): the blind run only for the request's verified
/// client key, and the run's session pattern ring, which a final turn never binds to because it
/// may not write.
pub struct FinalTurnFinalizer {
    pub(in crate::gpu_engine) blind: SharedBlindCache,
    pub(in crate::gpu_engine) patterns: std::sync::Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>>,
    pub(in crate::gpu_engine) contract: crate::tool_routing::RequestContract,
    pub(in crate::gpu_engine) client_key: Option<crate::tool_routing::BlindCacheKey>,
}

impl FinalTurnFinalizer {
    /// `None` unless `final_turn` is declared and the contract names its run.
    pub fn arm(
        blind: &SharedBlindCache,
        patterns: &std::sync::Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>>,
        contract: Option<&crate::tool_routing::RequestContract>,
        client_key: Option<&crate::tool_routing::BlindCacheKey>,
        final_turn: bool,
    ) -> Option<Self> {
        let contract = contract.filter(|c| final_turn && c.run_id.is_some())?;
        Some(Self {
            blind: std::sync::Arc::clone(blind),
            patterns: std::sync::Arc::clone(patterns),
            contract: contract.clone(),
            client_key: client_key.cloned(),
        })
    }
}

impl Drop for FinalTurnFinalizer {
    fn drop(&mut self) {
        if self.blind.close_run_after_final_turn(
            Some(&self.contract),
            self.client_key.as_ref(),
            true,
        ) {
            tracing::info!("closed blind cache run after its final turn");
        }
        if let Some(run_id) = self.contract.run_id.as_deref() {
            let mut patterns = self
                .patterns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let key = patterns.derive_key(self.contract.tenant_id.as_deref(), run_id);
            patterns.close_final_turn(key);
        }
    }
}

/// Result of [`delete_run_caches`].
#[derive(Debug)]
pub struct RunCacheDeletion {
    /// The run's blind erase secrets were zeroized.
    pub blind_erased: bool,
    pub checkpoints: CheckpointEviction,
}

/// `DELETE /v1/cache/run/{id}`: advances the run's deletion generation first (so no save, seal
/// or index entry admitted before now can commit afterwards, even for a run that holds nothing
/// yet, and later requests of the run are tombstoned), shreds the blind run (zeroizing 32-byte
/// secrets under a lock nothing holds for long), drops the run's claims on host image embeddings,
/// queues its device image claims and automatic prefix pins for the GPU worker, then evicts
/// plaintext checkpoints inline when the store is free or on a background thread when it is not,
/// so the caller never waits behind a save.
pub fn delete_run_caches(
    fence: &qwen4_cache::RunDeletionFence,
    blind: &EngineBlindCache,
    sessions: &std::sync::Arc<std::sync::Mutex<EngineSessionCaches>>,
    run_scoped: &RunScopedCacheHandles,
    tenant_id: &str,
    run_id: &str,
    now: std::time::Instant,
) -> RunCacheDeletion {
    fence.delete(tenant_id, run_id, now);
    let blind_erased = blind.delete_run(tenant_id, run_id);
    lock_run_scoped(&run_scoped.run_deletions).record(tenant_id, run_id);
    lock_run_scoped(&run_scoped.vision).evict_run(tenant_id, run_id);
    let evict = |caches: &mut EngineSessionCaches| match caches.evict_run(tenant_id, run_id) {
        Ok(n) => CheckpointEviction::Evicted(n),
        Err(err) => CheckpointEviction::Failed(err.to_string()),
    };
    let checkpoints = match sessions.try_lock() {
        Ok(mut caches) => evict(&mut caches),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => evict(&mut poisoned.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => {
            let sessions = std::sync::Arc::clone(sessions);
            let (tenant_id, run_id) = (tenant_id.to_string(), run_id.to_string());
            CheckpointEviction::Deferred(std::thread::spawn(move || {
                let mut caches = sessions
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Err(err) = caches.evict_run(&tenant_id, &run_id) {
                    tracing::warn!(error = %err, "deferred L2 run eviction failed");
                }
            }))
        }
    };
    RunCacheDeletion {
        blind_erased,
        checkpoints,
    }
}

// ============================================================================================
// Wave 2A-Finish: live L2 session checkpoints (capture after prefill, restore before prefill)
// and the Tier-0 `%globaltimer` trace ring readback.
// ============================================================================================

/// Byte sizes of the live state regions an L2 checkpoint captures.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CaptureSizes {
    /// One full-attention layer: KV rows of the prompt plus FP8 scales.
    pub kv_layer_bytes: usize,
    pub num_full_layers: usize,
    /// MTP K / V (one `kv_layer_bytes` each) and its boundary hidden state are captured.
    pub mtp: bool,
    pub ssm_bytes: usize,
    pub conv_bytes: usize,
    pub ple_conv_bytes: Option<usize>,
    /// MTP boundary `hc_streams` row.
    pub hc_bytes: usize,
}

/// Where each region lands in the single pinned capture buffer (contiguous, in copy order).
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CaptureSpans {
    pub full_k: std::ops::Range<usize>,
    pub full_v: std::ops::Range<usize>,
    pub mtp_k: Option<std::ops::Range<usize>>,
    pub mtp_v: Option<std::ops::Range<usize>>,
    pub mtp_last_hc: Option<std::ops::Range<usize>>,
    pub ssm: std::ops::Range<usize>,
    pub conv: std::ops::Range<usize>,
    pub ple_conv: Option<std::ops::Range<usize>>,
    pub qsa_pooled_k: Option<std::ops::Range<usize>>,
    pub qsa_valid_len: usize,
    pub total: usize,
}

/// Lays the capture regions out back to back, so one buffer receives every async D2H copy.
#[cfg(any(feature = "cuda", test))]
#[cfg(test)]
pub(crate) fn plan_capture_spans(sizes: CaptureSizes) -> CaptureSpans {
    plan_capture_spans_with_qsa(sizes, None, 0)
}

/// [`plan_capture_spans`] with an optional compact BF16 QSA indexer pooled-K cache section.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn plan_capture_spans_with_qsa(
    sizes: CaptureSizes,
    qsa_pooled_k_bytes: Option<usize>,
    qsa_valid_len: usize,
) -> CaptureSpans {
    let mut at = 0usize;
    let mut take = |len: usize| {
        let r = at..at + len;
        at += len;
        r
    };
    let full = sizes.num_full_layers * sizes.kv_layer_bytes;
    let full_k = take(full);
    let full_v = take(full);
    let mtp_k = sizes.mtp.then(|| take(sizes.kv_layer_bytes));
    let mtp_v = sizes.mtp.then(|| take(sizes.kv_layer_bytes));
    let mtp_last_hc = sizes.mtp.then(|| take(sizes.hc_bytes));
    let ssm = take(sizes.ssm_bytes);
    let conv = take(sizes.conv_bytes);
    let ple_conv = sizes.ple_conv_bytes.map(&mut take);
    let qsa_pooled_k = qsa_pooled_k_bytes.filter(|&n| n > 0 && qsa_valid_len > 0).map(&mut take);
    let qsa_valid_len = if qsa_pooled_k.is_some() { qsa_valid_len } else { 0 };
    CaptureSpans {
        full_k,
        full_v,
        mtp_k,
        mtp_v,
        mtp_last_hc,
        ssm,
        conv,
        ple_conv,
        qsa_pooled_k,
        qsa_valid_len,
        total: at,
    }
}

/// Live state copied to the host in one pinned D2H batch, plus everything needed to turn it
/// into a [`qwen4_cache::FrozenToolState`] off the decode thread.
#[cfg(any(feature = "cuda", test))]
pub(crate) struct RawCapturedSessionState<B> {
    /// Capture buffer (at least `spans.total` bytes): the pinned buffer in the engine.
    pub buf: B,
    pub spans: CaptureSpans,
    pub tool_id: String,
    pub release: String,
    pub prompt_tokens: Vec<i32>,
    pub next_rope_pos: i32,
    pub kv_dtype: KvCacheDType,
    pub num_full_layers: usize,
    pub num_linear_layers: usize,
    pub weights_fingerprint: u64,
}

#[cfg(any(feature = "cuda", test))]
impl<B: AsRef<[u8]>> RawCapturedSessionState<B> {
    pub fn build_state(&self) -> anyhow::Result<qwen4_cache::FrozenToolState> {
        use anyhow::Context as _;
        let buf = self.buf.as_ref();
        let sl = |r: &std::ops::Range<usize>| &buf[r.clone()];
        let mut state = qwen4_cache::FrozenToolState::build(qwen4_cache::FrozenToolStateInput {
            tool_id: self.tool_id.clone(),
            release: self.release.clone(),
            prompt_tokens: &self.prompt_tokens,
            next_rope_pos: self.next_rope_pos,
            kv_dtype: self.kv_dtype,
            num_full_layers: self.num_full_layers,
            num_linear_layers: self.num_linear_layers,
            full_k: sl(&self.spans.full_k),
            full_v: sl(&self.spans.full_v),
            mtp_k: self.spans.mtp_k.as_ref().map(sl),
            mtp_v: self.spans.mtp_v.as_ref().map(sl),
            mtp_last_hc: self.spans.mtp_last_hc.as_ref().map(sl),
            ssm: sl(&self.spans.ssm),
            conv: sl(&self.spans.conv),
            ple_conv: self.spans.ple_conv.as_ref().map(sl),
        })
        .context("build FrozenToolState")?
        .with_weights_fingerprint(self.weights_fingerprint);
        if let Some(ref qsa_range) = self.spans.qsa_pooled_k
            && self.spans.qsa_valid_len > 0
        {
            state = state
                .with_qsa_pooled_k(sl(qsa_range), self.spans.qsa_valid_len)
                .context("attach QSA pooled_k to FrozenToolState")?;
        }
        Ok(state)
    }
}

/// Owns a reusable host capture buffer. When `sanitize` is set (a blind run), every byte of the
/// buffer, including any tail an earlier, larger capture left behind, is zeroized whenever
/// ownership leaves the save: when [`Self::into_reusable`] hands it back to the idle pool, and when
/// it is dropped on an error or a panic. A blind checkpoint is only ever stored encrypted, so no
/// plaintext copy may outlive the save in a buffer that the pool keeps for later requests.
#[cfg(any(feature = "cuda", test))]
pub(crate) struct SanitizingCaptureBuf<B: AsMut<[u8]>> {
    pub(in crate::gpu_engine) buf: Option<B>,
    pub(in crate::gpu_engine) sanitize: bool,
}

#[cfg(any(feature = "cuda", test))]
impl<B: AsMut<[u8]>> SanitizingCaptureBuf<B> {
    pub fn new(buf: B, sanitize: bool) -> Self {
        Self {
            buf: Some(buf),
            sanitize,
        }
    }

    /// Returns the buffer for reuse, zeroized in full first when it held blind state.
    pub fn into_reusable(mut self) -> B {
        let mut buf = self.buf.take().expect("capture buffer present");
        if self.sanitize {
            zeroize::Zeroize::zeroize(buf.as_mut());
        }
        buf
    }
}

#[cfg(any(feature = "cuda", test))]
impl<B: AsMut<[u8]>> Drop for SanitizingCaptureBuf<B> {
    fn drop(&mut self) {
        if self.sanitize
            && let Some(buf) = self.buf.as_mut()
        {
            zeroize::Zeroize::zeroize(buf.as_mut());
        }
    }
}

#[cfg(any(feature = "cuda", test))]
impl<B: AsMut<[u8]> + AsRef<[u8]>> AsRef<[u8]> for SanitizingCaptureBuf<B> {
    fn as_ref(&self) -> &[u8] {
        self.buf.as_ref().expect("capture buffer present").as_ref()
    }
}

#[cfg(any(feature = "cuda", test))]
impl<B: AsMut<[u8]>> AsMut<[u8]> for SanitizingCaptureBuf<B> {
    fn as_mut(&mut self) -> &mut [u8] {
        self.buf.as_mut().expect("capture buffer present").as_mut()
    }
}

/// Copies `payload` into the front of the reusable host `staging` buffer and runs `upload` on that
/// prefix. `upload` must finish every transfer that reads the prefix before it returns. When
/// `sanitize` is set (a decrypted blind checkpoint), the whole staging buffer, including the tail
/// an earlier, larger payload used, is zeroized afterwards whether the upload succeeded, failed or
/// panicked, so no plaintext survives in the buffer for the next request.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn upload_via_staging<B: AsMut<[u8]> + ?Sized, T>(
    staging: &mut B,
    payload: &[u8],
    sanitize: bool,
    upload: impl FnOnce(&[u8]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    /// Zeroizes the whole staging buffer when dropped, which covers success, early error returns
    /// and unwinding alike.
    struct WipeStaging<'a> {
        bytes: &'a mut [u8],
        sanitize: bool,
    }
    impl Drop for WipeStaging<'_> {
        fn drop(&mut self) {
            if self.sanitize {
                zeroize::Zeroize::zeroize(&mut *self.bytes);
            }
        }
    }
    let staged = WipeStaging {
        bytes: staging.as_mut(),
        sanitize,
    };
    anyhow::ensure!(
        payload.len() <= staged.bytes.len(),
        "staging buffer of {} bytes cannot hold a {}-byte payload",
        staged.bytes.len(),
        payload.len()
    );
    staged.bytes[..payload.len()].copy_from_slice(payload);
    upload(&staged.bytes[..payload.len()])
}

/// One L2 checkpoint save handed to the background saver thread (owned: no borrows of the
/// request outlive the decode thread's call).
#[cfg(any(feature = "cuda", test))]
pub(crate) struct SessionSaveJob<B> {
    pub raw: RawCapturedSessionState<B>,
    pub contract: crate::tool_routing::RequestContract,
    pub image_hashes: Vec<(usize, [u8; 32])>,
    pub mrope: Vec<[i32; 3]>,
}

/// Builds, encodes and stores one checkpoint (the CPU / RAM / SSD part of a save) at depth
/// `prompt_tokens.len()`. Runs on the background saver thread.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn run_session_save_job<B: AsRef<[u8]>>(
    caches: &std::sync::Mutex<EngineSessionCaches>,
    job: &SessionSaveJob<B>,
) -> anyhow::Result<Option<qwen4_cache::ttl_session_cache::PutOutcome>> {
    use qwen4_cache::ttl_session_cache::{
        ConversationCheckpointStore, PrefixKeyInput, PutOutcome,
    };
    let policy = EngineSessionCaches::retention_policy(&job.contract);
    if policy.clamped_ttl(std::time::Duration::MAX).is_none() {
        return Ok(Some(PutOutcome::SkippedZeroDataRetention));
    }
    let Some((tenant_id, _run_id)) = EngineSessionCaches::checkpoint_ids(&job.contract) else {
        return Ok(None);
    };
    let state = job.raw.build_state()?;
    let payload = encode_session_payload(&state);
    // Compute SHA-256 prefix key and convert payload Vec -> Arc<[u8]> completely OUTSIDE
    // `session_caches` lock so unrelated requests never block on 300 MiB copies/hashing.
    let weights_fingerprint = lock_session_caches(caches).weights_fingerprint;
    let prefix = PrefixKeyInput {
        tenant_salt: tenant_id.as_bytes(),
        weights_fingerprint,
        token_ids: &job.raw.prompt_tokens,
        image_hashes: &job.image_hashes,
        mrope_positions: &job.mrope,
    };
    let prepared = ConversationCheckpointStore::prepare_checkpoint_off_lock(
        &prefix,
        job.raw.prompt_tokens.len(),
        payload,
    )
    .map_err(|err| anyhow::anyhow!("{err}"))?;
    // Insert into RAM index under a short O(1) lock, then run any SSD spill + hardware CRC32C
    // completely outside the mutex so HTTP vision checks and GPU worker lookups never stall.
    let (outcome, spills) = lock_session_caches(caches)
        .save_preencoded_checkpoint_no_io(&job.contract, job.raw.prompt_tokens.len(), prepared)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    for spill in spills {
        match qwen4_cache::ttl_session_cache::ConversationCheckpointStore::execute_ssd_spill(&spill) {
            Ok(completed) => {
                let _ = lock_session_caches(caches)
                    .commit_ssd_spill(completed)
                    .map_err(|err| anyhow::anyhow!("{err}"))?;
            }
            Err(err) => {
                // Evict the overflow RAM entry so disk-full failures never grow RAM past budget.
                let _ = lock_session_caches(caches).abort_ssd_spill(&spill);
                return Err(anyhow::anyhow!("{err}"));
            }
        }
    }
    Ok(outcome)
}

/// Blind counterpart of [`run_session_save_job`]: builds and encodes the checkpoint, then seals
/// it in the [`EngineBlindCache`] under the client key. The encoded plaintext is wiped after
/// sealing, and nothing reaches the plaintext checkpoint store or disk.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn run_blind_session_save_job<B: AsRef<[u8]>>(
    blind: &EngineBlindCache,
    client_key: &crate::tool_routing::BlindCacheKey,
    turn: Option<u64>,
    job: &SessionSaveJob<B>,
) -> anyhow::Result<qwen4_cache::SealOutcome> {
    let state = job.raw.build_state()?.with_zeroize_on_drop();
    let payload = WipeOnDrop(encode_session_payload(&state));
    blind
        .seal_checkpoint(
            client_key,
            &job.contract,
            turn,
            BlindPrefix {
                tokens: &job.raw.prompt_tokens,
                image_hashes: &job.image_hashes,
                mrope_positions: &job.mrope,
            },
            &payload.0,
            unix_now_secs(),
        )
        .map_err(|err| anyhow::anyhow!("{err}"))
}

/// Where a background save stores its checkpoint: sealed in the blind cache under the client key,
/// or in the plaintext checkpoint store when `None`.
#[cfg(any(feature = "cuda", test))]
pub(crate) type BlindSaveTarget<'a> = (
    &'a EngineBlindCache,
    &'a crate::tool_routing::BlindCacheKey,
    Option<u64>,
);

/// The body of one background save thread: stores the checkpoint (sealed when `blind` is set,
/// plaintext otherwise), logs the outcome and returns the capture buffer for reuse. A blind
/// capture buffer comes back zeroized in full; see [`SanitizingCaptureBuf`].
#[cfg(any(feature = "cuda", test))]
pub(crate) fn run_session_save_and_recycle<B: AsRef<[u8]> + AsMut<[u8]>>(
    caches: &std::sync::Mutex<EngineSessionCaches>,
    blind: Option<BlindSaveTarget<'_>>,
    job: SessionSaveJob<SanitizingCaptureBuf<B>>,
) -> B {
    let depth = job.raw.prompt_tokens.len();
    match blind {
        Some((cache, key, turn)) => match run_blind_session_save_job(cache, key, turn, &job) {
            Ok(outcome) => tracing::info!(?outcome, depth, "sealed blind L2 session checkpoint"),
            Err(err) => tracing::warn!(error = %err, "failed to seal blind L2 session checkpoint"),
        },
        None => match run_session_save_job(caches, &job) {
            Ok(outcome) => tracing::info!(?outcome, depth, "saved L2 session checkpoint"),
            Err(err) => tracing::warn!(error = %err, "failed to save L2 session checkpoint"),
        },
    }
    job.raw.buf.into_reusable()
}

/// Wall-clock unix seconds, the time base of the blind cache.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Locks the L2 / L3 caches; a panicked saver thread cannot poison them for later requests.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn lock_session_caches(
    caches: &std::sync::Mutex<EngineSessionCaches>,
) -> std::sync::MutexGuard<'_, EngineSessionCaches> {
    caches.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// At most one L2 checkpoint save in flight. Every reader of the checkpoint store joins it
/// first (`join`), and dropping the saver joins it, so the next lookup always sees the save.
#[cfg(any(feature = "cuda", test))]
/// Maximum number of concurrent background L2 session saves kept in flight before the GPU worker
/// waits on the oldest save to recycle its pinned buffer (matches `MAX_CONCURRENT_SLOTS = 64`
/// so a full 64-slot admission burst never stalls on background CPU serialization).
#[cfg(any(feature = "cuda", test))]
pub(crate) const SESSION_SAVER_MAX_INFLIGHT: usize =
    qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;

/// Maximum number of idle pinned capture buffers retained after a burst finishes so host RAM
/// returns to a small steady-state footprint.
#[cfg(any(feature = "cuda", test))]
pub(crate) const SESSION_PINNED_POOL_MAX_IDLE: usize = 4;

/// Pushes a recycled buffer onto `pool` only while `pool.len() < cap`, dropping excess burst
/// buffers cleanly once in-flight saves drain.
#[cfg(any(feature = "cuda", test))]
#[cfg(test)]
pub(crate) fn push_pinned_buf_capped<T>(pool: &mut Vec<T>, buf: T, cap: usize) {
    if pool.len() < cap {
        pool.push(buf);
    }
}

/// Starts a session save thread on the service's CPUs: the GPU worker that starts it is pinned
/// to one core, which the thread and its encryption workers would otherwise inherit.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn spawn_saver_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> std::thread::JoinHandle<T> {
    std::thread::spawn(|| {
        qwen4_cache::thread_affinity::restore_service_cpus();
        work()
    })
}

/// Minimum prompt length for generic (`__generic_turns__`) post-tok0 L2 checkpoint saves on
/// discrete Blackwell GPUs (RTX 5090 / RTX PRO 6000): re-prefilling `< 1024` tokens takes
/// `<= 30 ms` while capturing + background-saving + joining an L2 checkpoint can stall `160-230 ms`.
pub const GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE: usize = 1_024;
/// Maximum prompt length for generic (`__generic_turns__`) post-tok0 L2 checkpoint saves on
/// discrete Blackwell GPUs: above `32_768` tokens (~320 MiB FP8 KV), synchronous D2H capture of
/// one-shot long-context prompts (64K..1M = 0.65..10.2 GiB) stalls decode for 0.4..6.1 seconds
/// right after `tok0`. Explicit `x-perence-run-id` sessions bypass this cap.
pub const GENERIC_POST_TOK0_MAX_TOKENS_DISCRETE: usize = 32_768;
/// Minimum prompt length for generic post-tok0 L2 checkpoint saves on unified-memory GB10.
pub const GENERIC_POST_TOK0_MIN_TOKENS_UMA: usize = 256;

/// Returns `true` when post-tok0 L2 checkpoint saving is worth the capture cost for this request.
pub fn should_save_generic_post_tok0_checkpoint(
    is_generic_session: bool,
    unified_memory: bool,
    prompt_len: usize,
    restored_start: usize,
) -> bool {
    if !is_generic_session {
        return true;
    }
    let min_tokens = if unified_memory {
        GENERIC_POST_TOK0_MIN_TOKENS_UMA
    } else {
        GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE
    };
    let within_max = unified_memory || prompt_len <= GENERIC_POST_TOK0_MAX_TOKENS_DISCRETE;
    within_max && prompt_len >= min_tokens && prompt_len.saturating_sub(restored_start) >= 64
}

/// Bounded pool of background L2 session save threads tagged by `run_id` and saved prompt depth
/// so concurrent requests with unrelated `run_id`s (or repeated same-length synthetic generic
/// prompts) never stall waiting for an earlier request's CPU checkpoint write.
#[cfg(any(feature = "cuda", test))]
pub(crate) struct BackgroundSessionSaver<T> {
    pub(in crate::gpu_engine) pending: Vec<(Option<String>, usize, std::thread::JoinHandle<T>)>,
}

#[cfg(any(feature = "cuda", test))]
impl<T> Default for BackgroundSessionSaver<T> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
        }
    }
}

#[cfg(any(feature = "cuda", test))]
impl<T: Send + 'static> BackgroundSessionSaver<T> {
    /// Non-blockingly reclaims every finished background save handle.
    pub fn reclaim_finished(&mut self) -> Vec<T> {
        let mut reclaimed = Vec::new();
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].2.is_finished() {
                let (_, _, handle) = self.pending.remove(i);
                if let Ok(val) = handle.join() {
                    reclaimed.push(val);
                }
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    /// Joins any finished saves (and the oldest save if at `SESSION_SAVER_MAX_INFLIGHT`), then
    /// spawns `work` tagged with `run_id` and saved prompt `depth`.
    pub fn spawn_tagged_with_depth<F>(&mut self, run_id: Option<String>, depth: usize, work: F) -> Vec<T>
    where
        F: FnOnce() -> T + Send + 'static,
    {
        let mut reclaimed = self.reclaim_finished();
        while self.pending.len() >= SESSION_SAVER_MAX_INFLIGHT {
            let (_, _, oldest) = self.pending.remove(0);
            if let Ok(val) = oldest.join() {
                reclaimed.push(val);
            }
        }
        self.pending.push((run_id, depth, spawn_saver_thread(work)));
        reclaimed
    }

    /// Joins any finished saves (and the oldest save if at `SESSION_SAVER_MAX_INFLIGHT`), then
    /// spawns `work` tagged with `run_id`.
    pub fn spawn_tagged<F>(&mut self, run_id: Option<String>, work: F) -> Vec<T>
    where
        F: FnOnce() -> T + Send + 'static,
    {
        self.spawn_tagged_with_depth(run_id, 0, work)
    }

    /// Joins matching in-flight saves for explicit `run_id`s without ever blocking synthetic
    /// `__generic_turns__:*` lookups (which only non-blockingly reclaim already-finished saves,
    /// preventing 160-700 ms stalls when unrelated prompts happen to share a 64-token prefix).
    pub fn join_for_run_id_and_len(&mut self, target: Option<&str>, _prompt_len: usize) -> Vec<T> {
        let mut reclaimed = self.reclaim_finished();
        let Some(target_id) = target else {
            return reclaimed;
        };
        if target_id.starts_with("__generic_turns__:") {
            return reclaimed;
        }
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].0.as_deref() == Some(target_id) {
                let (_, _, handle) = self.pending.remove(i);
                if let Ok(val) = handle.join() {
                    reclaimed.push(val);
                }
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    /// Joins every in-flight save whose `run_id` matches `target` (plus opportunistically reclaims
    /// any already-finished saves), without blocking on unrelated in-flight `run_id`s.
    #[cfg(test)]
    pub fn join_for_run_id(&mut self, target: Option<&str>) -> Vec<T> {
        self.join_for_run_id_and_len(target, usize::MAX)
    }

    /// Joins all in-flight saves and returns every reclaimed output.
    pub fn join_all(&mut self) -> Vec<T> {
        let mut reclaimed = Vec::with_capacity(self.pending.len());
        for (_, _, handle) in self.pending.drain(..) {
            if let Ok(val) = handle.join() {
                reclaimed.push(val);
            }
        }
        reclaimed
    }

    /// Joins all previous saves (returning the last output), then starts `work` on a new thread.
    #[cfg(test)]
    pub fn spawn<F>(&mut self, work: F) -> Option<T>
    where
        F: FnOnce() -> T + Send + 'static,
    {
        let previous = self.join();
        self.pending.push((None, 0, spawn_saver_thread(work)));
        previous
    }

    /// Waits for all in-flight saves and returns the last output (or `None` when idle).
    #[cfg(test)]
    pub fn join(&mut self) -> Option<T> {
        self.join_all().pop()
    }

    #[cfg(test)]
    pub fn is_pending(&self) -> bool {
        !self.pending.is_empty()
    }
}

#[cfg(any(feature = "cuda", test))]
impl<T> Drop for BackgroundSessionSaver<T> {
    fn drop(&mut self) {
        for (_, _, handle) in self.pending.drain(..) {
            let _ = handle.join();
        }
    }
}

/// `tool_id` stamped into L2 session snapshots (the `release` field carries the `run_id`).
pub const SESSION_SNAPSHOT_TOOL_ID: &str = "perence-session";
pub(in crate::gpu_engine) const SESSION_PAYLOAD_MAGIC: &[u8; 8] = b"Q4SESS01";

/// `(start position, raw image SHA-256)` of every `<|image_pad|>` span, in prompt order, for the
/// checkpoint prefix key. `None` when the span count differs from the hash count, so a prompt
/// whose images cannot be attributed is never keyed (and never restored from a wrong image).
pub fn image_hash_positions(
    prompt: &[i32],
    image_pad_id: i32,
    hashes: &[[u8; 32]],
) -> Option<Vec<(usize, [u8; 32])>> {
    let mut hashes_iter = hashes.iter();
    let mut out = Vec::with_capacity(hashes.len());
    for (pos, _) in prompt.iter().enumerate().filter(|&(i, &tok)| {
        tok == image_pad_id && (i == 0 || prompt[i - 1] != image_pad_id)
    }) {
        out.push((pos, *hashes_iter.next()?));
    }
    hashes_iter.next().is_none().then_some(out)
}

/// Per-token `[t, h, w]` M-RoPE positions for the checkpoint prefix key.
pub fn mrope_positions(pos_t: &[i32], pos_h: &[i32], pos_w: &[i32]) -> Vec<[i32; 3]> {
    pos_t
        .iter()
        .zip(pos_h)
        .zip(pos_w)
        .map(|((&t, &h), &w)| [t, h, w])
        .collect()
}

/// `true` only when the request may retain a checkpoint: a contract with `tenant_id` +
/// `run_id`, no ZDR, and a non-zero TTL. Checked BEFORE the GPU state is copied to the host, so
/// ZDR requests write zero bytes anywhere.
/// Returns `true` when a stateless generic OpenAI request (no explicit session contract) should
/// split prefill at `depth` (`prompt_len - 6`) to save an L2 session checkpoint before `tok0`.
/// Keeps multi-turn conversations (`<= 8,192` tokens) cached while skipping synchronous `>100 MiB`
/// D2H stalls + 6-token tail splits on long cold single-turn prompts (`9.6K` / `40K`).
pub fn should_split_generic_session_checkpoint(depth: usize, restored_start: usize) -> bool {
    (256..=8192).contains(&depth) && depth.saturating_sub(restored_start) >= 64
}

pub fn should_save_session_checkpoint(
    contract: Option<&crate::tool_routing::RequestContract>,
) -> bool {
    contract.is_some_and(|c| {
        EngineSessionCaches::retention_policy(c)
            .clamped_ttl(std::time::Duration::MAX)
            .is_some()
            && EngineSessionCaches::checkpoint_ids(c).is_some()
    })
}

/// [`should_save_session_checkpoint`] that also honors the request's [`PrivacyPolicy`]: a
/// request without cache writes (`x-perence-cache-write: false`) or on its final turn
/// (`x-perence-final-turn: true`, e.g. `doc-summary`, `tool-faq`, `tool-eval`) saves
/// no L2 checkpoint, since no later turn reuses it.
///
/// [`PrivacyPolicy`]: crate::tool_routing::PrivacyPolicy
pub fn should_save_session_checkpoint_with_privacy(
    contract: Option<&crate::tool_routing::RequestContract>,
    privacy: Option<&crate::tool_routing::PrivacyPolicy>,
) -> bool {
    should_save_session_checkpoint(contract)
        && privacy.is_none_or(|p| p.cache_write && !p.final_turn)
}

/// `true` when a released slot's private VRAM (SSM banks, conv state, DFlash2 ring, private KV
/// and scale pages) is zeroed before its pages return to the free pool: always for ZDR, and for
/// every request with `QWEN4_SCRUB_VRAM_ON_RELEASE=1`.
pub fn should_scrub_slot_vram(zdr: bool, scrub_all: bool) -> bool {
    zdr || scrub_all
}

/// `QWEN4_SCRUB_VRAM_ON_RELEASE`: `1` / `true` scrubs every released slot, not only ZDR ones.
pub fn parse_scrub_vram_env(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1" | "true" | "on"))
}

/// Consecutive KV page ids as `(first page, pages)` runs, so a scrub issues one
/// `cuMemsetD8Async` per run and buffer instead of one per page.
pub fn coalesce_page_runs(pages: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &p in pages {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == p => *n += 1,
            _ => runs.push((p, 1)),
        }
    }
    runs
}

/// `true` when the single-stream decode state is committed exactly up to the next feed: every
/// prompt and generated token except the last one has its KV row written (`kv_rows`), so the
/// state can move into a concurrent slot whose next step feeds that last token.
pub fn single_stream_can_yield(kv_rows: usize, prompt_len: usize, generated: usize) -> bool {
    generated > 0 && kv_rows + 1 == prompt_len + generated
}

/// Which cached prefix seeds the GPU state before prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixSource {
    None,
    /// L1 static `.q4state` tool snapshot covering this many tokens.
    ToolBank(usize),
    /// L2 conversation checkpoint covering this many tokens.
    Session(usize),
}

/// Tokens of the L1 `.q4state` prefix a concurrent slot may map from shared pinned pages: the
/// L1 match must win [`select_prefix_source`] against the request's actual L2 checkpoint depth
/// (`None` when there is no checkpoint, the request is ZDR, or it has no run ID), and image
/// requests never share. `None` gives the slot private pages.
pub fn l1_cow_prefix_tokens(
    l1_tokens: Option<usize>,
    l2_depth: Option<usize>,
    prompt_len: usize,
    has_image: bool,
) -> Option<usize> {
    if has_image {
        return None;
    }
    match select_prefix_source(l1_tokens, l2_depth, prompt_len) {
        PrefixSource::ToolBank(tokens) => Some(tokens),
        _ => None,
    }
}

/// Picks the prefix that reuses more tokens. A depth must leave at least one prompt token to
/// prefill (its logits produce the first completion token). Ties keep the L1 bank, whose VRAM
/// DtoD restore is cheaper than the L2 host upload.
pub fn select_prefix_source(
    tool_len: Option<usize>,
    session_depth: Option<usize>,
    prompt_len: usize,
) -> PrefixSource {
    let usable = |d: &usize| *d > 0 && *d < prompt_len;
    let tool = tool_len.filter(usable);
    match (tool, session_depth.filter(usable)) {
        (_, Some(depth)) if tool.is_none_or(|t| depth > t) => PrefixSource::Session(depth),
        (Some(t), _) => PrefixSource::ToolBank(t),
        _ => PrefixSource::None,
    }
}

pub(in crate::gpu_engine) fn push_session_section(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// Serializes a captured live state (KV + SSM + conv + PLE + MTP boundary) for the L2 store.
pub fn encode_session_payload(state: &qwen4_cache::FrozenToolState) -> Vec<u8> {
    let hdr = state.header();
    // Customer prompt text: this temporary copy is wiped when it goes.
    let tokens: zeroize::Zeroizing<Vec<u8>> = zeroize::Zeroizing::new(
        state
            .prompt_tokens()
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect(),
    );
    let mut out = Vec::with_capacity(state.payload().len() + 256);
    out.extend_from_slice(SESSION_PAYLOAD_MAGIC);
    push_session_section(&mut out, hdr.tool_id.as_bytes());
    push_session_section(&mut out, hdr.release.as_bytes());
    out.extend_from_slice(&hdr.next_rope_pos.to_le_bytes());
    out.push(match hdr.kv_dtype {
        KvCacheDType::BF16 => 0,
        KvCacheDType::FP8E4M3 => 1,
    });
    out.extend_from_slice(&(hdr.num_full_layers as u64).to_le_bytes());
    out.extend_from_slice(&(hdr.num_linear_layers as u64).to_le_bytes());
    out.extend_from_slice(&hdr.weights_fingerprint.to_le_bytes());
    for section in [
        tokens.as_slice(),
        state.full_k(),
        state.full_v(),
        state.mtp_k(),
        state.mtp_v(),
        state.mtp_last_hc(),
        state.ssm(),
        state.conv(),
        state.ple_conv(),
    ] {
        push_session_section(&mut out, section);
    }
    if state.qsa_valid_len() > 0 && !state.qsa_pooled_k().is_empty() {
        out.extend_from_slice(&(state.qsa_valid_len() as u64).to_le_bytes());
        push_session_section(&mut out, state.qsa_pooled_k());
    }
    out
}

pub(in crate::gpu_engine) struct SessionPayloadReader<'a> {
    pub(in crate::gpu_engine) raw: &'a [u8],
}

impl<'a> SessionPayloadReader<'a> {
    pub(in crate::gpu_engine) fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        if self.raw.len() < n {
            anyhow::bail!("session payload truncated");
        }
        let (head, tail) = self.raw.split_at(n);
        self.raw = tail;
        Ok(head)
    }

    pub(in crate::gpu_engine) fn array<const N: usize>(&mut self) -> anyhow::Result<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    pub(in crate::gpu_engine) fn section(&mut self) -> anyhow::Result<&'a [u8]> {
        let len = usize::try_from(u64::from_le_bytes(self.array()?))?;
        self.take(len)
    }

    pub(in crate::gpu_engine) fn string(&mut self) -> anyhow::Result<String> {
        Ok(std::str::from_utf8(self.section()?)?.to_string())
    }
}

/// Inverse of [`encode_session_payload`]; rejects truncated, padded, or foreign bytes.
/// Tag used by `BackgroundSessionSaver` to match in-flight L2 saves with follow-up lookups.
/// Explicit `run_id`s keep their exact ID; synthetic `"__generic_turns__"` requests include a
/// 64-bit FNV-1a fingerprint of the first 64 prompt tokens so unrelated generic prompts never
/// stall waiting on a prior prompt's CPU checkpoint serialization while multi-turn continuations
/// (which share the exact leading tokens) still join Turn 1's save cleanly.
pub fn session_save_tag(run_id: &str, tokens: &[i32]) -> String {
    if run_id != "__generic_turns__" {
        return run_id.to_string();
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in &tokens[..tokens.len().min(64)] {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("__generic_turns__:{h:016x}")
}

pub fn decode_session_payload(raw: &[u8]) -> anyhow::Result<qwen4_cache::FrozenToolState> {
    let mut r = SessionPayloadReader { raw };
    if &r.array::<8>()? != SESSION_PAYLOAD_MAGIC {
        anyhow::bail!("not a session checkpoint payload");
    }
    let tool_id = r.string()?;
    let release = r.string()?;
    let next_rope_pos = i32::from_le_bytes(r.array()?);
    let kv_dtype = match r.array::<1>()?[0] {
        0 => KvCacheDType::BF16,
        1 => KvCacheDType::FP8E4M3,
        other => anyhow::bail!("unknown session KV dtype tag {other}"),
    };
    let num_full_layers = usize::try_from(u64::from_le_bytes(r.array()?))?;
    let num_linear_layers = usize::try_from(u64::from_le_bytes(r.array()?))?;
    let weights_fingerprint = u64::from_le_bytes(r.array()?);
    let token_bytes = r.section()?;
    if token_bytes.len() % 4 != 0 {
        anyhow::bail!("session prompt token section is not a whole number of i32");
    }
    let tokens: Vec<i32> = token_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let [full_k, full_v, mtp_k, mtp_v, mtp_last_hc, ssm, conv, ple_conv] = [
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
    ];
    let (qsa_valid_len, qsa_pooled_k) = if !r.raw.is_empty() {
        let valid_len = usize::try_from(u64::from_le_bytes(r.array()?))?;
        let pooled_k = r.section()?;
        if !r.raw.is_empty() {
            anyhow::bail!("session payload has {} trailing bytes", r.raw.len());
        }
        (valid_len, Some(pooled_k))
    } else {
        (0, None)
    };
    let mut state = qwen4_cache::FrozenToolState::build(qwen4_cache::FrozenToolStateInput {
        tool_id,
        release,
        prompt_tokens: &tokens,
        next_rope_pos,
        kv_dtype,
        num_full_layers,
        num_linear_layers,
        full_k,
        full_v,
        mtp_k: (!mtp_k.is_empty()).then_some(mtp_k),
        mtp_v: (!mtp_v.is_empty()).then_some(mtp_v),
        mtp_last_hc: (!mtp_last_hc.is_empty()).then_some(mtp_last_hc),
        ssm,
        conv,
        ple_conv: (!ple_conv.is_empty()).then_some(ple_conv),
    })?
    .with_weights_fingerprint(weights_fingerprint);
    if let Some(qsa) = qsa_pooled_k
        && qsa_valid_len > 0
        && !qsa.is_empty()
    {
        state = state.with_qsa_pooled_k(qsa, qsa_valid_len)?;
    }
    Ok(state)
}

/// Fast ephemeral session-payload decoder for live HostRam / CRC-verified SSD restores in
/// `lookup_session_state`: uses `FrozenToolState::build_ephemeral` to skip the double byte-by-byte
/// FNV-1a64 + CRC32C scan (~140 ms saved per Multi-Turn restore).
pub fn decode_session_payload_ephemeral(raw: &[u8]) -> anyhow::Result<qwen4_cache::FrozenToolState> {
    let mut r = SessionPayloadReader { raw };
    if &r.array::<8>()? != SESSION_PAYLOAD_MAGIC {
        anyhow::bail!("not a session checkpoint payload");
    }
    let tool_id = r.string()?;
    let release = r.string()?;
    let next_rope_pos = i32::from_le_bytes(r.array()?);
    let kv_dtype = match r.array::<1>()?[0] {
        0 => KvCacheDType::BF16,
        1 => KvCacheDType::FP8E4M3,
        other => anyhow::bail!("unknown session KV dtype tag {other}"),
    };
    let num_full_layers = usize::try_from(u64::from_le_bytes(r.array()?))?;
    let num_linear_layers = usize::try_from(u64::from_le_bytes(r.array()?))?;
    let weights_fingerprint = u64::from_le_bytes(r.array()?);
    let token_bytes = r.section()?;
    if token_bytes.len() % 4 != 0 {
        anyhow::bail!("session prompt token section is not a whole number of i32");
    }
    let tokens: Vec<i32> = token_bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let [full_k, full_v, mtp_k, mtp_v, mtp_last_hc, ssm, conv, ple_conv] = [
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
        r.section()?,
    ];
    let (qsa_valid_len, qsa_pooled_k) = if !r.raw.is_empty() {
        let valid_len = usize::try_from(u64::from_le_bytes(r.array()?))?;
        let pooled_k = r.section()?;
        if !r.raw.is_empty() {
            anyhow::bail!("session payload has {} trailing bytes", r.raw.len());
        }
        (valid_len, Some(pooled_k))
    } else {
        (0, None)
    };
    let qsa_opt = qsa_pooled_k
        .filter(|qsa| qsa_valid_len > 0 && !qsa.is_empty())
        .map(|qsa| (qsa, qsa_valid_len));
    let state = qwen4_cache::FrozenToolState::build_ephemeral(
        qwen4_cache::FrozenToolStateInput {
            tool_id,
            release,
            prompt_tokens: &tokens,
            next_rope_pos,
            kv_dtype,
            num_full_layers,
            num_linear_layers,
            full_k,
            full_v,
            mtp_k: (!mtp_k.is_empty()).then_some(mtp_k),
            mtp_v: (!mtp_v.is_empty()).then_some(mtp_v),
            mtp_last_hc: (!mtp_last_hc.is_empty()).then_some(mtp_last_hc),
            ssm,
            conv,
            ple_conv: (!ple_conv.is_empty()).then_some(ple_conv),
        },
        qsa_opt,
    )?
    .with_weights_fingerprint(weights_fingerprint);
    Ok(state)
}

/// Power-of-two `%globaltimer` stamp slots in the 128 KiB VRAM trace ring.
pub const TRACE_RING_SLOTS: usize = 2048;
/// `g_perence_trace_mask`: the kernels index the ring with `round & mask`.
pub const TRACE_RING_MASK: u32 = (TRACE_RING_SLOTS - 1) as u32;
/// Bytes of stamps the end-of-turn readback copies (2,048 x 48 B = 96 KiB).
pub const TRACE_RING_STAMP_BYTES: usize =
    TRACE_RING_SLOTS * crate::telemetry::GPU_ROUND_STAMP_BYTES;

/// Little-endian bytes written into `g_perence_trace_ring` (ring device pointer) and
/// `g_perence_trace_mask` at boot.
pub fn trace_ring_bind_payload(ring_ptr: u64) -> ([u8; 8], [u8; 4]) {
    (ring_ptr.to_le_bytes(), TRACE_RING_MASK.to_le_bytes())
}

/// Decodes the end-of-turn readback: closed GPU rounds ordered by round, and the
/// `u32[40][256]` MoE routing histogram.
pub fn decode_turn_gpu_readback(
    ring: &[u8],
    hist: &[u8],
) -> (Vec<crate::telemetry::GpuRoundStamp>, Vec<u32>) {
    (
        crate::telemetry::decode_trace_ring(ring),
        hist.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Parses `QWEN4_V13_FUSED_STOCH_VERIFY`: only `1|true|on` enables the fused V13 kernel, so the
/// default stays on the A/B-verified two-kernel reduce + verify path.
pub fn parse_fused_stoch_verify_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

/// `lmhead_topk_stoch_reduce_verify_v13_sm120` replaces reduce + verify for `B = 1..=8` when
/// opted in and present in the cubin.
pub fn use_v13_fused_stoch_verify(enabled: bool, has_kernel: bool, b: usize) -> bool {
    enabled && has_kernel && (1..=MAX_DECODE_BATCH).contains(&b)
}

/// f32 -> BF16 bit pattern, round-to-nearest-even (NaN stays a quiet NaN).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

/// BF16 bit pattern -> f32 (exact).
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Packs a ViT output (`num_merged_tokens x 2048` f32) as an L3 BF16 embedding.
pub fn vision_embedding_from_f32(
    img: &PreprocessedImage,
    embeds: &[f32],
) -> anyhow::Result<qwen4_cache::ttl_session_cache::VisionEmbedding> {
    let expected = img.num_merged_tokens * qwen4_core::HIDDEN_SIZE;
    if img.num_merged_tokens == 0 || embeds.len() != expected {
        anyhow::bail!(
            "vision embedding has {} values, expected {expected} ({} tokens x {})",
            embeds.len(),
            img.num_merged_tokens,
            qwen4_core::HIDDEN_SIZE
        );
    }
    let (t, h, w) = img.grid_thw;
    let dim = |v: usize| u32::try_from(v).map_err(|_| anyhow::anyhow!("grid dim {v} overflows u32"));
    Ok(qwen4_cache::ttl_session_cache::VisionEmbedding {
        grid_thw: [dim(t)?, dim(h)?, dim(w)?],
        num_tokens: img.num_merged_tokens,
        bf16_embeddings: embeds.iter().map(|&x| f32_to_bf16_bits(x)).collect(),
    })
}

/// Result of [`LiveQwen4Engine::prewarm_request`] (`POST /v1/prewarm`).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct PrewarmStats {
    pub tool_state_ready: bool,
    pub images_requested: usize,
    pub images_already_cached: usize,
    pub images_encoded: usize,
    pub images_stored: usize,
    pub state_ms: f64,
    pub vision_ms: f64,
    /// Exact SHA-256 hashes of every image confirmed present in L3 (already cached or newly
    /// stored), so `handle_prewarm` indexes every cached image without skipping on duplicates.
    #[serde(skip)]
    pub cached_shas: Vec<[u8; 32]>,
}

/// `true` when the snapshot was stamped by the engine's exact weights fingerprint (strict when
/// `weights_fingerprint != 0`, rejecting unfingerprinted `0` snapshots).
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn snapshot_weights_match(hdr: &qwen4_cache::StateSnapshotHeader, weights_fingerprint: u64) -> bool {
    hdr.validate_fingerprint_strict(weights_fingerprint).is_ok()
}

/// State layout checks shared by L1 tool snapshots and L2 session checkpoints: a usable depth,
/// the engine's KV dtype and weights, and the PLE conv / MTP boundary sections the active
/// features need.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn snapshot_state_is_compatible(
    hdr: &qwen4_cache::StateSnapshotHeader,
    ctx: &SnapshotCompatCtx<'_>,
) -> bool {
    let slen = hdr.prompt_token_len;
    slen > 0
        && slen < ctx.prompt_len
        && hdr.kv_dtype == ctx.kv_dtype
        && snapshot_weights_match(hdr, ctx.weights_fingerprint)
        && (!ctx.ple_active
            || (hdr.has_ple_conv && hdr.ple_conv_bytes.len == SNAPSHOT_PLE_CONV_BYTES))
        && (!ctx.mtp_active
            || (hdr.has_mtp_kv && hdr.mtp_last_hc_bytes.len == SNAPSHOT_HC_STREAM_BYTES))
}

/// L1 tool snapshots are keyed only by tool + release, so their prefix must also be text-only
/// with `(i, i, i)` positions.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn snapshot_is_compatible(
    hdr: &qwen4_cache::StateSnapshotHeader,
    ctx: &SnapshotCompatCtx<'_>,
) -> bool {
    let slen = hdr.prompt_token_len;
    snapshot_state_is_compatible(hdr, ctx)
        && (ctx.mm_slots.is_empty() || ctx.mm_slots[..slen].iter().all(|&s| s < 0))
        && (0..slen).all(|idx| {
            let p = idx as i32;
            ctx.pos_t[idx] == p && ctx.pos_h[idx] == p && ctx.pos_w[idx] == p
        })
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::gpu_engine) struct VramKvPrefixSig {
    pub(in crate::gpu_engine) key: qwen4_cache::ToolStateKey,
    pub(in crate::gpu_engine) prompt_hash_fnv1a64: u64,
    pub(in crate::gpu_engine) prompt_token_len: usize,
    pub(in crate::gpu_engine) payload_checksum_fnv1a64: u64,
}

#[cfg(any(feature = "cuda", test))]
impl VramKvPrefixSig {
    #[cfg(feature = "cuda")]
    pub(in crate::gpu_engine) fn from_header(hdr: &qwen4_cache::StateSnapshotHeader) -> Self {
        Self {
            key: qwen4_cache::ToolStateKey::new(hdr.tool_id.clone(), hdr.release.clone()),
            prompt_hash_fnv1a64: hdr.prompt_hash_fnv1a64,
            prompt_token_len: hdr.prompt_token_len,
            payload_checksum_fnv1a64: hdr.payload_checksum_fnv1a64,
        }
    }
}

/// Shared L1 prefix page key for one `.q4state` snapshot: FNV-1a over its tool id, release,
/// prompt hash, length and payload checksum, so two requests share pages only when they restore
/// byte-identical prefix KV.
pub fn l1_prefix_key(hdr: &qwen4_cache::StateSnapshotHeader) -> u64 {
    let mut bytes = Vec::with_capacity(hdr.tool_id.len() + hdr.release.len() + 26);
    bytes.extend_from_slice(hdr.tool_id.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(hdr.release.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&hdr.prompt_hash_fnv1a64.to_le_bytes());
    bytes.extend_from_slice(&(hdr.prompt_token_len as u64).to_le_bytes());
    bytes.extend_from_slice(&hdr.payload_checksum_fnv1a64.to_le_bytes());
    qwen4_cache::state_snapshot::fnv1a64_bytes(&bytes)
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum ToolRestoreMode {
    /// Upload KV caches + SSM + conv + PLE conv from host snapshot into VRAM.
    FullUpload,
    /// Immutable KV prefix `[0..L)` is already resident in VRAM; restore only mutated recurrent
    /// state (33.1 MiB SSM + GDN conv + PLE conv) via async GDDR7 DtoD copy (~20 us).
    RecurrentOnlyDtod,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn plan_tool_restore(
    active_kv_sig: Option<&VramKvPrefixSig>,
    incoming_sig: &VramKvPrefixSig,
    has_recurrent_backup: bool,
) -> ToolRestoreMode {
    if has_recurrent_backup && active_kv_sig == Some(incoming_sig) {
        ToolRestoreMode::RecurrentOnlyDtod
    } else {
        ToolRestoreMode::FullUpload
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum VisionSlotSource {
    CacheHit(usize),
    EncodedMiss(usize),
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) struct VisionBatchPlan {
    pub(in crate::gpu_engine) unique_miss_indices: Vec<usize>,
    pub(in crate::gpu_engine) slot_sources: Vec<VisionSlotSource>,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn plan_vision_batch<K, F>(keys: &[K], mut is_cached: F) -> VisionBatchPlan
where
    K: Clone + PartialEq,
    F: FnMut(K) -> bool,
{
    let mut hit_idx = 0usize;
    let mut unique_miss_indices = Vec::new();
    let mut miss_keys: Vec<&K> = Vec::new();
    let mut slot_sources = Vec::with_capacity(keys.len());

    for (img_idx, key) in keys.iter().enumerate() {
        if is_cached(key.clone()) {
            slot_sources.push(VisionSlotSource::CacheHit(hit_idx));
            hit_idx += 1;
        } else if let Some(miss_pos) = miss_keys.iter().position(|&k| k == key) {
            slot_sources.push(VisionSlotSource::EncodedMiss(miss_pos));
        } else {
            let miss_pos = unique_miss_indices.len();
            unique_miss_indices.push(img_idx);
            miss_keys.push(key);
            slot_sources.push(VisionSlotSource::EncodedMiss(miss_pos));
        }
    }

    VisionBatchPlan {
        unique_miss_indices,
        slot_sources,
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Default)]
pub(in crate::gpu_engine) struct VramToolBankLru {
    pub(in crate::gpu_engine) budget_bytes: usize,
    pub(in crate::gpu_engine) used_bytes: usize,
    /// Ordered oldest (LRU) at index 0 to newest (MRU) at the back.
    pub(in crate::gpu_engine) order: Vec<(qwen4_cache::ToolStateKey, usize)>,
}

#[cfg(any(feature = "cuda", test))]
impl VramToolBankLru {
    pub(in crate::gpu_engine) fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            order: Vec::new(),
        }
    }

    pub(in crate::gpu_engine) fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    #[cfg(test)]
    pub(in crate::gpu_engine) fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[cfg(test)]
    pub(in crate::gpu_engine) fn contains(&self, key: &qwen4_cache::ToolStateKey) -> bool {
        self.order.iter().any(|(k, _)| k == key)
    }

    /// Marks `key` as most-recently-used. Returns `true` if `key` was present.
    pub(in crate::gpu_engine) fn touch(&mut self, key: &qwen4_cache::ToolStateKey) -> bool {
        if let Some(pos) = self.order.iter().position(|(k, _)| k == key) {
            let entry = self.order.remove(pos);
            self.order.push(entry);
            true
        } else {
            false
        }
    }

    /// Removes `key` from the LRU table and releases its accounted bytes.
    pub(in crate::gpu_engine) fn remove(&mut self, key: &qwen4_cache::ToolStateKey) -> bool {
        if let Some(pos) = self.order.iter().position(|(k, _)| k == key) {
            let (_, old_bytes) = self.order.remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            true
        } else {
            false
        }
    }

    /// Inserts or updates `key` with `bytes`, evicting oldest entries until `used_bytes <= budget_bytes`.
    /// Returns the list of evicted keys (empty if everything fit).
    pub(in crate::gpu_engine) fn insert(
        &mut self,
        key: qwen4_cache::ToolStateKey,
        bytes: usize,
    ) -> Vec<qwen4_cache::ToolStateKey> {
        if let Some(pos) = self.order.iter().position(|(k, _)| k == &key) {
            let (_, old_bytes) = self.order.remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
        }
        let mut evicted = Vec::new();
        while self.used_bytes.saturating_add(bytes) > self.budget_bytes && !self.order.is_empty() {
            let (old_key, old_bytes) = self.order.remove(0);
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            evicted.push(old_key);
        }
        if bytes <= self.budget_bytes {
            self.order.push((key, bytes));
            self.used_bytes = self.used_bytes.saturating_add(bytes);
        }
        evicted
    }
}

/// Unified 68-byte packed decode control block (`[tok0..tok7, pos0..pos7, seq_pos]`) copied in a
/// single pinned `cuMemcpyHtoDAsync` call before replaying any `B = 1..=8` CUDA Graph.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_BYTES: usize = 68;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_TOKS_BYTE_OFF: usize = 0;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_POS_BYTE_OFF: usize = 32;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_SEQ_POS_BYTE_OFF: usize = 64;

/// Packs `[cur_tok_0..7, rope_pos_0..7, seq_pos]` into the 68-byte little-endian control block
/// consumed directly by `embed_tokens_to_hc4` and all `_devpos` FP8 attention kernels.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn pack_decode_ctrl(
    tokens: &[i32],
    rope_positions: &[i32],
    seq_pos: i32,
) -> [u8; DECODE_CTRL_BYTES] {
    let mut words = [0i32; 17];
    for (slot, &tok) in words[0..8].iter_mut().zip(tokens.iter()) {
        *slot = tok;
    }
    for (slot, &pos) in words[8..16].iter_mut().zip(rope_positions.iter()) {
        *slot = pos;
    }
    words[16] = seq_pos;
    let mut out = [0u8; DECODE_CTRL_BYTES];
    for (i, w) in words.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Bit-exact zero-rollback reconstruction of Layer-1 PLE rolling 9-tap `conv_state` (`[C, 9]` F32)
/// after an MTP verification batch of size `verify_b` (`2..=8`) accepts `adv` (`1..verify_b`) tokens.
///
/// CPU reference verified against V8 GPU `splice_ple_conv_state_after_reject_gpu`.
#[cfg(test)]
pub(in crate::gpu_engine) fn splice_ple_conv_state_after_reject(
    pre: &[f32],
    post: &[f32],
    verify_b: usize,
    adv: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(pre.len(), post.len());
    debug_assert_eq!(pre.len(), out.len());
    debug_assert!(pre.len().is_multiple_of(9));
    debug_assert!((2..=MAX_DECODE_BATCH).contains(&verify_b));
    debug_assert!((1..verify_b).contains(&adv));

    let keep_pre = 9 - adv;
    let post_g0_off = 9 - verify_b;
    for ch in 0..(pre.len() / 9) {
        let base = ch * 9;
        out[base..base + keep_pre].copy_from_slice(&pre[base + adv..base + 9]);
        out[base + keep_pre..base + 9]
            .copy_from_slice(&post[base + post_g0_off..base + post_g0_off + adv]);
    }
}

/// All 11 canonical `cuBLASLt` NVFP4 prefill `M` buckets warmed during idle prewarm and matched
/// at runtime by [`cublaslt_nvfp4_bucket_m`].
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const CUBLASLT_NVFP4_CANONICAL_BUCKETS: [i32; 11] =
    [16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024];

/// Rounds prefill token count `b` up to canonical `cuBLASLt` NVFP4 buckets
/// `{16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024}` (or next multiple of 16 above 1024)
/// so heuristic + descriptor cache hit rate is ~100% and `M_padded` is always a multiple of 16.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn cublaslt_nvfp4_bucket_m(b: i32) -> i32 {
    let b = b.max(1);
    for &bucket in &CUBLASLT_NVFP4_CANONICAL_BUCKETS {
        if b <= bucket {
            return bucket;
        }
    }
    ((b + 15) / 16) * 16
}

/// Returns `true` when an NVFP4 dense projection may safely dispatch through fixed-scale W4A4
/// `CublasLtNvfp4` (`SAFE_ACT_TENSOR_SCALE = 0.0625`, clipping `|x| <= 168.0`).
///
/// `moe.shared_down_proj` MUST pass `allow_cublaslt_nvfp4 = false` so Qwen4's SwiGLU activation
/// spikes (`> 65,504`) stay in BF16x2 with full FP32 exponent range instead of being truncated 400x!
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_cublaslt_nvfp4_for_dense(
    b: i32,
    n: i32,
    k: i32,
    allow_cublaslt_nvfp4: bool,
    has_swizzled_scales: bool,
    has_cublaslt: bool,
    min_b: i32,
) -> bool {
    allow_cublaslt_nvfp4
        && has_swizzled_scales
        && has_cublaslt
        && b >= min_b
        && k > 0
        && n > 0
        && k % 32 == 0
        && n % 16 == 0
        && k <= 8192
}

/// V8-P0 2D launch grid `(4, B, 1)` for `fused_hc_inject_rmsnorm_fp16_{bf16,fp8}_sm120`, giving
/// `B x` more active SMs and only 2 `__syncthreads()` per `(stream, token)` block.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn hc_inject_rmsnorm_grid(b: i32) -> (u32, u32, u32) {
    (4, b.max(1) as u32, 1)
}

/// V8-P2 exact-`B` kernel selector for `fused_gdn_in_proj_4way_conv_b{1,2,4,8}_sm120` and
/// `fused_qkv_proj_3way_b{1,2,4,8}_sm120`.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum FusedProjBatchVariant {
    B1,
    B2,
    B4,
    B8,
    Generic,
}

#[cfg(any(feature = "cuda", test))]
impl VisionCachePolicy {
    /// The claim a device entry this request caches or reuses carries; `None` when the request
    /// may not leave image state behind.
    pub(crate) fn device_claim(&self, now: std::time::Instant) -> Option<VisionRunClaim> {
        self.write_ttl_secs.map(|ttl| VisionRunClaim {
            run_id: self.run_id.clone(),
            expires_at: now + std::time::Duration::from_secs(ttl),
        })
    }

    /// Same as [`Self::device_claim`], returning `None` if this policy's run was deleted after
    /// admission so any device entry written during the turn is dropped when the turn ends.
    pub(crate) fn fenced_device_claim(
        &self,
        fence: &qwen4_cache::RunDeletionFence,
        now: std::time::Instant,
    ) -> Option<VisionRunClaim> {
        self.admitted_by(fence).then(|| self.device_claim(now)).flatten()
    }
}

/// Pre-allocated GPU vision slab allocator (4 KiB aligned blocks with coalescing free-list) so
/// multimodal requests allocate and release device vision embeddings with zero live `cuMemAlloc`
/// or `cuMemFree` stalls on the GPU worker thread.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VisionSlabSlice {
    pub offset: usize,
    pub len: usize,
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug)]
pub(crate) struct VisionSlabAllocator {
    pub(in crate::gpu_engine) align: usize,
    /// Sorted, non-overlapping free ranges `(offset, len)`.
    pub(in crate::gpu_engine) free: Vec<(usize, usize)>,
    pub(in crate::gpu_engine) allocated_bytes: usize,
}

#[cfg(any(feature = "cuda", test))]
impl VisionSlabAllocator {
    pub(crate) fn new(capacity: usize) -> Self {
        let align = 4096usize;
        let cap = (capacity / align) * align;
        Self {
            align,
            free: if cap > 0 { vec![(0, cap)] } else { Vec::new() },
            allocated_bytes: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    pub(crate) fn alloc(&mut self, bytes: usize) -> Option<VisionSlabSlice> {
        let need = bytes.max(1).div_ceil(self.align) * self.align;
        let idx = self.free.iter().position(|&(_, len)| len >= need)?;
        let (off, len) = self.free[idx];
        if len == need {
            self.free.remove(idx);
        } else {
            self.free[idx] = (off + need, len - need);
        }
        self.allocated_bytes += need;
        Some(VisionSlabSlice {
            offset: off,
            len: need,
        })
    }

    pub(crate) fn free(&mut self, slice: VisionSlabSlice) {
        if slice.len == 0 {
            return;
        }
        self.allocated_bytes = self.allocated_bytes.saturating_sub(slice.len);
        let pos = self
            .free
            .binary_search_by_key(&slice.offset, |&(off, _)| off)
            .unwrap_or_else(|i| i);
        self.free.insert(pos, (slice.offset, slice.len));
        // Coalesce with next range.
        if pos + 1 < self.free.len() {
            let (o0, l0) = self.free[pos];
            let (o1, l1) = self.free[pos + 1];
            if o0 + l0 == o1 {
                self.free[pos] = (o0, l0 + l1);
                self.free.remove(pos + 1);
            }
        }
        // Coalesce with previous range.
        if pos > 0 {
            let (o0, l0) = self.free[pos - 1];
            let (o1, l1) = self.free[pos];
            if o0 + l0 == o1 {
                self.free[pos - 1] = (o0, l0 + l1);
                self.free.remove(pos);
            }
        }
    }
}

/// Refcounted handle to a slice inside a pre-allocated [`VisionSlabAllocator`], returning its
/// bytes to the slab free-list in `Drop` with zero CUDA driver calls.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug)]
pub(crate) struct VisionSlabAllocation {
    pub(in crate::gpu_engine) allocator: std::sync::Arc<std::sync::Mutex<VisionSlabAllocator>>,
    pub(in crate::gpu_engine) base_ptr: u64,
    pub(in crate::gpu_engine) slice: VisionSlabSlice,
    pub(in crate::gpu_engine) logical_bytes: usize,
}

#[cfg(any(feature = "cuda", test))]
impl VisionSlabAllocation {
    pub(crate) fn allocate(
        allocator: &std::sync::Arc<std::sync::Mutex<VisionSlabAllocator>>,
        base_ptr: u64,
        bytes: usize,
    ) -> Option<Self> {
        let slice = allocator.lock().ok()?.alloc(bytes)?;
        Some(Self {
            allocator: std::sync::Arc::clone(allocator),
            base_ptr,
            slice,
            logical_bytes: bytes,
        })
    }

    pub(crate) fn device_ptr(&self) -> u64 {
        self.base_ptr + self.slice.offset as u64
    }

    pub(crate) fn bytes(&self) -> usize {
        self.logical_bytes
    }
}

#[cfg(any(feature = "cuda", test))]
impl Drop for VisionSlabAllocation {
    fn drop(&mut self) {
        if let Ok(mut alloc) = self.allocator.lock() {
            alloc.free(self.slice);
        }
    }
}

/// GPU vision buffer backing: either a zero-free-cost slice inside the pre-allocated vision slab
/// or a standalone fallback `DeviceBuffer` for single images larger than the slab.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub(crate) enum VisionDevBuf {
    Slab(std::sync::Arc<VisionSlabAllocation>),
    Owned(std::sync::Arc<qwen4_kernels::DeviceBuffer>),
}

#[cfg(feature = "cuda")]
impl VisionDevBuf {
    pub(crate) fn device_ptr(&self) -> u64 {
        match self {
            Self::Slab(s) => s.device_ptr(),
            Self::Owned(b) => b.device_ptr(),
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Slab(s) => s.bytes(),
            Self::Owned(b) => b.bytes(),
        }
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug)]
pub(in crate::gpu_engine) struct DeviceVisionEntry<B> {
    pub(in crate::gpu_engine) key: VramVisionKey,
    pub(in crate::gpu_engine) grid_thw: (usize, usize, usize),
    pub(in crate::gpu_engine) buf: B,
    pub(in crate::gpu_engine) bytes: usize,
    /// No claim: encoded or uploaded by the current turn of a request that may not cache it,
    /// so [`DeviceVisionCache::drop_unclaimed`] removes it when that turn ends.
    pub(in crate::gpu_engine) claims: Vec<VisionRunClaim>,
}

#[cfg(any(feature = "cuda", test))]
impl<B> DeviceVisionEntry<B> {
    pub(in crate::gpu_engine) fn is_live(&self, now: std::time::Instant) -> bool {
        self.claims.is_empty() || self.claims.iter().any(|c| c.expires_at > now)
    }
}

#[cfg(any(feature = "cuda", test))]
/// LRU cache of image embeddings already on the device (`B` is the device buffer), keyed by
/// tenant scope + raw-image SHA-256 + patch grid. Each entry carries the claims of the runs that
/// cached or reused it, so run deletion and expiry release it like the host store does, while
/// an entry written by a request that may not cache lives only until its turn ends.
#[derive(Debug)]
pub(crate) struct DeviceVisionCache<B> {
    pub(in crate::gpu_engine) entries: std::collections::VecDeque<DeviceVisionEntry<B>>,
    pub(in crate::gpu_engine) bytes: usize,
    pub(in crate::gpu_engine) max_entries: usize,
    pub(in crate::gpu_engine) max_bytes: usize,
}

#[cfg(any(feature = "cuda", test))]
impl<B: Clone> DeviceVisionCache<B> {
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: std::collections::VecDeque::with_capacity(max_entries),
            bytes: 0,
            max_entries,
            max_bytes,
        }
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(in crate::gpu_engine) fn position(&self, key: &VramVisionKey, grid_thw: (usize, usize, usize), now: std::time::Instant) -> Option<usize> {
        self.entries
            .iter()
            .position(|e| e.key == *key && e.grid_thw == grid_thw && e.is_live(now))
    }

    /// Whether a live entry for `key` and `grid_thw` is cached.
    pub(crate) fn contains(&self, key: &VramVisionKey, grid_thw: (usize, usize, usize), now: std::time::Instant) -> bool {
        self.position(key, grid_thw, now).is_some()
    }

    /// Whether a live entry for `key` is cached under any grid.
    pub(crate) fn contains_key(&self, key: &VramVisionKey, now: std::time::Instant) -> bool {
        self.entries.iter().any(|e| e.key == *key && e.is_live(now))
    }

    /// The buffer of a live entry, without touching its LRU position.
    pub(crate) fn peek(&self, key: &VramVisionKey, grid_thw: (usize, usize, usize), now: std::time::Instant) -> Option<B> {
        self.position(key, grid_thw, now).map(|i| self.entries[i].buf.clone())
    }

    /// The buffer of a live entry and its embedding bytes, made most recently used.
    pub(crate) fn get(
        &mut self,
        key: &VramVisionKey,
        grid_thw: (usize, usize, usize),
        now: std::time::Instant,
    ) -> Option<(B, usize)> {
        let entry = self.entries.remove(self.position(key, grid_thw, now)?)?;
        let hit = (entry.buf.clone(), entry.bytes);
        self.entries.push_back(entry);
        Some(hit)
    }

    /// Caches `buf`, deduplicating existing `(key, grid_thw)` entries, evicting expired entries
    /// BEFORE live LRU entries, and never double-counting `self.bytes`. An entry larger than the
    /// whole budget is not cached.
    pub(crate) fn insert(
        &mut self,
        key: VramVisionKey,
        grid_thw: (usize, usize, usize),
        buf: B,
        bytes: usize,
        claim: Option<VisionRunClaim>,
    ) {
        if bytes > self.max_bytes {
            return;
        }
        let now = std::time::Instant::now();
        // Deduplicate any existing entry for `(key, grid_thw)` so we never double-count `self.bytes`
        // or leave stale duplicate entries behind.
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.grid_thw == grid_thw)
            && let Some(old) = self.entries.remove(pos)
        {
            self.bytes = self.bytes.saturating_sub(old.bytes);
            let mut merged_claims: Vec<VisionRunClaim> = old
                .claims
                .into_iter()
                .filter(|c| c.expires_at > now)
                .collect();
            if let Some(c) = claim {
                match merged_claims.iter_mut().find(|h| h.run_id == c.run_id) {
                    Some(held) => held.expires_at = held.expires_at.max(c.expires_at),
                    None => merged_claims.push(c),
                }
            }
            self.evict_for_space(bytes, now);
            self.bytes += bytes;
            self.entries.push_back(DeviceVisionEntry {
                key,
                grid_thw,
                buf,
                bytes,
                claims: merged_claims,
            });
            return;
        }
        self.evict_for_space(bytes, now);
        self.bytes += bytes;
        self.entries.push_back(DeviceVisionEntry {
            key,
            grid_thw,
            buf,
            bytes,
            claims: claim.into_iter().collect(),
        });
    }

    pub(in crate::gpu_engine) fn evict_for_space(&mut self, incoming_bytes: usize, now: std::time::Instant) {
        // First purge expired entries before evicting any live LRU entry.
        if self.entries.len() >= self.max_entries || self.bytes + incoming_bytes > self.max_bytes {
            let mut i = 0;
            while i < self.entries.len() {
                if !self.entries[i].is_live(now) {
                    if let Some(evicted) = self.entries.remove(i) {
                        self.bytes = self.bytes.saturating_sub(evicted.bytes);
                    }
                } else {
                    i += 1;
                }
            }
        }
        while self.entries.len() >= self.max_entries || self.bytes + incoming_bytes > self.max_bytes
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(evicted.bytes);
        }
    }

    /// Adds `claim` to the cached entry, extending the same run's earlier claim lifetime.
    pub(crate) fn claim(&mut self, key: &VramVisionKey, grid_thw: (usize, usize, usize), claim: VisionRunClaim) {
        let Some(entry) = self.entries.iter_mut().find(|e| e.key == *key && e.grid_thw == grid_thw) else {
            return;
        };
        match entry.claims.iter_mut().find(|c| c.run_id == claim.run_id) {
            Some(held) => held.expires_at = held.expires_at.max(claim.expires_at),
            None => entry.claims.push(claim),
        }
    }

    /// Removes every entry the current turn could use but may not leave behind.
    pub(crate) fn drop_unclaimed(&mut self) {
        self.retain_claimed(|_, _| true);
    }

    /// Drops the claims `run_id` of `tenant_id` holds; returns how many entries that freed.
    pub(crate) fn release_run(&mut self, tenant_id: &str, run_id: &str) -> usize {
        self.retain_claimed(|key, c| {
            !(key.0.as_deref() == Some(tenant_id) && c.run_id.as_deref() == Some(run_id))
        })
    }

    /// Drops lapsed claims; returns how many entries that freed.
    pub(crate) fn expire(&mut self, now: std::time::Instant) -> usize {
        self.retain_claimed(|_, c| c.expires_at > now)
    }

    /// Keeps the claims `keep` accepts and removes every entry left without one.
    pub(in crate::gpu_engine) fn retain_claimed(&mut self, mut keep: impl FnMut(&VramVisionKey, &VisionRunClaim) -> bool) -> usize {
        let before = self.entries.len();
        let mut freed = 0usize;
        self.entries.retain_mut(|e| {
            e.claims.retain(|c| keep(&e.key, c));
            let live = !e.claims.is_empty();
            if !live {
                freed += e.bytes;
            }
            live
        });
        self.bytes -= freed;
        before - self.entries.len()
    }
}

#[cfg(any(feature = "cuda", test))]
/// Indices of images whose embedding is in VRAM under this request's scoped key but missing
/// from the request's L3 scope, each SHA-256 once. Covers both fresh ViT output and VRAM hits,
/// so a later `perence-sha256:` reference always resolves. Empty when nothing may be retained.
pub(crate) fn plan_vision_l3_write_through<V, L>(
    retain: bool,
    shas: &[[u8; 32]],
    keys: &[VramVisionKey],
    mut in_vram: V,
    mut in_l3: L,
) -> Vec<usize>
where
    V: FnMut(&VramVisionKey) -> bool,
    L: FnMut(&[u8; 32]) -> bool,
{
    if !retain {
        return Vec::new();
    }
    let mut out: Vec<usize> = Vec::new();
    for (i, (sha, key)) in shas.iter().zip(keys).enumerate() {
        if out.iter().any(|&j| shas[j] == *sha) || !in_vram(key) || in_l3(sha) {
            continue;
        }
        out.push(i);
    }
    out
}

#[cfg(any(feature = "cuda", test))]
/// What `POST /v1/prewarm` `bake_l1` does with a rendered tool-prompt prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum L1BakePlan {
    Bake(qwen4_cache::ToolStateKey),
    Skip(&'static str),
}

#[cfg(any(feature = "cuda", test))]
/// A bake needs a PERENCE tool contract (the `(tool, release)` key), retention allowed (a ZDR
/// prefix must not outlive its request), a [`qwen4_cache::ToolStateBank`] to register into, and
/// a prompt that fits the context.
pub(crate) fn plan_l1_bake(
    contract: Option<&crate::tool_routing::RequestContract>,
    has_bank: bool,
    prompt_len: usize,
    max_seq_len: usize,
) -> L1BakePlan {
    let Some(c) = contract else {
        return L1BakePlan::Skip("no PERENCE tool contract");
    };
    if c.zdr {
        return L1BakePlan::Skip("zero data retention");
    }
    if !has_bank {
        return L1BakePlan::Skip("no tool state bank (state_dir unset)");
    }
    if prompt_len == 0 {
        return L1BakePlan::Skip("empty prompt");
    }
    if prompt_len >= max_seq_len {
        return L1BakePlan::Skip("prompt reaches max_seq_len");
    }
    L1BakePlan::Bake(qwen4_cache::ToolStateKey::new(c.tool.as_tool_id(), c.release.clone()))
}

#[cfg(any(feature = "cuda", test))]
/// The parts of a banked [`qwen4_cache::FrozenToolState`] that decide an exact L1 hit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct L1StateFacts {
    pub prompt_token_len: usize,
    pub matches_prefix: bool,
    pub kv_dtype: KvCacheDType,
    pub weights_fingerprint: u64,
}

#[cfg(any(feature = "cuda", test))]
/// `true` when the banked state covers exactly `prompt_tokens` for these weights and KV dtype,
/// so baking again would only rebuild the same state.
pub(crate) fn is_exact_l1_hit(
    facts: &L1StateFacts,
    prompt_tokens: &[i32],
    kv_dtype: KvCacheDType,
    weights_fingerprint: u64,
) -> bool {
    facts.prompt_token_len == prompt_tokens.len()
        && facts.matches_prefix
        && facts.kv_dtype == kv_dtype
        && facts.weights_fingerprint == weights_fingerprint
}

#[cfg(any(feature = "cuda", test))]
/// Live slot-pool telemetry, else the snapshot taken when `run_concurrent_batch` borrowed the
/// pool (so turn traces report real page counts instead of zeros during a batch).
pub(crate) fn concurrent_pool_view(
    live: Option<qwen4_cache::paged_slot_pool::PoolTelemetry>,
    snapshot: Option<qwen4_cache::paged_slot_pool::PoolTelemetry>,
) -> Option<qwen4_cache::paged_slot_pool::PoolTelemetry> {
    live.or(snapshot)
}

#[cfg(any(feature = "cuda", test))]
/// Fills the KV page / slot fields of a turn's [`crate::telemetry::CacheSnap`].
pub(crate) fn cache_snap_with_pool(
    mut snap: crate::telemetry::CacheSnap,
    pool: Option<qwen4_cache::paged_slot_pool::PoolTelemetry>,
) -> crate::telemetry::CacheSnap {
    if let Some(p) = pool {
        snap.kv_pages_used = p.kv_pages_used;
        snap.kv_pages_total = p.kv_pages_total;
        snap.active_slots = p.active_slots;
    }
    snap
}

/// V14 kernel entry names in `qwen4_sm120.cu` and their exact parameter counts.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_GDN_VERIFY_NORM_GATE_ARGS: usize = 16;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_MOE_DOWN_SHARED_GATED_REDUCE: &str = "moe_nvfp4_down_shared_gated_reduce_v14_sm120";
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_MOE_DOWN_SHARED_GATED_REDUCE_ARGS: usize = 13;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_PLE_MULTI_SLOT: &str = "fused_ple_engram_layer1_multi_slot_v14_sm120";
/// `[32]` `u32` per-head arrival counters of the V14 GDN kernel (zeroed once; self-resetting).
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_GDN_HEAD_DONE_BYTES: usize = 32 * 4;

/// `(grid, block)` of `fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120`: 32 heads x 16 column tiles.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn v14_gdn_verify_norm_gate_launch() -> ((u32, u32, u32), (u32, u32, u32)) {
    ((32, 16, 1), (128, 1, 1))
}

/// `(grid, block)` of `moe_nvfp4_down_shared_reduce_v14_sm120`: 256 row groups x `B` tokens.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn v14_moe_down_shared_reduce_launch(b: i32) -> ((u32, u32, u32), (u32, u32, u32)) {
    ((256, b as u32, 1), (256, 1, 1))
}

/// `(grid, block)` of `fused_ple_engram_layer1_multi_slot_v14_sm120`: 4 HC streams x `C` slots.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn v14_ple_multi_slot_launch(c: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    ((4, c as u32, 1), (256, 1, 1))
}

/// V14.1 gated MoE down: routed down-reduce + shared down + `sigmoid(shared_gate_w . x)` in one
/// launch. It takes priority over `fused_top8_and_shared_down_*`, so the prelude runs only the
/// router and neither the shared down GEMV nor the shared gate GEMV launches.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn select_v14_moe_down_shared_gated(
    enabled: bool,
    use_sm120: bool,
    b: i32,
    has_kernel: bool,
    staged_path_selected: bool,
    shared_shapes_ok: bool,
    gate_shape_ok: bool,
) -> bool {
    enabled
        && use_sm120
        && has_kernel
        && (1..=16).contains(&b)
        && staged_path_selected
        && shared_shapes_ok
        && gate_shape_ok
}

#[cfg(any(feature = "cuda", test))]
/// One verify round derived from [`crate::tool_routing::plan_v14_chained_drafts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct V14Round {
    /// Grammar + suffix tokens, verified as point-mass drafts.
    pub deterministic: Vec<i32>,
    /// `true` when no MTP draft graph runs this round (only the MTP KV sync).
    pub skip_mtp: bool,
    /// MTP draft steps to run (`0` when `skip_mtp`).
    pub mtp_steps: usize,
    /// Most drafts this round verifies (`target_batch_b - 1`, within the adaptive cap).
    pub max_drafts: usize,
}

/// Resolves the scheduler restore-vs-recompute cutoff (`QWEN4_MIN_RESTORE_TOKENS` when set;
/// `256` on unified-memory GB10; `MIN_SESSION_CHECKPOINT_TOKENS` on discrete GPUs).
pub fn resolve_min_restore_tokens(unified_memory: bool, env_override: Option<usize>) -> usize {
    env_override.unwrap_or(if unified_memory {
        DEFAULT_GB10_MIN_RESTORE_TOKENS
    } else {
        MIN_SESSION_CHECKPOINT_TOKENS
    })
}

/// `true` when restoring a cached L2 session checkpoint of `reusable_tokens` beats recomputing
/// the prompt fresh under the scheduler's `min_restore_tokens` policy.
pub fn should_restore_session_prefix(reusable_tokens: usize, min_restore_tokens: usize) -> bool {
    reusable_tokens >= min_restore_tokens
}

/// Single-stream L1 hot GPU state retained across consecutive text-only multi-turn requests so
/// Turn 2/3/4 reuse the full prompt + generated assistant reply directly in GPU VRAM (`0.00 ms`
/// restore copy, zero re-prefill of the prior assistant turn).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSinglePrefix {
    pub tokens: Vec<i32>,
    pub next_rope_pos: i32,
    pub tenant_scope: Option<String>,
    pub run_id: Option<String>,
    pub weights_fingerprint: u64,
    pub expires_at: Option<std::time::Instant>,
}

/// Returns `true` when a WebSocket prefix checkpoint is still allowed to write under `fence`:
/// unscoped/shared prefixes (`run_id.is_none()`) are always admitted, whereas run-scoped prefixes
/// must match a live, non-deleted admission generation.
pub fn ws_checkpoint_run_admitted(
    fence: &qwen4_cache::RunDeletionFence,
    tenant_id: Option<&str>,
    run_id: Option<&str>,
    run_generation: qwen4_cache::RunGeneration,
) -> bool {
    match run_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(rid) => fence.admits(tenant_id.unwrap_or("__generic__"), rid, run_generation),
        None => true,
    }
}

/// Parameters for [`LiveQwen4Engine::capture_ws_prefix_checkpoint`].
#[cfg(feature = "cuda")]
pub(in crate::gpu_engine) struct WsPrefixCheckpointSpec<'a> {
    pub tenant_id: Option<&'a str>,
    pub run_id: Option<&'a str>,
    pub run_generation: qwen4_cache::RunGeneration,
    pub session_id: Option<&'a str>,
    pub tokens: &'a [i32],
    pub ttl_secs: u64,
    pub save_static: bool,
    pub save_radix: bool,
    pub save_draft_resident: bool,
}

/// Resolves the tenant isolation scope for [`LiveSinglePrefix`] so cross-tenant reuse is
/// impossible even for anonymous or generic sessions.
pub fn live_single_prefix_tenant_scope(ext: &GenerateRequestExt) -> Option<String> {
    ext.contract
        .as_ref()
        .and_then(|c| c.tenant_id.clone())
        .or_else(|| ext.generic_prefix_cache_tenant.clone())
}

/// `true` when this single-stream request may read hot single-stream GPU VRAM state
/// (text-only, release scrubbing disabled, and prefix cache reads permitted by request policy).
pub fn can_read_live_single_prefix(
    ext: &GenerateRequestExt,
    has_images: bool,
    scrub_vram_on_release: bool,
) -> bool {
    !has_images && !scrub_vram_on_release && auto_prefix_read_allowed(ext)
}

/// Returns the retention TTL when this single-stream request is permitted to retain hot
/// single-stream GPU VRAM state after completion. Enforces non-ZDR, non-blind-key, positive
/// cache TTL, cache writes enabled, and `!final_turn` consistently with
/// [`auto_prefix_pin_allowed`] and [`resolve_static_prefix_policy`].
pub fn live_single_prefix_write_ttl(
    ext: &GenerateRequestExt,
    has_images: bool,
    scrub_vram_on_release: bool,
) -> Option<std::time::Duration> {
    if has_images || scrub_vram_on_release || !auto_prefix_pin_allowed(ext) {
        return None;
    }
    let (_, ttl_secs, save_allowed) = resolve_static_prefix_policy(ext)?;
    (save_allowed && ttl_secs > 0).then(|| std::time::Duration::from_secs(ttl_secs))
}

/// Returns `Some(depth)` when the live GPU single-stream state is an unexpired, strict, exact,
/// tenant-matched prefix of `prompt` that is at least as deep as `best_snapshot_depth`.
pub fn match_live_single_prefix(
    live: Option<&LiveSinglePrefix>,
    prompt: &[i32],
    tenant_scope: Option<&str>,
    weights_fingerprint: u64,
    cur_pos: i32,
    best_snapshot_depth: usize,
    now: std::time::Instant,
) -> Option<usize> {
    let live = live?;
    if live.expires_at.is_some_and(|exp| now >= exp) {
        return None;
    }
    let depth = live.tokens.len();
    if depth == 0
        || cur_pos < 0
        || cur_pos as usize != depth
        || live.weights_fingerprint != weights_fingerprint
        || live.tenant_scope.as_deref() != tenant_scope
        || depth >= prompt.len()
        || depth < best_snapshot_depth
    {
        return None;
    }
    prompt.starts_with(&live.tokens).then_some(depth)
}

/// Exact number of rows `adv` in `verify_tokens[..verify_b]` to commit on an early speculative
/// decode exit so GPU KV + GDN SSM + PLE conv + DFlash2 ring stay bit-exact with `full_history`.
/// When `stopped_on_eos_draft` is true, `accepted` includes the EOS draft at index `accepted - 1`,
/// so committing `adv = accepted` keeps `[cur_tok, d_0..d_{accepted-2}]` (every emitted token,
/// excluding EOS). Otherwise `adv = accepted + 1` commits `[cur_tok, d_0..d_{accepted-1}]`.
pub fn spec_early_stop_commit_adv(
    accepted: usize,
    stopped_on_eos_draft: bool,
    verify_b: usize,
) -> Option<usize> {
    let adv = if stopped_on_eos_draft {
        accepted
    } else {
        accepted.saturating_add(1)
    };
    (adv >= 1 && adv <= verify_b).then_some(adv)
}

/// Slots of the in-RAM FP8 Engram row cache (`131_072 * 2048 B = 256 MiB`).
pub const HOT_ENGRAM_CACHE_SLOTS: usize = 1 << 17;

/// The `(prev2, prev1, tok_t)` key an Engram FP8 row is a pure function of: the last 3 tokens,
/// left-padded with `PLE_DEFAULT_EOS_TOKEN_ID`, with `prev2` masked to EOS when either earlier
/// token is EOS. Mirrors `ssd_engram_runtime::normalized_ngram_key` exactly.
pub fn normalized_ngram_key_v18(history: &[i32]) -> [i32; 3] {
    let eos = qwen4_weights::ssd_engram_runtime::PLE_DEFAULT_EOS_TOKEN_ID;
    let len = history.len();
    let tok_t = if len >= 1 { history[len - 1] } else { eos };
    let prev1 = if len >= 2 { history[len - 2] } else { eos };
    let raw_prev2 = if len >= 3 { history[len - 3] } else { eos };
    let prev2 = if prev1 == eos || raw_prev2 == eos { eos } else { raw_prev2 };
    [prev2, prev1, tok_t]
}

/// Unless `QWEN4_ENGRAM_RAM_CACHE` forces it, the RAM cache exists wherever warm rows are
/// expensive (a FUSE / NFS mount, where every lookup pays a `pread` round trip) or the host keeps
/// Engram in RAM anyway (`RetainInHostRam`, so the 256 MiB cache is affordable); GB10 on local
/// NVMe (`TrimHostRss`) allocates nothing.
pub fn should_alloc_hot_engram_cache(
    env_override: Option<bool>,
    on_network_fs: bool,
    policy: EngramCachePolicy,
) -> bool {
    env_override.unwrap_or(on_network_fs || policy == EngramCachePolicy::RetainInHostRam)
}

/// Hardware-aware Engram RAM row cache policy: keeps discrete GPUs unchanged and enables the
/// bounded 256 MiB in-RAM FP8 row cache on unified-memory GB10 (`~81 GiB` free post-boot) so
/// hot n-gram lookups stop hitting Linux page-cache stalls without bloating OS page cache.
pub fn should_alloc_hot_engram_cache_for_hw(
    env_override: Option<bool>,
    on_network_fs: bool,
    policy: EngramCachePolicy,
    unified_memory: bool,
) -> bool {
    env_override.unwrap_or(
        on_network_fs || policy == EngramCachePolicy::RetainInHostRam || unified_memory,
    )
}

/// The path whose filesystem backs the Engram shards: the canonical target of the first
/// (sorted) `.safetensors` file in `checkpoint_dir`, because a model view such as
/// `/tmp/qwen4_model_view` is a `tmpfs` directory of symlinks into a FUSE volume, and probing the
/// directory itself reports `tmpfs`. Falls back to the canonical directory, then to the path as
/// given.
pub fn engram_fs_probe_path(checkpoint_dir: &std::path::Path) -> std::path::PathBuf {
    let first_shard = std::fs::read_dir(checkpoint_dir).ok().and_then(|entries| {
        entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
            .min()
    });
    first_shard
        .and_then(|p| std::fs::canonicalize(p).ok())
        .or_else(|| std::fs::canonicalize(checkpoint_dir).ok())
        .unwrap_or_else(|| checkpoint_dir.to_path_buf())
}

/// Direct-mapped in-RAM cache of FP8 Engram rows keyed by [`normalized_ngram_key_v18`]. A slot
/// holds one exact key, so a hit is always the row the SSD lookup would return; a colliding key
/// overwrites the slot.
pub struct HotEngramFp8Cache {
    pub(in crate::gpu_engine) tags: Vec<([i32; 3], bool)>,
    pub(in crate::gpu_engine) data: Vec<u8>,
    pub(in crate::gpu_engine) row_bytes: usize,
}

impl HotEngramFp8Cache {
    /// `slots` must be a power of two.
    pub fn new(slots: usize, row_bytes: usize) -> Self {
        assert!(slots.is_power_of_two(), "slots {slots} must be a power of two");
        Self {
            tags: vec![([0; 3], false); slots],
            data: vec![0u8; slots * row_bytes],
            row_bytes,
        }
    }

    pub fn capacity(&self) -> usize {
        self.tags.len()
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// splitmix64 finalizer over the three tokens.
    pub fn mix_key(key: [i32; 3]) -> usize {
        let mut z = (u64::from(key[0] as u32) | (u64::from(key[1] as u32) << 32))
            ^ u64::from(key[2] as u32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as usize
    }

    pub(in crate::gpu_engine) fn slot(&self, key: [i32; 3]) -> usize {
        Self::mix_key(key) & (self.tags.len() - 1)
    }

    pub fn get(&self, key: [i32; 3]) -> Option<&[u8]> {
        let idx = self.slot(key);
        (self.tags[idx] == (key, true))
            .then(|| &self.data[idx * self.row_bytes..(idx + 1) * self.row_bytes])
    }

    pub fn insert(&mut self, key: [i32; 3], row: &[u8]) {
        let idx = self.slot(key);
        self.tags[idx] = (key, true);
        self.data[idx * self.row_bytes..(idx + 1) * self.row_bytes].copy_from_slice(row);
    }
}

/// Copies every cached row into its `row_bytes` slice of `out` (row `t` for `keys[t]`) and
/// returns the `(t, key)` misses still to be looked up.
pub fn fill_hits_from_hot_engram_cache(
    cache: &HotEngramFp8Cache,
    keys: &[[i32; 3]],
    out: &mut [u8],
) -> Vec<(usize, [i32; 3])> {
    let mut misses = Vec::new();
    for (t, (&key, dst)) in keys.iter().zip(out.chunks_mut(cache.row_bytes)).enumerate() {
        match cache.get(key) {
            Some(row) => dst.copy_from_slice(row),
            None => misses.push((t, key)),
        }
    }
    misses
}

/// `true` while the committed output is inside `<think>` reasoning prose. The chat template
/// leaves `<think>` open at the end of the prompt when reasoning is on (`think_open_at_start`),
/// so that opener never appears in the generated text itself. A `<tool_call>` is never prose.
pub fn is_in_think_prose(committed_text: &str, think_open_at_start: bool) -> bool {
    let after_open = match committed_text.rfind("<think>") {
        Some(at) => &committed_text[at + "<think>".len()..],
        None if think_open_at_start => committed_text,
        None => return false,
    };
    !after_open.contains("</think>") && !after_open.contains("<tool_call>")
}

#[cfg(feature = "cuda")]
mod cuda_part {
    use super::*;
    use super::super::LiveQwen4Engine;
    use super::super::config_and_types::cuda_reexports::*;
    
    
    
    
    use super::super::boot_and_vmm::*;
    
    
    
    use super::super::moe_and_layers::*;
    
    
    
    use std::path::Path;
    
    use std::sync::{Arc, Mutex};
    use std::time::{Instant, SystemTime};

    use anyhow::{Context, Result, anyhow, bail};
    use qwen4_cache::{
        FrozenToolState, ToolStateKey,
    };
    use qwen4_core::HIDDEN_SIZE;
    use qwen4_kernels::backend::PinnedHostBuffer;
    use qwen4_kernels::{
        DeviceBuffer,
    };
    
    
    
    use tracing::{debug, info, warn};

    
    use crate::qwen4_tokenizer::IMAGE_PAD_ID;
    use crate::qwen4_vision::PreprocessedImage;
    
    
    


    /// L2 checkpoint key inputs for one request. Built for non-ZDR contracted requests and
    /// non-ZDR generic multi-turn OpenAI requests whose every `<|image_pad|>` span has a raw-image
    /// hash, so a checkpoint can never be keyed ambiguously.
    pub(in crate::gpu_engine) struct SessionPrefix<'a> {
        pub(in crate::gpu_engine) contract: std::borrow::Cow<'a, crate::tool_routing::RequestContract>,
        pub(in crate::gpu_engine) image_hashes: Vec<(usize, [u8; 32])>,
        pub(in crate::gpu_engine) mrope: Vec<[i32; 3]>,
        /// Whether this request may save a new L2 checkpoint (`!final_turn`, positive TTL, and
        /// write permission).
        pub(in crate::gpu_engine) save: bool,
        /// `x-perence-cache-key`: checkpoints are sealed in / opened from the blind cache only.
        pub(in crate::gpu_engine) blind_key: Option<&'a crate::tool_routing::BlindCacheKey>,
        pub(in crate::gpu_engine) cache_turn: Option<u64>,
    }

    /// L2 checkpoint key of a request: non-ZDR contracts OR non-ZDR generic multi-turn OpenAI
    /// requests with a positive prefix cache TTL, provided every image is hashed.
    pub(in crate::gpu_engine) fn session_prefix_for<'a>(
        input: &GenerateInput,
        ext: &'a GenerateRequestExt,
    ) -> Option<SessionPrefix<'a>> {
        let (contract, save) = if let Some(c) = ext.contract.as_ref() {
            if c.zdr {
                return None;
            }
            (
                std::borrow::Cow::Borrowed(c),
                session_checkpoint_save_allowed(ext),
            )
        } else if ext.blind_cache_key.is_none()
            && let Some(ttl) = ext.generic_prefix_cache_ttl_secs.filter(|&t| t > 0)
        {
            let synthetic = crate::tool_routing::RequestContract {
                tool: crate::tool_routing::ToolId::new("generic"),
                release: "generic".to_string(),
                run_id: Some(
                    ext.generic_run_id
                        .clone()
                        .unwrap_or_else(|| "__generic_turns__".to_string()),
                ),
                tenant_id: Some(
                    ext.generic_prefix_cache_tenant
                        .clone()
                        .unwrap_or_else(|| "__generic__".to_string()),
                ),
                priority: ext
                    .priority
                    .unwrap_or(crate::tool_routing::RequestPriority::Interactive),
                zdr: false,
                cache_ttl_secs: ttl,
                schema_hints: None,
                run_generation: ext.run_generation,
            };
            (
                std::borrow::Cow::Owned(synthetic),
                ext.generic_prefix_cache_write && !ext.final_turn && ttl > 0,
            )
        } else {
            return None;
        };
        let hashes: Vec<[u8; 32]> = ext
            .vision_inputs
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(crate::qwen4_vision::VisionImageInput::sha256)
            .collect();
        Some(SessionPrefix {
            contract,
            image_hashes: image_hash_positions(&input.prompt_tokens, IMAGE_PAD_ID, &hashes)?,
            mrope: mrope_positions(&input.pos_t, &input.pos_h, &input.pos_w),
            save,
            blind_key: ext.blind_cache_key.as_ref(),
            cache_turn: ext.cache_turn,
        })
    }

    impl LiveQwen4Engine {

        /// Direct lock-free-of-`session_caches` L3 vision lookup (locks only `run_scoped.vision`).
        pub(in crate::gpu_engine) fn lookup_l3_vision(
            &self,
            tenant: Option<&str>,
            sha256: &[u8; 32],
        ) -> Option<Arc<qwen4_cache::ttl_session_cache::VisionEmbedding>> {
            super::lock_run_scoped(&self.run_scoped.vision).lookup_by_hash(
                &super::vision_cache_key(tenant, sha256),
                SystemTime::now(),
            )
        }

        /// Direct lock-free-of-`session_caches` L3 vision write (locks only `run_scoped.vision`).
        pub(in crate::gpu_engine) fn put_l3_vision(
            &self,
            policy: &VisionCachePolicy,
            sha256: &[u8; 32],
            embedding: qwen4_cache::ttl_session_cache::VisionEmbedding,
        ) -> Result<
            qwen4_cache::ttl_session_cache::PutOutcome,
            qwen4_cache::ttl_session_cache::SessionCacheError,
        > {
            use qwen4_cache::ttl_session_cache::{CacheRetentionPolicy, PutOutcome};
            let retention =
                policy
                    .write_ttl_secs
                    .map_or(CacheRetentionPolicy::ZeroDataRetention, |t| {
                        CacheRetentionPolicy::from_client(
                            false,
                            Some(std::time::Duration::from_secs(t)),
                        )
                    });
            let mut vision = super::lock_run_scoped(&self.run_scoped.vision);
            if !policy.admitted_by(&self.run_fence) {
                return Ok(PutOutcome::SkippedDeletedRun);
            }
            vision.put(
                super::vision_cache_key(policy.tenant.as_deref(), sha256),
                policy.run_id.as_deref(),
                retention,
                embedding,
                SystemTime::now(),
            )
        }

        /// Allocates `bytes` from the pre-allocated GPU vision slab (zero `cuMemAlloc`/`cuMemFree`
        /// driver stalls), falling back to a standalone `DeviceBuffer` only when the slab is full
        /// or disabled.
        pub(in crate::gpu_engine) fn alloc_vision_dev_buf(&mut self, bytes: usize) -> Result<super::VisionDevBuf> {
            if let Some((ref slab_buf, ref slab_alloc)) = self.vision_slab {
                let base_ptr = slab_buf.device_ptr();
                if let Some(alloc) = super::VisionSlabAllocation::allocate(slab_alloc, base_ptr, bytes) {
                    return Ok(super::VisionDevBuf::Slab(Arc::new(alloc)));
                }
                // Evict expired device cache entries first and retry slab allocation once.
                self.vision_cache.expire(Instant::now());
                if let Some(alloc) = super::VisionSlabAllocation::allocate(slab_alloc, base_ptr, bytes) {
                    return Ok(super::VisionDevBuf::Slab(Arc::new(alloc)));
                }
            }
            let dev = self
                .backend
                .alloc_device_bytes_raw(bytes)
                .context("alloc fallback VRAM vision buffer")?;
            Ok(super::VisionDevBuf::Owned(Arc::new(dev)))
        }

        /// Ensures the persistent ViT output scratch buffer holds at least `bytes` (2 MiB rounded
        /// geometric growth), avoiding per-image `cuMemAlloc`/`cuMemFree` stalls.
        pub(in crate::gpu_engine) fn ensure_vit_out_scratch(&mut self, bytes: usize) -> Result<(u64, usize)> {
            let need = bytes.max(1);
            let cur = self.vit_out_scratch.as_ref().map_or(0, DeviceBuffer::bytes);
            if cur < need {
                const ALIGN: usize = 2 * 1024 * 1024;
                let grown = need.max(cur.saturating_mul(2)).div_ceil(ALIGN) * ALIGN;
                let buf = self
                    .backend
                    .alloc_device_bytes_raw(grown)
                    .context("alloc persistent ViT output scratch")?;
                self.vit_out_scratch = Some(buf);
            }
            let buf = self
                .vit_out_scratch
                .as_ref()
                .expect("vit_out_scratch allocated");
            Ok((buf.device_ptr(), buf.bytes()))
        }

        /// `true` when the L3 cache holds a live BF16 embedding for this raw-image SHA-256 in
        /// the tenant's scope (anonymous requests: shared scope). Backs `perence-sha256:` refs.
        pub fn lookup_vision_cache_hash(&mut self, tenant: Option<&str>, sha256: &[u8; 32]) -> bool {
            self.lookup_l3_vision(tenant, sha256).is_some()
        }

        /// Returns the cached `(grid_t, grid_h, grid_w)` for this raw-image SHA-256 in the
        /// tenant's scope so `perence-sha256:` hash-only references can be served without bytes.
        pub fn lookup_vision_cache_grid(
            &mut self,
            tenant: Option<&str>,
            sha256: &[u8; 32],
        ) -> Option<(usize, usize, usize)> {
            self.lookup_l3_vision(tenant, sha256).map(|emb| {
                (
                    emb.grid_thw[0] as usize,
                    emb.grid_thw[1] as usize,
                    emb.grid_thw[2] as usize,
                )
            })
        }

        /// Purges GPU-side caches (device vision claims, automatic prefix pins, static prefixes,
        /// unified radix prefixes, and DFlash2 ring snapshots) for runs deleted through
        /// `DELETE /v1/cache/run/{id}` and expired entries, even while the server is otherwise
        /// idle. Also drains queues when no consumer exists so queues never grow unbounded.
        pub fn purge_stale_device_caches(&mut self) -> Result<usize> {
            let now = Instant::now();
            self.release_stale_device_images();
            let deleted_static =
                super::lock_run_scoped(&self.run_scoped.run_deletions).take_static_prefixes();
            let mut static_purged = 0usize;
            for (tenant_id, run_id) in &deleted_static {
                static_purged += self.static_prefix_cache.release_run(tenant_id, run_id);
                static_purged += self.unified_radix_cache.release_run(tenant_id, run_id).len();
                static_purged += self.draft_resident_pool.release_run(tenant_id, run_id);
                if self.live_single_prefix.as_ref().is_some_and(|live| {
                    live.tenant_scope.as_deref().unwrap_or("__generic__") == tenant_id
                        && live.run_id.as_deref() == Some(run_id.as_str())
                }) {
                    self.live_single_prefix = None;
                    static_purged += 1;
                }
            }
            static_purged += self.static_prefix_cache.prune_expired(now);
            static_purged += self.unified_radix_cache.prune_expired(now).len();
            static_purged += self.draft_resident_pool.prune_expired(now);
            let prefixes = match self.concurrent.as_mut() {
                Some(cb) => {
                    let deleted =
                        super::lock_run_scoped(&self.run_scoped.run_deletions).take_prefix_pins();
                    cb.scheduler.release_stale_auto_prefixes(&deleted, now)
                }
                // Without a slot pool nothing is ever pinned, so drain to keep the queue bounded.
                None if self.concurrent_telemetry_snapshot.is_none() => {
                    let _ =
                        super::lock_run_scoped(&self.run_scoped.run_deletions).take_prefix_pins();
                    0
                }
                // A running batch's driver drains prefix pin deletions before each admission/tick.
                None => 0,
            };
            let rings = self.dflash2_apply_ring_purges()?;
            Ok(static_purged + prefixes + rings)
        }

        /// The plaintext L2 / L3 caches and the blind L2 cache, for the HTTP task's
        /// `DELETE /v1/cache/run/{id}`, periodic expiry and `/debug/profile` (none waits on the
        /// GPU queue).
        pub fn session_cache_handles(&self) -> (Arc<Mutex<EngineSessionCaches>>, SharedBlindCache) {
            (Arc::clone(&self.session_caches), Arc::clone(&self.blind_cache))
        }

        /// `POST /v1/prewarm` with a default policy derived from `contract`.
        pub fn prewarm_request(
            &mut self,
            contract: Option<&crate::tool_routing::RequestContract>,
            images: &[([u8; 32], PreprocessedImage)],
        ) -> Result<PrewarmStats> {
            let policy = super::VisionCachePolicy::for_prewarm(contract);
            self.prewarm_request_with_policy(contract, &policy, images)
        }

        /// `POST /v1/prewarm`: validates & uploads the contract's `.q4state` tool snapshot into
        /// the VRAM bank (checking `weights_fingerprint`, `kv_dtype`, `ple_active`, `mtp_active`)
        /// and runs the ViT on `images` whose BF16 embeddings are not cached yet in `policy`'s
        /// tenant scope. Records every already-cached or newly-stored SHA in `stats.cached_shas`.
        pub fn prewarm_request_with_policy(
            &mut self,
            contract: Option<&crate::tool_routing::RequestContract>,
            policy: &VisionCachePolicy,
            images: &[([u8; 32], PreprocessedImage)],
        ) -> Result<PrewarmStats> {
            self.backend.make_current()?;
            let mut stats = PrewarmStats {
                images_requested: images.len(),
                ..PrewarmStats::default()
            };
            let t_state = Instant::now();
            if let Some(c) = contract {
                let key = ToolStateKey::new(c.tool.as_tool_id(), c.release.clone());
                let snapshot = self.tool_state_bank.as_ref().and_then(|bank| {
                    bank.host_cached_snapshots()
                        .into_iter()
                        .find_map(|(k, state)| (k == key).then_some(state))
                });
                let mtp_active = super::snapshot_requires_mtp_kv(
                    self.mtp.is_some() && self.config.mtp_steps > 0,
                    self.dflash2.is_some(),
                    self.dflash2_sync_mtp,
                );
                let ple_active = self.ple_layer1.is_some();
                if let Some(state) = snapshot {
                    let hdr = state.header();
                    let fp_ok = super::snapshot_weights_match(hdr, self.weights_fingerprint);
                    let ple_ok = !ple_active
                        || (hdr.has_ple_conv && hdr.ple_conv_bytes.len == PLE_CONV_STATE_BYTES);
                    let mtp_ok = !mtp_active
                        || (hdr.has_mtp_kv && hdr.mtp_last_hc_bytes.len == HC_STREAM_BYTES);
                    if fp_ok
                        && hdr.kv_dtype == self.kv_cache_dtype
                        && hdr.prompt_token_len < self.config.max_seq_len
                        && ple_ok
                        && mtp_ok
                    {
                        self.ensure_tool_state_in_vram(&key, &state)?;
                        stats.tool_state_ready = true;
                    }
                }
            }
            stats.state_ms = t_state.elapsed().as_secs_f64() * 1000.0;

            if !policy.allow_read
                || policy.write_ttl_secs.is_none()
                || !policy.admitted_by(&self.run_fence)
                || images.is_empty()
            {
                return Ok(stats);
            }
            let vit = self
                .vision
                .as_ref()
                .ok_or_else(|| anyhow!("prewarm with images requires the vision encoder"))?;
            let t_vis = Instant::now();
            for (sha, img) in images {
                if self.lookup_l3_vision(policy.tenant.as_deref(), sha).is_some() {
                    stats.images_already_cached += 1;
                    stats.cached_shas.push(*sha);
                    continue;
                }
                let embeds = vit
                    .encode_image_refs(&self.backend, &[img])
                    .context("encode prewarm image with VisionEncoderGpu")?;
                stats.images_encoded += 1;
                let outcome = self
                    .put_l3_vision(policy, sha, vision_embedding_from_f32(img, &embeds)?)
                    .map_err(|err| anyhow!("store prewarm vision embedding: {err}"))?;
                if matches!(outcome, qwen4_cache::ttl_session_cache::PutOutcome::Stored(_)) {
                    stats.images_stored += 1;
                    stats.cached_shas.push(*sha);
                }
            }
            stats.vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;
            Ok(stats)
        }

        /// Uploads host BF16 embeddings into the VRAM vision cache (and returns request-local
        /// device pins so >64-image requests never lose earlier images to cache eviction).
        /// Completely bypassed when `!policy.allow_read || !policy.admitted_by(&self.run_fence)`
        /// (ZDR, blind-key, or deleted runs never touch shared caches).
        pub(in crate::gpu_engine) fn inject_l3_vision_embeddings(
            &mut self,
            input: &GenerateInput,
            ext: &GenerateRequestExt,
            (policy, vision_keys, claim): (&VisionCachePolicy, &[VramVisionKey], Option<&super::VisionRunClaim>),
        ) -> Result<(usize, Vec<Option<super::VisionDevBuf>>)> {
            let mut pinned: Vec<Option<super::VisionDevBuf>> = vec![None; input.images.len()];
            if !policy.allow_read || !policy.admitted_by(&self.run_fence) {
                return Ok((0, pinned));
            }
            let Some(refs) = ext.vision_inputs.as_ref().filter(|r| r.len() == input.images.len())
            else {
                return Ok((0, pinned));
            };
            let now = Instant::now();
            let mut injected = 0usize;
            let mut drained_saver = false;
            for (i, ((img, vref), key)) in input.images.iter().zip(refs).zip(vision_keys).enumerate() {
                if let Some((hit, _)) = self.vision_cache.get(key, img.grid_thw, now) {
                    if let Some(c) = claim {
                        self.vision_cache.claim(key, img.grid_thw, c.clone());
                    }
                    pinned[i] = Some(hit);
                    continue;
                }
                if !drained_saver {
                    // Only join in-flight async vision L3 copies when an image actually misses VRAM.
                    let _ = self.vision_saver.join_all();
                    drained_saver = true;
                }
                let claimed = ext.vision_claims.get(i).cloned().flatten();
                let Some(emb) = claimed
                    .or_else(|| self.lookup_l3_vision(policy.tenant.as_deref(), &vref.sha256()))
                    .filter(|e| {
                        e.num_tokens == img.num_merged_tokens
                            && e.bf16_embeddings.len() == e.num_tokens * HIDDEN_SIZE
                    })
                else {
                    continue;
                };
                let host: Vec<u8> = emb
                    .bf16_embeddings
                    .iter()
                    .flat_map(|&h| bf16_bits_to_f32(h).to_le_bytes())
                    .collect();
                let dev = self.alloc_vision_dev_buf(host.len())?;
                self.mem_ops.memcpy_htod_async(
                    dev.device_ptr(),
                    &host,
                    self.backend.raw_stream(),
                )?;
                self.vision_cache
                    .insert(key.clone(), img.grid_thw, dev.clone(), host.len(), claim.cloned());
                pinned[i] = Some(dev);
                injected += 1;
            }
            Ok((injected, pinned))
        }

        /// Releases device image claims of runs deleted since the last turn and of lapsed
        /// deadlines, before any lookup can reuse them.
        pub(in crate::gpu_engine) fn release_stale_device_images(&mut self) {
            let deleted = super::lock_run_scoped(&self.run_scoped.run_deletions).take_device_images();
            for (tenant_id, run_id) in &deleted {
                self.vision_cache.release_run(tenant_id, run_id);
            }
            self.vision_cache.expire(Instant::now());
        }

        /// Writes every image embedding this request has in VRAM into the request's L3 scope
        /// asynchronously via a dedicated pinned-DMA `CudaStream` + `CudaEvent` + background
        /// worker (`vision_saver`), locking `run_scoped.vision` directly (never `session_caches`)
        /// and removing all `backend.synchronize()` stalls from the TTFT and GPU worker critical path.
        pub(in crate::gpu_engine) fn store_new_vision_embeddings(
            &mut self,
            input: &GenerateInput,
            ext: &GenerateRequestExt,
            policy: &VisionCachePolicy,
            vision_keys: &[VramVisionKey],
        ) -> Result<()> {
            let _ = self.vision_saver.reclaim_finished();
            if !policy.allow_read || policy.write_ttl_secs.is_none() || !policy.admitted_by(&self.run_fence) {
                return Ok(());
            }
            let Some(refs) = ext.vision_inputs.as_ref().filter(|r| r.len() == input.images.len())
            else {
                return Ok(());
            };
            let now = Instant::now();
            let shas: Vec<[u8; 32]> = refs
                .iter()
                .map(crate::qwen4_vision::VisionImageInput::sha256)
                .collect();
            let writes = plan_vision_l3_write_through(
                policy.write_ttl_secs.is_some(),
                &shas,
                vision_keys,
                |key| self.vision_cache.contains_key(key, now),
                |sha| self.lookup_l3_vision(policy.tenant.as_deref(), sha).is_some(),
            );
            if writes.is_empty() {
                return Ok(());
            }
            let main_stream = self.backend.raw_stream();
            if let Some((ref dma_stream, ref ready_ev)) = self.vision_dma {
                // SAFETY: `main_stream` and `dma_stream` belong to this engine's CUDA context.
                unsafe {
                    ready_ev.record_on_raw(main_stream)?;
                    ready_ev.wait_on_raw_stream(dma_stream.raw())?;
                }
                for i in writes {
                    let Some(dev) = self.vision_cache.peek(&vision_keys[i], input.images[i].grid_thw, now)
                    else {
                        continue;
                    };
                    let bytes = dev.bytes();
                    let mut pinned = self
                        .backend
                        .alloc_pinned_host_bytes(bytes)
                        .context("alloc pinned L3 vision D2H staging")?;
                    self.mem_ops.memcpy_dtoh_async(
                        pinned.as_mut_slice(),
                        dev.device_ptr(),
                        dma_stream.raw(),
                    )?;
                    let done_ev = self.backend.create_event()?;
                    done_ev.record_on(dma_stream)?;
                    let run_scoped_vision = Arc::clone(&self.run_scoped.vision);
                    let run_fence = Arc::clone(&self.run_fence);
                    let policy_owned = policy.clone();
                    let sha = shas[i];
                    let grid_thw = input.images[i].grid_thw;
                    let num_merged_tokens = input.images[i].num_merged_tokens;
                    let run_id = policy.run_id.clone();
                    let _ = self.vision_saver.spawn_tagged(run_id, move || {
                        use qwen4_cache::ttl_session_cache::CacheRetentionPolicy;
                        qwen4_core::thread_affinity::pin_current_thread_to_pool(
                            &qwen4_core::thread_affinity::host_topology().e_core_pool,
                        );
                        if let Err(err) = done_ev.synchronize() {
                            warn!(error = %err, "async vision L3 DMA event sync failed");
                            drop(dev);
                            return;
                        }
                        let raw = pinned.as_slice();
                        let expected = num_merged_tokens * HIDDEN_SIZE;
                        if num_merged_tokens == 0 || raw.len() != expected * 4 {
                            drop(dev);
                            return;
                        }
                        let (t, h, w) = grid_thw;
                        let Ok(t) = u32::try_from(t) else { drop(dev); return; };
                        let Ok(h) = u32::try_from(h) else { drop(dev); return; };
                        let Ok(w) = u32::try_from(w) else { drop(dev); return; };
                        let bf16_embeddings: Vec<u16> = raw
                            .chunks_exact(4)
                            .map(|c| {
                                f32_to_bf16_bits(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            })
                            .collect();
                        let emb = qwen4_cache::ttl_session_cache::VisionEmbedding {
                            grid_thw: [t, h, w],
                            num_tokens: num_merged_tokens,
                            bf16_embeddings,
                        };
                        let retention = policy_owned
                            .write_ttl_secs
                            .map_or(CacheRetentionPolicy::ZeroDataRetention, |secs| {
                                CacheRetentionPolicy::from_client(
                                    false,
                                    Some(std::time::Duration::from_secs(secs)),
                                )
                            });
                        let mut vision = super::lock_run_scoped(&run_scoped_vision);
                        if policy_owned.admitted_by(&run_fence)
                            && let Err(err) = vision.put(
                                super::vision_cache_key(policy_owned.tenant.as_deref(), &sha),
                                policy_owned.run_id.as_deref(),
                                retention,
                                emb,
                                SystemTime::now(),
                            )
                        {
                            warn!(error = %err, "async vision L3 store failed");
                        }
                        drop(dev);
                    });
                }
                return Ok(());
            }
            // Fallback only if DMA stream creation failed at boot.
            let done_ev = self.backend.create_event()?;
            // SAFETY: `main_stream` is the active primary compute stream.
            unsafe {
                done_ev.record_on_raw(main_stream)?;
            }
            let mut pending: Vec<(super::VisionDevBuf, [u8; 32], (usize, usize, usize), usize)> =
                Vec::with_capacity(writes.len());
            for i in writes {
                let Some(dev) =
                    self.vision_cache
                        .peek(&vision_keys[i], input.images[i].grid_thw, now)
                else {
                    continue;
                };
                pending.push((
                    dev,
                    shas[i],
                    input.images[i].grid_thw,
                    input.images[i].num_merged_tokens,
                ));
            }
            if pending.is_empty() {
                return Ok(());
            }
            let backend = Arc::clone(&self.backend);
            let run_scoped_vision = Arc::clone(&self.run_scoped.vision);
            let run_fence = Arc::clone(&self.run_fence);
            let policy_owned = policy.clone();
            std::thread::Builder::new()
                .name("perence-vision-l3-wt".into())
                .spawn(move || {
                    use qwen4_cache::ttl_session_cache::CacheRetentionPolicy;
                    qwen4_core::thread_affinity::pin_current_thread_to_pool(
                        &qwen4_core::thread_affinity::host_topology().e_core_pool,
                    );
                    if backend.make_current().is_err() || done_ev.synchronize().is_err() {
                        return;
                    }
                    let retention = policy_owned
                        .write_ttl_secs
                        .map_or(CacheRetentionPolicy::ZeroDataRetention, |t| {
                            CacheRetentionPolicy::from_client(
                                false,
                                Some(std::time::Duration::from_secs(t)),
                            )
                        });
                    for (dev, sha, grid_thw, num_merged_tokens) in pending {
                        let mut host = vec![0u8; dev.bytes()];
                        // SAFETY: `dev` owns valid device memory of `dev.bytes()` bytes and
                        // `done_ev.synchronize()` completed before this read.
                        if unsafe { backend.copy_dtoh_raw(&mut host, dev.device_ptr()) }.is_err() {
                            continue;
                        }
                        let mut bf16_embeddings = Vec::with_capacity(host.len() / 4);
                        for c in host.chunks_exact(4) {
                            let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            bf16_embeddings.push(super::f32_to_bf16_bits(f));
                        }
                        if bf16_embeddings.len() != num_merged_tokens * HIDDEN_SIZE {
                            continue;
                        }
                        let emb = qwen4_cache::ttl_session_cache::VisionEmbedding {
                            grid_thw: [grid_thw.0 as u32, grid_thw.1 as u32, grid_thw.2 as u32],
                            num_tokens: num_merged_tokens,
                            bf16_embeddings,
                        };
                        let mut vision = super::lock_run_scoped(&run_scoped_vision);
                        if !policy_owned.admitted_by(&run_fence) {
                            continue;
                        }
                        let _ = vision.put(
                            super::vision_cache_key(policy_owned.tenant.as_deref(), &sha),
                            policy_owned.run_id.as_deref(),
                            retention,
                            emb,
                            SystemTime::now(),
                        );
                    }
                })
                .ok();
            Ok(())
        }

        /// Encodes cache-miss images on the GPU ViT and assembles contiguous VRAM vision
        /// embeddings + per-token `mm_slots_all` for either single-stream or chunked background
        /// multimodal prefill. When `own_concat_buf == true`, multi-image concatenation allocates
        /// a dedicated buffer held by `_mm_pinned_guards` so interactive preemptions can never
        /// overwrite a parked background prefill's vision embeddings.
        pub(in crate::gpu_engine) fn prepare_prompt_vision_embeddings(
            &mut self,
            input: &GenerateInput,
            ext: &GenerateRequestExt,
            vision_keys: &[VramVisionKey],
            own_concat_buf: bool,
        ) -> Result<(u64, Vec<i32>, Vec<super::VisionDevBuf>, u64)> {
            if input.images.is_empty() {
                return Ok((0, Vec::new(), Vec::new(), 0));
            }
            let stream = self.backend.raw_stream();
            let t_vis = Instant::now();
            if self.vision.is_none() {
                bail!(
                    "request contains {} image(s), but vision encoder is disabled",
                    input.images.len()
                );
            }
            let expected_mm: usize = input.images.iter().map(|im| im.num_merged_tokens).sum();
            if vision_keys.len() != input.images.len() {
                bail!(
                    "{} VRAM vision keys for {} images",
                    vision_keys.len(),
                    input.images.len()
                );
            }
            let img_keys: Vec<(VramVisionKey, (usize, usize, usize))> = input
                .images
                .iter()
                .zip(vision_keys)
                .map(|(img, key)| (key.clone(), img.grid_thw))
                .collect();
            let now = Instant::now();
            let vision_claim =
                VisionCachePolicy::for_request(ext).fenced_device_claim(&self.run_fence, now);
            let mut hit_devs: Vec<(super::VisionDevBuf, usize)> = Vec::new();
            let plan = plan_vision_batch(&img_keys, |(h, grid_thw)| {
                let Some(hit) = self.vision_cache.get(&h, grid_thw, now) else {
                    return false;
                };
                if let Some(claim) = &vision_claim {
                    self.vision_cache.claim(&h, grid_thw, claim.clone());
                }
                hit_devs.push(hit);
                true
            });
            let mut guards: Vec<super::VisionDevBuf> = Vec::new();
            let mut miss_devs: Vec<(super::VisionDevBuf, usize)> =
                Vec::with_capacity(plan.unique_miss_indices.len());
            if !plan.unique_miss_indices.is_empty() {
                let miss_refs: Vec<_> = plan
                    .unique_miss_indices
                    .iter()
                    .map(|&idx| &input.images[idx])
                    .collect();
                // Dispatch live ViT vision encoding onto the `HeavyMixed` Green Context compute
                // stream whenever concurrent decoders are active so vision never starves decode SMs.
                let active_decode_now = self
                    .concurrent
                    .as_ref()
                    .map_or(0, |c| c.scheduler.active_slots());
                let vit_heavy_stream = (active_decode_now > 0)
                    .then(|| {
                        self.dual_stream_green_ctx
                            .as_ref()
                            .map(|rt| rt.heavy_mixed.compute_stream_raw())
                    })
                    .flatten();
                let (batched_dev, encoded_merged) = if let Some(vit_stream) = vit_heavy_stream {
                    if let Some(ref rt) = self.dual_stream_green_ctx {
                        // SAFETY: Both streams belong to `self.backend`'s primary CUDA context.
                        unsafe {
                            let _ = rt.stream_fence_event.record_on_raw(stream);
                            let _ = rt.stream_fence_event.wait_on_raw_stream(vit_stream);
                        }
                    }
                    let _vit_guard = StreamOverrideGuard::new(Arc::clone(&self.backend), vit_stream);
                    let res = self
                        .vision
                        .as_ref()
                        .expect("vision checked above")
                        .encode_image_refs_to_device(&self.backend, &miss_refs)
                        .context("encode multimodal image batch on HeavyMixed Green Context")?;
                    if let Some(ref rt) = self.dual_stream_green_ctx {
                        // SAFETY: Fence `stream` on `vit_stream` completion with zero host stall.
                        unsafe {
                            let _ = rt.stream_fence_event.record_on_raw(vit_stream);
                            let _ = rt.stream_fence_event.wait_on_raw_stream(stream);
                        }
                    }
                    res
                } else {
                    self.vision
                        .as_ref()
                        .expect("vision checked above")
                        .encode_image_refs_to_device(&self.backend, &miss_refs)
                        .context("encode multimodal image batch on GPU with VisionEncoderGpu")?
                };
                let expected_miss_merged: usize =
                    miss_refs.iter().map(|im| im.num_merged_tokens).sum();
                if encoded_merged < expected_miss_merged {
                    bail!(
                        "vision encoder batch returned {encoded_merged} merged tokens, expected {expected_miss_merged}"
                    );
                }
                if plan.unique_miss_indices.len() == 1 {
                    let img_idx = plan.unique_miss_indices[0];
                    let bytes = input.images[img_idx].num_merged_tokens * HIDDEN_SIZE * 4;
                    let dev_buf = super::VisionDevBuf::Owned(Arc::new(batched_dev));
                    let (h, grid_thw) = img_keys[img_idx].clone();
                    self.vision_cache
                        .insert(h, grid_thw, dev_buf.clone(), bytes, vision_claim.clone());
                    miss_devs.push((dev_buf, bytes));
                } else {
                    let mut byte_off = 0usize;
                    for &img_idx in &plan.unique_miss_indices {
                        let bytes = input.images[img_idx].num_merged_tokens * HIDDEN_SIZE * 4;
                        let per_img_dev = self
                            .alloc_vision_dev_buf(bytes)
                            .context("alloc per-image VRAM vision cache buffer")?;
                        self.mem_ops.memcpy_dtod_async(
                            per_img_dev.device_ptr(),
                            batched_dev.device_ptr() + byte_off as u64,
                            bytes,
                            stream,
                        )?;
                        byte_off += bytes;
                        let (h, grid_thw) = img_keys[img_idx].clone();
                        self.vision_cache
                            .insert(h, grid_thw, per_img_dev.clone(), bytes, vision_claim.clone());
                        miss_devs.push((per_img_dev, bytes));
                    }
                    guards.push(super::VisionDevBuf::Owned(Arc::new(batched_dev)));
                }
            }
            let total_mm_bytes = expected_mm * HIDDEN_SIZE * 4;
            let mm_embeds_ptr = if plan.slot_sources.len() == 1 {
                let (dev_buf, bytes) = match plan.slot_sources[0] {
                    VisionSlotSource::CacheHit(i) => &hit_devs[i],
                    VisionSlotSource::EncodedMiss(i) => &miss_devs[i],
                };
                if *bytes != total_mm_bytes {
                    bail!("vision encoder returned {} bytes, expected {total_mm_bytes}", *bytes);
                }
                let ptr = dev_buf.device_ptr();
                guards.push(dev_buf.clone());
                ptr
            } else {
                let dst_base = if own_concat_buf {
                    let owned = self
                        .alloc_vision_dev_buf(total_mm_bytes)
                        .context("alloc chunked multimodal mm_embeds buffer")?;
                    let ptr = owned.device_ptr();
                    guards.push(owned);
                    ptr
                } else {
                    self.scratch.ensure_mm_embeds_buf(&self.backend, total_mm_bytes)?
                };
                let mut dst_off = 0usize;
                for src in &plan.slot_sources {
                    let (dev_buf, bytes) = match *src {
                        VisionSlotSource::CacheHit(i) => &hit_devs[i],
                        VisionSlotSource::EncodedMiss(i) => &miss_devs[i],
                    };
                    self.mem_ops.memcpy_dtod_async(
                        dst_base + dst_off as u64,
                        dev_buf.device_ptr(),
                        *bytes,
                        stream,
                    )?;
                    dst_off += *bytes;
                    guards.push(dev_buf.clone());
                }
                if dst_off != total_mm_bytes {
                    bail!("vision encoder assembled {dst_off} bytes, expected {total_mm_bytes}");
                }
                dst_base
            };
            let mut mm_slots_all = Vec::with_capacity(input.prompt_tokens.len());
            let mut cursor = 0i32;
            for &tok in &input.prompt_tokens {
                if tok == IMAGE_PAD_ID {
                    mm_slots_all.push(cursor);
                    cursor += 1;
                } else {
                    mm_slots_all.push(-1);
                }
            }
            if cursor as usize != expected_mm {
                bail!(
                    "prompt has {cursor} <|image_pad|> tokens, but vision encoder produced {expected_mm} tokens"
                );
            }
            Ok((mm_embeds_ptr, mm_slots_all, guards, t_vis.elapsed().as_micros() as u64))
        }

        pub fn reset_request_state(&mut self) -> Result<()> {
            self.backend.make_current()?;
            let stream = self.backend.raw_stream();
            self.active_ssm_bank = 0;
            self.mem_ops.memset_zero_async(
                self.ssm_pool_ptr_for_bank(0),
                self.ssm_bank_bytes,
                stream,
            )?;
            self.mem_ops.memset_zero_async(
                self.conv_state_pool.device_ptr(),
                self.conv_state_pool.bytes(),
                stream,
            )?;
            if let Some(ref ple) = self.ple_layer1 {
                self.mem_ops.memset_zero_async(
                    ple.conv_state.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
            }
            self.cur_pos = 0;
            self.invalidate_qsa();
            self.reclaim_idle_single_stream_kv();
            self.mtp_kv_valid_len = 0;
            self.next_rope_pos = 0;
            self.vram_state_clean_key = None;
            self.live_single_prefix = None;
            self.vram_kv_prefix_sig = None;
            if let Some(ref mut bank) = self.tool_state_bank {
                bank.clear_active_vram();
            }
            if let Some(ref mut d) = self.dflash2 {
                d.coverage.reset();
            }
            Ok(())
        }

        /// Zero-data-retention scrub of the single-stream state (stream-ordered `cuMemsetD8Async`):
        /// [`Self::reset_request_state`] (counters, reuse keys, SSM bank 0, GDN / PLE conv), then
        /// both SSM banks, every full-attention KV / scale buffer (and the MTP layer's), the
        /// DFlash2 ring and the verify checkpoint bank. Nothing of the request survives for a
        /// later VRAM prefix reuse.
        pub(in crate::gpu_engine) fn scrub_single_stream_state(&mut self) -> Result<()> {
            self.reset_request_state()?;
            let stream = self.backend.raw_stream();
            let zero = |buf: &DeviceBuffer| self.mem_ops.memset_zero_async(buf.device_ptr(), buf.bytes(), stream);
            let zero_kv = |buf: &ElasticKvBacking| {
                let len = buf.bytes();
                if len > 0 {
                    self.mem_ops.memset_zero_async(buf.device_ptr(), len, stream)
                } else {
                    Ok(())
                }
            };
            // Zero Bank 0 and Bank 1 individually so ZDR scrub never clobbers packed Shared Expert
            // or Hot Routed weights residing in `[payload_offset .. payload_offset + payload_bytes)`.
            self.mem_ops
                .memset_zero_async(self.ssm_pool_ptr_for_bank(0), self.ssm_bank_bytes, stream)?;
            self.mem_ops
                .memset_zero_async(self.ssm_pool_ptr_for_bank(1), self.ssm_bank_bytes, stream)?;
            let mtp_layer = self.mtp.as_ref().map(|m| &m.layer0);
            for layer in self.layers.iter().chain(mtp_layer) {
                if let AttnGpu::Full(fa) = &layer.attn {
                    zero_kv(&fa.k_cache)?;
                    zero_kv(&fa.v_cache)?;
                    for sc in [fa.k_scales.as_ref(), fa.v_scales.as_ref()].into_iter().flatten() {
                        zero(sc)?;
                    }
                }
            }
            if let Some(d) = self.dflash2.as_ref() {
                zero(&d.ring)?;
            }
            if let Some(bank) = self.ckpt_bank.as_ref() {
                zero(&bank.conv_ckpts)?;
                zero(&bank.replay_kv_pool)?;
                zero(&bank.replay_gb_pool)?;
                if let Some(ple) = bank.ple_conv_pre.as_ref() {
                    zero(ple)?;
                }
            }
            Ok(())
        }

        /// End of a single-stream turn: [`Self::scrub_single_stream_state`] when the request is
        /// ZDR or `QWEN4_SCRUB_VRAM_ON_RELEASE=1` (best effort; a failure is logged).
        pub(in crate::gpu_engine) fn scrub_single_stream_after_turn(&mut self, ext: &GenerateRequestExt) {
            let zdr = ext.contract.as_ref().is_some_and(|c| c.zdr);
            if should_scrub_slot_vram(zdr, self.scrub_vram_on_release)
                && let Err(err) = self.scrub_single_stream_state()
            {
                warn!(error = %err, "failed to scrub the single-stream VRAM state");
            }
        }

        /// Zeroes a released slot's private VRAM before its pages return to the free pool
        /// (stream-ordered, so a later admission's copies into the same pages land after it):
        /// SSM bank 0 + GDN conv + PLE conv, the alternate SSM bank and DFlash2 ring of a
        /// speculative slot, and the KV / scale rows of `private_pages` in every full-attention
        /// layer (shared read-only L1 prefix pages are never passed in), one memset per run of
        /// consecutive pages.
        pub(in crate::gpu_engine) fn scrub_concurrent_slot(&self, pool: &ConcurrentGpuPool, slot: usize, private_pages: &[u32]) -> Result<()> {
            use qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
            let stream = self.backend.raw_stream();
            self.mem_ops
                .memset_zero_async(pool.slot_base(slot), CONCURRENT_SLOT_STATE_BYTES, stream)?;
            if let Some(spec) = pool.spec.as_ref().filter(|sp| slot < sp.spec_slots) {
                self.mem_ops.memset_zero_async(
                    spec.alt_ssm_ptr(slot, 0),
                    CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES,
                    stream,
                )?;
                self.mem_ops
                    .memset_zero_async(spec.ring_ptr(slot), CONCURRENT_SPEC_RING_BYTES, stream)?;
            }
            let kv_row = qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
            let scale_row = qwen4_core::NUM_KV_HEADS * 4;
            let runs = coalesce_page_runs(private_pages);
            for layer in &pool.kv_layers {
                for (base_ptr, row_bytes) in [
                    (layer.k_pages.device_ptr(), kv_row),
                    (layer.v_pages.device_ptr(), kv_row),
                    (layer.k_scales.device_ptr(), scale_row),
                    (layer.v_scales.device_ptr(), scale_row),
                ] {
                    let page_bytes = KV_PAGE_TOKENS * row_bytes;
                    for &(first, pages) in &runs {
                        self.mem_ops.memset_zero_async(
                            base_ptr + (first as usize * page_bytes) as u64,
                            pages as usize * page_bytes,
                            stream,
                        )?;
                    }
                }
            }
            Ok(())
        }

        /// Prefills ONLY `prompt_tokens` (a frozen tool system prompt), copies all 10 full-attention
        /// KV caches (+ FP8 scales when FP8 KV is active), optional MTP KV cache, contiguous 30 MiB
        /// GDN SSM pool, contiguous GDN conv pool, and optional Layer-1 PLE conv state to host, and
        /// saves the `.q4state` snapshot atomically to `out_path`.
        pub fn bake_tool_state(
            &mut self,
            tool_id: &str,
            release: &str,
            prompt_tokens: &[i32],
            out_path: &Path,
        ) -> Result<FrozenToolState> {
            let state = self
                .prefill_and_capture_tool_state(tool_id, release, prompt_tokens)?
                .with_weights_fingerprint(self.weights_fingerprint);
            state
                .save_atomic(out_path)
                .with_context(|| format!("save .q4state to {}", out_path.display()))?;

            info!(
                tool = tool_id,
                release,
                prompt_len = prompt_tokens.len(),
                kv_dtype = ?self.kv_cache_dtype,
                mib = format_args!("{:.2}", state.host_bytes() as f64 / (1024.0 * 1024.0)),
                path = %out_path.display(),
                "baked frozen tool state (.q4state)"
            );
            Ok(state)
        }

        /// `POST /v1/prewarm` `bake_l1`: makes `prompt_tokens` (an exact tool-prompt prefix) an
        /// L1 state every later request with that prefix restores from VRAM, single-stream and
        /// concurrent alike. Returns `Ok(false)` when nothing was baked: the prefix is already
        /// banked exactly (it is then made VRAM-resident), or [`plan_l1_bake`] skips it (no
        /// contract, ZDR, no bank, prompt too long). Otherwise prefills the prefix text-only,
        /// captures it stamped with the weights fingerprint, uploads it into the VRAM tool bank
        /// and saves it through the bank. A failed save (read-only `state_dir`) is logged, never
        /// returned: the request still succeeds.
        pub fn prewarm_bake_l1_prefix(
            &mut self,
            contract: Option<&crate::tool_routing::RequestContract>,
            prompt_tokens: &[i32],
        ) -> Result<bool> {
            let key = match plan_l1_bake(
                contract,
                self.tool_state_bank.is_some(),
                prompt_tokens.len(),
                self.config.max_seq_len,
            ) {
                L1BakePlan::Bake(key) => key,
                L1BakePlan::Skip(reason) => {
                    info!(reason, tokens = prompt_tokens.len(), "prewarm bake_l1 skipped");
                    return Ok(false);
                }
            };
            self.backend.make_current()?;
            let banked = self.tool_state_bank.as_mut().and_then(|bank| {
                bank.resolve_for_request(Some(&key.tool_id), Some(&key.release), prompt_tokens)
            });
            if let Some(state) = banked {
                let hdr = state.header();
                let facts = L1StateFacts {
                    prompt_token_len: hdr.prompt_token_len,
                    matches_prefix: state.matches_prefix(prompt_tokens),
                    kv_dtype: hdr.kv_dtype,
                    weights_fingerprint: hdr.weights_fingerprint,
                };
                if is_exact_l1_hit(&facts, prompt_tokens, self.kv_cache_dtype, self.weights_fingerprint) {
                    self.ensure_tool_state_in_vram(&key, &state)?;
                    return Ok(false);
                }
            }

            let state = self
                .prefill_and_capture_tool_state(&key.tool_id, &key.release, prompt_tokens)?
                .with_weights_fingerprint(self.weights_fingerprint);
            // A stale payload under the same `(tool, release)` must not satisfy the upload or
            // leak bytes inside `vram_tool_lru`.
            self.vram_tool_states.remove(&key);
            self.vram_tool_lru.remove(&key);
            let resident = self.ensure_tool_state_in_vram(&key, &state)?.is_some();
            let mib = state.host_bytes() as f64 / (1024.0 * 1024.0);
            if let Some(bank) = self.tool_state_bank.as_mut() {
                match bank.save_or_register_in_memory(state) {
                    (Some(path), None) => info!(
                        tool = %key.tool_id,
                        release = %key.release,
                        prompt_len = prompt_tokens.len(),
                        resident,
                        mib = format_args!("{mib:.2}"),
                        path = %path.display(),
                        "prewarm baked L1 tool state"
                    ),
                    (_, Some(err)) => warn!(
                        tool = %key.tool_id,
                        release = %key.release,
                        prompt_len = prompt_tokens.len(),
                        resident,
                        error = %err,
                        "prewarm baked L1 tool state into RAM/VRAM (disk save skipped)"
                    ),
                    (None, None) => {}
                }
            }
            Ok(true)
        }

        /// Prefills ONLY `prompt_tokens` text-only from a clean state and copies the live state
        /// to the host as a [`FrozenToolState`] (see [`Self::bake_tool_state`]).
        pub(in crate::gpu_engine) fn prefill_and_capture_tool_state(
            &mut self,
            tool_id: &str,
            release: &str,
            prompt_tokens: &[i32],
        ) -> Result<FrozenToolState> {
            let prompt_len = prompt_tokens.len();
            if prompt_len == 0 {
                bail!("bake_tool_state requires non-empty prompt_tokens");
            }
            if prompt_len >= self.config.max_seq_len {
                bail!(
                    "bake_tool_state prompt_len {prompt_len} >= max_seq_len {}",
                    self.config.max_seq_len
                );
            }

            self.reset_request_state()?;
            // The DFlash2 ring fills alongside the prefill so the baked prefix gets a ring
            // snapshot every L1 hit restores (otherwise those hits draft with MTP only).
            self.dflash2_begin_request(None)?;
            let positions: Vec<i32> = (0..prompt_len as i32).collect();
            let mtp_active = self.mtp.is_some();

            let mut start = 0usize;
            while start < prompt_len {
                let end = (start + self.max_prefill_chunk).min(prompt_len);
                let b = end - start;
                let is_last = end == prompt_len;
                self.dispatch_40_layers(&ForwardStep {
                    tokens: &prompt_tokens[start..end],
                    pos_t: &positions[start..end],
                    pos_h: &positions[start..end],
                    pos_w: &positions[start..end],
                    mm_embeds_ptr: 0,
                    mm_slots: None,
                    engram_history: &prompt_tokens[..end],
                    engram_prefix_len: start,
                    start_pos: start as i32,
                    lm_head_mode: LmHeadMode::Skip,
                    record_ckpts: false,
                })?;
                self.dflash2_ingest_forward(start, b, prompt_len)?;

                if mtp_active {
                    if is_last {
                        // Persist hidden state of the final prefix token (`L - 1`) BEFORE
                        // `dispatch_mtp_batch` overwrites `self.scratch.hc_streams`, so restored
                        // requests can populate MTP KV position `L - 1` cleanly with the first
                        // user token `prompt_tokens[L]`.
                        let stream = self.backend.raw_stream();
                        let last_hc_src = self.scratch.hc_streams.device_ptr()
                            + ((b - 1) * HC_STREAM_BYTES) as u64;
                        self.mem_ops.memcpy_dtod_async(
                            self.scratch.last_hc_streams.device_ptr(),
                            last_hc_src,
                            HC_STREAM_BYTES,
                            stream,
                        )?;
                        if b > 1 {
                            self.dispatch_mtp_batch(&MtpBatchArgs {
                                hc_src_ptr: self.scratch.hc_streams.device_ptr(),
                                next_tokens: &prompt_tokens[start + 1..end],
                                pos_t: &positions[start + 1..end],
                                pos_h: &positions[start + 1..end],
                                pos_w: &positions[start + 1..end],
                                kv_start_pos: start as i32,
                                lm_head_mode: LmHeadMode::Skip,
                            })?;
                        }
                        self.mtp_kv_valid_len = end;
                    } else {
                        self.dispatch_mtp_batch(&MtpBatchArgs {
                            hc_src_ptr: self.scratch.hc_streams.device_ptr(),
                            next_tokens: &prompt_tokens[start + 1..end + 1],
                            pos_t: &positions[start + 1..end + 1],
                            pos_h: &positions[start + 1..end + 1],
                            pos_w: &positions[start + 1..end + 1],
                            kv_start_pos: start as i32,
                            lm_head_mode: LmHeadMode::Skip,
                        })?;
                        self.mtp_kv_valid_len = end;
                    }
                }
                start = end;
            }
            self.dflash2_snapshot_ring(Dflash2RingWrite {
                id: dflash2_tool_bank_ring_id(prompt_tokens),
                allow_host_spill: false,
                expires_at: None,
                run_claims: Vec::new(),
            })?;

            let state = self.capture_live_state(
                tool_id,
                release,
                prompt_tokens,
                prompt_len as i32,
            )?;
            self.cur_pos = prompt_len as i32;
            self.next_rope_pos = prompt_len as i32;
            Ok(state)
        }

        /// Queues every live-state D2H copy after `prompt_len` tokens (10 full-attention K/V +
        /// FP8 scales, valid MTP K/V + boundary hidden state, active 30 MiB SSM bank, GDN conv
        /// pool, Layer-1 PLE conv, and compact BF16 QSA pooled-K) into a reusable pinned capture
        /// buffer and synchronizes ONCE. Excess pinned buffers are retired off-thread via
        /// `pinned_reaper`.
        pub(in crate::gpu_engine) fn capture_live_state_pinned_raw(
            &mut self,
            prompt_len: usize,
            sanitize: bool,
        ) -> Result<(SanitizingCaptureBuf<PinnedHostBuffer>, CaptureSpans)> {
            for buf in self.session_saver.reclaim_finished() {
                super::push_pinned_buf_reaped(
                    &mut self.capture_pinned_pool,
                    buf,
                    SESSION_PINNED_POOL_MAX_IDLE,
                    &self.pinned_reaper,
                );
            }
            let (kv_data_bytes, kv_scale_bytes) =
                kv_layer_data_and_scale_bytes(prompt_len, self.kv_cache_dtype);
            let kv_layer_bytes = kv_data_bytes + kv_scale_bytes;
            let num_full_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.attn, AttnGpu::Full(_)))
                .count();
            // Only capture MTP KV + `last_hc_streams` when MTP prefill actually populated them
            // through `prompt_len` (prevents capturing stale previous-request MTP state).
            let mtp_valid = self.mtp_kv_valid_len >= prompt_len;
            let qsa_compact = self.pack_qsa_pooled_k_compact(prompt_len)?;
            let mtp_fa = if mtp_valid {
                match self.mtp.as_ref().map(|m| &m.layer0.attn) {
                    Some(AttnGpu::Full(fa)) => Some(fa),
                    _ => None,
                }
            } else {
                None
            };
            let spans = super::plan_capture_spans_with_qsa(
                CaptureSizes {
                    kv_layer_bytes,
                    num_full_layers,
                    mtp: mtp_fa.is_some(),
                    ssm_bytes: self.ssm_bank_bytes,
                    conv_bytes: self.conv_state_pool.bytes(),
                    ple_conv_bytes: self.ple_layer1.as_ref().map(|_| PLE_CONV_STATE_BYTES),
                    hc_bytes: HC_STREAM_BYTES,
                },
                qsa_compact.map(|(_, bytes, _)| bytes),
                qsa_compact.map_or(0, |(_, _, vlen)| vlen),
            );
            let pinned = if let Some(pos) = self
                .capture_pinned_pool
                .iter()
                .position(|b| b.len() >= spans.total)
            {
                self.capture_pinned_pool.swap_remove(pos)
            } else {
                if let Some(old) = self.capture_pinned_pool.pop() {
                    self.pinned_reaper.retire(old);
                }
                self.backend
                    .alloc_pinned_host_bytes(spans.total)
                    .context("alloc pinned capture buffer")?
            };
            let mut pinned = SanitizingCaptureBuf::new(pinned, sanitize);
            let stream = self.backend.raw_stream();
            let mut copies: Vec<(std::ops::Range<usize>, u64)> = Vec::with_capacity(50);
            let full_layers = self.layers.iter().filter_map(|l| match &l.attn {
                AttnGpu::Full(fa) => Some(fa),
                AttnGpu::Linear(_) => None,
            });
            let kv_regions = full_layers
                .enumerate()
                .map(|(i, fa)| (spans.full_k.start + i * kv_layer_bytes, spans.full_v.start + i * kv_layer_bytes, fa))
                .chain(mtp_fa.map(|fa| {
                    (
                        spans.mtp_k.as_ref().map_or(0, |r| r.start),
                        spans.mtp_v.as_ref().map_or(0, |r| r.start),
                        fa,
                    )
                }));
            for (k_at, v_at, fa) in kv_regions {
                copies.push((k_at..k_at + kv_data_bytes, fa.k_cache.device_ptr()));
                copies.push((v_at..v_at + kv_data_bytes, fa.v_cache.device_ptr()));
                if kv_scale_bytes > 0
                    && let (Some(ks), Some(vs)) = (&fa.k_scales, &fa.v_scales)
                {
                    copies.push((k_at + kv_data_bytes..k_at + kv_layer_bytes, ks.device_ptr()));
                    copies.push((v_at + kv_data_bytes..v_at + kv_layer_bytes, vs.device_ptr()));
                }
            }
            if let Some(ref r) = spans.mtp_last_hc {
                copies.push((r.clone(), self.scratch.last_hc_streams.device_ptr()));
            }
            copies.push((spans.ssm.clone(), self.active_ssm_pool_ptr()));
            copies.push((spans.conv.clone(), self.conv_state_pool.device_ptr()));
            if let (Some(r), Some(ple)) = (spans.ple_conv.as_ref(), self.ple_layer1.as_ref()) {
                copies.push((r.clone(), ple.conv_state.device_ptr()));
            }
            if let (Some(r), Some((qsa_ptr, _, _))) = (spans.qsa_pooled_k.as_ref(), qsa_compact) {
                copies.push((r.clone(), qsa_ptr));
            }
            let buf = pinned.as_mut();
            for (dst, src) in copies {
                if let Err(err) = self.mem_ops.memcpy_dtoh_async(&mut buf[dst], src, stream) {
                    // Copies already queued must land before the buffer is wiped and freed.
                    let _ = self.backend.synchronize();
                    return Err(err).context("DtoH live state capture");
                }
            }
            self.backend.synchronize()?;
            Ok((pinned, spans))
        }

        /// Joins only in-flight background L2 saves for `run_id` that can serve a strict prefix
        /// of `prompt_len` (plus non-blockingly reclaims any already-finished buffers), so
        /// unrelated concurrent requests and repeated same-length generic prompts never stall.
        pub(in crate::gpu_engine) fn finish_pending_session_save_for(&mut self, run_id: Option<&str>, prompt_len: usize) {
            for buf in self.session_saver.join_for_run_id_and_len(run_id, prompt_len) {
                super::push_pinned_buf_reaped(
                    &mut self.capture_pinned_pool,
                    buf,
                    SESSION_PINNED_POOL_MAX_IDLE,
                    &self.pinned_reaper,
                );
            }
        }

        /// Captures the live GPU state after `prompt_tokens` as a [`FrozenToolState`] (one pinned
        /// D2H batch + one sync). Used by `.q4state` baking.
        pub(in crate::gpu_engine) fn capture_live_state(
            &mut self,
            tool_id: &str,
            release: &str,
            prompt_tokens: &[i32],
            next_rope_pos: i32,
        ) -> Result<FrozenToolState> {
            let (pinned, spans) = self.capture_live_state_pinned_raw(prompt_tokens.len(), false)?;
            let num_full_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.attn, AttnGpu::Full(_)))
                .count();
            let state = RawCapturedSessionState {
                buf: &pinned,
                spans,
                tool_id: tool_id.to_string(),
                release: release.to_string(),
                prompt_tokens: prompt_tokens.to_vec(),
                next_rope_pos,
                kv_dtype: self.kv_cache_dtype,
                num_full_layers,
                num_linear_layers: self.layers.len() - num_full_layers,
                weights_fingerprint: self.weights_fingerprint,
            }
            .build_state();
            super::push_pinned_buf_reaped(
                &mut self.capture_pinned_pool,
                pinned.into_reusable(),
                SESSION_PINNED_POOL_MAX_IDLE,
                &self.pinned_reaper,
            );
            state
        }

        /// Uploads a `.q4state` payload into the 512 MiB multi-tool VRAM bank (evicting LRU tools
        /// only AFTER allocation, upload, and sync succeed so failed uploads never leak LRU bytes).
        pub(in crate::gpu_engine) fn ensure_tool_state_in_vram(
            &mut self,
            key: &ToolStateKey,
            state: &FrozenToolState,
        ) -> Result<Option<u64>> {
            if let Some(entry) = self.vram_tool_states.get(key) {
                self.vram_tool_lru.touch(key);
                return Ok(Some(entry.payload_dev.device_ptr()));
            }
            let payload = state.payload();
            if payload.len() > self.vram_tool_lru.budget_bytes() {
                return Ok(None);
            }
            let payload_dev = self
                .backend
                .alloc_device_bytes_raw(payload.len())
                .context("alloc VramToolState payload_dev")?;
            let need_realloc = self
                .restore_pinned_buf
                .as_ref()
                .is_none_or(|b| b.len() < payload.len());
            if need_realloc {
                if let Some(old) = self.restore_pinned_buf.take() {
                    self.pinned_reaper.retire(old);
                }
                let pinned = self
                    .backend
                    .alloc_pinned_host_bytes(payload.len())
                    .context("alloc pinned restore buffer")?;
                self.restore_pinned_buf = Some(pinned);
            }
            let pinned = self
                .restore_pinned_buf
                .as_mut()
                .expect("pinned restore buffer allocated");
            pinned.as_mut_slice()[..payload.len()].copy_from_slice(payload);
            let stream = self.backend.raw_stream();
            // SAFETY: Pinned host slice matches `payload_dev` bytes; synchronized immediately below.
            unsafe {
                self.backend.copy_htod_async_on_stream(
                    payload_dev.device_ptr(),
                    &pinned.as_slice()[..payload.len()],
                    stream,
                )?;
            }
            self.backend.synchronize()?;
            // Commit LRU accounting only after upload + sync succeeded.
            let evicted = self.vram_tool_lru.insert(key.clone(), payload.len());
            for old_key in evicted {
                self.vram_tool_states.remove(&old_key);
            }
            let ptr = payload_dev.device_ptr();
            self.vram_tool_states
                .insert(key.clone(), VramToolState { payload_dev });
            Ok(Some(ptr))
        }

        /// Restores a frozen `.q4state` snapshot into live GPU KV + recurrent pools.
        ///
        /// V7 Multi-Tool VRAM Bank:
        /// - When cached in `self.vram_tool_states` (512 MiB LRU bank holding all active tools),
        ///   restores purely via async GDDR7 `cuMemcpyDtoDAsync` (~0.02 ms recurrent-only when
        ///   same KV prefix is resident, ~0.04 ms full cross-tool switch, ZERO H2D, ZERO
        ///   `cuMemHostAlloc`, ZERO `backend.synchronize()`!).
        /// - On first access of a tool not yet in VRAM, uploads its payload into `vram_tool_states`
        ///   once (~1.2 ms) and restores from it immediately.
        pub fn restore_tool_state(&mut self, state: &FrozenToolState) -> Result<()> {
            self.check_snapshot_fits(state)?;
            let hdr = state.header();
            let (kv_data_bytes, kv_scale_bytes) =
                kv_layer_data_and_scale_bytes(hdr.prompt_token_len, hdr.kv_dtype);
            let kv_layer_bytes = kv_layer_snapshot_bytes(hdr.prompt_token_len, hdr.kv_dtype);

            self.backend.make_current()?;
            self.ensure_single_stream_kv_mapped(hdr.prompt_token_len)?;
            let stream = self.backend.raw_stream();
            let incoming_sig = VramKvPrefixSig::from_header(hdr);
            let key = incoming_sig.key.clone();

            if let Some(src_base) = self.ensure_tool_state_in_vram(&key, state)? {
                let recurrent_only =
                    plan_tool_restore(self.vram_kv_prefix_sig.as_ref(), &incoming_sig, true)
                        == ToolRestoreMode::RecurrentOnlyDtod;

                // 1. Always restore recurrent states into bank 0 (`ssm_pool_dual` bank 0 + conv + PLE).
                self.active_ssm_bank = 0;
                self.mem_ops.memcpy_dtod_async(
                    self.ssm_pool_ptr_for_bank(0),
                    src_base + hdr.ssm_bytes.offset as u64,
                    hdr.ssm_bytes.len,
                    stream,
                )?;
                self.mem_ops.memcpy_dtod_async(
                    self.conv_state_pool.device_ptr(),
                    src_base + hdr.conv_bytes.offset as u64,
                    hdr.conv_bytes.len,
                    stream,
                )?;
                if let Some(ref ple) = self.ple_layer1 {
                    let ple_span = hdr.ple_conv_bytes;
                    if hdr.has_ple_conv && ple_span.len == PLE_CONV_STATE_BYTES {
                        self.mem_ops.memcpy_dtod_async(
                            ple.conv_state.device_ptr(),
                            src_base + ple_span.offset as u64,
                            PLE_CONV_STATE_BYTES,
                            stream,
                        )?;
                    } else {
                        self.mem_ops.memset_zero_async(
                            ple.conv_state.device_ptr(),
                            PLE_CONV_STATE_BYTES,
                            stream,
                        )?;
                    }
                }

                // 2. When switching between tools in VRAM, copy all 10 full-attn K/V + MTP K/V
                //    purely via async GDDR7 DtoD (~20 us, zero synchronize!).
                if !recurrent_only {
                    self.vram_kv_prefix_sig = None;
                    let fk_base = hdr.full_k_bytes.offset;
                    let fv_base = hdr.full_v_bytes.offset;
                    let mut full_idx = 0usize;
                    for layer in &self.layers {
                        if let AttnGpu::Full(fa) = &layer.attn {
                            let off = full_idx * kv_layer_bytes;
                            self.mem_ops.memcpy_dtod_async(
                                fa.k_cache.device_ptr(),
                                src_base + (fk_base + off) as u64,
                                kv_data_bytes,
                                stream,
                            )?;
                            self.mem_ops.memcpy_dtod_async(
                                fa.v_cache.device_ptr(),
                                src_base + (fv_base + off) as u64,
                                kv_data_bytes,
                                stream,
                            )?;
                            if kv_scale_bytes > 0
                                && let (Some(ks), Some(vs)) = (&fa.k_scales, &fa.v_scales)
                            {
                                self.mem_ops.memcpy_dtod_async(
                                    ks.device_ptr(),
                                    src_base + (fk_base + off + kv_data_bytes) as u64,
                                    kv_scale_bytes,
                                    stream,
                                )?;
                                self.mem_ops.memcpy_dtod_async(
                                    vs.device_ptr(),
                                    src_base + (fv_base + off + kv_data_bytes) as u64,
                                    kv_scale_bytes,
                                    stream,
                                )?;
                            }
                            full_idx += 1;
                        }
                    }

                    if let Some(ref mtp) = self.mtp
                        && let AttnGpu::Full(fa) = &mtp.layer0.attn
                        && hdr.has_mtp_kv
                        && hdr.mtp_k_bytes.len == kv_layer_bytes
                        && hdr.mtp_v_bytes.len == kv_layer_bytes
                    {
                        let mk_base = hdr.mtp_k_bytes.offset;
                        let mv_base = hdr.mtp_v_bytes.offset;
                        self.mem_ops.memcpy_dtod_async(
                            fa.k_cache.device_ptr(),
                            src_base + mk_base as u64,
                            kv_data_bytes,
                            stream,
                        )?;
                        self.mem_ops.memcpy_dtod_async(
                            fa.v_cache.device_ptr(),
                            src_base + mv_base as u64,
                            kv_data_bytes,
                            stream,
                        )?;
                        if kv_scale_bytes > 0
                            && let (Some(ks), Some(vs)) = (&fa.k_scales, &fa.v_scales)
                        {
                            self.mem_ops.memcpy_dtod_async(
                                ks.device_ptr(),
                                src_base + (mk_base + kv_data_bytes) as u64,
                                kv_scale_bytes,
                                stream,
                            )?;
                            self.mem_ops.memcpy_dtod_async(
                                vs.device_ptr(),
                                src_base + (mv_base + kv_data_bytes) as u64,
                                kv_scale_bytes,
                                stream,
                            )?;
                        }
                    }
                    self.vram_kv_prefix_sig = Some(incoming_sig);
                }

                self.cur_pos = hdr.prompt_token_len as i32;
                self.mtp_kv_valid_len =
                    if hdr.has_mtp_kv && hdr.mtp_last_hc_bytes.len == HC_STREAM_BYTES {
                        hdr.prompt_token_len
                    } else {
                        0
                    };
                // Restore persisted BF16 QSA indexer pooled_k when present so sparse QSA stays
                // active instead of falling back to dense O(N^2) prefill.
                let qsa_restored = if hdr.qsa_valid_len > 0 && hdr.qsa_pooled_k_bytes.len > 0 {
                    let clamped_valid = hdr.qsa_valid_len.min(hdr.prompt_token_len);
                    self.restore_qsa_pooled_k_from_dev(
                        src_base + hdr.qsa_pooled_k_bytes.offset as u64,
                        hdr.qsa_pooled_k_bytes.len,
                        clamped_valid,
                    )?
                } else {
                    false
                };
                if !qsa_restored {
                    self.invalidate_qsa();
                }
                self.next_rope_pos = hdr.next_rope_pos;
                self.vram_state_clean_key = Some(key.clone());
                self.live_single_prefix = None;
            self.live_single_prefix = None;
                if let Some(ref mut bank) = self.tool_state_bank {
                    bank.mark_active_vram(key);
                }
                return Ok(());
            }

            // Fallback for oversized snapshots exceeding the 512 MiB VRAM bank budget.
            self.vram_kv_prefix_sig = None;
            self.upload_snapshot_from_host(state)?;
            self.vram_kv_prefix_sig = Some(incoming_sig);
            self.vram_state_clean_key = Some(key.clone());
            self.live_single_prefix = None;
            if let Some(ref mut bank) = self.tool_state_bank {
                bank.mark_active_vram(key);
            }
            Ok(())
        }

        /// Rejects a snapshot whose dtype or tensor sizes do not match this engine's pools.
        pub(in crate::gpu_engine) fn check_snapshot_fits(&self, state: &FrozenToolState) -> Result<()> {
            let hdr = state.header();
            if hdr.kv_dtype != self.kv_cache_dtype {
                bail!(
                    "snapshot kv_dtype {:?} does not match engine kv_dtype {:?}",
                    hdr.kv_dtype,
                    self.kv_cache_dtype
                );
            }
            if hdr.prompt_token_len >= self.config.max_seq_len {
                bail!(
                    "snapshot prompt_token_len {} >= max_seq_len {}",
                    hdr.prompt_token_len,
                    self.config.max_seq_len
                );
            }
            if state.ssm().len() != self.ssm_bank_bytes {
                bail!(
                    "snapshot ssm bytes {} != pool bytes {}",
                    state.ssm().len(),
                    self.ssm_bank_bytes
                );
            }
            if state.conv().len() != self.conv_state_pool.bytes() {
                bail!(
                    "snapshot conv bytes {} != pool bytes {}",
                    state.conv().len(),
                    self.conv_state_pool.bytes()
                );
            }

            let kv_layer_bytes = kv_layer_snapshot_bytes(hdr.prompt_token_len, hdr.kv_dtype);
            let expected_full_kv = hdr.num_full_layers * kv_layer_bytes;
            if state.full_k().len() != expected_full_kv || state.full_v().len() != expected_full_kv
            {
                bail!(
                    "snapshot full KV length mismatch: k={}, v={}, expected={expected_full_kv}",
                    state.full_k().len(),
                    state.full_v().len()
                );
            }
            Ok(())
        }

        /// Deepest L2 checkpoint for this prompt, decoded and checked against the live engine
        /// (exact token prefix + state layout). Lookup or decode failures only log: the request
        /// then prefills normally.
        pub(in crate::gpu_engine) fn lookup_session_state(
            &mut self,
            sp: &SessionPrefix<'_>,
            tokens: &[i32],
            compat: &SnapshotCompatCtx<'_>,
        ) -> Option<FrozenToolState> {
            // Only wait for an in-flight save belonging to THIS conversation's tag, never unrelated bursts.
            let join_tag = sp
                .contract
                .run_id
                .as_deref()
                .map(|rid| session_save_tag(rid, tokens));
            self.finish_pending_session_save_for(join_tag.as_deref(), tokens.len());
            if let Some(key) = sp.blind_key {
                // Blind mode never reads the plaintext store; any failure is a cold miss.
                let opened = self.blind_cache.open_checkpoint(
                    key,
                    sp.contract.as_ref(),
                    sp.cache_turn,
                    BlindPrefix {
                        tokens,
                        image_hashes: &sp.image_hashes,
                        mrope_positions: &sp.mrope,
                    },
                    unix_now_secs(),
                );
                return match opened {
                    Ok(state) => snapshot_state_is_compatible(state.header(), compat).then_some(state),
                    Err(err) => {
                        debug!(error = %err, "blind L2 checkpoint miss");
                        None
                    }
                };
            }
            // Look up metadata under `session_caches` lock, then execute any SSD file read +
            // hardware CRC32C verification OUTSIDE the lock so concurrent requests never stall.
            let step = match lock_session_caches(&self.session_caches).restore_checkpoint_no_io(
                sp.contract.as_ref(),
                tokens,
                &sp.image_hashes,
                &sp.mrope,
            ) {
                Ok(step) => step?,
                Err(err) => {
                    warn!(error = %err, "L2 session checkpoint lookup failed");
                    return None;
                }
            };
            // Scheduler restore-vs-recompute gate: skip copying a 30+ MiB SSM+KV checkpoint
            // when the reusable prefix is shorter than `min_restore_tokens`.
            let matched_depth = match &step {
                qwen4_cache::ttl_session_cache::LookupStep::Hit(h) => h.depth,
                qwen4_cache::ttl_session_cache::LookupStep::NeedSsdRead(pending) => pending.depth,
            };
            if !should_restore_session_prefix(matched_depth, self.wave3c.min_restore_tokens) {
                return None;
            }
            let hit = match step {
                qwen4_cache::ttl_session_cache::LookupStep::Hit(h) => h,
                qwen4_cache::ttl_session_cache::LookupStep::NeedSsdRead(pending) => {
                    match qwen4_cache::ttl_session_cache::ConversationCheckpointStore::execute_ssd_read(&pending) {
                        Ok(h) => h,
                        Err(err) => {
                            warn!(error = %err, "L2 session checkpoint SSD read failed");
                            return None;
                        }
                    }
                }
            };
            let state = match super::decode_session_payload_ephemeral(&hit.payload) {
                Ok(state) => state,
                Err(err) => {
                    warn!(error = %err, depth = hit.depth, "corrupt L2 session checkpoint");
                    return None;
                }
            };
            (state.header().prompt_token_len == hit.depth
                && state.matches_prefix(tokens)
                && snapshot_state_is_compatible(state.header(), compat))
            .then_some(state)
        }

        /// Depth of the deepest L2 checkpoint for this prompt (`None` when there is none), after
        /// joining an in-flight save for the same run ID, as [`Self::lookup_session_state`] does.
        /// Answered from the checkpoint index alone, so it reads no checkpoint file; the restore
        /// that follows reads the winner once. Blind runs report `None`: learning the depth would
        /// mean decrypting the whole checkpoint, and an unknown depth only costs L1 sharing, never
        /// correctness.
        pub(in crate::gpu_engine) fn session_checkpoint_depth(&mut self, sp: &SessionPrefix<'_>, tokens: &[i32]) -> Option<usize> {
            if sp.blind_key.is_some() {
                return None;
            }
            let join_tag = sp
                .contract
                .run_id
                .as_deref()
                .map(|rid| session_save_tag(rid, tokens));
            self.finish_pending_session_save_for(join_tag.as_deref(), tokens.len());
            lock_session_caches(&self.session_caches).checkpoint_depth(
                sp.contract.as_ref(),
                tokens,
                &sp.image_hashes,
                &sp.mrope,
            )
        }

        /// Uploads an L2 checkpoint into the live pools. It is not a tool snapshot, so the VRAM
        /// tool bank's "clean state" markers are cleared.
        pub(in crate::gpu_engine) fn restore_session_state(&mut self, state: &FrozenToolState) -> Result<()> {
            self.check_snapshot_fits(state)?;
            self.vram_kv_prefix_sig = None;
            self.vram_state_clean_key = None;
            self.live_single_prefix = None;
            if let Some(ref mut bank) = self.tool_state_bank {
                bank.clear_active_vram();
            }
            self.upload_snapshot_from_host(state)
        }

        /// Captures the post-prefill state of `tokens` (one pinned D2H batch + one sync on the
        /// decode thread) and hands building, encoding and storing the L2 checkpoint at depth
        /// `tokens.len()` to the background saver, so decode resumes right away. The next
        /// lookup, save, or engine drop joins it first. Failures only log.
        pub(in crate::gpu_engine) fn save_session_state(&mut self, sp: &SessionPrefix<'_>, tokens: &[i32]) {
            let Some(run_id) = sp.contract.run_id.as_deref() else {
                return;
            };
            let (buf, spans) = match self.capture_live_state_pinned_raw(tokens.len(), sp.blind_key.is_some()) {
                Ok(captured) => captured,
                Err(err) => {
                    warn!(error = %err, "failed to capture L2 session checkpoint");
                    return;
                }
            };
            if let Some(write) = dflash2_session_ring_write(
                &self.run_fence,
                sp.contract.as_ref(),
                sp.blind_key.is_some(),
                tokens,
                &sp.image_hashes,
                &sp.mrope,
                Instant::now(),
            ) && let Err(err) = self.dflash2_snapshot_ring(write)
            {
                warn!(error = %err, "failed to snapshot the DFlash2 ring");
            }
            let num_full_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.attn, AttnGpu::Full(_)))
                .count();
            let run_id_owned = run_id.to_string();
            let job = SessionSaveJob {
                raw: RawCapturedSessionState {
                    buf,
                    spans,
                    tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
                    release: run_id_owned.clone(),
                    prompt_tokens: tokens.to_vec(),
                    next_rope_pos: self.next_rope_pos,
                    kv_dtype: self.kv_cache_dtype,
                    num_full_layers,
                    num_linear_layers: self.layers.len() - num_full_layers,
                    weights_fingerprint: self.weights_fingerprint,
                },
                contract: sp.contract.as_ref().clone(),
                // A turn-boundary checkpoint is shorter than the prompt: key it on its own rows.
                image_hashes: sp
                    .image_hashes
                    .iter()
                    .filter(|(pos, _)| *pos < tokens.len())
                    .cloned()
                    .collect(),
                mrope: sp.mrope[..tokens.len().min(sp.mrope.len())].to_vec(),
            };
            let caches = Arc::clone(&self.session_caches);
            let blind = sp
                .blind_key
                .map(|key| (Arc::clone(&self.blind_cache), key.clone(), sp.cache_turn));
            let save_tag = session_save_tag(&run_id_owned, tokens);
            let reclaimed =
                self.session_saver
                    .spawn_tagged_with_depth(Some(save_tag), tokens.len(), move || {
                        let target = blind.as_ref().map(|(cache, key, turn)| (&**cache, key, *turn));
                        run_session_save_and_recycle(&caches, target, job)
                    });
            for buf in reclaimed {
                super::push_pinned_buf_reaped(
                    &mut self.capture_pinned_pool,
                    buf,
                    SESSION_PINNED_POOL_MAX_IDLE,
                    &self.pinned_reaper,
                );
            }
        }

        /// Captures the exact continuation state (KV + SSM + conv + PLE + QSA + DFlash2 ring) of a
        /// tenant-scoped non-ZDR leading system+tools prefix into `static_prefix_cache` AND
        /// `unified_radix_cache`, gated by `run_fence` + `!final_turn` and carrying per-run claims
        /// so `DELETE /v1/cache/run/{id}` purges both entries and their DFlash2 ring snapshots.
        pub(in crate::gpu_engine) fn save_static_prefix_state(
            &mut self,
            ext: &GenerateRequestExt,
            tenant_id: Option<&str>,
            tokens: &[i32],
            ttl_secs: u64,
        ) {
            if ttl_secs == 0 || ext.final_turn {
                return;
            }
            let (run_id, run_gen) = match ext.contract.as_ref() {
                Some(c) => (c.run_id.as_deref(), c.run_generation),
                None => (ext.generic_run_id.as_deref(), ext.run_generation),
            };
            if let Some(rid) = run_id
                && !self.run_fence.admits(tenant_id.unwrap_or(""), rid, run_gen)
            {
                return;
            }
            let (buf, spans) = match self.capture_live_state_pinned_raw(tokens.len(), false) {
                Ok(captured) => captured,
                Err(err) => {
                    warn!(error = %err, "failed to capture static system prefix state");
                    return;
                }
            };
            let run_claims: Vec<String> = run_id.map(|r| vec![r.to_string()]).unwrap_or_default();
            let write = Dflash2RingWrite {
                id: dflash2_static_prefix_ring_id(tenant_id, tokens),
                allow_host_spill: true,
                expires_at: Some(Instant::now() + std::time::Duration::from_secs(ttl_secs)),
                run_claims,
            };
            if let Err(err) = self.dflash2_snapshot_ring(write) {
                warn!(error = %err, "failed to snapshot DFlash2 ring for static system prefix");
            }
            let num_full_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.attn, AttnGpu::Full(_)))
                .count();
            let raw = RawCapturedSessionState {
                buf,
                spans,
                tool_id: "auto_static_system".to_string(),
                release: "runtime".to_string(),
                prompt_tokens: tokens.to_vec(),
                next_rope_pos: self.next_rope_pos,
                kv_dtype: self.kv_cache_dtype,
                num_full_layers,
                num_linear_layers: self.layers.len() - num_full_layers,
                weights_fingerprint: self.weights_fingerprint,
            };
            match raw.build_state() {
                Ok(state) => {
                    let state = Arc::new(state);
                    let now = Instant::now();
                    self.static_prefix_cache.insert_with_run(
                        tenant_id,
                        run_id,
                        tokens,
                        Arc::clone(&state),
                        now,
                        ttl_secs,
                    );
                    let aligned_pages = tokens.len() / qwen4_core::DEFAULT_PAGE_SIZE;
                    if aligned_pages > 0 {
                        let page_ids: Vec<u32> = (0..aligned_pages as u32).collect();
                        let _ = self.unified_radix_cache.insert(
                            (tenant_id, run_id),
                            tokens,
                            page_ids,
                            state,
                            now,
                            ttl_secs,
                        );
                    }
                    info!(depth = tokens.len(), "cached compute-skipping static system prefix state");
                }
                Err(err) => {
                    warn!(error = %err, "failed to build static system prefix FrozenToolState");
                }
            }
            super::push_pinned_buf_reaped(
                &mut self.capture_pinned_pool,
                raw.buf.into_reusable(),
                SESSION_PINNED_POOL_MAX_IDLE,
                &self.pinned_reaper,
            );
        }

        /// Captures the live single-stream continuation state at `spec.tokens.len()` into
        /// `static_prefix_cache` (when `save_static`), `unified_radix_cache` (when `save_radix`
        /// and `tokens.len()` is a multiple of 16 tokens), and `draft_resident_pool` (when
        /// `session_id` is present so concurrent typing sessions never wipe each other), while
        /// retaining `spec.run_id` deletion claims and blocking writes for deleted runs.
        pub(in crate::gpu_engine) fn capture_ws_prefix_checkpoint(
            &mut self,
            spec: &super::WsPrefixCheckpointSpec<'_>,
        ) -> bool {
            if spec.tokens.is_empty() || spec.ttl_secs == 0 {
                return false;
            }
            if !super::ws_checkpoint_run_admitted(
                &self.run_fence,
                spec.tenant_id,
                spec.run_id,
                spec.run_generation,
            ) {
                return false;
            }
            let (buf, spans) = match self.capture_live_state_pinned_raw(spec.tokens.len(), false) {
                Ok(captured) => captured,
                Err(err) => {
                    warn!(error = %err, "failed to capture WS prefix checkpoint");
                    return false;
                }
            };
            let run_claims: Vec<String> = spec
                .run_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .into_iter()
                .collect();
            let write = Dflash2RingWrite {
                id: dflash2_static_prefix_ring_id(spec.tenant_id, spec.tokens),
                allow_host_spill: true,
                expires_at: Some(Instant::now() + std::time::Duration::from_secs(spec.ttl_secs)),
                run_claims,
            };
            if let Err(err) = self.dflash2_snapshot_ring(write) {
                warn!(error = %err, "failed to snapshot DFlash2 ring for WS prefix");
            }
            let num_full_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.attn, AttnGpu::Full(_)))
                .count();
            let raw = RawCapturedSessionState {
                buf,
                spans,
                tool_id: "ws_prefill".to_string(),
                release: "runtime".to_string(),
                prompt_tokens: spec.tokens.to_vec(),
                next_rope_pos: spec.tokens.len() as i32,
                kv_dtype: self.kv_cache_dtype,
                num_full_layers,
                num_linear_layers: self.layers.len() - num_full_layers,
                weights_fingerprint: self.weights_fingerprint,
            };
            let mut saved = false;
            match raw.build_state() {
                Ok(state) => {
                    let state = Arc::new(state);
                    let now = Instant::now();
                    if spec.save_static {
                        self.static_prefix_cache.insert_with_run(
                            spec.tenant_id,
                            spec.run_id,
                            spec.tokens,
                            Arc::clone(&state),
                            now,
                            spec.ttl_secs,
                        );
                        saved = true;
                    }
                    if spec.save_draft_resident
                        && let Some(sid) = spec.session_id.filter(|s| !s.is_empty())
                    {
                        let _evicted = self.draft_resident_pool.upsert_with_run(
                            (spec.tenant_id, spec.run_id, sid),
                            spec.tokens,
                            Arc::clone(&state),
                            now,
                            spec.ttl_secs,
                        );
                        saved = true;
                    }
                    if spec.save_radix
                        && spec.tokens.len() >= qwen4_core::DEFAULT_PAGE_SIZE
                        && spec.tokens.len().is_multiple_of(qwen4_core::DEFAULT_PAGE_SIZE)
                    {
                        let aligned_pages = spec.tokens.len() / qwen4_core::DEFAULT_PAGE_SIZE;
                        let page_ids: Vec<u32> = (0..aligned_pages as u32).collect();
                        let _ = self.unified_radix_cache.insert(
                            (spec.tenant_id, spec.run_id),
                            spec.tokens,
                            page_ids,
                            state,
                            now,
                            spec.ttl_secs,
                        );
                        saved = true;
                    }
                }
                Err(err) => {
                    warn!(error = %err, "failed to build WS prefix FrozenToolState");
                }
            }
            super::push_pinned_buf_reaped(
                &mut self.capture_pinned_pool,
                raw.buf.into_reusable(),
                SESSION_PINNED_POOL_MAX_IDLE,
                &self.pinned_reaper,
            );
            saved
        }

        /// Flushes unexpired shared static prefixes into `--state-dir` (`ToolStateBank`) so the
        /// next serverless cold wake reloads them in parallel with `.q4bin` streaming.
        pub fn hibernate_caches(&mut self) -> super::HibernateStats {
            let Some(ref mut bank) = self.tool_state_bank else {
                return super::HibernateStats::default();
            };
            let stats = super::hibernate_static_cache_to_bank(
                &self.static_prefix_cache,
                bank,
                Instant::now(),
            );
            info!(
                persisted = stats.persisted_states,
                skipped = stats.skipped_states,
                failed = stats.failed_states,
                elapsed_ms = format_args!("{:.1}", stats.elapsed_ms),
                "hibernated shared static prefix snapshots to --state-dir"
            );
            stats
        }

        /// Uploads a snapshot from host memory through the pinned staging buffer into the live
        /// KV / SSM bank 0 / conv / PLE / QSA pools and sets `cur_pos` / `next_rope_pos`.
        pub(in crate::gpu_engine) fn upload_snapshot_from_host(&mut self, state: &FrozenToolState) -> Result<()> {
            let hdr = state.header();
            self.backend.make_current()?;
            self.ensure_single_stream_kv_mapped(hdr.prompt_token_len)?;
            let payload = state.payload();
            let mut staging = match self.restore_pinned_buf.take() {
                Some(buf) if buf.len() >= payload.len() => buf,
                old => {
                    if let Some(old_buf) = old {
                        self.pinned_reaper.retire(old_buf);
                    }
                    self.backend
                        .alloc_pinned_host_bytes(payload.len())
                        .context("alloc pinned restore buffer")?
                }
            };
            let uploaded = upload_via_staging(&mut staging, payload, state.zeroizes_on_drop(), |staged| {
                let copied = self.upload_snapshot_sections(hdr, staged);
                if copied.is_err() {
                    // Copies already queued must finish reading the staging buffer first.
                    let _ = self.backend.synchronize();
                }
                copied
            });
            self.restore_pinned_buf = Some(staging);
            let qsa_restored = uploaded?;
            self.cur_pos = hdr.prompt_token_len as i32;
            self.mtp_kv_valid_len =
                if hdr.has_mtp_kv && hdr.mtp_last_hc_bytes.len == HC_STREAM_BYTES {
                    hdr.prompt_token_len
                } else {
                    0
                };
            if !qsa_restored {
                self.invalidate_qsa();
            }
            self.next_rope_pos = hdr.next_rope_pos;
            Ok(())
        }

        /// Copies every snapshot section of `pinned_slice` (the staged payload) into the live
        /// pools and synchronizes. Returns `true` when QSA `pooled_k` was restored.
        pub(in crate::gpu_engine) fn upload_snapshot_sections(
            &mut self,
            hdr: &qwen4_cache::StateSnapshotHeader,
            pinned_slice: &[u8],
        ) -> Result<bool> {
            let (kv_data_bytes, kv_scale_bytes) =
                kv_layer_data_and_scale_bytes(hdr.prompt_token_len, hdr.kv_dtype);
            let kv_layer_bytes = kv_layer_snapshot_bytes(hdr.prompt_token_len, hdr.kv_dtype);
            let stream = self.backend.raw_stream();
            let ssm_bank0_ptr = self.ssm_pool_ptr_for_bank(0);

            let ssm_span = hdr.ssm_bytes;
            let conv_span = hdr.conv_bytes;
            // SAFETY: Validated sizes match device allocations; synchronized before function exit.
            self.active_ssm_bank = 0;
            unsafe {
                self.backend.copy_htod_async_on_stream(
                    ssm_bank0_ptr,
                    &pinned_slice[ssm_span.offset..ssm_span.offset + ssm_span.len],
                    stream,
                )?;
                self.backend.copy_htod_async_on_stream(
                    self.conv_state_pool.device_ptr(),
                    &pinned_slice[conv_span.offset..conv_span.offset + conv_span.len],
                    stream,
                )?;
            }
            if let Some(ref ple) = self.ple_layer1 {
                let ple_span = hdr.ple_conv_bytes;
                if hdr.has_ple_conv && ple_span.len == PLE_CONV_STATE_BYTES {
                    // SAFETY: Size matches `PLE_CONV_STATE_BYTES`; synchronized below.
                    unsafe {
                        self.backend.copy_htod_async_on_stream(
                            ple.conv_state.device_ptr(),
                            &pinned_slice[ple_span.offset..ple_span.offset + ple_span.len],
                            stream,
                        )?;
                    }
                } else {
                    self.mem_ops.memset_zero_async(
                        ple.conv_state.device_ptr(),
                        PLE_CONV_STATE_BYTES,
                        stream,
                    )?;
                }
            }
            let fk_base = hdr.full_k_bytes.offset;
            let fv_base = hdr.full_v_bytes.offset;
            let mut full_idx = 0usize;
            for layer in &self.layers {
                if let AttnGpu::Full(fa) = &layer.attn {
                    let off = full_idx * kv_layer_bytes;
                    // SAFETY: Validated bounds inside `pinned_slice` and `fa.{k,v}_cache`.
                    unsafe {
                        self.backend.copy_htod_async_on_stream(
                            fa.k_cache.device_ptr(),
                            &pinned_slice[fk_base + off..fk_base + off + kv_data_bytes],
                            stream,
                        )?;
                        self.backend.copy_htod_async_on_stream(
                            fa.v_cache.device_ptr(),
                            &pinned_slice[fv_base + off..fv_base + off + kv_data_bytes],
                            stream,
                        )?;
                        if kv_scale_bytes > 0
                            && let (Some(ks), Some(vs)) = (&fa.k_scales, &fa.v_scales)
                        {
                            self.backend.copy_htod_async_on_stream(
                                ks.device_ptr(),
                                &pinned_slice
                                    [fk_base + off + kv_data_bytes..fk_base + off + kv_layer_bytes],
                                stream,
                            )?;
                            self.backend.copy_htod_async_on_stream(
                                vs.device_ptr(),
                                &pinned_slice
                                    [fv_base + off + kv_data_bytes..fv_base + off + kv_layer_bytes],
                                stream,
                            )?;
                        }
                    }
                    full_idx += 1;
                }
            }
            if let Some(ref mtp) = self.mtp
                && let AttnGpu::Full(fa) = &mtp.layer0.attn
                && hdr.has_mtp_kv
                && hdr.mtp_k_bytes.len == kv_layer_bytes
                && hdr.mtp_v_bytes.len == kv_layer_bytes
            {
                let mk_base = hdr.mtp_k_bytes.offset;
                let mv_base = hdr.mtp_v_bytes.offset;
                // SAFETY: Validated bounds inside `pinned_slice` and MTP KV allocations.
                unsafe {
                    self.backend.copy_htod_async_on_stream(
                        fa.k_cache.device_ptr(),
                        &pinned_slice[mk_base..mk_base + kv_data_bytes],
                        stream,
                    )?;
                    self.backend.copy_htod_async_on_stream(
                        fa.v_cache.device_ptr(),
                        &pinned_slice[mv_base..mv_base + kv_data_bytes],
                        stream,
                    )?;
                    if kv_scale_bytes > 0
                        && let (Some(ks), Some(vs)) = (&fa.k_scales, &fa.v_scales)
                    {
                        self.backend.copy_htod_async_on_stream(
                            ks.device_ptr(),
                            &pinned_slice[mk_base + kv_data_bytes..mk_base + kv_layer_bytes],
                            stream,
                        )?;
                        self.backend.copy_htod_async_on_stream(
                            vs.device_ptr(),
                            &pinned_slice[mv_base + kv_data_bytes..mv_base + kv_layer_bytes],
                            stream,
                        )?;
                    }
                }
            }
            let mut qsa_restored = false;
            if hdr.qsa_valid_len > 0 && hdr.qsa_pooled_k_bytes.len > 0 {
                let qspan = hdr.qsa_pooled_k_bytes;
                if qspan.offset + qspan.len <= pinned_slice.len() {
                    let cur_cap = self.qsa_compact_scratch.as_ref().map_or(0, DeviceBuffer::bytes);
                    if cur_cap < qspan.len {
                        let alloc_bytes = qspan.len.div_ceil(4096) * 4096;
                        self.qsa_compact_scratch = Some(
                            self.backend
                                .alloc_device_bytes_raw(alloc_bytes)
                                .context("alloc qsa_compact_scratch for restore")?,
                        );
                    }
                    if let Some(ref scratch_qsa) = self.qsa_compact_scratch {
                        let dst_ptr = scratch_qsa.device_ptr();
                        // SAFETY: Validated bounds inside `pinned_slice` and `qsa_compact_scratch`.
                        unsafe {
                            self.backend.copy_htod_async_on_stream(
                                dst_ptr,
                                &pinned_slice[qspan.offset..qspan.offset + qspan.len],
                                stream,
                            )?;
                        }
                        qsa_restored = self.restore_qsa_pooled_k_from_dev(
                            dst_ptr,
                            qspan.len,
                            hdr.qsa_valid_len.min(hdr.prompt_token_len),
                        )?;
                    }
                }
            }

            self.backend.synchronize()?;
            Ok(qsa_restored)
        }
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {
    pub(in crate::gpu_engine) use super::cuda_part::*;
}
