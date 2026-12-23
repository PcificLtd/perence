
use qwen4_core::KvCacheDType;
use qwen4_weights::EngramCachePolicy;

use crate::qwen4_vision::PreprocessedImage;
use super::config_and_types::*;
use super::scheduler::*;
use super::spec_and_grammar::*;

#[derive(Debug)]
pub(in crate::gpu_engine) struct StaticPrefixEntry<T> {
    pub(in crate::gpu_engine) tenant_id: Option<String>,
    pub(in crate::gpu_engine) key: (usize, u64),
    pub(in crate::gpu_engine) tokens: Vec<i32>,
    pub(in crate::gpu_engine) value: T,
    pub(in crate::gpu_engine) expires_at: std::time::Instant,
    pub(in crate::gpu_engine) last_used: u64,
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

    pub fn prune_expired(&mut self, now: std::time::Instant) -> usize {
        let before = self.entries.len();
        self.entries.retain_mut(|e| {
            e.run_claims.retain(|(_, exp)| *exp > now);
            e.expires_at > now
        });
        before - self.entries.len()
    }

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

    pub fn release_run(&mut self, tenant_id: &str, run_id: &str) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| {
            !(e.tenant_id.as_deref().unwrap_or("__generic__") == tenant_id
                && e.run_id.as_deref() == Some(run_id))
        });
        before - self.entries.len()
    }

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

#[cfg(feature = "cuda")]
const HOST_SNAPSHOT_NO_KV_PAGE_ID: u32 = u32::MAX;

#[inline]
fn normalize_radix_tenant(tenant_id: Option<&str>) -> &str {
    match tenant_id.map(str::trim) {
        Some(t) if !t.is_empty() => t,
        _ => "__generic__",
    }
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

    #[cfg(test)]
    pub(in crate::gpu_engine) fn total_radix_pages(&self) -> usize {
        self.trees.values().map(|t| t.cached_pages()).sum()
    }

    fn prune_checkpoint_from_tree(&mut self, ssm_id: u32, ckpt: &UnifiedRadixCheckpoint<S>) {
        let token_u32: Vec<u32> = ckpt.prefix_tokens.iter().map(|&t| t as u32).collect();
        let page_hashes = qwen4_cache::radix::compute_page_hashes(&token_u32, self.page_size);
        let tenant_key = ckpt.tenant_id.clone();
        let mut drop_tree = false;
        if let Some(tree) = self.trees.get_mut(&tenant_key) {
            let _ = tree.remove_prefix_metadata_only(
                &page_hashes,
                qwen4_cache::ssm_pool::SsmSlotId(ssm_id),
            );
            drop_tree = tree.cached_pages() == 0 && tree.cached_ssm_checkpoints() == 0;
        }
        if drop_tree {
            self.trees.remove(&tenant_key);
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

    pub fn insert(
        &mut self,
        scope: (Option<&str>, Option<&str>),
        prompt_tokens: &[i32],
        kv_pages: Vec<u32>,
        ssm_slot_data: S,
        now: std::time::Instant,
        ttl_secs: u64,
    ) -> Option<(u32, UnifiedRadixCheckpoint<S>)> {
        let (raw_tenant_id, run_id) = scope;
        let tenant_key = Some(normalize_radix_tenant(raw_tenant_id).to_string());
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
                evicted = self.checkpoints.remove(&vid).map(|c| {
                    self.prune_checkpoint_from_tree(vid, &c);
                    (vid, c)
                });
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
            .entry(tenant_key.clone())
            .or_insert_with(|| {
                qwen4_cache::radix::HybridRadixTree::new(
                    self.page_size,
                    self.page_size * self.max_nodes_per_tenant.clamp(1, 128),
                )
                .expect("valid HybridRadixTree config")
            });
        let _ = tree.insert_prefix_metadata_only(
            &page_hashes,
            &page_ids,
            Some(qwen4_cache::ssm_pool::SsmSlotId(ssm_id)),
        );

        self.checkpoints.insert(
            ssm_id,
            UnifiedRadixCheckpoint {
                tenant_id: tenant_key,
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

    pub fn lookup_longest(
        &mut self,
        tenant_id: Option<&str>,
        prompt_tokens: &[i32],
        now: std::time::Instant,
    ) -> Option<UnifiedRadixHit<'_, S>> {
        self.lookup_longest_inner(tenant_id, prompt_tokens, now, false)
    }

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
        let norm_tenant = normalize_radix_tenant(tenant_id);
        let tenant_key = Some(norm_tenant.to_string());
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
                self.checkpoints
                    .iter()
                    .filter(|(_, c)| {
                        normalize_radix_tenant(c.tenant_id.as_deref()) == norm_tenant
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
        let mut removed = Vec::with_capacity(doomed.len());
        for id in doomed {
            if let Some(c) = self.checkpoints.remove(&id) {
                self.prune_checkpoint_from_tree(id, &c);
                removed.push((id, c));
            }
        }
        removed
    }

    pub fn release_run(
        &mut self,
        tenant_id: &str,
        run_id: &str,
    ) -> Vec<(u32, UnifiedRadixCheckpoint<S>)> {
        let norm_tenant = normalize_radix_tenant(Some(tenant_id));
        let doomed: Vec<u32> = self
            .checkpoints
            .iter_mut()
            .filter_map(|(&id, c)| {
                if normalize_radix_tenant(c.tenant_id.as_deref()) != norm_tenant
                    || c.run_claims.is_empty()
                {
                    return None;
                }
                if !c.run_claims.iter().any(|(r, _)| r == run_id) {
                    return None;
                }
                c.run_claims.retain(|(r, _)| r != run_id);
                c.run_claims.is_empty().then_some(id)
            })
            .collect();
        let mut removed = Vec::with_capacity(doomed.len());
        for id in doomed {
            if let Some(c) = self.checkpoints.remove(&id) {
                self.prune_checkpoint_from_tree(id, &c);
                removed.push((id, c));
            }
        }
        removed
    }
}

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

#[derive(Debug, Default)]
pub struct DynamicShortlistAppendix {
    pub(in crate::gpu_engine) base: std::collections::HashSet<i32>,
    pub(in crate::gpu_engine) base_len: usize,
    pub(in crate::gpu_engine) slots: std::collections::BTreeMap<usize, Vec<i32>>,
    pub(in crate::gpu_engine) table: Vec<i32>,
    pub(in crate::gpu_engine) dirty: bool,
}

impl VisionCachePolicy {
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

    pub fn admitted_by(&self, fence: &qwen4_cache::RunDeletionFence) -> bool {
        match (self.tenant.as_deref(), self.run_id.as_deref()) {
            (Some(t), Some(r)) => fence.admits(t, r, self.run_generation),
            _ => true,
        }
    }
}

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

    pub fn take_prefix_pins(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.prefix_pins)
    }

    pub fn take_device_images(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.device_images)
    }

    pub fn take_static_prefixes(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.static_prefixes)
    }

    pub fn pending_len(&self) -> usize {
        self.prefix_pins.len() + self.device_images.len() + self.static_prefixes.len()
    }
}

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
        "moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a",
        "moe_w4a4_tma_down_reduce_m16_v34_sm120",
        "moe_w4a4_tma_down_reduce_v34_sm120",
        "moe_nvfp4_down_atomic_pair_pro6000_sm120a",
        "moe_nvfp4_down_projected_pro6000_sm120a",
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

#[derive(Debug, Clone)]
pub struct RunScopedCacheHandles {
    pub vision: std::sync::Arc<std::sync::Mutex<qwen4_cache::ttl_session_cache::VisionCacheStore>>,
    pub run_deletions: std::sync::Arc<std::sync::Mutex<PendingRunDeletions>>,
}

pub fn lock_run_scoped<T>(lock: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Debug)]
pub struct EngineSessionCaches {
    pub(in crate::gpu_engine) checkpoints: qwen4_cache::ttl_session_cache::ConversationCheckpointStore,
    pub(in crate::gpu_engine) run_scoped: RunScopedCacheHandles,
    pub(in crate::gpu_engine) session_patterns: std::sync::Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>>,
    pub(in crate::gpu_engine) draft_ring_purges: std::sync::Arc<Dflash2RingPurgeQueue>,
    pub(in crate::gpu_engine) run_fence: std::sync::Arc<qwen4_cache::RunDeletionFence>,
    pub(in crate::gpu_engine) weights_fingerprint: u64,
}

impl EngineSessionCaches {
    pub fn new(
        checkpoint_config: qwen4_cache::ttl_session_cache::CheckpointStoreConfig,
        vision_budget_bytes: usize,
        weights_fingerprint: u64,
    ) -> Result<Self, qwen4_cache::ttl_session_cache::SessionCacheError> {
        Self::new_with_persistence(
            checkpoint_config,
            vision_budget_bytes,
            weights_fingerprint,
            false,
        )
    }

    pub fn new_with_persistence(
        checkpoint_config: qwen4_cache::ttl_session_cache::CheckpointStoreConfig,
        vision_budget_bytes: usize,
        weights_fingerprint: u64,
        persist_across_restart: bool,
    ) -> Result<Self, qwen4_cache::ttl_session_cache::SessionCacheError> {
        let max_ttl = checkpoint_config.max_ttl;
        Ok(Self {
            checkpoints: qwen4_cache::ttl_session_cache::ConversationCheckpointStore::open_with_persistence(
                checkpoint_config,
                persist_across_restart,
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
            run_fence: std::sync::Arc::new(qwen4_cache::RunDeletionFence::new(
                std::time::Duration::from_secs(crate::tool_routing::MAX_EPHEMERAL_CACHE_TTL_SECS),
            )),
            weights_fingerprint,
        })
    }

    pub fn draft_ring_purges(&self) -> std::sync::Arc<Dflash2RingPurgeQueue> {
        std::sync::Arc::clone(&self.draft_ring_purges)
    }

    pub fn run_fence(&self) -> std::sync::Arc<qwen4_cache::RunDeletionFence> {
        std::sync::Arc::clone(&self.run_fence)
    }

    pub fn session_patterns(
        &self,
    ) -> std::sync::Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>> {
        std::sync::Arc::clone(&self.session_patterns)
    }

    pub fn retention_policy(
        contract: &crate::tool_routing::RequestContract,
    ) -> qwen4_cache::ttl_session_cache::CacheRetentionPolicy {
        qwen4_cache::ttl_session_cache::CacheRetentionPolicy::from_client(
            contract.zdr,
            Some(std::time::Duration::from_secs(contract.cache_ttl_secs)),
        )
    }

    pub fn run_scoped_handles(&self) -> RunScopedCacheHandles {
        self.run_scoped.clone()
    }

    pub fn lookup_vision_hash(&mut self, tenant: Option<&str>, sha256: &[u8; 32]) -> bool {
        self.lookup_vision(tenant, sha256).is_some()
    }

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

pub const DEFAULT_BLIND_CACHE_BYTES: usize = 1024 * 1024 * 1024;
pub(in crate::gpu_engine) const BLIND_CHECKPOINT_SLOTS: [&str; 2] = ["l2-checkpoint-0", "l2-checkpoint-1"];
pub(in crate::gpu_engine) const BLIND_PREFIX_KEY_BYTES: usize = 32;

pub fn blind_cache_bytes_from_env(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_BLIND_CACHE_BYTES, |mib| mib.saturating_mul(1024 * 1024))
}

pub fn session_checkpoint_save_allowed(ext: &GenerateRequestExt) -> bool {
    should_save_session_checkpoint(ext.contract.as_ref()) && !ext.final_turn
}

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

pub const MIN_SESSION_CHECKPOINT_TOKENS: usize = 32;

pub fn safe_session_checkpoint_depth(prompt_tokens: &[i32]) -> Option<usize> {
    let idx = prompt_tokens
        .iter()
        .rposition(|&t| t == crate::qwen4_tokenizer::IM_END_ID)?;
    let depth = idx + 1;
    (depth >= MIN_SESSION_CHECKPOINT_TOKENS && depth < prompt_tokens.len()).then_some(depth)
}

pub type SharedBlindCache = std::sync::Arc<EngineBlindCache>;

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

#[derive(Debug)]
pub struct EngineBlindCache {
    pub(in crate::gpu_engine) cache: qwen4_cache::ConcurrentEphemeralRunCache,
    pub(in crate::gpu_engine) run_fence: std::sync::Arc<qwen4_cache::RunDeletionFence>,
    pub(in crate::gpu_engine) weights_fingerprint: u64,
    pub(in crate::gpu_engine) run_slot_counters: std::sync::Mutex<std::collections::HashMap<(String, String), usize>>,
    pub(in crate::gpu_engine) hits: std::sync::atomic::AtomicU64,
    pub(in crate::gpu_engine) seals: std::sync::atomic::AtomicU64,
    pub(in crate::gpu_engine) deletes: std::sync::atomic::AtomicU64,
}

#[derive(Debug, Clone, Copy)]
pub struct BlindPrefix<'a> {
    pub tokens: &'a [i32],
    pub image_hashes: &'a [(usize, [u8; 32])],
    pub mrope_positions: &'a [[i32; 3]],
}

pub(in crate::gpu_engine) struct WipeOnDrop(pub(in crate::gpu_engine) Vec<u8>);

impl Drop for WipeOnDrop {
    fn drop(&mut self) {
        for byte in self.0.iter_mut() {
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl EngineBlindCache {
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

    pub fn evict_expired(&self, now_unix: u64) -> usize {
        self.cache.evict_expired(now_unix)
    }
}

#[derive(Debug)]
pub enum CheckpointEviction {
    Evicted(usize),
    Deferred(std::thread::JoinHandle<()>),
    Failed(String),
}

pub struct FinalTurnFinalizer {
    pub(in crate::gpu_engine) blind: SharedBlindCache,
    pub(in crate::gpu_engine) patterns: std::sync::Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>>,
    pub(in crate::gpu_engine) contract: crate::tool_routing::RequestContract,
    pub(in crate::gpu_engine) client_key: Option<crate::tool_routing::BlindCacheKey>,
}

impl FinalTurnFinalizer {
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

#[derive(Debug)]
pub struct RunCacheDeletion {
    pub blind_erased: bool,
    pub checkpoints: CheckpointEviction,
}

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

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CaptureSizes {
    pub kv_layer_bytes: usize,
    pub num_full_layers: usize,
    pub mtp: bool,
    pub ssm_bytes: usize,
    pub conv_bytes: usize,
    pub ple_conv_bytes: Option<usize>,
    pub hc_bytes: usize,
}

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

#[cfg(test)]
pub(crate) fn plan_capture_spans(sizes: CaptureSizes) -> CaptureSpans {
    plan_capture_spans_with_qsa(sizes, None, 0)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn plan_capture_spans_with_qsa(
    sizes: CaptureSizes,
    qsa_pooled_k_bytes: Option<usize>,
    qsa_valid_len: usize,
) -> CaptureSpans {
    plan_capture_layout(sizes, qsa_pooled_k_bytes, qsa_valid_len, None).0
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn plan_capture_layout(
    sizes: CaptureSizes,
    qsa_pooled_k_bytes: Option<usize>,
    qsa_valid_len: usize,
    prompt_len: Option<usize>,
) -> (CaptureSpans, qwen4_cache::SectionSpan) {
    let mut at = 0usize;
    let mut take = |len: usize| {
        if prompt_len.is_some() {
            at = at.next_multiple_of(qwen4_cache::PAYLOAD_SECTION_ALIGN);
        }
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
    let prompt = prompt_len.map(|n| take(n * 4)).unwrap_or_default();
    let qsa_pooled_k = qsa_pooled_k_bytes.filter(|&n| n > 0 && qsa_valid_len > 0).map(&mut take);
    let qsa_valid_len = if qsa_pooled_k.is_some() { qsa_valid_len } else { 0 };
    let spans = CaptureSpans {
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
    };
    (spans, qwen4_cache::SectionSpan { offset: prompt.start, len: prompt.len() })
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn split_snapshot_staging(
    staging: &mut [u8],
    limit: usize,
) -> anyhow::Result<(&mut [u8], &mut [u8])> {
    let width = staging.len().min(limit) / 2;
    anyhow::ensure!(width > 0, "empty snapshot staging buffer");
    Ok(staging[..width * 2].split_at_mut(width))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn append_snapshot_chunk(
    output: &mut Vec<u8>,
    src: &[u8],
    cancelled: &(impl Fn() -> bool + Sync),
) -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let len = output.len();
    let target = output.spare_capacity_mut().get_mut(..src.len())
        .ok_or_else(|| anyhow::anyhow!("insufficient reserved snapshot capacity"))?;
    let initialized = AtomicUsize::new(0);
    stage_snapshot_chunk(target, src, true, |dst, bytes| {
        if !cancelled() {
            let initialized_bytes = dst.write_copy_of_slice(bytes);
            initialized.fetch_add(initialized_bytes.len(), Ordering::Relaxed);
        }
    });
    anyhow::ensure!(initialized.into_inner() == src.len() && !cancelled(), "snapshot capture cancelled");
    unsafe { output.set_len(len + src.len()) };
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn snapshot_huge_pages(
    storage: &mut [std::mem::MaybeUninit<u8>],
) -> Option<&mut [std::mem::MaybeUninit<u8>]> {
    use qwen4_weights::HUGE_PAGE_SIZE;
    let offset = storage.as_ptr().align_offset(HUGE_PAGE_SIZE);
    let aligned = storage.get_mut(offset..)?;
    let bytes = aligned.len() / HUGE_PAGE_SIZE * HUGE_PAGE_SIZE;
    (bytes > 0).then_some(&mut aligned[..bytes])
}

#[cfg(any(feature = "cuda", test))]
struct SnapshotTransfer<F: FnMut() -> anyhow::Result<()>> {
    wait: F,
    pending: bool,
}

#[cfg(any(feature = "cuda", test))]
impl<F: FnMut() -> anyhow::Result<()>> SnapshotTransfer<F> {
    fn finish(&mut self) -> anyhow::Result<()> {
        if std::mem::take(&mut self.pending) {
            (self.wait)()?;
        }
        Ok(())
    }
}

#[cfg(any(feature = "cuda", test))]
impl<F: FnMut() -> anyhow::Result<()>> Drop for SnapshotTransfer<F> {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn capture_snapshot_payload(
    staging: &mut [u8],
    copies: &mut [(std::ops::Range<usize>, u64)],
    total: usize,
    cancelled: impl Fn() -> bool + Sync,
    mut read: impl FnMut(&mut [u8], u64) -> anyhow::Result<()>,
    wait: impl FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<Vec<u8>> {
    let (mut next, mut ready) = split_snapshot_staging(staging, SNAPSHOT_BUFFER_BYTES)?;
    let width = next.len();
    copies.sort_unstable_by_key(|(dst, _)| dst.start);
    let mut end = 0;
    for (dst, src) in copies.iter() {
        anyhow::ensure!(
            end <= dst.start && dst.start <= dst.end && dst.end <= total && src.checked_add(dst.len() as u64).is_some(),
            "invalid snapshot capture span"
        );
        end = dst.end;
    }
    anyhow::ensure!(!cancelled(), "snapshot capture cancelled");
    let mut output = Vec::new();
    output.try_reserve_exact(total)?;
    if total > SNAPSHOT_BUFFER_BYTES
        && let Some(pages) = snapshot_huge_pages(&mut output.spare_capacity_mut()[..total])
    {
        let _ = qwen4_weights::advise_hugepages(pages.as_mut_ptr().cast(), pages.len());
    }
    let mut transfer = SnapshotTransfer { wait, pending: false };
    let mut pending = 0;
    for (dst, src) in copies.iter() {
        for start in (0..dst.len()).step_by(width) {
            let size = width.min(dst.len() - start);
            transfer.pending = true;
            read(&mut next[..size], src + start as u64)?;
            append_snapshot_chunk(&mut output, &ready[..pending], &cancelled)?;
            output.resize(dst.start + start, 0);
            transfer.finish()?;
            std::mem::swap(&mut next, &mut ready);
            pending = size;
        }
    }
    append_snapshot_chunk(&mut output, &ready[..pending], &cancelled)?;
    output.resize(total, 0);
    Ok(output)
}

pub(crate) struct RawCapturedSessionState<B> {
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
impl RawCapturedSessionState<Vec<u8>> {
    pub(in crate::gpu_engine) fn finish_memory_capture(
        self,
        prompt: qwen4_cache::SectionSpan,
    ) -> anyhow::Result<qwen4_cache::FrozenToolState> {
        let hash = qwen4_cache::fnv1a64_tokens(&self.prompt_tokens);
        let (mut header, tokens, mut payload) = self.into_snapshot_parts(prompt, hash);
        if !header.has_mtp_kv {
            header.mtp_k_bytes.offset = header.ssm_bytes.offset;
            header.mtp_v_bytes.offset = header.ssm_bytes.offset;
        }
        if !header.has_ple_conv {
            header.ple_conv_bytes.offset = prompt.offset;
        }
        let dst = payload.get_mut(prompt.offset..prompt.offset.saturating_add(prompt.len))
            .ok_or_else(|| anyhow::anyhow!("snapshot prompt outside capture"))?;
        for (out, token) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&tokens) {
            *out = token.to_le_bytes();
        }
        Ok(qwen4_cache::FrozenToolState::build_ephemeral_capture(header, tokens, payload)?)
    }
}

impl<B: AsRef<[u8]>> RawCapturedSessionState<B> {
    #[cfg(any(feature = "cuda", test))]
    fn into_snapshot_parts(
        self,
        prompt_tokens_bytes: qwen4_cache::SectionSpan,
        prompt_hash_fnv1a64: u64,
    ) -> (qwen4_cache::StateSnapshotHeader, Vec<i32>, B) {
        let spans = self.spans;
        let span = |r: std::ops::Range<usize>| qwen4_cache::SectionSpan { offset: r.start, len: r.len() };
        let header = qwen4_cache::StateSnapshotHeader {
            version: qwen4_cache::STATE_SNAPSHOT_VERSION,
            tool_id: self.tool_id,
            release: self.release,
            prompt_hash_fnv1a64,
            prompt_token_len: self.prompt_tokens.len(),
            next_rope_pos: self.next_rope_pos,
            kv_dtype: self.kv_dtype,
            num_full_layers: self.num_full_layers,
            num_linear_layers: self.num_linear_layers,
            has_mtp_kv: spans.mtp_k.is_some(),
            has_ple_conv: spans.ple_conv.is_some(),
            weights_fingerprint: self.weights_fingerprint,
            full_k_bytes: span(spans.full_k),
            full_v_bytes: span(spans.full_v),
            mtp_k_bytes: span(spans.mtp_k.unwrap_or_default()),
            mtp_v_bytes: span(spans.mtp_v.unwrap_or_default()),
            mtp_last_hc_bytes: span(spans.mtp_last_hc.unwrap_or_default()),
            ssm_bytes: span(spans.ssm),
            conv_bytes: span(spans.conv),
            ple_conv_bytes: span(spans.ple_conv.unwrap_or_default()),
            prompt_tokens_bytes,
            qsa_pooled_k_bytes: span(spans.qsa_pooled_k.unwrap_or_default()),
            qsa_valid_len: spans.qsa_valid_len,
            payload_checksum_fnv1a64: 0,
            payload_checksum_crc32c: None,
        };
        (header, self.prompt_tokens, self.buf)
    }

    fn snapshot_input(&self) -> qwen4_cache::FrozenToolStateInput<'_> {
        let buf = self.buf.as_ref();
        let sl = |r: &std::ops::Range<usize>| &buf[r.clone()];
        qwen4_cache::FrozenToolStateInput {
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
        }
    }

    fn sparse_keys(&self) -> Option<(&[u8], usize)> {
        let span = self.spans.qsa_pooled_k.clone()?;
        let n = self.spans.qsa_valid_len;
        (n > 0).then(|| (&self.buf.as_ref()[span], n))
    }

    pub(in crate::gpu_engine) fn build_memory_prefix(&self) -> anyhow::Result<qwen4_cache::FrozenToolState> {
        let state = qwen4_cache::FrozenToolState::build_ephemeral(self.snapshot_input(), self.sparse_keys())?;
        Ok(state.with_weights_fingerprint(self.weights_fingerprint))
    }

    #[cfg(any(feature = "cuda", test))]
    pub(in crate::gpu_engine) fn encode_ordinary_session(&self) -> anyhow::Result<Vec<u8>> {
        use anyhow::Context as _;
        if self.tool_id.len() + self.release.len() > MAX_DIRECT_SESSION_ID_BYTES {
            return Ok(encode_session_payload(&self.build_state()?));
        }
        let input = self.snapshot_input();
        input.validate().context("build FrozenToolState")?;
        Ok(SessionPayload {
            tool_id: &input.tool_id,
            release: &input.release,
            prompt_tokens: input.prompt_tokens,
            next_rope_pos: input.next_rope_pos,
            kv_dtype: input.kv_dtype,
            num_full_layers: input.num_full_layers,
            num_linear_layers: input.num_linear_layers,
            weights_fingerprint: self.weights_fingerprint,
            sections: [
                input.full_k,
                input.full_v,
                input.mtp_k.unwrap_or_default(),
                input.mtp_v.unwrap_or_default(),
                input.mtp_last_hc.unwrap_or_default(),
                input.ssm,
                input.conv,
                input.ple_conv.unwrap_or_default(),
            ],
            sparse_keys: self.sparse_keys(),
        }.encode())
    }

    pub fn build_state(&self) -> anyhow::Result<qwen4_cache::FrozenToolState> {
        use anyhow::Context as _;
        let mut state = qwen4_cache::FrozenToolState::build(self.snapshot_input())
            .context("build FrozenToolState")?
            .with_weights_fingerprint(self.weights_fingerprint);
        if let Some((keys, n)) = self.sparse_keys() {
            state = state
                .with_qsa_pooled_k(keys, n)
                .context("attach QSA pooled_k to FrozenToolState")?;
        }
        Ok(state)
    }
}

#[cfg(any(feature = "cuda", test))]
impl<B: AsRef<[u8]> + AsMut<[u8]>> RawCapturedSessionState<SanitizingCaptureBuf<B>> {
    pub(in crate::gpu_engine) fn build_static_prefix(
        &self,
        state_dir: Option<&std::path::Path>,
        bank: Option<&qwen4_cache::ToolStateBank>,
    ) -> anyhow::Result<qwen4_cache::FrozenToolState> {
        anyhow::ensure!(!self.buf.sanitize, "protected capture cannot enter the static cache");
        if state_dir.is_some() || bank.is_some() {
            self.build_state()
        } else {
            self.build_memory_prefix()
        }
    }
}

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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const SNAPSHOT_BUFFER_BYTES: usize = 128 * 1024 * 1024;

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SnapshotStaging {
    Direct,
    Protected,
    Parallel,
}

#[cfg(any(feature = "cuda", test))]
impl SnapshotStaging {
    pub(in crate::gpu_engine) fn new(hardware: &qwen4_core::HardwareProfile, protected: bool) -> Self {
        if protected {
            Self::Protected
        } else if !hardware.unified_memory && hardware.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT {
            Self::Parallel
        } else {
            Self::Direct
        }
    }

    pub(in crate::gpu_engine) fn capacity(self, bytes: usize) -> usize {
        if self == Self::Parallel { bytes.min(SNAPSHOT_BUFFER_BYTES) } else { bytes }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn snapshot_worker_cap(bytes: usize, capture: bool) -> usize {
    match bytes / (1024 * 1024) {
        0..8 => 1,
        64.. if capture => 12,
        _ => 8,
    }
}

#[cfg(any(feature = "cuda", test))]
fn stage_snapshot_chunk<T: Send>(
    dst: &mut [T],
    src: &[u8],
    capture: bool,
    write: impl Fn(&mut [T], &[u8]) + Sync,
) {
    assert_eq!(dst.len(), src.len());
    let cap = snapshot_worker_cap(src.len(), capture);
    if cap == 1 {
        write(dst, src);
        return;
    }
    let pool = qwen4_core::thread_affinity::p_core_pool();
    let stride = src.len().div_ceil(pool.worker_count().clamp(1, cap));
    let shards: Vec<_> = dst.chunks_mut(stride).map(std::sync::Mutex::new).collect();
    pool.parallel_for(shards.len(), |i| {
        let mut shard = shards[i].lock().expect("exclusive staging slice");
        let start = i * stride;
        let end = start + shard.len();
        write(&mut shard, &src[start..end]);
    });
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn check_snapshot_upload(
    stop: Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> anyhow::Result<()> {
    anyhow::ensure!(!prefill_cancelled(stop), "snapshot upload cancelled");
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn upload_snapshot_region(
    staging: Option<&mut [u8]>,
    dst: u64,
    bytes: &[u8],
    stop: Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
    mut send: impl FnMut(u64, &[u8]) -> anyhow::Result<()>,
    wait: impl FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    check_snapshot_upload(stop)?;
    let Some(staging) = staging else { return send(dst, bytes) };
    let (mut next, mut prior) = split_snapshot_staging(staging, 64 * 1024 * 1024)?;
    let width = next.len();
    anyhow::ensure!(dst.checked_add(bytes.len() as u64).is_some(), "invalid snapshot upload span");
    let mut transfer = SnapshotTransfer { wait, pending: false };
    for (i, chunk) in bytes.chunks(width).enumerate() {
        stage_snapshot_chunk(&mut next[..chunk.len()], chunk, false, <[u8]>::copy_from_slice);
        transfer.finish()?;
        check_snapshot_upload(stop)?;
        transfer.pending = true;
        send(dst + (i * width) as u64, &next[..chunk.len()])?;
        std::mem::swap(&mut next, &mut prior);
    }
    transfer.finish()?;
    check_snapshot_upload(stop)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn upload_via_staging<B: AsMut<[u8]> + ?Sized, T>(
    staging: &mut B,
    payload: &[u8],
    mode: SnapshotStaging,
    upload: impl FnOnce(&[u8]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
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
        sanitize: mode == SnapshotStaging::Protected,
    };
    anyhow::ensure!(
        payload.len() <= staged.bytes.len(),
        "staging buffer of {} bytes cannot hold a {}-byte payload",
        staged.bytes.len(),
        payload.len()
    );
    let dst = &mut staged.bytes[..payload.len()];
    if mode == SnapshotStaging::Parallel {
        stage_snapshot_chunk(dst, payload, false, <[u8]>::copy_from_slice);
    } else {
        dst.copy_from_slice(payload);
    }
    upload(dst)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct SessionSaveJob<B> {
    pub raw: RawCapturedSessionState<B>,
    pub contract: crate::tool_routing::RequestContract,
    pub image_hashes: Vec<(usize, [u8; 32])>,
    pub mrope: Vec<[i32; 3]>,
}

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
    let payload = job.raw.encode_ordinary_session()?;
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
                let _ = lock_session_caches(caches).abort_ssd_spill(&spill);
                return Err(anyhow::anyhow!("{err}"));
            }
        }
    }
    Ok(outcome)
}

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

#[cfg(any(feature = "cuda", test))]
pub(crate) type BlindSaveTarget<'a> = (
    &'a EngineBlindCache,
    &'a crate::tool_routing::BlindCacheKey,
    Option<u64>,
);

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
            Ok(outcome) => tracing::info!(?outcome, depth, run_id = %job.raw.release, "saved L2 session checkpoint"),
            Err(err) => tracing::warn!(error = %err, depth, run_id = %job.raw.release, "failed to save L2 session checkpoint"),
        },
    }
    job.raw.buf.into_reusable()
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn lock_session_caches(
    caches: &std::sync::Mutex<EngineSessionCaches>,
) -> std::sync::MutexGuard<'_, EngineSessionCaches> {
    caches.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) const SESSION_SAVER_MAX_INFLIGHT: usize =
    qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;

#[cfg(any(feature = "cuda", test))]
pub(crate) const SESSION_PINNED_POOL_MAX_IDLE: usize = 4;

#[cfg(any(feature = "cuda", test))]
#[cfg(test)]
pub(crate) fn push_pinned_buf_capped<T>(pool: &mut Vec<T>, buf: T, cap: usize) {
    if pool.len() < cap {
        pool.push(buf);
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn spawn_saver_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> std::thread::JoinHandle<T> {
    std::thread::spawn(|| {
        qwen4_cache::thread_affinity::restore_service_cpus();
        work()
    })
}

pub const GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE: usize = 1_024;
pub const GENERIC_POST_TOK0_MAX_TOKENS_DISCRETE: usize = 32_768;
pub const GENERIC_POST_TOK0_MIN_TOKENS_UMA: usize = 256;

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

    pub fn spawn_tagged<F>(&mut self, run_id: Option<String>, work: F) -> Vec<T>
    where
        F: FnOnce() -> T + Send + 'static,
    {
        self.spawn_tagged_with_depth(run_id, 0, work)
    }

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

    #[cfg(test)]
    pub fn join_for_run_id(&mut self, target: Option<&str>) -> Vec<T> {
        self.join_for_run_id_and_len(target, usize::MAX)
    }

    pub fn join_all(&mut self) -> Vec<T> {
        let mut reclaimed = Vec::with_capacity(self.pending.len());
        for (_, _, handle) in self.pending.drain(..) {
            if let Ok(val) = handle.join() {
                reclaimed.push(val);
            }
        }
        reclaimed
    }

    #[cfg(test)]
    pub fn spawn<F>(&mut self, work: F) -> Option<T>
    where
        F: FnOnce() -> T + Send + 'static,
    {
        let previous = self.join();
        self.pending.push((None, 0, spawn_saver_thread(work)));
        previous
    }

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

pub const SESSION_SNAPSHOT_TOOL_ID: &str = "perence-session";
pub(in crate::gpu_engine) const SESSION_PAYLOAD_MAGIC: &[u8; 8] = b"Q4SESS01";
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const MAX_DIRECT_SESSION_ID_BYTES: usize = 256;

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

pub fn mrope_positions(pos_t: &[i32], pos_h: &[i32], pos_w: &[i32]) -> Vec<[i32; 3]> {
    pos_t
        .iter()
        .zip(pos_h)
        .zip(pos_w)
        .map(|((&t, &h), &w)| [t, h, w])
        .collect()
}

pub const LCP_RADIX_MAX_PROMPT_TOKENS: usize = 32_768;
pub const LCP_RADIX_MAX_CAPTURED_TOKENS: usize = 16_384;
pub const LCP_RADIX_TOOL_ID: &str = "auto_lcp_radix";

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn document_checkpoint(
    prompt: &[i32],
    paragraph_end: impl Fn(i32) -> bool,
) -> Option<usize> {
    let n = prompt.len();
    if !(1024..=LCP_RADIX_MAX_CAPTURED_TOKENS).contains(&n) {
        return None;
    }
    let page = qwen4_core::DEFAULT_PAGE_SIZE;
    let start = n - 256;
    let i = prompt[start..n - 1].iter().rposition(|&t| paragraph_end(t))?;
    Some((start + i + 1) / page * page)
}

pub fn should_restore_radix_snapshot(
    prompt_len: usize,
    header: &qwen4_cache::StateSnapshotHeader,
) -> bool {
    prompt_len <= LCP_RADIX_MAX_PROMPT_TOKENS
        || header.tool_id != LCP_RADIX_TOOL_ID
        || header.qsa_valid_len > 0
}

pub fn compute_lcp_radix_split_depth(
    recent: &[(Option<String>, Option<String>, Vec<i32>)],
    tenant_id: Option<&str>,
    prompt_tokens: &[i32],
    min_exclusive: usize,
) -> Option<usize> {
    if prompt_tokens.len() > LCP_RADIX_MAX_PROMPT_TOKENS {
        return None;
    }
    let norm = normalize_radix_tenant(tenant_id);
    let page = qwen4_core::DEFAULT_PAGE_SIZE;
    let mut best = 0usize;
    for (t, _, prev) in recent {
        if normalize_radix_tenant(t.as_deref()) != norm {
            continue;
        }
        let lcp = prev
            .iter()
            .zip(prompt_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let aligned = (lcp / page) * page;
        if aligned > best {
            best = aligned;
        }
    }
    (best >= AUTO_PREFIX_MIN_TOKENS
        && best < prompt_tokens.len()
        && best > min_exclusive)
        .then_some(best)
}

pub fn record_recent_prefix_prompt_into(
    recent: &mut Vec<(Option<String>, Option<String>, Vec<i32>)>,
    tenant_id: Option<&str>,
    run_id: Option<&str>,
    tokens: &[i32],
) {
    if tokens.len() > LCP_RADIX_MAX_PROMPT_TOKENS {
        return;
    }
    let cap = tokens.len().min(LCP_RADIX_MAX_CAPTURED_TOKENS);
    if cap < AUTO_PREFIX_MIN_TOKENS {
        return;
    }
    let norm = normalize_radix_tenant(tenant_id);
    recent.retain(|(t, r, prev)| {
        !(normalize_radix_tenant(t.as_deref()) == norm
            && r.as_deref() == run_id
            && prev.as_slice() == &tokens[..cap])
    });
    if recent.len() >= 4 {
        recent.remove(0);
    }
    recent.push((
        tenant_id.map(str::to_string),
        run_id.map(str::to_string),
        tokens[..cap].to_vec(),
    ));
}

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

pub fn should_save_session_checkpoint_with_privacy(
    contract: Option<&crate::tool_routing::RequestContract>,
    privacy: Option<&crate::tool_routing::PrivacyPolicy>,
) -> bool {
    should_save_session_checkpoint(contract)
        && privacy.is_none_or(|p| p.cache_write && !p.final_turn)
}

pub fn should_scrub_slot_vram(zdr: bool, scrub_all: bool) -> bool {
    zdr || scrub_all
}

pub fn parse_scrub_vram_env(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1" | "true" | "on"))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn private_scrub_page_runs(private_pages: &[u32]) -> Vec<(u32, u32)> {
    if private_pages.is_sorted() {
        return coalesce_page_runs(private_pages);
    }
    let mut ordered = private_pages.to_vec();
    ordered.sort_unstable();
    coalesce_page_runs(&ordered)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn mapped_scrub_range(
    mapped: usize,
    first: usize,
    count: usize,
    stride: usize,
) -> Option<std::ops::Range<usize>> {
    let start = first.checked_mul(stride)?;
    let end = first.saturating_add(count).saturating_mul(stride).min(mapped);
    (start < end).then_some(start..end)
}

#[cfg(any(feature = "cuda", test))]
const SCRUB_PAGES_PER_TILE: usize = 256;

#[cfg(any(feature = "cuda", test))]
#[repr(C)]
pub(in crate::gpu_engine) struct PrivateScrubPages {
    pub(in crate::gpu_engine) layers: [[u64; 4]; qwen4_core::NUM_FULL_ATTENTION_LAYERS],
    pub(in crate::gpu_engine) pages: [u32; SCRUB_PAGES_PER_TILE],
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn scrub_private_page_tiles(
    private_pages: &[u32],
    mut layers: impl Iterator<Item = [(u64, usize); 4]>,
    mut launch: impl FnMut(&mut PrivateScrubPages, u32) -> anyhow::Result<()>,
) -> anyhow::Result<bool> {
    use qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    use qwen4_core::{FULL_HEAD_DIM, NUM_FULL_ATTENTION_LAYERS, NUM_KV_HEADS};
    const KV: usize = KV_PAGE_TOKENS * NUM_KV_HEADS * FULL_HEAD_DIM;
    const SCALE: usize = KV_PAGE_TOKENS * NUM_KV_HEADS * 4;
    const _: () = assert!(KV == 8192 && SCALE == 128 && NUM_FULL_ATTENTION_LAYERS == 10);
    const _: () = assert!(std::mem::size_of::<PrivateScrubPages>() == 1344);
    let Some(end) = private_pages.iter().max().and_then(|id| id.checked_add(1)) else {
        return Ok(false);
    };
    let mut plan = PrivateScrubPages {
        layers: [[0; 4]; NUM_FULL_ATTENTION_LAYERS],
        pages: [0; SCRUB_PAGES_PER_TILE],
    };
    for dst in &mut plan.layers {
        let Some(buffers) = layers.next() else {
            return Ok(false);
        };
        for ((ptr, (base, bytes)), stride) in dst.iter_mut().zip(buffers).zip([KV, KV, SCALE, SCALE]) {
            let size = end as u64 * stride as u64;
            if base == 0
                || !base.is_multiple_of(16)
                || (bytes as u64) < size
                || base.checked_add(size).is_none()
            {
                return Ok(false);
            }
            *ptr = base;
        }
    }
    if layers.next().is_some() {
        return Ok(false);
    }
    for ids in private_pages.chunks(SCRUB_PAGES_PER_TILE) {
        plan.pages[..ids.len()].copy_from_slice(ids);
        launch(&mut plan, ids.len() as u32)?;
    }
    Ok(true)
}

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

pub fn single_stream_can_yield(kv_rows: usize, prompt_len: usize, generated: usize) -> bool {
    generated > 0 && kv_rows + 1 == prompt_len + generated
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixSource {
    None,
    ToolBank(usize),
    Session(usize),
}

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

struct SessionPayload<'a> {
    tool_id: &'a str,
    release: &'a str,
    prompt_tokens: &'a [i32],
    next_rope_pos: i32,
    kv_dtype: KvCacheDType,
    num_full_layers: usize,
    num_linear_layers: usize,
    weights_fingerprint: u64,
    sections: [&'a [u8]; 8],
    sparse_keys: Option<(&'a [u8], usize)>,
}

impl SessionPayload<'_> {
    fn encode(self) -> Vec<u8> {
        let sparse = self.sparse_keys.filter(|(keys, len)| *len > 0 && !keys.is_empty());
        let token_bytes = std::mem::size_of_val(self.prompt_tokens);
        let len = SESSION_PAYLOAD_MAGIC.len()
            + 8 + self.tool_id.len()
            + 8 + self.release.len()
            + 4 + 1 + 3 * 8
            + 8 + token_bytes
            + self.sections.iter().map(|s| 8 + s.len()).sum::<usize>()
            + sparse.map_or(0, |(keys, _)| 16 + keys.len());
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(SESSION_PAYLOAD_MAGIC);
        push_session_section(&mut out, self.tool_id.as_bytes());
        push_session_section(&mut out, self.release.as_bytes());
        out.extend_from_slice(&self.next_rope_pos.to_le_bytes());
        out.push(match self.kv_dtype {
            KvCacheDType::BF16 => 0,
            KvCacheDType::FP8E4M3 => 1,
        });
        out.extend_from_slice(&(self.num_full_layers as u64).to_le_bytes());
        out.extend_from_slice(&(self.num_linear_layers as u64).to_le_bytes());
        out.extend_from_slice(&self.weights_fingerprint.to_le_bytes());
        out.extend_from_slice(&(token_bytes as u64).to_le_bytes());
        for token in self.prompt_tokens {
            out.extend_from_slice(&token.to_le_bytes());
        }
        for section in self.sections {
            push_session_section(&mut out, section);
        }
        if let Some((keys, valid_len)) = sparse {
            out.extend_from_slice(&(valid_len as u64).to_le_bytes());
            push_session_section(&mut out, keys);
        }
        out
    }
}

pub fn encode_session_payload(state: &qwen4_cache::FrozenToolState) -> Vec<u8> {
    let hdr = state.header();
    SessionPayload {
        tool_id: &hdr.tool_id,
        release: &hdr.release,
        prompt_tokens: state.prompt_tokens(),
        next_rope_pos: hdr.next_rope_pos,
        kv_dtype: hdr.kv_dtype,
        num_full_layers: hdr.num_full_layers,
        num_linear_layers: hdr.num_linear_layers,
        weights_fingerprint: hdr.weights_fingerprint,
        sections: [
            state.full_k(),
            state.full_v(),
            state.mtp_k(),
            state.mtp_v(),
            state.mtp_last_hc(),
            state.ssm(),
            state.conv(),
            state.ple_conv(),
        ],
        sparse_keys: Some((state.qsa_pooled_k(), state.qsa_valid_len())),
    }.encode()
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

    fn range(&mut self, total: usize) -> anyhow::Result<std::ops::Range<usize>> {
        let n = self.section()?.len();
        let end = total - self.raw.len();
        Ok(end - n..end)
    }

    pub(in crate::gpu_engine) fn string(&mut self) -> anyhow::Result<String> {
        Ok(std::str::from_utf8(self.section()?)?.to_string())
    }
}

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

fn parse_session_payload(
    raw: &[u8],
) -> anyhow::Result<(RawCapturedSessionState<&[u8]>, qwen4_cache::SectionSpan)> {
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
    let token_range = r.range(raw.len())?;
    let token_bytes = &raw[token_range.clone()];
    if !token_bytes.len().is_multiple_of(4) {
        anyhow::bail!("session prompt token section is not a whole number of i32");
    }
    let tokens: Vec<i32> = token_bytes
        .as_chunks::<4>().0.iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    let present = |range: std::ops::Range<usize>| (!range.is_empty()).then_some(range);
    let mut spans = CaptureSpans {
        full_k: r.range(raw.len())?,
        full_v: r.range(raw.len())?,
        mtp_k: present(r.range(raw.len())?),
        mtp_v: present(r.range(raw.len())?),
        mtp_last_hc: present(r.range(raw.len())?),
        ssm: r.range(raw.len())?,
        conv: r.range(raw.len())?,
        ple_conv: present(r.range(raw.len())?),
        total: raw.len(),
        ..CaptureSpans::default()
    };
    if !r.raw.is_empty() {
        let valid_len = usize::try_from(u64::from_le_bytes(r.array()?))?;
        let pooled = r.range(raw.len())?;
        if !r.raw.is_empty() {
            anyhow::bail!("session payload has {} trailing bytes", r.raw.len());
        }
        if valid_len > 0 && !pooled.is_empty() {
            spans.qsa_valid_len = valid_len;
            spans.qsa_pooled_k = Some(pooled);
        }
    }
    let state = RawCapturedSessionState {
        buf: raw,
        spans,
        tool_id,
        release,
        prompt_tokens: tokens,
        next_rope_pos,
        kv_dtype,
        num_full_layers,
        num_linear_layers,
        weights_fingerprint,
    };
    let token_span = qwen4_cache::SectionSpan { offset: token_range.start, len: token_range.len() };
    Ok((state, token_span))
}

pub fn decode_session_payload(raw: &[u8]) -> anyhow::Result<qwen4_cache::FrozenToolState> {
    parse_session_payload(raw)?.0.build_state()
}

pub fn decode_session_payload_ephemeral(raw: &[u8]) -> anyhow::Result<qwen4_cache::FrozenToolState> {
    parse_session_payload(raw)?.0.build_memory_prefix()
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn validate_snapshot_layers(
    hdr: &qwen4_cache::StateSnapshotHeader,
    full_layers: usize,
) -> anyhow::Result<()> {
    anyhow::ensure!(hdr.num_full_layers == full_layers, "snapshot layer count mismatch");
    let bytes = kv_layer_snapshot_bytes(hdr.prompt_token_len, hdr.kv_dtype)
        .checked_mul(full_layers)
        .ok_or_else(|| anyhow::anyhow!("snapshot size overflow"))?;
    anyhow::ensure!(
        hdr.full_k_bytes.len == bytes && hdr.full_v_bytes.len == bytes,
        "snapshot full KV length mismatch: k={}, v={}, expected={bytes}",
        hdr.full_k_bytes.len,
        hdr.full_v_bytes.len
    );
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) enum SessionRestore {
    Snapshot(std::sync::Arc<qwen4_cache::FrozenToolState>),
    Encoded(Box<qwen4_cache::StateSnapshotHeader>, std::sync::Arc<[u8]>),
    Staged(Box<qwen4_cache::StateSnapshotHeader>, std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>, usize),
}

#[cfg(any(feature = "cuda", test))]
impl SessionRestore {
    pub(in crate::gpu_engine) fn from_payload(
        payload: std::sync::Arc<[u8]>,
        depth: usize,
        prompt: &[i32],
    ) -> anyhow::Result<Option<Self>> {
        Ok(Self::parse_header(&payload, depth, prompt)?.map(|h| Self::Encoded(h, payload)))
    }

    pub(in crate::gpu_engine) fn from_ssd<B: AsRef<[u8]> + AsMut<[u8]> + Send + Sync + 'static>(
        pending: &qwen4_cache::ttl_session_cache::PendingSsdRead,
        staging: Option<&mut std::sync::Arc<B>>,
        prompt: &[i32],
        mut cancelled: impl FnMut() -> bool,
    ) -> anyhow::Result<Option<Self>> {
        use qwen4_cache::ttl_session_cache::ConversationCheckpointStore;
        if let Some(owner) = staging
            && let Some(buffer) = std::sync::Arc::get_mut(owner)
            && let Some(bytes) = buffer.as_mut().get_mut(..pending.expected_len)
        {
            if !ConversationCheckpointStore::execute_ssd_read_into(pending, bytes, &mut cancelled)? {
                return Ok(None);
            }
            let header = Self::parse_header(bytes, pending.depth, prompt);
            if cancelled() {
                zeroize::Zeroize::zeroize(bytes);
                return Ok(None);
            }
            if !matches!(header, Ok(Some(_))) {
                zeroize::Zeroize::zeroize(bytes);
            }
            return Ok(header?.map(|h| Self::Staged(h, owner.clone(), pending.expected_len)));
        }
        if cancelled() {
            return Ok(None);
        }
        let hit = ConversationCheckpointStore::execute_ssd_read(pending)?;
        if cancelled() {
            return Ok(None);
        }
        Self::from_payload(hit.payload, hit.depth, prompt)
    }

    fn parse_header(
        payload: &[u8],
        depth: usize,
        prompt: &[i32],
    ) -> anyhow::Result<Option<Box<qwen4_cache::StateSnapshotHeader>>> {
        let (state, prompt_tokens_bytes) = parse_session_payload(payload)?;
        state.snapshot_input().validate()?;
        let Some(prefix) = prompt.get(..depth) else { return Ok(None) };
        let prompt_hash_fnv1a64 = qwen4_cache::fnv1a64_tokens(&state.prompt_tokens);
        if depth != state.prompt_tokens.len()
            || qwen4_cache::fnv1a64_tokens(prefix) != prompt_hash_fnv1a64
            || prefix != state.prompt_tokens
        {
            return Ok(None);
        }
        let (header, _, _) = state.into_snapshot_parts(prompt_tokens_bytes, prompt_hash_fnv1a64);
        Ok(Some(Box::new(header)))
    }

    pub(in crate::gpu_engine) fn parts(&self) -> (&qwen4_cache::StateSnapshotHeader, &[u8], bool) {
        match self {
            Self::Snapshot(state) => (state.header(), state.payload(), state.zeroizes_on_drop()),
            Self::Encoded(header, payload) => (header, payload, false),
            Self::Staged(header, owner, len) => (header, &owner.as_ref().as_ref()[..*len], false),
        }
    }

    pub(in crate::gpu_engine) fn header(&self) -> &qwen4_cache::StateSnapshotHeader {
        self.parts().0
    }

    pub(in crate::gpu_engine) fn mtp_last_hc(&self) -> &[u8] {
        let (hdr, bytes, _) = self.parts();
        let span = hdr.mtp_last_hc_bytes;
        &bytes[span.offset..span.offset + span.len]
    }
}

pub const TRACE_RING_SLOTS: usize = 2048;
pub const TRACE_RING_MASK: u32 = (TRACE_RING_SLOTS - 1) as u32;
pub const TRACE_RING_STAMP_BYTES: usize =
    TRACE_RING_SLOTS * crate::telemetry::GPU_ROUND_STAMP_BYTES;

pub fn trace_ring_bind_payload(ring_ptr: u64) -> ([u8; 8], [u8; 4]) {
    (ring_ptr.to_le_bytes(), TRACE_RING_MASK.to_le_bytes())
}

pub fn decode_turn_gpu_readback(
    ring: &[u8],
    hist: &[u8],
) -> (Vec<crate::telemetry::GpuRoundStamp>, Vec<u32>) {
    (
        crate::telemetry::decode_trace_ring(ring),
        hist.as_chunks::<4>().0.iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect(),
    )
}

pub fn parse_fused_stoch_verify_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

pub fn use_v13_fused_stoch_verify(enabled: bool, has_kernel: bool, b: usize) -> bool {
    enabled && has_kernel && (1..=MAX_DECODE_BATCH).contains(&b)
}

pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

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

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct PrewarmStats {
    pub tool_state_ready: bool,
    pub images_requested: usize,
    pub images_already_cached: usize,
    pub images_encoded: usize,
    pub images_stored: usize,
    pub state_ms: f64,
    pub vision_ms: f64,
    #[serde(skip)]
    pub cached_shas: Vec<[u8; 32]>,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn snapshot_weights_match(hdr: &qwen4_cache::StateSnapshotHeader, weights_fingerprint: u64) -> bool {
    hdr.validate_fingerprint_strict(weights_fingerprint).is_ok()
}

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
    FullUpload,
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

    pub(in crate::gpu_engine) fn touch(&mut self, key: &qwen4_cache::ToolStateKey) -> bool {
        if let Some(pos) = self.order.iter().position(|(k, _)| k == key) {
            let entry = self.order.remove(pos);
            self.order.push(entry);
            true
        } else {
            false
        }
    }

    pub(in crate::gpu_engine) fn remove(&mut self, key: &qwen4_cache::ToolStateKey) -> bool {
        if let Some(pos) = self.order.iter().position(|(k, _)| k == key) {
            let (_, old_bytes) = self.order.remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            true
        } else {
            false
        }
    }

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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_BYTES: usize = 68;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_TOKS_BYTE_OFF: usize = 0;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_POS_BYTE_OFF: usize = 32;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DECODE_CTRL_SEQ_POS_BYTE_OFF: usize = 64;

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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const CUBLASLT_NVFP4_CANONICAL_BUCKETS: [i32; 11] =
    [16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024];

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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn hc_inject_rmsnorm_grid(b: i32) -> (u32, u32, u32) {
    (4, b.max(1) as u32, 1)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn hc_wide_inject_shape(
    b: i32,
    single: bool,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    if single {
        (hc_inject_rmsnorm_grid(b), (512, 1, 1))
    } else {
        ((16, b as u32, 1), (128, 1, 1))
    }
}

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
    pub(crate) fn device_claim(&self, now: std::time::Instant) -> Option<VisionRunClaim> {
        self.write_ttl_secs.map(|ttl| VisionRunClaim {
            run_id: self.run_id.clone(),
            expires_at: now + std::time::Duration::from_secs(ttl),
        })
    }

    pub(crate) fn fenced_device_claim(
        &self,
        fence: &qwen4_cache::RunDeletionFence,
        now: std::time::Instant,
    ) -> Option<VisionRunClaim> {
        self.admitted_by(fence).then(|| self.device_claim(now)).flatten()
    }
}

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
        if pos + 1 < self.free.len() {
            let (o0, l0) = self.free[pos];
            let (o1, l1) = self.free[pos + 1];
            if o0 + l0 == o1 {
                self.free[pos] = (o0, l0 + l1);
                self.free.remove(pos + 1);
            }
        }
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
    pub(in crate::gpu_engine) claims: Vec<VisionRunClaim>,
}

#[cfg(any(feature = "cuda", test))]
impl<B> DeviceVisionEntry<B> {
    pub(in crate::gpu_engine) fn is_live(&self, now: std::time::Instant) -> bool {
        self.claims.is_empty() || self.claims.iter().any(|c| c.expires_at > now)
    }
}

#[cfg(any(feature = "cuda", test))]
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

    pub(crate) fn contains(&self, key: &VramVisionKey, grid_thw: (usize, usize, usize), now: std::time::Instant) -> bool {
        self.position(key, grid_thw, now).is_some()
    }

    pub(crate) fn contains_key(&self, key: &VramVisionKey, now: std::time::Instant) -> bool {
        self.entries.iter().any(|e| e.key == *key && e.is_live(now))
    }

    pub(crate) fn peek(&self, key: &VramVisionKey, grid_thw: (usize, usize, usize), now: std::time::Instant) -> Option<B> {
        self.position(key, grid_thw, now).map(|i| self.entries[i].buf.clone())
    }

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

    pub(crate) fn claim(&mut self, key: &VramVisionKey, grid_thw: (usize, usize, usize), claim: VisionRunClaim) {
        let Some(entry) = self.entries.iter_mut().find(|e| e.key == *key && e.grid_thw == grid_thw) else {
            return;
        };
        match entry.claims.iter_mut().find(|c| c.run_id == claim.run_id) {
            Some(held) => held.expires_at = held.expires_at.max(claim.expires_at),
            None => entry.claims.push(claim),
        }
    }

    pub(crate) fn drop_unclaimed(&mut self) {
        self.retain_claimed(|_, _| true);
    }

    pub(crate) fn release_run(&mut self, tenant_id: &str, run_id: &str) -> usize {
        self.retain_claimed(|key, c| {
            !(key.0.as_deref() == Some(tenant_id) && c.run_id.as_deref() == Some(run_id))
        })
    }

    pub(crate) fn expire(&mut self, now: std::time::Instant) -> usize {
        self.retain_claimed(|_, c| c.expires_at > now)
    }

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum L1BakePlan {
    Bake(qwen4_cache::ToolStateKey),
    Skip(&'static str),
}

#[cfg(any(feature = "cuda", test))]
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
#[derive(Debug, Clone, Copy)]
pub(crate) struct L1StateFacts {
    pub prompt_token_len: usize,
    pub matches_prefix: bool,
    pub kv_dtype: KvCacheDType,
    pub weights_fingerprint: u64,
}

#[cfg(any(feature = "cuda", test))]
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
pub(crate) fn concurrent_pool_view(
    live: Option<qwen4_cache::paged_slot_pool::PoolTelemetry>,
    snapshot: Option<qwen4_cache::paged_slot_pool::PoolTelemetry>,
) -> Option<qwen4_cache::paged_slot_pool::PoolTelemetry> {
    live.or(snapshot)
}

#[cfg(any(feature = "cuda", test))]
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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_GDN_VERIFY_NORM_GATE_ARGS: usize = 16;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_MOE_DOWN_SHARED_GATED_REDUCE: &str = "moe_nvfp4_down_shared_gated_reduce_v14_sm120";
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_MOE_DOWN_SHARED_GATED_REDUCE_ARGS: usize = 13;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_PLE_MULTI_SLOT: &str = "fused_ple_engram_layer1_multi_slot_v14_sm120";
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const V14_GDN_HEAD_DONE_BYTES: usize = 32 * 4;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn v14_gdn_verify_norm_gate_launch() -> ((u32, u32, u32), (u32, u32, u32)) {
    ((32, 16, 1), (128, 1, 1))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn v14_moe_down_shared_reduce_launch(b: i32) -> ((u32, u32, u32), (u32, u32, u32)) {
    ((256, b as u32, 1), (256, 1, 1))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn v14_ple_multi_slot_launch(c: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    ((4, c as u32, 1), (256, 1, 1))
}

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct V14Round {
    pub deterministic: Vec<i32>,
    pub skip_mtp: bool,
    pub mtp_steps: usize,
    pub max_drafts: usize,
}

pub fn resolve_min_restore_tokens(unified_memory: bool, env_override: Option<usize>) -> usize {
    env_override.unwrap_or(if unified_memory {
        DEFAULT_GB10_MIN_RESTORE_TOKENS
    } else {
        MIN_SESSION_CHECKPOINT_TOKENS
    })
}

pub fn should_restore_session_prefix(reusable_tokens: usize, min_restore_tokens: usize) -> bool {
    reusable_tokens >= min_restore_tokens
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSinglePrefix {
    pub tokens: Vec<i32>,
    pub next_rope_pos: i32,
    pub tenant_scope: Option<String>,
    pub run_id: Option<String>,
    pub weights_fingerprint: u64,
    pub expires_at: Option<std::time::Instant>,
}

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

pub fn live_single_prefix_tenant_scope(ext: &GenerateRequestExt) -> Option<String> {
    ext.contract
        .as_ref()
        .and_then(|c| c.tenant_id.clone())
        .or_else(|| ext.generic_prefix_cache_tenant.clone())
}

pub fn can_read_live_single_prefix(
    ext: &GenerateRequestExt,
    has_images: bool,
    scrub_vram_on_release: bool,
) -> bool {
    !has_images && !scrub_vram_on_release && auto_prefix_read_allowed(ext)
}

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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn needs_session_restore_lookup(
    live: Option<usize>,
    blind: bool,
    saved_depth: impl FnOnce() -> Option<usize>,
) -> bool {
    blind || live.is_none_or(|depth| saved_depth().is_some_and(|saved| saved > depth))
}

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

pub const HOT_ENGRAM_CACHE_SLOTS: usize = 1 << 17;

pub fn normalized_ngram_key_v18(history: &[i32]) -> [i32; 3] {
    let eos = qwen4_weights::ssd_engram_runtime::PLE_DEFAULT_EOS_TOKEN_ID;
    let len = history.len();
    let tok_t = if len >= 1 { history[len - 1] } else { eos };
    let prev1 = if len >= 2 { history[len - 2] } else { eos };
    let raw_prev2 = if len >= 3 { history[len - 3] } else { eos };
    let prev2 = if prev1 == eos || raw_prev2 == eos { eos } else { raw_prev2 };
    [prev2, prev1, tok_t]
}

pub fn should_alloc_hot_engram_cache(
    env_override: Option<bool>,
    on_network_fs: bool,
    policy: EngramCachePolicy,
) -> bool {
    env_override.unwrap_or(on_network_fs || policy == EngramCachePolicy::RetainInHostRam)
}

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

pub struct HotEngramFp8Cache {
    pub(in crate::gpu_engine) tags: Vec<([i32; 3], bool)>,
    pub(in crate::gpu_engine) data: Vec<u8>,
    pub(in crate::gpu_engine) row_bytes: usize,
}

impl HotEngramFp8Cache {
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

    struct LiveCapture {
        pinned: SanitizingCaptureBuf<PinnedHostBuffer>,
        spans: CaptureSpans,
        streamed: Option<(qwen4_cache::SectionSpan, Vec<u8>)>,
    }

    pub(in crate::gpu_engine) struct SessionPrefix<'a> {
        pub(in crate::gpu_engine) contract: std::borrow::Cow<'a, crate::tool_routing::RequestContract>,
        pub(in crate::gpu_engine) image_hashes: Vec<(usize, [u8; 32])>,
        pub(in crate::gpu_engine) mrope: Vec<[i32; 3]>,
        pub(in crate::gpu_engine) save: bool,
        pub(in crate::gpu_engine) blind_key: Option<&'a crate::tool_routing::BlindCacheKey>,
        pub(in crate::gpu_engine) cache_turn: Option<u64>,
    }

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

        pub(in crate::gpu_engine) fn alloc_vision_dev_buf(&mut self, bytes: usize) -> Result<super::VisionDevBuf> {
            if let Some((ref slab_buf, ref slab_alloc)) = self.vision_slab {
                let base_ptr = slab_buf.device_ptr();
                if let Some(alloc) = super::VisionSlabAllocation::allocate(slab_alloc, base_ptr, bytes) {
                    return Ok(super::VisionDevBuf::Slab(Arc::new(alloc)));
                }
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

        pub fn lookup_vision_cache_hash(&mut self, tenant: Option<&str>, sha256: &[u8; 32]) -> bool {
            self.lookup_l3_vision(tenant, sha256).is_some()
        }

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
                self.recent_prefix_prompts.retain(|(t, r, _)| {
                    !(t.as_deref().unwrap_or("__generic__") == tenant_id
                        && r.as_deref() == Some(run_id.as_str()))
                });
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
                None if self.concurrent_telemetry_snapshot.is_none() => {
                    let _ =
                        super::lock_run_scoped(&self.run_scoped.run_deletions).take_prefix_pins();
                    0
                }
                None => 0,
            };
            let rings = self.dflash2_apply_ring_purges()?;
            Ok(static_purged + prefixes + rings)
        }

        pub fn session_cache_handles(&self) -> (Arc<Mutex<EngineSessionCaches>>, SharedBlindCache) {
            (Arc::clone(&self.session_caches), Arc::clone(&self.blind_cache))
        }

        pub fn prewarm_request(
            &mut self,
            contract: Option<&crate::tool_routing::RequestContract>,
            images: &[([u8; 32], PreprocessedImage)],
        ) -> Result<PrewarmStats> {
            let policy = super::VisionCachePolicy::for_prewarm(contract);
            self.prewarm_request_with_policy(contract, &policy, images)
        }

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

        pub(in crate::gpu_engine) fn release_stale_device_images(&mut self) {
            let deleted = super::lock_run_scoped(&self.run_scoped.run_deletions).take_device_images();
            for (tenant_id, run_id) in &deleted {
                self.vision_cache.release_run(tenant_id, run_id);
            }
            self.vision_cache.expire(Instant::now());
        }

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
                            .as_chunks::<4>().0.iter()
                            .map(|&c| f32_to_bf16_bits(f32::from_le_bytes(c)))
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
            let done_ev = self.backend.create_event()?;
            unsafe {
                done_ev.record_on_raw(main_stream)?;
            }
            let mut pending = Vec::with_capacity(writes.len());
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
                        if unsafe { backend.copy_dtoh_raw(&mut host, dev.device_ptr()) }.is_err() {
                            continue;
                        }
                        let mut bf16_embeddings = Vec::with_capacity(host.len() / 4);
                        for &c in host.as_chunks::<4>().0 {
                            let f = f32::from_le_bytes(c);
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

        pub(in crate::gpu_engine) fn scrub_single_stream_after_turn(&mut self, ext: &GenerateRequestExt) {
            let zdr = ext.contract.as_ref().is_some_and(|c| c.zdr);
            if should_scrub_slot_vram(zdr, self.scrub_vram_on_release)
                && let Err(err) = self.scrub_single_stream_state()
            {
                warn!(error = %err, "failed to scrub the single-stream VRAM state");
            }
        }

        pub(in crate::gpu_engine) fn scrub_concurrent_slot(&self, pool: &ConcurrentGpuPool, slot: usize, private_pages: &[u32]) -> Result<()> {
            use qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
            let stream = self.backend.raw_stream();
            let zero = |buf: &ElasticKvBacking, first, count, stride| -> Result<()> {
                if let Some(bytes) = mapped_scrub_range(buf.bytes(), first, count, stride) {
                    self.mem_ops.memset_zero_async(
                        buf.device_ptr() + bytes.start as u64,
                        bytes.len(),
                        stream,
                    )?;
                }
                Ok(())
            };
            zero(&pool.slot_state, slot, 1, CONCURRENT_SLOT_STATE_BYTES)?;
            if let Some(spec) = pool.spec.as_ref().filter(|sp| slot < sp.spec_slots) {
                zero(&spec.slot_state_alt, slot, 1, CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES)?;
                zero(&spec.dflash2_rings, slot, 1, CONCURRENT_SPEC_RING_BYTES)?;
            }
            let kv_row = qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
            let scale_row = qwen4_core::NUM_KV_HEADS * 4;
            let runs = private_scrub_page_runs(private_pages);
            if self.hardware_profile.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
                && !self.hardware_profile.unified_memory
                && self.kv_cache_dtype == KvCacheDType::FP8E4M3
                && private_pages.len().div_ceil(SCRUB_PAGES_PER_TILE) < runs.len() * pool.kv_layers.len() * 4
                && let Some(kernel) = self.kernels.kv_fp8_scrub_private_pages_sm120.as_ref()
            {
                let mappings = pool.kv_layers.iter().map(|layer| {
                    [&layer.k_pages, &layer.v_pages, &layer.k_scales, &layer.v_scales]
                        .map(|buf| (buf.device_ptr(), buf.bytes()))
                });
                match scrub_private_page_tiles(private_pages, mappings, |plan, pages| {
                    let grid = (pages, plan.layers.len() as u32, 1);
                    let mut args = [std::ptr::from_mut(plan).cast()];
                    unsafe { kernel.launch(grid, (256, 1, 1), 0, stream, &mut args)? };
                    Ok(())
                }) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(err) => warn!(slot, error = %err, "retrying private page clear by physical range"),
                }
            }
            for layer in &pool.kv_layers {
                for (buf, row_bytes) in [
                    (&layer.k_pages, kv_row),
                    (&layer.v_pages, kv_row),
                    (&layer.k_scales, scale_row),
                    (&layer.v_scales, scale_row),
                ] {
                    for &(first, pages) in &runs {
                        zero(buf, first as usize, pages as usize, KV_PAGE_TOKENS * row_bytes)?;
                    }
                }
            }
            Ok(())
        }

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

        pub(in crate::gpu_engine) fn capture_live_state_pinned_raw(
            &mut self,
            prompt_len: usize,
            sanitize: bool,
        ) -> Result<(SanitizingCaptureBuf<PinnedHostBuffer>, CaptureSpans)> {
            let capture = self.capture_live_state_bytes(prompt_len, sanitize, false)?;
            Ok((capture.pinned, capture.spans))
        }

        fn capture_live_state_bytes(
            &mut self,
            prompt_len: usize,
            sanitize: bool,
            memory_only: bool,
        ) -> Result<LiveCapture> {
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
            let mtp_valid = self.mtp_kv_valid_len >= prompt_len;
            let qsa_compact = self.wave3c.qsa.as_ref().and_then(|q| q.snapshot(prompt_len));
            let mtp_fa = if mtp_valid {
                match self.mtp.as_ref().map(|m| &m.layer0.attn) {
                    Some(AttnGpu::Full(fa)) => Some(fa),
                    _ => None,
                }
            } else {
                None
            };
            let sizes = CaptureSizes {
                kv_layer_bytes,
                num_full_layers,
                mtp: mtp_fa.is_some(),
                ssm_bytes: self.ssm_bank_bytes,
                conv_bytes: self.conv_state_pool.bytes(),
                ple_conv_bytes: self.ple_layer1.as_ref().map(|_| PLE_CONV_STATE_BYTES),
                hc_bytes: HC_STREAM_BYTES,
            };
            let sparse = qsa_compact.map(|plan| plan.bytes);
            let mut spans = super::plan_capture_spans_with_qsa(sizes, sparse, prompt_len);
            let capacity = SnapshotStaging::new(&self.hardware_profile, sanitize || !memory_only).capacity(spans.total);
            let prompt = (capacity < spans.total).then(|| {
                let (aligned, prompt) = plan_capture_layout(sizes, sparse, prompt_len, Some(prompt_len));
                spans = aligned;
                prompt
            });
            let pinned = if let Some(pos) = self
                .capture_pinned_pool
                .iter()
                .position(|b| b.len() >= capacity)
            {
                self.capture_pinned_pool.swap_remove(pos)
            } else {
                if let Some(old) = self.capture_pinned_pool.pop() {
                    self.pinned_reaper.retire(old);
                }
                self.backend
                    .alloc_pinned_host_bytes(capacity)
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
            if let (Some(r), Some(plan), Some(qsa)) =
                (spans.qsa_pooled_k.as_ref(), qsa_compact, self.wave3c.qsa.as_ref())
            {
                copies.extend(qsa.regions(plan).map(|(src, ptr)| {
                    (r.start + src.start..r.start + src.end, ptr)
                }));
            }
            let buf = &mut pinned.as_mut()[..capacity];
            let streamed = if let Some(prompt) = prompt {
                let stop = self.single_stop.as_ref();
                let payload = capture_snapshot_payload(
                    buf,
                    &mut copies,
                    spans.total,
                    || prefill_cancelled(stop),
                    |dst, src| self.mem_ops.memcpy_dtoh_async(dst, src, stream),
                    || self.backend.synchronize().map_err(Into::into),
                ).context("stream live state capture")?;
                Some((prompt, payload))
            } else {
                for (dst, src) in copies {
                    if let Err(err) = self.mem_ops.memcpy_dtoh_async(&mut buf[dst], src, stream) {
                        let _ = self.backend.synchronize();
                        return Err(err).context("DtoH live state capture");
                    }
                }
                self.backend.synchronize()?;
                None
            };
            Ok(LiveCapture { pinned, spans, streamed })
        }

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
            self.restore_pinned_buf = Some(self.take_restore_staging(payload.len())?);
            let pinned = self.restore_pinned_buf.as_mut().and_then(Arc::get_mut)
                .expect("unique pinned restore buffer");
            pinned.as_mut_slice()[..payload.len()].copy_from_slice(payload);
            let stream = self.backend.raw_stream();
            unsafe {
                self.backend.copy_htod_async_on_stream(
                    payload_dev.device_ptr(),
                    &pinned.as_slice()[..payload.len()],
                    stream,
                )?;
            }
            self.backend.synchronize()?;
            let evicted = self.vram_tool_lru.insert(key.clone(), payload.len());
            for old_key in evicted {
                self.vram_tool_states.remove(&old_key);
            }
            let ptr = payload_dev.device_ptr();
            self.vram_tool_states
                .insert(key.clone(), VramToolState { payload_dev });
            Ok(Some(ptr))
        }

        pub fn restore_tool_state(&mut self, state: &FrozenToolState) -> Result<()> {
            let hdr = state.header();
            self.check_snapshot_fits(hdr)?;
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
                let span = hdr.qsa_pooled_k_bytes;
                let qsa_restored = if let Some(qsa) = self.wave3c.qsa.as_mut() {
                    qsa.restore(hdr.prompt_token_len, hdr.qsa_valid_len, span.len, |dst, r| {
                        self.mem_ops.memcpy_dtod_async(
                            dst, src_base + (span.offset + r.start) as u64, r.len(), stream,
                        )?;
                        Ok(())
                    })?
                } else {
                    false
                };
                if !qsa_restored {
                    self.invalidate_qsa();
                }
                self.next_rope_pos = hdr.next_rope_pos;
                self.vram_state_clean_key = Some(key.clone());
                self.live_single_prefix = None;
                if let Some(ref mut bank) = self.tool_state_bank {
                    bank.mark_active_vram(key);
                }
                return Ok(());
            }

            self.vram_kv_prefix_sig = None;
            self.upload_snapshot_from_host(hdr, state.payload(), state.zeroizes_on_drop())?;
            self.vram_kv_prefix_sig = Some(incoming_sig);
            self.vram_state_clean_key = Some(key.clone());
            self.live_single_prefix = None;
            if let Some(ref mut bank) = self.tool_state_bank {
                bank.mark_active_vram(key);
            }
            Ok(())
        }

        fn check_snapshot_fits(&self, hdr: &qwen4_cache::StateSnapshotHeader) -> Result<()> {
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
            if hdr.ssm_bytes.len != self.ssm_bank_bytes {
                bail!(
                    "snapshot ssm bytes {} != pool bytes {}",
                    hdr.ssm_bytes.len,
                    self.ssm_bank_bytes
                );
            }
            if hdr.conv_bytes.len != self.conv_state_pool.bytes() {
                bail!(
                    "snapshot conv bytes {} != pool bytes {}",
                    hdr.conv_bytes.len,
                    self.conv_state_pool.bytes()
                );
            }

            let full_layers = self.layers.iter().filter(|l| matches!(l.attn, AttnGpu::Full(_))).count();
            validate_snapshot_layers(hdr, full_layers)
        }

        pub(in crate::gpu_engine) fn lookup_session_state(
            &mut self,
            sp: &SessionPrefix<'_>,
            tokens: &[i32],
            compat: &SnapshotCompatCtx<'_>,
        ) -> Option<SessionRestore> {
            let join_tag = sp
                .contract
                .run_id
                .as_deref()
                .map(|rid| session_save_tag(rid, tokens));
            self.finish_pending_session_save_for(join_tag.as_deref(), tokens.len());
            if let Some(key) = sp.blind_key {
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
                    Ok(state) => snapshot_state_is_compatible(state.header(), compat)
                        .then(|| SessionRestore::Snapshot(Arc::new(state))),
                    Err(err) => {
                        debug!(error = %err, "blind L2 checkpoint miss");
                        None
                    }
                };
            }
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
            let matched_depth = match &step {
                qwen4_cache::ttl_session_cache::LookupStep::Hit(h) => h.depth,
                qwen4_cache::ttl_session_cache::LookupStep::NeedSsdRead(pending) => pending.depth,
            };
            if !should_restore_session_prefix(matched_depth, self.wave3c.min_restore_tokens) {
                return None;
            }
            let loaded = match step {
                qwen4_cache::ttl_session_cache::LookupStep::Hit(hit) =>
                    SessionRestore::from_payload(hit.payload, hit.depth, tokens),
                qwen4_cache::ttl_session_cache::LookupStep::NeedSsdRead(pending) => {
                    let direct = self.hardware_profile.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
                        && !self.hardware_profile.unified_memory && !compat.mtp_active;
                    let staging = self.restore_pinned_buf.as_mut().filter(|_| direct);
                    SessionRestore::from_ssd(&pending, staging, tokens, || prefill_cancelled(self.single_stop.as_ref()))
                }
            };
            match loaded {
                Ok(state) => state.filter(|s| snapshot_state_is_compatible(s.header(), compat)),
                Err(err) => {
                    warn!(error = %err, depth = matched_depth, "failed to load L2 session checkpoint");
                    None
                }
            }
        }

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

        pub(in crate::gpu_engine) fn restore_session_state(&mut self, state: &SessionRestore) -> Result<()> {
            let (hdr, payload, sanitize) = state.parts();
            self.check_snapshot_fits(hdr)?;
            self.vram_kv_prefix_sig = None;
            self.vram_state_clean_key = None;
            self.live_single_prefix = None;
            if let Some(ref mut bank) = self.tool_state_bank {
                bank.clear_active_vram();
            }
            self.upload_snapshot_from_host(hdr, payload, sanitize)
        }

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
            if prefill_cancelled(self.single_stop.as_ref()) {
                return;
            }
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
            tracing::debug!(depth = tokens.len(), save_tag = %save_tag, "enqueued L2 session checkpoint");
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

        fn raw_static_capture<B>(
            &self,
            tokens: &[i32],
            spans: CaptureSpans,
            buf: B,
        ) -> RawCapturedSessionState<B> {
            let num_full_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.attn, AttnGpu::Full(_)))
                .count();
            RawCapturedSessionState {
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
            }
        }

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
            let memory_only = self.config.state_dir.is_none() && self.tool_state_bank.is_none();
            let capture = match self.capture_live_state_bytes(tokens.len(), false, memory_only) {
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
            let (state, pinned) = if let Some((prompt, payload)) = capture.streamed {
                let raw = self.raw_static_capture(tokens, capture.spans, payload);
                (raw.finish_memory_capture(prompt), capture.pinned)
            } else {
                let raw = self.raw_static_capture(tokens, capture.spans, capture.pinned);
                (raw.build_static_prefix(self.config.state_dir.as_deref(), self.tool_state_bank.as_ref()), raw.buf)
            };
            match state {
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
                        let page_ids = vec![HOST_SNAPSHOT_NO_KV_PAGE_ID; aligned_pages];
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
                pinned.into_reusable(),
                SESSION_PINNED_POOL_MAX_IDLE,
                &self.pinned_reaper,
            );
        }

        pub(in crate::gpu_engine) fn lcp_radix_split_depth(
            &self,
            tenant_id: Option<&str>,
            prompt_tokens: &[i32],
            min_exclusive: usize,
        ) -> Option<usize> {
            compute_lcp_radix_split_depth(
                &self.recent_prefix_prompts,
                tenant_id,
                prompt_tokens,
                min_exclusive,
            )
        }

        pub(in crate::gpu_engine) fn record_recent_prefix_prompt(
            &mut self,
            tenant_id: Option<&str>,
            run_id: Option<&str>,
            tokens: &[i32],
        ) {
            record_recent_prefix_prompt_into(
                &mut self.recent_prefix_prompts,
                tenant_id,
                run_id,
                tokens,
            );
        }

        pub(in crate::gpu_engine) fn save_radix_prefix_state(
            &mut self,
            ext: &GenerateRequestExt,
            tenant_id: Option<&str>,
            tokens: &[i32],
            ttl_secs: u64,
        ) {
            if ttl_secs == 0 || ext.final_turn || tokens.is_empty() {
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
                    warn!(error = %err, "failed to capture LCP radix prefix state");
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
                warn!(error = %err, "failed to snapshot DFlash2 ring for LCP radix prefix");
            }
            let num_full_layers = self
                .layers
                .iter()
                .filter(|l| matches!(l.attn, AttnGpu::Full(_)))
                .count();
            let raw = RawCapturedSessionState {
                buf,
                spans,
                tool_id: LCP_RADIX_TOOL_ID.to_string(),
                release: "runtime".to_string(),
                prompt_tokens: tokens.to_vec(),
                next_rope_pos: self.next_rope_pos,
                kv_dtype: self.kv_cache_dtype,
                num_full_layers,
                num_linear_layers: self.layers.len() - num_full_layers,
                weights_fingerprint: self.weights_fingerprint,
            };
            match raw.build_memory_prefix() {
                Ok(state) => {
                    let aligned_pages = tokens.len() / qwen4_core::DEFAULT_PAGE_SIZE;
                    if aligned_pages > 0 {
                        let page_ids = vec![HOST_SNAPSHOT_NO_KV_PAGE_ID; aligned_pages];
                        let _ = self.unified_radix_cache.insert(
                            (tenant_id, run_id),
                            tokens,
                            page_ids,
                            Arc::new(state),
                            Instant::now(),
                            ttl_secs,
                        );
                        info!(depth = tokens.len(), "cached LCP radix prefix state");
                    }
                }
                Err(err) => {
                    warn!(error = %err, "failed to build LCP radix prefix FrozenToolState");
                }
            }
            super::push_pinned_buf_reaped(
                &mut self.capture_pinned_pool,
                raw.buf.into_reusable(),
                SESSION_PINNED_POOL_MAX_IDLE,
                &self.pinned_reaper,
            );
        }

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
            match raw.build_static_prefix(self.config.state_dir.as_deref(), self.tool_state_bank.as_ref()) {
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
                        let page_ids = vec![HOST_SNAPSHOT_NO_KV_PAGE_ID; aligned_pages];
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

        fn take_restore_staging(&mut self, len: usize) -> Result<Arc<PinnedHostBuffer>> {
            if let Some(mut buf) = self.restore_pinned_buf.take() {
                if buf.len() >= len && Arc::get_mut(&mut buf).is_some() {
                    return Ok(buf);
                }
                if let Some(old) = Arc::into_inner(buf) {
                    self.pinned_reaper.retire(old);
                }
            }
            self.backend.alloc_pinned_host_bytes(len)
                .map(Arc::new)
                .context("alloc pinned restore buffer")
        }

        fn upload_snapshot_from_host(
            &mut self,
            hdr: &qwen4_cache::StateSnapshotHeader,
            payload: &[u8],
            sanitize: bool,
        ) -> Result<()> {
            self.backend.make_current()?;
            self.ensure_single_stream_kv_mapped(hdr.prompt_token_len)?;
            let already_staged = !sanitize && self.restore_pinned_buf.as_ref().is_some_and(|buf| {
                payload.as_ptr() == buf.as_ptr() && payload.len() <= buf.len()
            });
            let upload = |engine: &mut Self, bytes: &[u8], staging: Option<&mut [u8]>| {
                let copied = engine.upload_snapshot_sections(hdr, bytes, staging);
                if copied.is_err() {
                    let _ = engine.backend.synchronize();
                    engine.invalidate_qsa();
                }
                copied
            };
            let qsa_restored = if already_staged {
                upload(self, payload, None)?
            } else {
                let mode = SnapshotStaging::new(&self.hardware_profile, sanitize);
                let capacity = mode.capacity(payload.len());
                let mut staging = self.take_restore_staging(capacity)?;
                let unique = Arc::get_mut(&mut staging).expect("unique pinned restore buffer");
                let result = if capacity < payload.len() {
                    upload(self, payload, Some(&mut unique.as_mut()[..capacity]))
                } else {
                    upload_via_staging(unique, payload, mode, |bytes| upload(self, bytes, None))
                };
                self.restore_pinned_buf = Some(staging);
                result?
            };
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

        fn upload_snapshot_sections(
            &mut self,
            hdr: &qwen4_cache::StateSnapshotHeader,
            payload: &[u8],
            mut staging: Option<&mut [u8]>,
        ) -> Result<bool> {
            let (kv_data_bytes, kv_scale_bytes) =
                kv_layer_data_and_scale_bytes(hdr.prompt_token_len, hdr.kv_dtype);
            let kv_layer_bytes = kv_data_bytes + kv_scale_bytes;
            let stream = self.backend.raw_stream();
            let ssm_bank0_ptr = self.ssm_pool_ptr_for_bank(0);
            let mut copy = |dst, src: &[u8]| {
                upload_snapshot_region(
                    staging.as_deref_mut(),
                    dst,
                    src,
                    self.single_stop.as_ref(),
                    |address, chunk| unsafe {
                        self.backend.copy_htod_async_on_stream(address, chunk, stream).map_err(Into::into)
                    },
                    || self.backend.synchronize().map_err(Into::into),
                )
            };
            let section = |span: qwen4_cache::SectionSpan| &payload[span.offset..span.offset + span.len];
            self.active_ssm_bank = 0;
            copy(ssm_bank0_ptr, section(hdr.ssm_bytes))?;
            copy(self.conv_state_pool.device_ptr(), section(hdr.conv_bytes))?;
            if let Some(ref ple) = self.ple_layer1 {
                if hdr.has_ple_conv && hdr.ple_conv_bytes.len == PLE_CONV_STATE_BYTES {
                    copy(ple.conv_state.device_ptr(), section(hdr.ple_conv_bytes))?;
                } else {
                    self.mem_ops.memset_zero_async(
                        ple.conv_state.device_ptr(),
                        PLE_CONV_STATE_BYTES,
                        stream,
                    )?;
                }
            }
            let layers = self.layers.iter().filter_map(|layer| match &layer.attn {
                AttnGpu::Full(fa) => Some(fa),
                AttnGpu::Linear(_) => None,
            });
            let mtp = self.mtp.as_ref().and_then(|mtp| match &mtp.layer0.attn {
                AttnGpu::Full(fa) if hdr.has_mtp_kv
                    && hdr.mtp_k_bytes.len == kv_layer_bytes
                    && hdr.mtp_v_bytes.len == kv_layer_bytes =>
                {
                    Some((hdr.mtp_k_bytes.offset, hdr.mtp_v_bytes.offset, fa))
                }
                _ => None,
            });
            let regions = layers.enumerate().map(|(i, fa)| {
                let off = i * kv_layer_bytes;
                (hdr.full_k_bytes.offset + off, hdr.full_v_bytes.offset + off, fa)
            });
            for (k, v, fa) in regions.chain(mtp) {
                copy(fa.k_cache.device_ptr(), &payload[k..k + kv_data_bytes])?;
                copy(fa.v_cache.device_ptr(), &payload[v..v + kv_data_bytes])?;
                if kv_scale_bytes > 0
                    && let (Some(ks), Some(vs)) = (&fa.k_scales, &fa.v_scales)
                {
                    copy(ks.device_ptr(), &payload[k + kv_data_bytes..k + kv_layer_bytes])?;
                    copy(vs.device_ptr(), &payload[v + kv_data_bytes..v + kv_layer_bytes])?;
                }
            }
            let span = hdr.qsa_pooled_k_bytes;
            let qsa_restored = if let Some(qsa) = self.wave3c.qsa.as_mut()
                && let Some(src) = payload.get(span.offset..span.offset.saturating_add(span.len))
            {
                qsa.restore(hdr.prompt_token_len, hdr.qsa_valid_len, src.len(), |dst, r| copy(dst, &src[r]))?
            } else {
                false
            };
            self.backend.synchronize()?;
            check_snapshot_upload(self.single_stop.as_ref())?;
            Ok(qsa_restored)
        }
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {
    pub(in crate::gpu_engine) use super::cuda_part::*;
}
