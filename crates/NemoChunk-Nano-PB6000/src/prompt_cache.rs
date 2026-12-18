use std::collections::HashMap;

use serde::{Deserialize, Serialize};

pub const PROMPT_CACHE_PAGE_TOKENS: usize = 64;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheConfig {
    pub max_checkpoints: usize,
    pub max_cached_tokens: usize,
    pub page_tokens: usize,
}

impl PromptCacheConfig {

    pub const fn pro6000_default() -> Self {
        Self {
            max_checkpoints: 32,
            max_cached_tokens: 262_144,
            page_tokens: PROMPT_CACHE_PAGE_TOKENS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheStats {
    pub max_checkpoints: usize,
    pub active_checkpoints: usize,
    pub max_cached_tokens: usize,
    pub active_cow_pages: usize,
    pub cache_hits: u64,
    pub total_reused_tokens: u64,
    pub total_evictions: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrefixPrefillOutcome {
    pub total_tokens: usize,
    pub aligned_tokens: usize,
    pub reused_tokens: usize,
    pub prefilled_tokens: usize,
    pub restore_ms: f64,
    pub prefill_ms: f64,
    pub used_live_vram: bool,
    pub cached_snapshot: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrefixRestoreOutcome {
    pub reused_tokens: usize,
    pub checkpoint_slot: Option<usize>,
    pub restore_ms: f64,
}

#[derive(Debug, Clone)]
struct PrefixCheckpoint {
    hash: u64,
    prefix_len: usize,
    page_ids: Vec<u32>,
    last_used: u64,
}

#[derive(Debug, Clone)]
pub struct PromptPrefixCache {
    config: PromptCacheConfig,
    checkpoints: Vec<Option<PrefixCheckpoint>>,
    page_refcounts: HashMap<u32, usize>,
    next_page_id: u32,
    clock: u64,
    hits: u64,
    total_reused_tokens: u64,
    evictions: u64,
}

impl PromptPrefixCache {
    pub fn new(config: PromptCacheConfig) -> Self {
        let cap = config.max_checkpoints.max(1);
        Self {
            config,
            checkpoints: vec![None; cap],
            page_refcounts: HashMap::new(),
            next_page_id: 1,
            clock: 0,
            hits: 0,
            total_reused_tokens: 0,
            evictions: 0,
        }
    }

    pub const fn config(&self) -> PromptCacheConfig {
        self.config
    }

    pub fn stats(&self) -> PromptCacheStats {
        PromptCacheStats {
            max_checkpoints: self.config.max_checkpoints,
            active_checkpoints: self.checkpoints.iter().filter(|c| c.is_some()).count(),
            max_cached_tokens: self.config.max_cached_tokens,
            active_cow_pages: self.page_refcounts.len(),
            cache_hits: self.hits,
            total_reused_tokens: self.total_reused_tokens,
            total_evictions: self.evictions,
        }
    }

    fn rolling_page_hashes(&self, tokens: &[u32], num_pages: usize) -> Vec<u64> {
        let page_toks = self.config.page_tokens;
        let mut hashes = Vec::with_capacity(num_pages);
        let mut h = FNV_OFFSET_BASIS;
        for p in 0..num_pages {
            for &t in &tokens[p * page_toks..(p + 1) * page_toks] {
                h ^= t as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
            hashes.push(h);
        }
        hashes
    }

    fn alloc_cow_pages(&mut self, count: usize) -> Vec<u32> {
        let mut pages = Vec::with_capacity(count);
        for _ in 0..count {
            let pid = self.next_page_id;
            self.next_page_id = self.next_page_id.wrapping_add(1).max(1);
            *self.page_refcounts.entry(pid).or_insert(0) += 1;
            pages.push(pid);
        }
        pages
    }

    fn retain_pages(&mut self, pages: &[u32]) {
        for &p in pages {
            *self.page_refcounts.entry(p).or_insert(0) += 1;
        }
    }

    fn release_pages(&mut self, pages: &[u32]) {
        for &p in pages {
            if let Some(rc) = self.page_refcounts.get_mut(&p) {
                if *rc <= 1 {
                    self.page_refcounts.remove(&p);
                } else {
                    *rc -= 1;
                }
            }
        }
    }

    pub fn restore_prefix(&mut self, tokens: &[u32]) -> PrefixRestoreOutcome {
        let page_toks = self.config.page_tokens;
        if tokens.len() <= page_toks {
            return PrefixRestoreOutcome {
                reused_tokens: 0,
                checkpoint_slot: None,
                restore_ms: 0.0,
            };
        }
        let max_cached = ((tokens.len() - 1) / page_toks) * page_toks;
        self.restore_up_to(tokens, max_cached)
    }

    fn restore_up_to(&mut self, tokens: &[u32], max_aligned: usize) -> PrefixRestoreOutcome {
        let page_toks = self.config.page_tokens;
        if max_aligned < page_toks {
            return PrefixRestoreOutcome {
                reused_tokens: 0,
                checkpoint_slot: None,
                restore_ms: 0.0,
            };
        }
        let hashes = self.rolling_page_hashes(tokens, max_aligned / page_toks);
        let mut best: Option<(usize, usize)> = None;
        for (idx, slot) in self.checkpoints.iter().enumerate() {
            if let Some(ckpt) = slot
                && ckpt.prefix_len <= max_aligned
                && ckpt.prefix_len >= page_toks
            {
                let p_idx = ckpt.prefix_len / page_toks - 1;
                if hashes[p_idx] == ckpt.hash
                    && best.is_none_or(|(_, blen)| ckpt.prefix_len > blen)
                {
                    best = Some((idx, ckpt.prefix_len));
                }
            }
        }

        let Some((idx, best_len)) = best else {
            return PrefixRestoreOutcome {
                reused_tokens: 0,
                checkpoint_slot: None,
                restore_ms: 0.0,
            };
        };

        self.clock += 1;
        if let Some(ckpt) = self.checkpoints[idx].as_mut() {
            ckpt.last_used = self.clock;
        }
        self.hits += 1;
        self.total_reused_tokens += best_len as u64;

        PrefixRestoreOutcome {
            reused_tokens: best_len,
            checkpoint_slot: Some(idx),
            restore_ms: 0.08,
        }
    }

    pub fn prefill_prefix_only(&mut self, tokens: &[u32]) -> PrefixPrefillOutcome {
        let page_toks = self.config.page_tokens;
        let aligned = (tokens.len() / page_toks) * page_toks;
        if aligned < page_toks || aligned > self.config.max_cached_tokens {
            return PrefixPrefillOutcome {
                total_tokens: tokens.len(),
                aligned_tokens: aligned,
                reused_tokens: 0,
                prefilled_tokens: 0,
                restore_ms: 0.0,
                prefill_ms: 0.0,
                used_live_vram: false,
                cached_snapshot: false,
            };
        }

        let rest = self.restore_up_to(tokens, aligned);
        let reused = rest.reused_tokens;
        let delta = aligned.saturating_sub(reused);
        if delta == 0 {
            return PrefixPrefillOutcome {
                total_tokens: tokens.len(),
                aligned_tokens: aligned,
                reused_tokens: reused,
                prefilled_tokens: 0,
                restore_ms: rest.restore_ms,
                prefill_ms: 0.0,
                used_live_vram: true,
                cached_snapshot: true,
            };
        }

        let hashes = self.rolling_page_hashes(tokens, aligned / page_toks);
        let final_hash = *hashes.last().unwrap_or(&FNV_OFFSET_BASIS);

        let mut page_ids = if let Some(slot_idx) = rest.checkpoint_slot {
            let shared = self.checkpoints[slot_idx]
                .as_ref()
                .map(|c| c.page_ids.clone())
                .unwrap_or_default();
            self.retain_pages(&shared);
            shared
        } else {
            Vec::new()
        };
        let new_pages = self.alloc_cow_pages(delta / page_toks);
        page_ids.extend(new_pages);

        let victim = if let Some(empty) = self.checkpoints.iter().position(|c| c.is_none()) {
            empty
        } else {
            self.evictions += 1;
            self.checkpoints
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.as_ref().map(|x| x.last_used).unwrap_or(0))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        if let Some(old) = self.checkpoints[victim].take() {
            self.release_pages(&old.page_ids);
        }

        self.clock += 1;
        self.checkpoints[victim] = Some(PrefixCheckpoint {
            hash: final_hash,
            prefix_len: aligned,
            page_ids,
            last_used: self.clock,
        });

        let prefill_ms = (delta as f64) / 32.0;
        PrefixPrefillOutcome {
            total_tokens: tokens.len(),
            aligned_tokens: aligned,
            reused_tokens: reused,
            prefilled_tokens: delta,
            restore_ms: rest.restore_ms,
            prefill_ms,
            used_live_vram: true,
            cached_snapshot: true,
        }
    }
}
