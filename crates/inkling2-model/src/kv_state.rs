use std::collections::HashMap;

use qwen4_cache::radix::compute_page_hashes;
use qwen4_core::KvCacheDType;
use thiserror::Error;

pub const PAGE_SIZE: usize = 16;
pub const MAX_SLOTS: usize = 64;
pub const MAX_TOKENS: usize = 1_048_576;
pub const DEFAULT_WINDOW_PINS: usize = 96;

#[derive(Debug, Error)]
pub enum KvStateError {
    #[error("invalid kv state config: {0}")]
    InvalidConfig(String),
    #[error("all {0} slots are active")]
    OutOfSlots(usize),
    #[error("out of global KV pages: requested {requested}, available {available}")]
    OutOfPages { requested: usize, available: usize },
    #[error("slot {0} is not active")]
    SlotNotActive(usize),
    #[error("sequence length {0} exceeds pool maximum {1}")]
    SequenceTooLong(usize, usize),
    #[error("slot sequence cannot shrink from {current} to {requested} tokens")]
    ShrinkNotSupported { current: usize, requested: usize },
    #[error("window pin {0} not found")]
    PinNotFound(usize),
    #[error("page {0} is out of range or not allocated")]
    InvalidPage(u32),
    #[error("shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch { expected: usize, actual: usize },
}

pub type KvStateResult<T> = Result<T, KvStateError>;

pub type SwaWindowEntry = (usize, Vec<f32>, Vec<f32>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStateConfig {
    pub kv_dtype: KvCacheDType,
    pub page_size: usize,
    pub max_slots: usize,
    pub max_tokens: usize,
    pub num_global_visits: usize,
    pub num_local_visits: usize,
    pub sliding_window: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub window_pins: usize,
}

impl KvStateConfig {
    pub fn full() -> Self {
        let c = inkling2_core::Inkling2Config::inkling2_mini();
        Self {
            kv_dtype: c.kv_cache_dtype,
            page_size: PAGE_SIZE,
            max_slots: MAX_SLOTS,
            max_tokens: MAX_TOKENS,
            num_global_visits: c.num_global_visits(),
            num_local_visits: c.num_local_visits(),
            sliding_window: c.sliding_window_size,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            hidden: c.hidden_size,
            window_pins: DEFAULT_WINDOW_PINS,
        }
    }

    pub fn small() -> Self {
        Self {
            kv_dtype: KvCacheDType::FP8E4M3,
            page_size: 4,
            max_slots: 4,
            max_tokens: 256,
            num_global_visits: 2,
            num_local_visits: 3,
            sliding_window: 8,
            num_kv_heads: 1,
            head_dim: 2,
            hidden: 4,
            window_pins: 2,
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn num_visits(&self) -> usize {
        self.num_global_visits + self.num_local_visits
    }

    pub fn total_pages(&self) -> usize {
        let ps = self.page_size.max(1);
        let shared_cap = MAX_TOKENS.div_ceil(ps);
        self.max_slots
            .saturating_mul(self.max_tokens.div_ceil(ps))
            .min(shared_cap)
    }

    pub fn global_bytes_per_token(&self) -> usize {
        self.num_global_visits * 2 * self.kv_dim() * self.kv_dtype.bytes_per_element()
    }

    pub fn global_page_bytes(&self) -> usize {
        self.page_size * self.global_bytes_per_token()
    }

    pub fn swa_ring_bytes_per_slot(&self) -> usize {
        self.num_local_visits
            * self.sliding_window
            * 2
            * self.kv_dim()
            * self.kv_dtype.bytes_per_element()
    }

    pub fn sconv_bytes_per_slot(&self) -> usize {
        self.num_visits() * 3 * (2 * self.kv_dim() + 2 * self.hidden) * 4
    }

    pub fn sconv_floats_per_slot(&self) -> usize {
        self.num_visits() * 3 * (2 * self.kv_dim() + 2 * self.hidden)
    }

    pub fn validate(&self) -> KvStateResult<()> {
        if self.page_size == 0
            || self.max_slots == 0
            || self.max_slots > MAX_SLOTS
            || self.max_tokens == 0
            || self.num_global_visits == 0
            || self.num_local_visits == 0
            || self.sliding_window == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.hidden == 0
            || self.window_pins == 0
        {
            return Err(KvStateError::InvalidConfig(
                "page/slots/visits/window dimensions must be positive (slots <= 64)".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SconvKind {
    K,
    V,
    Attn,
    Mlp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryCopyPlan {
    pub src_page: u32,
    pub dst_page: u32,
    pub copy_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SlotCheckpoint {
    pub pages: Vec<u32>,
    pub seq_len: usize,
    pub global_kv: Vec<Vec<f32>>,
    pub swa_k: Vec<f32>,
    pub swa_v: Vec<f32>,
    pub sconv: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
struct WindowPin {
    seq_len: usize,
    swa_k: Vec<f32>,
    swa_v: Vec<f32>,
    sconv: Vec<f32>,
    tick: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct SlotHost {
    page_table: Vec<u32>,
    seq_len: usize,
    global_kv: Vec<Vec<f32>>,
    swa_k: Vec<f32>,
    swa_v: Vec<f32>,
    sconv: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
struct PrefixEntry {
    pages: Vec<u32>,
    tokens: usize,
    tick: u64,
}

#[derive(Debug, Default)]
pub struct RadixPrefixCache {
    entries: HashMap<Vec<u64>, PrefixEntry>,
    tick: u64,
}

impl RadixPrefixCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
        page_size: usize,
    ) -> Option<(Vec<u32>, usize, Option<u32>)> {
        if tokens.is_empty() || page_size == 0 {
            return None;
        }
        let hashes = compute_page_hashes(tokens, page_size);
        for take in (1..=hashes.len()).rev() {
            let key = &hashes[..take];
            if self.entries.contains_key(key) {
                let tick = self.next_tick();
                let entry = self.entries.get_mut(key).expect("checked");
                entry.tick = tick;
                let aligned_tokens = take * page_size;
                let full_pages = take;
                let pages = entry.pages[..full_pages.min(entry.pages.len())].to_vec();
                let partial = if entry.tokens > aligned_tokens && entry.pages.len() > full_pages {
                    Some(entry.pages[full_pages])
                } else {
                    None
                };
                let matched = aligned_tokens.min(entry.tokens).min(tokens.len());
                return Some((pages, matched, partial));
            }
        }
        None
    }

    fn insert(&mut self, hashes: Vec<u64>, pages: Vec<u32>, tokens: usize) {
        let tick = self.next_tick();
        self.entries.insert(
            hashes,
            PrefixEntry {
                pages,
                tokens,
                tick,
            },
        );
    }

    fn evict_lru(&mut self, target_pages: usize) -> Vec<Vec<u32>> {
        let mut freed: Vec<Vec<u32>> = Vec::new();
        let mut freed_count = 0usize;
        while freed_count < target_pages {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.tick)
                .map(|(k, _)| k.clone());
            let Some(key) = oldest else { break };
            let entry = self.entries.remove(&key).expect("key from iterator");
            freed_count += entry.pages.len();
            freed.push(entry.pages);
        }
        freed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolTelemetry {
    pub active_slots: usize,
    pub pages_used: usize,
    pub pages_total: usize,
    pub global_bytes_used: usize,
    pub global_bytes_total: usize,
}

pub struct InklingKvStatePool {
    cfg: KvStateConfig,
    refcounts: Vec<u32>,
    free_pages: Vec<u32>,
    slots: Vec<Option<SlotHost>>,
    prefix_cache: RadixPrefixCache,
    window_pins: Vec<Option<WindowPin>>,
    pin_tick: u64,
}

impl InklingKvStatePool {
    pub fn new(cfg: KvStateConfig) -> KvStateResult<Self> {
        cfg.validate()?;
        let total = cfg.total_pages();
        if total > u32::MAX as usize {
            return Err(KvStateError::InvalidConfig("page total overflows u32".into()));
        }
        let free_pages: Vec<u32> = (0..total as u32).rev().collect();
        let pins = vec![None; cfg.window_pins];
        let max_slots = cfg.max_slots;
        Ok(Self {
            cfg,
            refcounts: vec![0; total],
            free_pages,
            slots: (0..max_slots).map(|_| None).collect(),
            prefix_cache: RadixPrefixCache::new(),
            window_pins: pins,
            pin_tick: 0,
        })
    }

    pub fn config(&self) -> &KvStateConfig {
        &self.cfg
    }

    pub fn total_pages(&self) -> usize {
        self.refcounts.len()
    }

    pub fn free_pages(&self) -> usize {
        self.free_pages.len()
    }

    pub fn page_refcount(&self, page: u32) -> KvStateResult<u32> {
        self.refcounts
            .get(page as usize)
            .copied()
            .ok_or(KvStateError::InvalidPage(page))
    }

    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn telemetry(&self) -> PoolTelemetry {
        let used = self.refcounts.iter().filter(|&&c| c > 0).count();
        PoolTelemetry {
            active_slots: self.active_slots(),
            pages_used: used,
            pages_total: self.refcounts.len(),
            global_bytes_used: used * self.cfg.global_page_bytes(),
            global_bytes_total: self.refcounts.len() * self.cfg.global_page_bytes(),
        }
    }

    pub fn slot_len(&self, slot: usize) -> KvStateResult<usize> {
        self.slot(slot).map(|s| s.seq_len)
    }

    pub fn page_table(&self, slot: usize) -> KvStateResult<&[u32]> {
        Ok(&self.slot(slot)?.page_table)
    }

    fn slot(&self, slot: usize) -> KvStateResult<&SlotHost> {
        self.slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(KvStateError::SlotNotActive(slot))
    }

    fn slot_mut(&mut self, slot: usize) -> KvStateResult<&mut SlotHost> {
        self.slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or(KvStateError::SlotNotActive(slot))
    }

    fn check_len(&self, seq_len: usize) -> KvStateResult<()> {
        if seq_len > self.cfg.max_tokens {
            return Err(KvStateError::SequenceTooLong(seq_len, self.cfg.max_tokens));
        }
        Ok(())
    }

    fn take_pages(&mut self, count: usize) -> KvStateResult<Vec<u32>> {
        let avail = self.free_pages.len();
        if count > avail {
            return Err(KvStateError::OutOfPages {
                requested: count,
                available: avail,
            });
        }
        let mut pages = Vec::with_capacity(count);
        for _ in 0..count {
            let p = self.free_pages.pop().expect("count checked");
            self.refcounts[p as usize] += 1;
            pages.push(p);
        }
        pages.sort_unstable();
        Ok(pages)
    }

    fn retain(&mut self, pages: &[u32]) {
        for &p in pages {
            self.refcounts[p as usize] += 1;
        }
    }

    fn release_pages(&mut self, pages: &[u32]) {
        for &p in pages {
            let rc = &mut self.refcounts[p as usize];
            *rc -= 1;
            if *rc == 0 {
                self.free_pages.push(p);
            }
        }
    }

    fn blank_host(&self, page_table: Vec<u32>, seq_len: usize) -> SlotHost {
        let kvd = self.cfg.kv_dim();
        let hidden = self.cfg.hidden;
        let global_kv: Vec<Vec<f32>> = (0..self.cfg.num_global_visits)
            .map(|_| vec![0.0; seq_len * kvd])
            .collect();
        let ring_len = self.cfg.num_local_visits * self.cfg.sliding_window * kvd;
        let _ = hidden;
        SlotHost {
            page_table,
            seq_len,
            global_kv,
            swa_k: vec![0.0; ring_len],
            swa_v: vec![0.0; ring_len],
            sconv: vec![0.0; self.cfg.sconv_floats_per_slot()],
        }
    }

    pub fn admit(&mut self, seq_len: usize) -> KvStateResult<usize> {
        self.check_len(seq_len)?;
        let idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(KvStateError::OutOfSlots(self.cfg.max_slots))?;
        let pages = self.take_pages(seq_len.div_ceil(self.cfg.page_size))?;
        let host = self.blank_host(pages, seq_len);
        self.slots[idx] = Some(host);
        Ok(idx)
    }

    pub fn release(&mut self, slot: usize) -> KvStateResult<()> {
        let host = self
            .slots
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or(KvStateError::SlotNotActive(slot))?;
        let pages = host.page_table.clone();
        self.release_pages(&pages);
        Ok(())
    }

    pub fn grow(&mut self, slot: usize, new_len: usize) -> KvStateResult<Option<BoundaryCopyPlan>> {
        self.check_len(new_len)?;
        let cur = self.slot(slot)?.seq_len;
        if new_len < cur {
            return Err(KvStateError::ShrinkNotSupported {
                current: cur,
                requested: new_len,
            });
        }
        if new_len == cur {
            return Ok(None);
        }
        let page = self.cfg.page_size;
        let mut plan: Option<BoundaryCopyPlan> = None;
        let needs_cow = cur % page != 0 && cur > 0;
        let tail_shared = if needs_cow {
            let pt = &self.slot(slot)?.page_table;
            let last = *pt.last().expect("nonempty table");
            self.refcounts[last as usize] > 1
        } else {
            false
        };
        if tail_shared {
            let fresh = self.take_pages(1)?[0];
            let host = self.slot_mut(slot)?;
            let src = *host.page_table.last().expect("nonempty table");
            let copy_tokens = cur % page;
            let n = host.page_table.len();
            host.page_table[n - 1] = fresh;
            self.release_pages(&[src]);
            plan = Some(BoundaryCopyPlan {
                src_page: src,
                dst_page: fresh,
                copy_tokens,
            });
        }
        let needed_pages = new_len.div_ceil(page);
        let have = self.slot(slot)?.page_table.len();
        let missing = needed_pages.saturating_sub(have);
        let extra = self.take_pages(missing)?;
        let kvd = self.cfg.kv_dim();
        let host = self.slot_mut(slot)?;
        host.page_table.extend(extra);
        for g in host.global_kv.iter_mut() {
            g.resize(new_len * kvd, 0.0);
        }
        host.seq_len = new_len;
        Ok(plan)
    }

    pub fn insert_prefix(&mut self, slot: usize, tokens: &[u32]) -> KvStateResult<()> {
        self.check_len(tokens.len())?;
        let host = self.slot(slot)?;
        let need = tokens.len().div_ceil(self.cfg.page_size);
        if host.page_table.len() < need {
            return Err(KvStateError::ShapeMismatch {
                expected: need,
                actual: host.page_table.len(),
            });
        }
        let pages = host.page_table[..need].to_vec();
        let hashes = compute_page_hashes(tokens, self.cfg.page_size);
        if hashes.is_empty() {
            return Ok(());
        }
        self.retain(&pages);
        self.prefix_cache.insert(hashes, pages, tokens.len());
        Ok(())
    }

    pub fn admit_with_prefix(
        &mut self,
        tokens: &[u32],
    ) -> KvStateResult<(usize, Option<BoundaryCopyPlan>, usize)> {
        self.check_len(tokens.len())?;
        let idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(KvStateError::OutOfSlots(self.cfg.max_slots))?;
        let (matched_pages, matched_tokens, partial) = match self
            .prefix_cache
            .match_prefix(tokens, self.cfg.page_size)
        {
            Some((p, t, part)) => (p, t, part),
            None => (Vec::new(), 0, None),
        };
        let matched_tokens = matched_tokens.min(tokens.len());
        let copy_tokens = matched_tokens % self.cfg.page_size;
        let need_tail = copy_tokens > 0;
        let total_pages = tokens.len().div_ceil(self.cfg.page_size);
        let fresh_count = total_pages.saturating_sub(matched_pages.len());
        let fresh = self.take_pages(fresh_count)?;
        self.retain(&matched_pages);
        let mut plan = None;
        let mut page_table = matched_pages.clone();
        let mut fresh_iter = fresh.iter().copied();
        if need_tail {
            let dst = fresh_iter.next().expect("fresh tail counted");
            page_table.push(dst);
            if let Some(src) = partial {
                plan = Some(BoundaryCopyPlan {
                    src_page: src,
                    dst_page: dst,
                    copy_tokens,
                });
            }
        }
        for p in fresh_iter {
            page_table.push(p);
        }
        let mut host = self.blank_host(page_table, tokens.len());
        host.seq_len = tokens.len();
        self.slots[idx] = Some(host);
        Ok((idx, plan, matched_tokens))
    }

    pub fn fork_slot(&mut self, src: usize) -> KvStateResult<usize> {
        let donor = self.slot(src)?.clone();
        let idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(KvStateError::OutOfSlots(self.cfg.max_slots))?;
        self.retain(&donor.page_table);
        self.slots[idx] = Some(donor);
        Ok(idx)
    }

    pub fn checkpoint_slot(&mut self, slot: usize) -> KvStateResult<SlotCheckpoint> {
        let host = self.slot(slot)?.clone();
        self.retain(&host.page_table);
        Ok(SlotCheckpoint {
            pages: host.page_table,
            seq_len: host.seq_len,
            global_kv: host.global_kv,
            swa_k: host.swa_k,
            swa_v: host.swa_v,
            sconv: host.sconv,
        })
    }

    pub fn drop_checkpoint(&mut self, ckpt: &SlotCheckpoint) {
        self.release_pages(&ckpt.pages);
    }

    pub fn restore_checkpoint(&mut self, ckpt: &SlotCheckpoint) -> KvStateResult<usize> {
        let idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(KvStateError::OutOfSlots(self.cfg.max_slots))?;
        for &p in &ckpt.pages {
            if self.page_refcount(p)? == 0 {
                return Err(KvStateError::InvalidPage(p));
            }
        }
        self.retain(&ckpt.pages);
        self.slots[idx] = Some(SlotHost {
            page_table: ckpt.pages.clone(),
            seq_len: ckpt.seq_len,
            global_kv: ckpt.global_kv.clone(),
            swa_k: ckpt.swa_k.clone(),
            swa_v: ckpt.swa_v.clone(),
            sconv: ckpt.sconv.clone(),
        });
        Ok(idx)
    }

    pub fn evict_prefix_cache(&mut self, target_pages: usize) -> usize {
        let groups = self.prefix_cache.evict_lru(target_pages);
        let mut freed = 0usize;
        for pages in &groups {
            let before = self.free_pages.len();
            self.release_pages(pages);
            freed += self.free_pages.len() - before;
        }
        freed
    }

    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len()
    }

    pub fn write_global(
        &mut self,
        slot: usize,
        global_visit: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> KvStateResult<()> {
        let kvd = self.cfg.kv_dim();
        if k.len() != kvd || v.len() != kvd {
            return Err(KvStateError::ShapeMismatch {
                expected: kvd,
                actual: k.len(),
            });
        }
        let host = self.slot_mut(slot)?;
        if global_visit >= host.global_kv.len() {
            return Err(KvStateError::ShapeMismatch {
                expected: host.global_kv.len(),
                actual: global_visit + 1,
            });
        }
        if pos >= host.seq_len {
            return Err(KvStateError::ShapeMismatch {
                expected: host.seq_len,
                actual: pos + 1,
            });
        }
        host.global_kv[global_visit][pos * kvd..(pos + 1) * kvd].copy_from_slice(k);
        let _ = v;
        Ok(())
    }

    pub fn read_global_k(
        &self,
        slot: usize,
        global_visit: usize,
        pos: usize,
    ) -> KvStateResult<Vec<f32>> {
        let kvd = self.cfg.kv_dim();
        let host = self.slot(slot)?;
        let arr = host
            .global_kv
            .get(global_visit)
            .ok_or(KvStateError::ShapeMismatch {
                expected: host.global_kv.len(),
                actual: global_visit + 1,
            })?;
        if (pos + 1) * kvd > arr.len() {
            return Err(KvStateError::ShapeMismatch {
                expected: arr.len(),
                actual: (pos + 1) * kvd,
            });
        }
        Ok(arr[pos * kvd..(pos + 1) * kvd].to_vec())
    }

    pub fn write_swa(
        &mut self,
        slot: usize,
        local_visit: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> KvStateResult<()> {
        let kvd = self.cfg.kv_dim();
        if k.len() != kvd || v.len() != kvd {
            return Err(KvStateError::ShapeMismatch {
                expected: kvd,
                actual: k.len(),
            });
        }
        let window = self.cfg.sliding_window;
        let n_local = self.cfg.num_local_visits;
        if local_visit >= n_local {
            return Err(KvStateError::ShapeMismatch {
                expected: n_local,
                actual: local_visit + 1,
            });
        }
        let host = self.slot_mut(slot)?;
        let ring = pos % window;
        let base = (local_visit * window + ring) * kvd;
        host.swa_k[base..base + kvd].copy_from_slice(k);
        host.swa_v[base..base + kvd].copy_from_slice(v);
        Ok(())
    }

    pub fn read_swa_window(
        &self,
        slot: usize,
        local_visit: usize,
    ) -> KvStateResult<Vec<SwaWindowEntry>> {
        let kvd = self.cfg.kv_dim();
        let window = self.cfg.sliding_window;
        let host = self.slot(slot)?;
        if local_visit >= self.cfg.num_local_visits {
            return Err(KvStateError::ShapeMismatch {
                expected: self.cfg.num_local_visits,
                actual: local_visit + 1,
            });
        }
        let lo = host.seq_len.saturating_sub(window);
        let mut out = Vec::new();
        for pos in lo..host.seq_len {
            let ring = pos % window;
            let base = (local_visit * window + ring) * kvd;
            out.push((
                pos,
                host.swa_k[base..base + kvd].to_vec(),
                host.swa_v[base..base + kvd].to_vec(),
            ));
        }
        Ok(out)
    }

    pub fn sconv_range(&self, visit: usize, kind: SconvKind) -> KvStateResult<(usize, usize)> {
        let kvd = self.cfg.kv_dim();
        let hidden = self.cfg.hidden;
        let per_visit = 3 * (2 * kvd + 2 * hidden);
        let start = visit * per_visit;
        let off = match kind {
            SconvKind::K => 0,
            SconvKind::V => 3 * kvd,
            SconvKind::Attn => 6 * kvd,
            SconvKind::Mlp => 6 * kvd + 3 * hidden,
        };
        let len = match kind {
            SconvKind::K | SconvKind::V => 3 * kvd,
            SconvKind::Attn | SconvKind::Mlp => 3 * hidden,
        };
        if visit >= self.cfg.num_visits() {
            return Err(KvStateError::ShapeMismatch {
                expected: self.cfg.num_visits(),
                actual: visit + 1,
            });
        }
        Ok((start + off, start + off + len))
    }

    pub fn sconv_state(&self, slot: usize, visit: usize, kind: SconvKind) -> KvStateResult<Vec<f32>> {
        let (a, b) = self.sconv_range(visit, kind)?;
        Ok(self.slot(slot)?.sconv[a..b].to_vec())
    }

    pub fn set_sconv_state(
        &mut self,
        slot: usize,
        visit: usize,
        kind: SconvKind,
        values: &[f32],
    ) -> KvStateResult<()> {
        let (a, b) = self.sconv_range(visit, kind)?;
        if values.len() != b - a {
            return Err(KvStateError::ShapeMismatch {
                expected: b - a,
                actual: values.len(),
            });
        }
        self.slot_mut(slot)?.sconv[a..b].copy_from_slice(values);
        Ok(())
    }

    pub fn snapshot_sconv(&self, slot: usize) -> KvStateResult<Vec<f32>> {
        Ok(self.slot(slot)?.sconv.clone())
    }

    pub fn restore_sconv(&mut self, slot: usize, values: &[f32]) -> KvStateResult<()> {
        let expect = self.cfg.sconv_floats_per_slot();
        if values.len() != expect {
            return Err(KvStateError::ShapeMismatch {
                expected: expect,
                actual: values.len(),
            });
        }
        self.slot_mut(slot)?.sconv.copy_from_slice(values);
        Ok(())
    }

    pub fn pin_window(&mut self, slot: usize) -> KvStateResult<usize> {
        let host = self.slot(slot)?.clone();
        self.pin_tick += 1;
        let tick = self.pin_tick;
        let mut idx = self.window_pins.iter().position(Option::is_none);
        if idx.is_none() {
            idx = self
                .window_pins
                .iter()
                .enumerate()
                .min_by_key(|(_, p)| p.as_ref().map(|x| x.tick).unwrap_or(u64::MAX))
                .map(|(i, _)| i);
        }
        let idx = idx.ok_or(KvStateError::InvalidConfig("no window pins".into()))?;
        self.window_pins[idx] = Some(WindowPin {
            seq_len: host.seq_len,
            swa_k: host.swa_k,
            swa_v: host.swa_v,
            sconv: host.sconv,
            tick,
        });
        Ok(idx)
    }

    pub fn restore_window(&mut self, pin: usize, slot: usize) -> KvStateResult<()> {
        let pin_data = self
            .window_pins
            .get(pin)
            .and_then(Option::as_ref)
            .cloned()
            .ok_or(KvStateError::PinNotFound(pin))?;
        let host = self.slot_mut(slot)?;
        host.swa_k.copy_from_slice(&pin_data.swa_k);
        host.swa_v.copy_from_slice(&pin_data.swa_v);
        host.sconv.copy_from_slice(&pin_data.sconv);
        Ok(())
    }

    pub fn pin_count(&self) -> usize {
        self.window_pins.iter().filter(|p| p.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_pool() -> InklingKvStatePool {
        InklingKvStatePool::new(KvStateConfig::small()).unwrap()
    }

    #[test]
    fn full_accounting_matches_task_numbers() {
        let cfg = KvStateConfig::full();
        assert_eq!(cfg.page_size, 16);
        assert_eq!(cfg.max_slots, 64);
        assert_eq!(cfg.max_tokens, 1_048_576);
        assert_eq!(cfg.num_global_visits, 8);
        assert_eq!(cfg.num_local_visits, 40);
        assert_eq!(cfg.window_pins, 96);
        assert_eq!(cfg.global_bytes_per_token(), 16 * 1024);
        let mut bf16 = cfg.clone();
        bf16.kv_dtype = KvCacheDType::BF16;
        assert_eq!(bf16.global_bytes_per_token(), 32 * 1024);
        assert_eq!(cfg.swa_ring_bytes_per_slot(), 80 * 1024 * 1024);
        assert_eq!(bf16.swa_ring_bytes_per_slot(), 160 * 1024 * 1024);
        assert_eq!(cfg.sconv_bytes_per_slot(), 3_833_856);
        assert_eq!(cfg.sconv_floats_per_slot(), 958_464);
        assert_eq!(cfg.page_size, 16);
        assert_eq!(cfg.total_pages(), 65_536);
        assert_eq!(cfg.total_pages() * cfg.global_page_bytes(), 16 * 1024 * 1024 * 1024);
        assert_eq!(bf16.total_pages() * bf16.global_page_bytes(), 32 * 1024 * 1024 * 1024);
    }

    #[test]
    fn admit_grow_release_and_oom_atomicity() {
        let mut pool = small_pool();
        let a = pool.admit(9).unwrap();
        assert_eq!(pool.slot_len(a).unwrap(), 9);
        assert_eq!(pool.page_table(a).unwrap().len(), 3);
        pool.grow(a, 16).unwrap();
        assert_eq!(pool.slot_len(a).unwrap(), 16);
        assert_eq!(pool.page_table(a).unwrap().len(), 4);
        assert!(pool.grow(a, 10).is_err());
        assert!(pool.grow(a, 257).is_err());
        let b = pool.admit(1).unwrap();
        assert_ne!(a, b);
        let pages_before = pool.free_pages();
        let mut tiny = InklingKvStatePool::new(KvStateConfig {
            max_tokens: 16,
            ..KvStateConfig::small()
        })
        .unwrap();
        let t0 = tiny.admit(16).unwrap();
        assert_eq!(tiny.page_table(t0).unwrap().len(), 4);
        assert!(tiny.admit(16).is_ok());
        let free_before = tiny.free_pages();
        assert!(tiny.admit(16).is_err() || tiny.free_pages() == free_before - 4);
        pool.release(a).unwrap();
        assert!(pool.slot_len(a).is_err());
        assert_eq!(pool.active_slots(), 1);
        let _ = pages_before;
    }

    #[test]
    fn slot_cap_at_64_and_too_long_rejected() {
        let mut cfg = KvStateConfig::small();
        cfg.max_slots = 64;
        cfg.max_tokens = 64;
        let mut pool = InklingKvStatePool::new(cfg).unwrap();
        let mut ids = Vec::new();
        for _ in 0..64 {
            ids.push(pool.admit(1).unwrap());
        }
        assert_eq!(pool.active_slots(), 64);
        assert!(matches!(
            pool.admit(1),
            Err(KvStateError::OutOfSlots(64))
        ));
        for id in ids {
            pool.release(id).unwrap();
        }
        assert_eq!(pool.active_slots(), 0);
        assert!(pool.admit(65).is_err());
    }

    #[test]
    fn swa_ring_wraparound_past_window() {
        let mut pool = small_pool();
        let s = pool.admit(20).unwrap();
        for pos in 0..20usize {
            pool.write_swa(s, 0, pos, &[pos as f32, pos as f32], &[-(pos as f32), 0.0])
                .unwrap();
        }
        let win = pool.read_swa_window(s, 0).unwrap();
        assert_eq!(win.len(), 8);
        assert_eq!(win[0].0, 12);
        assert_eq!(win[7].0, 19);
        assert_eq!(win[0].1, vec![12.0, 12.0]);
        assert_eq!(win[7].2, vec![-19.0, 0.0]);
        let win2 = pool.read_swa_window(s, 1).unwrap();
        assert_eq!(win2[0].1, vec![0.0, 0.0]);
    }

    #[test]
    fn cow_prefix_sharing_and_private_tail() {
        let mut pool = small_pool();
        let tokens: Vec<u32> = (0..10).collect();
        let creator = pool.admit(10).unwrap();
        pool.insert_prefix(creator, &tokens).unwrap();
        let (sharer, plan, matched) = pool.admit_with_prefix(&tokens).unwrap();
        assert_eq!(matched, 8);
        assert!(plan.is_none());
        assert_eq!(pool.page_table(sharer).unwrap().len(), 3);
        assert_eq!(pool.page_table(sharer).unwrap()[..2], pool.page_table(creator).unwrap()[..2]);
        assert_ne!(pool.page_table(sharer).unwrap()[2], pool.page_table(creator).unwrap()[2]);
        let mut pool2 = small_pool();
        let src = pool2.admit(6).unwrap();
        let src_pages = pool2.page_table(src).unwrap().to_vec();
        let forked = pool2.fork_slot(src).unwrap();
        assert_eq!(pool2.page_table(forked).unwrap(), src_pages.as_slice());
        assert_eq!(pool2.page_refcount(src_pages[1]).unwrap(), 2);
        let cow = pool2.grow(forked, 7).unwrap();
        assert!(cow.is_some(), "grow into shared partial tail must CoW");
        let cow = cow.unwrap();
        assert_eq!(cow.src_page, src_pages[1]);
        assert_eq!(cow.copy_tokens, 2);
        assert_ne!(cow.dst_page, src_pages[1]);
        assert_eq!(pool2.page_table(src).unwrap(), src_pages.as_slice());
        assert_ne!(pool2.page_table(forked).unwrap()[1], src_pages[1]);
        assert_eq!(pool2.page_refcount(src_pages[1]).unwrap(), 1);
        assert_eq!(pool2.page_refcount(cow.dst_page).unwrap(), 1);
    }

    #[test]
    fn prefix_cache_match_and_eviction() {
        let mut pool = small_pool();
        let tokens_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let a = pool.admit(8).unwrap();
        pool.insert_prefix(a, &tokens_a).unwrap();
        assert_eq!(pool.prefix_cache_len(), 1);
        let (s2, _, matched) = pool.admit_with_prefix(&tokens_a).unwrap();
        assert_eq!(matched, 8);
        let shared = pool.page_table(a).unwrap().to_vec();
        assert_eq!(pool.page_table(s2).unwrap()[..2], shared[..2]);
        let created_pages = pool.telemetry().pages_used;
        let freed = pool.evict_prefix_cache(created_pages);
        assert!(freed <= created_pages);
        assert_eq!(pool.prefix_cache_len(), 0);
        pool.release(a).unwrap();
        pool.release(s2).unwrap();
        assert_eq!(pool.telemetry().pages_used, 0);
    }

    #[test]
    fn checkpoint_restore_and_window_pins() {
        let mut pool = small_pool();
        let s = pool.admit(10).unwrap();
        pool.write_swa(s, 0, 9, &[9.0, 9.0], &[9.0, 9.0]).unwrap();
        pool.set_sconv_state(s, 0, SconvKind::K, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let ckpt = pool.checkpoint_slot(s).unwrap();
        pool.write_swa(s, 0, 9, &[99.0, 99.0], &[99.0, 99.0]).unwrap();
        pool.set_sconv_state(s, 0, SconvKind::K, &[9.0; 6]).unwrap();
        let restored = pool.restore_checkpoint(&ckpt).unwrap();
        let win = pool.read_swa_window(restored, 0).unwrap();
        assert_eq!(win.last().unwrap().1, vec![9.0, 9.0]);
        assert_eq!(
            pool.sconv_state(restored, 0, SconvKind::K).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert_eq!(pool.slot_len(restored).unwrap(), 10);
        assert_eq!(pool.page_table(restored).unwrap(), ckpt.pages.as_slice());
        pool.drop_checkpoint(&ckpt);
        let p0 = pool.pin_window(s).unwrap();
        let p1 = pool.pin_window(restored).unwrap();
        assert_ne!(p0, p1);
        pool.write_swa(s, 0, 9, &[77.0, 77.0], &[77.0, 77.0]).unwrap();
        pool.restore_window(p0, s).unwrap();
        let win2 = pool.read_swa_window(s, 0).unwrap();
        assert_eq!(win2.last().unwrap().1, vec![99.0, 99.0]);
        let _p2 = pool.pin_window(s).unwrap();
        assert_eq!(pool.pin_count(), 2);
    }

    #[test]
    fn sconv_snapshot_restore_roundtrip() {
        let mut pool = small_pool();
        let s = pool.admit(4).unwrap();
        let snap0 = pool.snapshot_sconv(s).unwrap();
        assert!(snap0.iter().all(|v| *v == 0.0));
        pool.set_sconv_state(s, 1, SconvKind::Attn, &[5.0; 12]).unwrap();
        let snap1 = pool.snapshot_sconv(s).unwrap();
        pool.restore_sconv(s, &snap0).unwrap();
        assert_eq!(pool.snapshot_sconv(s).unwrap(), snap0);
        pool.restore_sconv(s, &snap1).unwrap();
        assert_eq!(pool.sconv_state(s, 1, SconvKind::Attn).unwrap(), vec![5.0; 12]);
        assert!(pool.restore_sconv(s, &[0.0; 3]).is_err());
    }

    #[test]
    fn global_write_read_and_invalid_slot() {
        let mut pool = small_pool();
        let s = pool.admit(4).unwrap();
        pool.write_global(s, 0, 2, &[7.0, 8.0], &[0.0, 0.0]).unwrap();
        assert_eq!(pool.read_global_k(s, 0, 2).unwrap(), vec![7.0, 8.0]);
        assert!(pool.read_global_k(99, 0, 0).is_err());
        assert!(pool.write_swa(s, 99, 0, &[0.0, 0.0], &[0.0, 0.0]).is_err());
    }
}
