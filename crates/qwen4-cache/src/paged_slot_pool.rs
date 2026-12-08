//! 64-slot continuous-batching pool of paged KV pages and SSM state slots.
//!
//! Each active request ("slot") owns a page table of physical KV page ids plus one SSM state
//! slot. Pages are handed out from a shared free list and growth is all-or-nothing, so a
//! failed step never leaves a half-extended page table.
//!
//! Full pages of a pinned shared prefix (one system prompt served to many slots) are the one
//! exception to "no aliasing": they are refcounted and mapped read-only into every slot that
//! starts from that prefix. A page returns to the free list only when its refcount reaches 0.
//! Private pages (the copied partial tail page and everything grown later) always have
//! refcount 1 and are never mapped into another slot.

use std::collections::HashMap;

use qwen4_core::{FULL_HEAD_DIM, KvCacheDType, NUM_FULL_ATTENTION_LAYERS, NUM_KV_HEADS};
use thiserror::Error;

/// Hard cap on concurrently decoding requests.
pub const MAX_CONCURRENT_SLOTS: usize = 64;
/// SSM slot count sized for RTX 5090 (32 GiB VRAM) deployments.
pub const RTX5090_DEFAULT_CONCURRENT_SLOTS: usize = 16;
/// Active-slot count the autoscaler aims for: the top of the `SpecMode::Light` band.
pub const DEFAULT_AUTOSCALE_TARGET: usize = 8;
/// Tokens per KV page, matching `qwen4_core::DEFAULT_PAGE_SIZE` (16).
pub const KV_PAGE_TOKENS: usize = 16;
/// Layers holding KV per page: the 10 full-attention layers (MTP is never paged into the slot pool).
pub const KV_PAGE_LAYERS: usize = NUM_FULL_ATTENTION_LAYERS;

/// Bytes of one KV page (K + V, plus per-head F32 scales for FP8) across all `KV_PAGE_LAYERS` layers.
/// - FP8: 10 * 16 * 2 * (2 * 256 + 2 * 4) = 166,400 bytes (matches GPU paged layout exactly).
/// - BF16: 10 * 16 * 2 * (2 * 256 * 2) = 327,680 bytes (320 KiB).
pub fn kv_page_bytes(dtype: KvCacheDType) -> usize {
    let per_vec_bytes = match dtype {
        KvCacheDType::FP8E4M3 => NUM_KV_HEADS * FULL_HEAD_DIM + NUM_KV_HEADS * 4,
        KvCacheDType::BF16 => NUM_KV_HEADS * FULL_HEAD_DIM * 2,
    };
    KV_PAGE_LAYERS * KV_PAGE_TOKENS * 2 * per_vec_bytes
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SlotPoolError {
    #[error("invalid slot pool configuration: {0}")]
    InvalidConfig(String),
    #[error("all {MAX_CONCURRENT_SLOTS} concurrent slots are active")]
    OutOfSlots,
    #[error("no free SSM state slot")]
    OutOfSsmSlots,
    #[error("out of KV pages: requested {requested}, available {available}")]
    OutOfKvPages { requested: usize, available: usize },
    #[error("slot {0} is not active")]
    SlotNotActive(usize),
    #[error("slot sequence cannot shrink from {current} to {requested} tokens")]
    ShrinkNotSupported { current: usize, requested: usize },
    #[error("KV page {0} is out of range or not allocated")]
    InvalidPage(u32),
    #[error("prefix of {tokens} tokens needs {expected} pages, got {actual}")]
    PrefixPageCountMismatch {
        tokens: usize,
        expected: usize,
        actual: usize,
    },
    #[error("shared prefix {0:#x} is already pinned")]
    PrefixAlreadyPinned(u64),
    #[error("shared prefix {0:#x} is not pinned")]
    PrefixNotPinned(u64),
}

/// A read-only prefix page list kept alive by one extra refcount per page while pinned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedPrefixPin {
    pub key: u64,
    /// `tokens.div_ceil(KV_PAGE_TOKENS)` pages; the last one may be partially filled.
    pub pages: Vec<u32>,
    pub tokens: usize,
}

/// One-page copy the GPU caller must perform before the slot appends past `prefix_tokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryCopyPlan {
    pub src_page: u32,
    pub dst_page: u32,
    /// Leading token rows of `src_page` to copy (`prefix_tokens % KV_PAGE_TOKENS`).
    pub copy_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPrefixSlot {
    pub slot: usize,
    pub boundary_copy: Option<BoundaryCopyPlan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPriority {
    Interactive,
    Background,
}

/// Speculative decoding mode chosen from batch occupancy: speculation spends spare compute,
/// which shrinks as more slots share each forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    /// Grammar jump-forward + MTP + suffix drafting, up to 8 draft tokens.
    Full,
    /// Grammar jump-forward + single-token MTP.
    Light,
    /// Grammar jump-forward only (zero-cost), MTP off.
    GrammarOnly,
}

impl SpecMode {
    pub fn for_active_slots(active_slots: usize) -> Self {
        match active_slots {
            0..=2 => Self::Full,
            3..=8 => Self::Light,
            _ => Self::GrammarOnly,
        }
    }

    pub fn max_draft_tokens(self) -> usize {
        match self {
            Self::Full => 8,
            Self::Light => 1,
            Self::GrammarOnly => 0,
        }
    }

    pub fn uses_mtp(self) -> bool {
        self != Self::GrammarOnly
    }

    pub fn uses_suffix(self) -> bool {
        self == Self::Full
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotState {
    pub page_table: Vec<u32>,
    pub seq_len: usize,
    pub ssm_slot_id: u32,
    pub priority: SlotPriority,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolTelemetry {
    pub active_slots: usize,
    pub kv_pages_used: usize,
    pub kv_pages_total: usize,
    pub kv_bytes_used: usize,
    pub kv_bytes_total: usize,
    pub ssm_slots_used: usize,
    pub ssm_slots_total: usize,
}

#[derive(Debug)]
pub struct PagedSlotPool {
    kv_dtype: KvCacheDType,
    kv_pages_total: usize,
    free_pages: Vec<u32>,
    /// Owners per physical page: slot page tables plus prefix pins. 0 means free.
    page_refcounts: Vec<u32>,
    prefix_pins: HashMap<u64, SharedPrefixPin>,
    ssm_slots_total: usize,
    free_ssm_slots: Vec<u32>,
    slots: [Option<SlotState>; MAX_CONCURRENT_SLOTS],
}

impl PagedSlotPool {
    pub fn new(
        kv_dtype: KvCacheDType,
        kv_pages_total: usize,
        ssm_slots_total: usize,
    ) -> Result<Self, SlotPoolError> {
        if kv_pages_total == 0 || ssm_slots_total == 0 {
            return Err(SlotPoolError::InvalidConfig(
                "kv_pages_total and ssm_slots_total must be greater than 0".into(),
            ));
        }
        let to_ids = |n: usize| -> Result<Vec<u32>, SlotPoolError> {
            let n = u32::try_from(n)
                .map_err(|_| SlotPoolError::InvalidConfig(format!("{n} ids overflow u32")))?;
            // Reversed so `pop` hands out the lowest id first.
            Ok((0..n).rev().collect())
        };
        Ok(Self {
            kv_dtype,
            kv_pages_total,
            free_pages: to_ids(kv_pages_total)?,
            page_refcounts: vec![0; kv_pages_total],
            prefix_pins: HashMap::new(),
            ssm_slots_total,
            free_ssm_slots: to_ids(ssm_slots_total)?,
            slots: std::array::from_fn(|_| None),
        })
    }

    /// Activates a free slot holding `seq_len` tokens; allocates nothing on failure.
    pub fn admit(
        &mut self,
        priority: SlotPriority,
        seq_len: usize,
    ) -> Result<usize, SlotPoolError> {
        let idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(SlotPoolError::OutOfSlots)?;
        if self.free_ssm_slots.is_empty() {
            return Err(SlotPoolError::OutOfSsmSlots);
        }
        let page_table = self.take_pages(seq_len.div_ceil(KV_PAGE_TOKENS))?;
        let ssm_slot_id = self
            .free_ssm_slots
            .pop()
            .ok_or(SlotPoolError::OutOfSsmSlots)?;
        self.slots[idx] = Some(SlotState {
            page_table,
            seq_len,
            ssm_slot_id,
            priority,
        });
        Ok(idx)
    }

    /// Extends a slot to `new_seq_len` tokens, adding pages all-or-nothing.
    pub fn grow(&mut self, slot: usize, new_seq_len: usize) -> Result<(), SlotPoolError> {
        let state = self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(SlotPoolError::SlotNotActive(slot))?;
        if new_seq_len < state.seq_len {
            return Err(SlotPoolError::ShrinkNotSupported {
                current: state.seq_len,
                requested: new_seq_len,
            });
        }
        let missing = new_seq_len
            .div_ceil(KV_PAGE_TOKENS)
            .saturating_sub(state.page_table.len());
        let pages = self.take_pages(missing)?;
        let state = self.slots[slot]
            .as_mut()
            .ok_or(SlotPoolError::SlotNotActive(slot))?;
        state.page_table.extend(pages);
        state.seq_len = new_seq_len;
        Ok(())
    }

    /// Frees a slot's KV pages and SSM slot.
    pub fn release(&mut self, slot: usize) -> Result<(), SlotPoolError> {
        let state = self
            .slots
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or(SlotPoolError::SlotNotActive(slot))?;
        self.release_pages(&state.page_table);
        self.free_ssm_slots.push(state.ssm_slot_id);
        Ok(())
    }

    /// Pins `pages` (already owned by some slot) as the shared prefix `key`.
    pub fn pin_shared_prefix(
        &mut self,
        key: u64,
        pages: &[u32],
        tokens: usize,
    ) -> Result<(), SlotPoolError> {
        if self.prefix_pins.contains_key(&key) {
            return Err(SlotPoolError::PrefixAlreadyPinned(key));
        }
        self.check_live_prefix(pages, tokens)?;
        self.retain(pages);
        self.prefix_pins.insert(
            key,
            SharedPrefixPin {
                key,
                pages: pages.to_vec(),
                tokens,
            },
        );
        Ok(())
    }

    /// Drops the pin's refcount; pages no slot still maps go straight back to the free list.
    pub fn unpin_shared_prefix(&mut self, key: u64) -> Result<(), SlotPoolError> {
        let pin = self
            .prefix_pins
            .remove(&key)
            .ok_or(SlotPoolError::PrefixNotPinned(key))?;
        self.release_pages(&pin.pages);
        Ok(())
    }

    pub fn shared_prefix(&self, key: u64) -> Option<&SharedPrefixPin> {
        self.prefix_pins.get(&key)
    }

    /// Activates a slot whose first `prefix_tokens / KV_PAGE_TOKENS` pages alias `prefix_pages`
    /// read-only. A partial tail gets one fresh private page plus a copy plan. Allocates
    /// nothing on failure.
    pub fn acquire_with_shared_prefix(
        &mut self,
        priority: SlotPriority,
        prefix_pages: &[u32],
        prefix_tokens: usize,
    ) -> Result<SharedPrefixSlot, SlotPoolError> {
        let idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(SlotPoolError::OutOfSlots)?;
        if self.free_ssm_slots.is_empty() {
            return Err(SlotPoolError::OutOfSsmSlots);
        }
        self.check_live_prefix(prefix_pages, prefix_tokens)?;
        let full_pages = prefix_tokens / KV_PAGE_TOKENS;
        let copy_tokens = prefix_tokens % KV_PAGE_TOKENS;
        let tail = self.take_pages(usize::from(copy_tokens > 0))?;
        let ssm_slot_id = self
            .free_ssm_slots
            .pop()
            .ok_or(SlotPoolError::OutOfSsmSlots)?;
        let shared = &prefix_pages[..full_pages];
        self.retain(shared);
        let boundary_copy = tail.first().map(|&dst_page| BoundaryCopyPlan {
            src_page: prefix_pages[full_pages],
            dst_page,
            copy_tokens,
        });
        let mut page_table = shared.to_vec();
        page_table.extend(tail);
        self.slots[idx] = Some(SlotState {
            page_table,
            seq_len: prefix_tokens,
            ssm_slot_id,
            priority,
        });
        Ok(SharedPrefixSlot {
            slot: idx,
            boundary_copy,
        })
    }

    pub fn page_refcount(&self, page: u32) -> u32 {
        self.page_refcounts.get(page as usize).copied().unwrap_or(0)
    }

    /// Physical pages saved by sharing: slot page-table entries minus distinct pages they map.
    pub fn shared_pages_saved(&self) -> usize {
        let mut mapped = vec![false; self.kv_pages_total];
        let mut entries = 0;
        let mut distinct = 0;
        for page in self.slots.iter().flatten().flat_map(|s| &s.page_table) {
            entries += 1;
            if !std::mem::replace(&mut mapped[*page as usize], true) {
                distinct += 1;
            }
        }
        entries - distinct
    }

    pub fn slot(&self, slot: usize) -> Option<&SlotState> {
        self.slots.get(slot).and_then(Option::as_ref)
    }

    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn spec_mode(&self) -> SpecMode {
        SpecMode::for_active_slots(self.active_slots())
    }

    pub fn telemetry(&self) -> PoolTelemetry {
        let kv_pages_used = self.kv_pages_total - self.free_pages.len();
        let page_bytes = kv_page_bytes(self.kv_dtype);
        PoolTelemetry {
            active_slots: self.active_slots(),
            kv_pages_used,
            kv_pages_total: self.kv_pages_total,
            kv_bytes_used: kv_pages_used * page_bytes,
            kv_bytes_total: self.kv_pages_total * page_bytes,
            ssm_slots_used: self.ssm_slots_total - self.free_ssm_slots.len(),
            ssm_slots_total: self.ssm_slots_total,
        }
    }

    fn take_pages(&mut self, count: usize) -> Result<Vec<u32>, SlotPoolError> {
        let available = self.free_pages.len();
        if count > available {
            return Err(SlotPoolError::OutOfKvPages {
                requested: count,
                available,
            });
        }
        let mut pages = self.free_pages.split_off(available - count);
        pages.reverse(); // the free list is a stack, so this yields ascending ids
        self.retain(&pages);
        Ok(pages)
    }

    fn retain(&mut self, pages: &[u32]) {
        for &page in pages {
            self.page_refcounts[page as usize] += 1;
        }
    }

    /// Drops one reference per page and frees every page whose refcount reaches 0.
    fn release_pages(&mut self, pages: &[u32]) {
        for &page in pages {
            let rc = &mut self.page_refcounts[page as usize];
            *rc -= 1;
            if *rc == 0 {
                self.free_pages.push(page);
            }
        }
    }

    fn check_live_prefix(&self, pages: &[u32], tokens: usize) -> Result<(), SlotPoolError> {
        let expected = tokens.div_ceil(KV_PAGE_TOKENS);
        if pages.len() != expected {
            return Err(SlotPoolError::PrefixPageCountMismatch {
                tokens,
                expected,
                actual: pages.len(),
            });
        }
        match pages.iter().find(|&&p| self.page_refcount(p) == 0) {
            Some(&page) => Err(SlotPoolError::InvalidPage(page)),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen4_core::KvCacheDType;

    #[test]
    fn page_geometry_matches_core_constants() {
        assert_eq!(MAX_CONCURRENT_SLOTS, 64);
        assert_eq!(RTX5090_DEFAULT_CONCURRENT_SLOTS, 16);
        assert_eq!(DEFAULT_AUTOSCALE_TARGET, 8);
        assert_eq!(KV_PAGE_TOKENS, 16);
        assert_eq!(KV_PAGE_LAYERS, 10);
        // 10 layers * 16 tokens * (K + V) * (2 KV heads * 256 head dim + 2 F32 scales).
        assert_eq!(kv_page_bytes(KvCacheDType::FP8E4M3), 166_400);
        assert_eq!(kv_page_bytes(KvCacheDType::BF16), 327_680);
    }

    #[test]
    fn spec_mode_policy_thresholds() {
        assert_eq!(SpecMode::for_active_slots(0), SpecMode::Full);
        assert_eq!(SpecMode::for_active_slots(1), SpecMode::Full);
        assert_eq!(SpecMode::for_active_slots(2), SpecMode::Full);
        assert_eq!(SpecMode::for_active_slots(3), SpecMode::Light);
        assert_eq!(SpecMode::for_active_slots(8), SpecMode::Light);
        assert_eq!(SpecMode::for_active_slots(9), SpecMode::GrammarOnly);
        assert_eq!(SpecMode::for_active_slots(16), SpecMode::GrammarOnly);
        assert_eq!(SpecMode::Full.max_draft_tokens(), 8);
        assert_eq!(SpecMode::Light.max_draft_tokens(), 1);
        assert_eq!(SpecMode::GrammarOnly.max_draft_tokens(), 0);
        assert!(SpecMode::Full.uses_mtp() && SpecMode::Full.uses_suffix());
        assert!(SpecMode::Light.uses_mtp() && !SpecMode::Light.uses_suffix());
        assert!(!SpecMode::GrammarOnly.uses_mtp() && !SpecMode::GrammarOnly.uses_suffix());
    }

    #[test]
    fn admit_grow_release_tracks_pages_ssm_and_telemetry() {
        let mut pool = PagedSlotPool::new(KvCacheDType::FP8E4M3, 64, 16).unwrap();
        let a = pool.admit(SlotPriority::Interactive, 33).unwrap();
        let s = pool.slot(a).unwrap();
        assert_eq!(s.seq_len, 33);
        assert_eq!(s.page_table.len(), 3); // ceil(33 / 16)
        assert_eq!(s.priority, SlotPriority::Interactive);

        pool.grow(a, 48).unwrap();
        assert_eq!(pool.slot(a).unwrap().page_table.len(), 3);
        pool.grow(a, 49).unwrap();
        assert_eq!(pool.slot(a).unwrap().page_table.len(), 4);

        let b = pool.admit(SlotPriority::Background, 1).unwrap();
        assert_ne!(a, b);
        assert_ne!(
            pool.slot(a).unwrap().ssm_slot_id,
            pool.slot(b).unwrap().ssm_slot_id
        );
        let t = pool.telemetry();
        assert_eq!(t.active_slots, 2);
        assert_eq!(t.kv_pages_used, 5);
        assert_eq!(t.kv_pages_total, 64);
        assert_eq!(t.ssm_slots_used, 2);
        assert_eq!(t.ssm_slots_total, 16);
        assert_eq!(t.kv_bytes_used, 5 * 166_400);
        assert_eq!(pool.spec_mode(), SpecMode::Full);

        // Physical page ids never alias between slots.
        let pa = &pool.slot(a).unwrap().page_table;
        let pb = &pool.slot(b).unwrap().page_table;
        assert!(pb.iter().all(|p| !pa.contains(p)));

        pool.release(a).unwrap();
        assert!(pool.slot(a).is_none());
        let t = pool.telemetry();
        assert_eq!(
            (t.active_slots, t.kv_pages_used, t.ssm_slots_used),
            (1, 1, 1)
        );
        assert_eq!(pool.release(a), Err(SlotPoolError::SlotNotActive(a)));
    }

    #[test]
    fn grow_is_all_or_nothing_when_pages_run_out() {
        let mut pool = PagedSlotPool::new(KvCacheDType::FP8E4M3, 4, 16).unwrap();
        let a = pool.admit(SlotPriority::Interactive, 32).unwrap();
        assert_eq!(
            pool.grow(a, 64 + 1),
            Err(SlotPoolError::OutOfKvPages {
                requested: 3,
                available: 2
            })
        );
        let s = pool.slot(a).unwrap();
        assert_eq!((s.seq_len, s.page_table.len()), (32, 2));
        assert_eq!(pool.telemetry().kv_pages_used, 2);
        assert_eq!(
            pool.admit(SlotPriority::Interactive, 100).unwrap_err(),
            SlotPoolError::OutOfKvPages {
                requested: 7,
                available: 2
            }
        );
        // A failed admit leaks neither a slot nor an SSM slot.
        assert_eq!(pool.telemetry().active_slots, 1);
        assert_eq!(pool.telemetry().ssm_slots_used, 1);
    }

    #[test]
    fn caps_at_max_concurrent_slots_and_switches_spec_modes() {
        let mut pool =
            PagedSlotPool::new(KvCacheDType::BF16, 1024, 2 * MAX_CONCURRENT_SLOTS).unwrap();
        let mut ids = Vec::new();
        for i in 0..MAX_CONCURRENT_SLOTS {
            ids.push(pool.admit(SlotPriority::Background, 16).unwrap());
            let expected = SpecMode::for_active_slots(i + 1);
            assert_eq!(pool.spec_mode(), expected);
        }
        assert_eq!(pool.spec_mode(), SpecMode::GrammarOnly);
        assert_eq!(
            pool.admit(SlotPriority::Interactive, 16),
            Err(SlotPoolError::OutOfSlots)
        );
        for id in ids.drain(2..) {
            pool.release(id).unwrap();
        }
        assert_eq!(pool.spec_mode(), SpecMode::Full);
    }

    #[test]
    fn sixty_four_slots_admit_grow_release_without_aliasing() {
        let mut pool =
            PagedSlotPool::new(KvCacheDType::FP8E4M3, 64 * 8, MAX_CONCURRENT_SLOTS).unwrap();
        let ids: Vec<usize> = (0..64)
            .map(|_| pool.admit(SlotPriority::Interactive, 17).unwrap())
            .collect();
        assert_eq!(pool.active_slots(), 64);
        for &id in &ids {
            pool.grow(id, 8 * KV_PAGE_TOKENS).unwrap();
        }
        let t = pool.telemetry();
        assert_eq!((t.kv_pages_used, t.ssm_slots_used), (64 * 8, 64));

        let mut pages: Vec<u32> = ids
            .iter()
            .flat_map(|&id| pool.slot(id).unwrap().page_table.clone())
            .collect();
        let mut ssm: Vec<u32> = ids
            .iter()
            .map(|&id| pool.slot(id).unwrap().ssm_slot_id)
            .collect();
        pages.sort_unstable();
        pages.dedup();
        ssm.sort_unstable();
        ssm.dedup();
        assert_eq!((pages.len(), ssm.len()), (64 * 8, 64));

        assert_eq!(
            pool.admit(SlotPriority::Interactive, 0),
            Err(SlotPoolError::OutOfSlots)
        );
        for id in ids {
            pool.release(id).unwrap();
        }
        let t = pool.telemetry();
        assert_eq!(
            (t.active_slots, t.kv_pages_used, t.ssm_slots_used),
            (0, 0, 0)
        );
    }

    #[test]
    fn rtx5090_sixteen_ssm_slots_reject_seventeenth_admit() {
        let mut pool =
            PagedSlotPool::new(KvCacheDType::FP8E4M3, 64, RTX5090_DEFAULT_CONCURRENT_SLOTS)
                .unwrap();
        for _ in 0..RTX5090_DEFAULT_CONCURRENT_SLOTS {
            pool.admit(SlotPriority::Background, 1).unwrap();
        }
        assert_eq!(
            pool.admit(SlotPriority::Background, 1),
            Err(SlotPoolError::OutOfSsmSlots)
        );
        assert_eq!(pool.active_slots(), RTX5090_DEFAULT_CONCURRENT_SLOTS);
    }

    #[test]
    fn single_slot_grows_to_300k_tokens() {
        let mut pool = PagedSlotPool::new(KvCacheDType::FP8E4M3, 18_750, 1).unwrap();
        let a = pool.admit(SlotPriority::Interactive, 1).unwrap();
        pool.grow(a, 300_000).unwrap();
        let s = pool.slot(a).unwrap();
        assert_eq!((s.seq_len, s.page_table.len()), (300_000, 18_750));
        assert_eq!(pool.telemetry().kv_pages_used, 18_750);
        assert_eq!(
            pool.grow(a, 300_001),
            Err(SlotPoolError::OutOfKvPages {
                requested: 1,
                available: 0
            })
        );
    }

    #[test]
    fn admit_fails_when_ssm_slots_exhausted() {
        let mut pool = PagedSlotPool::new(KvCacheDType::FP8E4M3, 64, 1).unwrap();
        pool.admit(SlotPriority::Interactive, 1).unwrap();
        assert_eq!(
            pool.admit(SlotPriority::Interactive, 1),
            Err(SlotPoolError::OutOfSsmSlots)
        );
        assert_eq!(pool.telemetry().kv_pages_used, 1);
    }

    #[test]
    fn rejects_zero_capacity_and_unknown_slots() {
        assert!(PagedSlotPool::new(KvCacheDType::FP8E4M3, 0, 16).is_err());
        assert!(PagedSlotPool::new(KvCacheDType::FP8E4M3, 16, 0).is_err());
        let mut pool = PagedSlotPool::new(KvCacheDType::FP8E4M3, 16, 16).unwrap();
        assert_eq!(pool.grow(3, 10), Err(SlotPoolError::SlotNotActive(3)));
        assert_eq!(pool.grow(99, 10), Err(SlotPoolError::SlotNotActive(99)));
        let a = pool.admit(SlotPriority::Interactive, 20).unwrap();
        assert_eq!(
            pool.grow(a, 19),
            Err(SlotPoolError::ShrinkNotSupported {
                current: 20,
                requested: 19
            })
        );
    }

    const L1_KEY: u64 = 0x0b17_5afe;
    const L1_TOKENS: usize = 2_500;
    const L1_FULL_PAGES: usize = L1_TOKENS / KV_PAGE_TOKENS; // 156
    const L1_PAGES: usize = L1_FULL_PAGES + 1; // 157, last page holds 4 tokens

    /// Creator slot prefilled with the L1 prompt, its pages pinned under `L1_KEY`.
    fn pool_with_pinned_l1(kv_pages: usize) -> (PagedSlotPool, usize, Vec<u32>) {
        let mut pool = PagedSlotPool::new(KvCacheDType::FP8E4M3, kv_pages, 64).unwrap();
        let creator = pool.admit(SlotPriority::Interactive, L1_TOKENS).unwrap();
        let prefix = pool.slot(creator).unwrap().page_table.clone();
        assert_eq!(prefix.len(), L1_PAGES);
        pool.pin_shared_prefix(L1_KEY, &prefix, L1_TOKENS).unwrap();
        (pool, creator, prefix)
    }

    #[test]
    fn thirty_two_slots_share_l1_prefix_pages() {
        let (mut pool, creator, prefix) = pool_with_pinned_l1(6_000);
        let sharers: Vec<usize> = (0..31)
            .map(|_| {
                pool.acquire_with_shared_prefix(SlotPriority::Interactive, &prefix, L1_TOKENS)
                    .unwrap()
                    .slot
            })
            .collect();
        assert_eq!(pool.active_slots(), 32);
        // 156 shared full pages + one private tail page per slot (creator's own included).
        assert_eq!(pool.telemetry().kv_pages_used, L1_FULL_PAGES + 32);
        assert_eq!(
            pool.shared_pages_saved(),
            32 * L1_PAGES - (L1_FULL_PAGES + 32)
        );
        assert_eq!(pool.shared_pages_saved(), 4_836);
        assert_eq!(
            pool.shared_pages_saved() * kv_page_bytes(KvCacheDType::FP8E4M3),
            4_836 * 166_400
        );

        let mut tails = vec![prefix[L1_FULL_PAGES]];
        for &s in &sharers {
            let st = pool.slot(s).unwrap();
            assert_eq!(st.seq_len, L1_TOKENS);
            assert_eq!(st.page_table[..L1_FULL_PAGES], prefix[..L1_FULL_PAGES]);
            assert_eq!(st.page_table.len(), L1_PAGES);
            tails.push(st.page_table[L1_FULL_PAGES]);
        }
        tails.sort_unstable();
        tails.dedup();
        assert_eq!(tails.len(), 32, "partial tail pages are private per slot");
        // creator + pin + 31 sharers.
        assert!(
            prefix[..L1_FULL_PAGES]
                .iter()
                .all(|&p| pool.page_refcount(p) == 33)
        );
        assert_eq!(pool.page_refcount(prefix[L1_FULL_PAGES]), 2);
        assert_ne!(creator, sharers[0]);
    }

    #[test]
    fn partial_boundary_emits_copy_plan_without_touching_shared_tail() {
        let (mut pool, _creator, prefix) = pool_with_pinned_l1(1_000);
        let used_before = pool.telemetry().kv_pages_used;
        let got = pool
            .acquire_with_shared_prefix(SlotPriority::Interactive, &prefix, L1_TOKENS)
            .unwrap();
        let dst = pool.slot(got.slot).unwrap().page_table[L1_FULL_PAGES];
        assert_eq!(
            got.boundary_copy,
            Some(BoundaryCopyPlan {
                src_page: prefix[L1_FULL_PAGES],
                dst_page: dst,
                copy_tokens: 4,
            })
        );
        assert_ne!(dst, prefix[L1_FULL_PAGES]);
        assert_eq!(
            pool.page_refcount(prefix[L1_FULL_PAGES]),
            2,
            "source tail is not mapped"
        );
        assert_eq!(pool.page_refcount(dst), 1);
        assert_eq!(pool.telemetry().kv_pages_used, used_before + 1);

        // A page-aligned prefix needs no copy and allocates zero pages.
        let aligned = L1_FULL_PAGES * KV_PAGE_TOKENS;
        pool.pin_shared_prefix(L1_KEY + 1, &prefix[..L1_FULL_PAGES], aligned)
            .unwrap();
        let got = pool
            .acquire_with_shared_prefix(SlotPriority::Background, &prefix[..L1_FULL_PAGES], aligned)
            .unwrap();
        assert_eq!(got.boundary_copy, None);
        assert_eq!(
            pool.slot(got.slot).unwrap().page_table,
            prefix[..L1_FULL_PAGES]
        );
        assert_eq!(pool.telemetry().kv_pages_used, used_before + 1);
    }

    #[test]
    fn shared_pages_live_until_last_slot_and_unpin_then_all_return() {
        let total = 6_000;
        let (mut pool, creator, prefix) = pool_with_pinned_l1(total);
        let sharers: Vec<usize> = (0..31)
            .map(|_| {
                pool.acquire_with_shared_prefix(SlotPriority::Interactive, &prefix, L1_TOKENS)
                    .unwrap()
                    .slot
            })
            .collect();
        pool.release(creator).unwrap();
        for &s in &sharers[..30] {
            pool.release(s).unwrap();
        }
        assert_eq!(pool.active_slots(), 1);
        assert!(prefix.iter().all(|&p| pool.page_refcount(p) >= 1));
        // Pinned 157 pages + the last slot's private tail.
        assert_eq!(pool.telemetry().kv_pages_used, L1_PAGES + 1);
        assert_eq!(pool.shared_pages_saved(), 0);

        pool.release(sharers[30]).unwrap();
        assert_eq!(
            pool.telemetry().kv_pages_used,
            L1_PAGES,
            "pin keeps the prefix"
        );
        pool.unpin_shared_prefix(L1_KEY).unwrap();
        assert_eq!(pool.shared_prefix(L1_KEY), None);
        assert_eq!(pool.telemetry().kv_pages_used, 0);
        assert!((0..total as u32).all(|p| pool.page_refcount(p) == 0));
        let mut free = pool.free_pages.clone();
        free.sort_unstable();
        free.dedup();
        assert_eq!(free.len(), total, "no page leaked or double-freed");
        assert_eq!(
            pool.unpin_shared_prefix(L1_KEY),
            Err(SlotPoolError::PrefixNotPinned(L1_KEY))
        );
    }

    #[test]
    fn unpin_while_slots_active_frees_nothing_until_they_finish() {
        let (mut pool, creator, prefix) = pool_with_pinned_l1(1_000);
        let s = pool
            .acquire_with_shared_prefix(SlotPriority::Interactive, &prefix, L1_TOKENS)
            .unwrap()
            .slot;
        pool.unpin_shared_prefix(L1_KEY).unwrap();
        assert_eq!(pool.telemetry().kv_pages_used, L1_PAGES + 1);
        pool.release(creator).unwrap();
        assert_eq!(pool.telemetry().kv_pages_used, L1_FULL_PAGES + 1);
        pool.release(s).unwrap();
        assert_eq!(pool.telemetry().kv_pages_used, 0);
    }

    #[test]
    fn private_grown_pages_are_never_shared_and_free_on_release() {
        let (mut pool, _creator, prefix) = pool_with_pinned_l1(1_000);
        let a = pool
            .acquire_with_shared_prefix(SlotPriority::Interactive, &prefix, L1_TOKENS)
            .unwrap()
            .slot;
        let b = pool
            .acquire_with_shared_prefix(SlotPriority::Interactive, &prefix, L1_TOKENS)
            .unwrap()
            .slot;
        pool.grow(a, L1_TOKENS + 40).unwrap();
        pool.grow(b, L1_TOKENS + 40).unwrap();
        let pa = pool.slot(a).unwrap().page_table[L1_FULL_PAGES..].to_vec();
        let pb = pool.slot(b).unwrap().page_table[L1_FULL_PAGES..].to_vec();
        assert_eq!(pa.len(), 3); // tail copy + 2 grown pages
        assert!(pa.iter().chain(&pb).all(|&p| pool.page_refcount(p) == 1));
        assert!(pa.iter().all(|p| !pb.contains(p) && !prefix.contains(p)));

        let used = pool.telemetry().kv_pages_used;
        pool.release(a).unwrap();
        assert_eq!(pool.telemetry().kv_pages_used, used - 3);
        assert!(pa.iter().all(|&p| pool.page_refcount(p) == 0));
    }

    #[test]
    fn shared_prefix_validation_leaks_nothing() {
        let (mut pool, _creator, prefix) = pool_with_pinned_l1(1_000);
        let before = pool.telemetry();
        assert_eq!(
            pool.acquire_with_shared_prefix(SlotPriority::Interactive, &prefix[..10], L1_TOKENS),
            Err(SlotPoolError::PrefixPageCountMismatch {
                tokens: L1_TOKENS,
                expected: L1_PAGES,
                actual: 10
            })
        );
        let mut bad = prefix.clone();
        bad[3] = 999; // never allocated
        assert_eq!(
            pool.acquire_with_shared_prefix(SlotPriority::Interactive, &bad, L1_TOKENS),
            Err(SlotPoolError::InvalidPage(999))
        );
        bad[3] = 5_000; // out of range
        assert_eq!(
            pool.pin_shared_prefix(7, &bad, L1_TOKENS),
            Err(SlotPoolError::InvalidPage(5_000))
        );
        assert_eq!(
            pool.pin_shared_prefix(L1_KEY, &prefix, L1_TOKENS),
            Err(SlotPoolError::PrefixAlreadyPinned(L1_KEY))
        );
        assert_eq!(pool.telemetry(), before);
        assert!(
            prefix[..L1_FULL_PAGES]
                .iter()
                .all(|&p| pool.page_refcount(p) == 2)
        );
    }
}
