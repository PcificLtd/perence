//! 64-slot continuous-batching pool of paged KV pages and SSM state slots.
//!
//! Each active request ("slot") owns a page table of physical KV page ids plus one SSM state
//! slot. Pages are handed out from a shared free list, so two slots never alias a page, and
//! growth is all-or-nothing so a failed step never leaves a half-extended page table.

use qwen4_core::{FULL_HEAD_DIM, KvCacheDType, NUM_FULL_ATTENTION_LAYERS, NUM_KV_HEADS};
use thiserror::Error;

/// Hard cap on concurrently decoding requests.
pub const MAX_CONCURRENT_SLOTS: usize = 64;
/// SSM slot count sized for RTX 5090 (32 GiB VRAM) deployments.
pub const RTX5090_DEFAULT_CONCURRENT_SLOTS: usize = 16;
/// Active-slot count the autoscaler aims for: the top of the `SpecMode::Light` band.
pub const DEFAULT_AUTOSCALE_TARGET: usize = 8;
/// Tokens per KV page. Note `qwen4_core::DEFAULT_PAGE_SIZE` (64) is used by `kv_pool`; this pool
/// uses 16-token pages so a short request wastes at most 15 token rows.
pub const KV_PAGE_TOKENS: usize = 16;
/// Layers holding KV per page: the 10 full-attention layers plus the MTP layer.
pub const KV_PAGE_LAYERS: usize = NUM_FULL_ATTENTION_LAYERS + 1;

/// Bytes of one KV page (K + V) across all `KV_PAGE_LAYERS` layers.
/// FP8: 11 * 2 * 2 heads * 256 dim * 16 tokens * 1 byte = 180,224 bytes (176 KiB).
pub fn kv_page_bytes(dtype: KvCacheDType) -> usize {
    KV_PAGE_LAYERS * 2 * NUM_KV_HEADS * FULL_HEAD_DIM * KV_PAGE_TOKENS * dtype.bytes_per_element()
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
        self.free_pages.extend(state.page_table);
        self.free_ssm_slots.push(state.ssm_slot_id);
        Ok(())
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
        Ok(pages)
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
        assert_eq!(KV_PAGE_LAYERS, 11);
        // 11 layers * (K + V) * 2 KV heads * 256 head dim * 16 tokens * 1 byte.
        assert_eq!(kv_page_bytes(KvCacheDType::FP8E4M3), 180_224);
        assert_eq!(kv_page_bytes(KvCacheDType::BF16), 360_448);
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
        assert_eq!(t.kv_bytes_used, 5 * 180_224);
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
}
