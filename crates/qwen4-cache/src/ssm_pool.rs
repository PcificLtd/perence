use crate::CacheError;
use qwen4_core::Qwen4Config;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Fixed-size BF16 linear-attention SSM state slot identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SsmSlotId(pub u32);

/// Borrowed view of a slot's host-side BF16 SSM recurrent state and conv_state bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsmSlotBytes<'a> {
    pub ssm_state: &'a [u8],
    pub conv_state: &'a [u8],
}

/// Lifecycle role of an allocated SSM slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SsmSlotRole {
    /// Mutable slot owned by an active prefill or decode request.
    Active,
    /// Immutable snapshot saved before speculative DFlash2 steps for instant rollback.
    RollbackSnapshot,
    /// Immutable prefix checkpoint pinned in the Hybrid RadixTree.
    PrefixCheckpoint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsmPoolConfig {
    pub max_slots: usize,
    pub ssm_state_bytes: usize,
    pub conv_state_bytes: usize,
}

impl SsmPoolConfig {
    pub fn from_qwen4_config(config: &Qwen4Config, max_slots: usize) -> Result<Self, CacheError> {
        if max_slots == 0 {
            return Err(CacheError::InvalidConfig(
                "max_slots must be greater than 0".into(),
            ));
        }
        let ssm_state_bytes = config.ssm_state_bytes_per_slot();
        let conv_state_bytes = config.conv_state_bytes_per_slot();
        if ssm_state_bytes == 0 || conv_state_bytes == 0 {
            return Err(CacheError::InvalidConfig(
                "SSM and conv state byte sizes must be non-zero".into(),
            ));
        }
        Ok(Self {
            max_slots,
            ssm_state_bytes,
            conv_state_bytes,
        })
    }

    pub fn bytes_per_slot(&self) -> usize {
        self.ssm_state_bytes + self.conv_state_bytes
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.max_slots * self.bytes_per_slot()
    }
}

#[derive(Debug, Default)]
struct SsmSlotEntry {
    refcount: u32,
    role: Option<SsmSlotRole>,
    backing_bytes: Option<(Vec<u8>, Vec<u8>)>,
}

/// Fixed-size BF16 linear-attention SSM + conv_state slot pool with rollback snapshots and refcounting.
#[derive(Debug)]
pub struct SsmStatePool {
    config: SsmPoolConfig,
    slots: Vec<SsmSlotEntry>,
    free_list: VecDeque<SsmSlotId>,
    used_slots: usize,
}

impl SsmStatePool {
    pub fn new(config: SsmPoolConfig) -> Result<Self, CacheError> {
        if config.max_slots == 0 || config.ssm_state_bytes == 0 || config.conv_state_bytes == 0 {
            return Err(CacheError::InvalidConfig(
                "max_slots, ssm_state_bytes, and conv_state_bytes must be non-zero".into(),
            ));
        }
        if config.max_slots > u32::MAX as usize {
            return Err(CacheError::InvalidConfig(
                "max_slots exceeds u32::MAX".into(),
            ));
        }
        let free_list = (0..config.max_slots as u32).map(SsmSlotId).collect();
        let slots = (0..config.max_slots)
            .map(|_| SsmSlotEntry::default())
            .collect();
        Ok(Self {
            config,
            slots,
            free_list,
            used_slots: 0,
        })
    }

    pub fn from_qwen4_config(config: &Qwen4Config, max_slots: usize) -> Result<Self, CacheError> {
        let pool_cfg = SsmPoolConfig::from_qwen4_config(config, max_slots)?;
        Self::new(pool_cfg)
    }

    pub fn config(&self) -> &SsmPoolConfig {
        &self.config
    }

    pub fn max_slots(&self) -> usize {
        self.config.max_slots
    }

    pub fn free_slots(&self) -> usize {
        self.free_list.len()
    }

    pub fn used_slots(&self) -> usize {
        self.used_slots
    }

    pub fn used_memory_bytes(&self) -> usize {
        self.used_slots * self.config.bytes_per_slot()
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.config.total_memory_bytes()
    }

    fn validate_allocated(&self, slot_id: SsmSlotId) -> Result<&SsmSlotEntry, CacheError> {
        let entry = self
            .slots
            .get(slot_id.0 as usize)
            .ok_or(CacheError::InvalidSsmSlot(slot_id.0))?;
        if entry.refcount == 0 {
            return Err(CacheError::InvalidSsmSlot(slot_id.0));
        }
        Ok(entry)
    }

    pub fn slot_role(&self, slot_id: SsmSlotId) -> Result<SsmSlotRole, CacheError> {
        let entry = self.validate_allocated(slot_id)?;
        entry.role.ok_or(CacheError::InvalidSsmSlot(slot_id.0))
    }

    pub fn refcount(&self, slot_id: SsmSlotId) -> Result<u32, CacheError> {
        self.slots
            .get(slot_id.0 as usize)
            .map(|e| e.refcount)
            .ok_or(CacheError::InvalidSsmSlot(slot_id.0))
    }

    /// Byte offset of `slot_id`'s recurrent SSM state within the contiguous SSM memory region.
    pub fn ssm_state_byte_offset(&self, slot_id: SsmSlotId) -> Result<u64, CacheError> {
        let idx = slot_id.0 as usize;
        if idx >= self.slots.len() {
            return Err(CacheError::InvalidSsmSlot(slot_id.0));
        }
        Ok((idx * self.config.bytes_per_slot()) as u64)
    }

    /// Byte offset of `slot_id`'s conv_state window within the contiguous SSM memory region.
    pub fn conv_state_byte_offset(&self, slot_id: SsmSlotId) -> Result<u64, CacheError> {
        let base = self.ssm_state_byte_offset(slot_id)?;
        Ok(base + self.config.ssm_state_bytes as u64)
    }

    /// Allocates a new SSM slot with the given role and refcount 1.
    pub fn allocate(&mut self, role: SsmSlotRole) -> Result<SsmSlotId, CacheError> {
        let slot_id = self
            .free_list
            .pop_front()
            .ok_or(CacheError::OutOfSsmSlots {
                requested: 1,
                available: 0,
            })?;
        let entry = &mut self.slots[slot_id.0 as usize];
        entry.refcount = 1;
        entry.role = Some(role);
        entry.backing_bytes = None;
        self.used_slots += 1;
        Ok(slot_id)
    }

    /// Copies the state of `src` into a newly allocated slot with `target_role` (e.g. rollback snapshot or prefix checkpoint).
    pub fn snapshot_from(
        &mut self,
        src: SsmSlotId,
        target_role: SsmSlotRole,
    ) -> Result<SsmSlotId, CacheError> {
        let cloned_data = self.validate_allocated(src)?.backing_bytes.clone();
        let dst = self.allocate(target_role)?;
        self.slots[dst.0 as usize].backing_bytes = cloned_data;
        Ok(dst)
    }

    /// Restores the state of `dst_active` from `snapshot` (used when DFlash2 rejects speculative draft tokens).
    pub fn restore_from_snapshot(
        &mut self,
        dst_active: SsmSlotId,
        snapshot: SsmSlotId,
    ) -> Result<(), CacheError> {
        let dst_role = self.slot_role(dst_active)?;
        if dst_role != SsmSlotRole::Active {
            return Err(CacheError::InvalidConfig(
                "restore_from_snapshot target must be an Active SSM slot".into(),
            ));
        }
        let cloned_data = self.validate_allocated(snapshot)?.backing_bytes.clone();
        self.slots[dst_active.0 as usize].backing_bytes = cloned_data;
        Ok(())
    }

    /// Writes host-side test/reference bytes into `slot_id` (SSM state + conv state).
    pub fn write_slot_bytes(
        &mut self,
        slot_id: SsmSlotId,
        ssm_bytes: &[u8],
        conv_bytes: &[u8],
    ) -> Result<(), CacheError> {
        if ssm_bytes.len() != self.config.ssm_state_bytes {
            return Err(CacheError::SsmByteLengthMismatch {
                expected: self.config.ssm_state_bytes,
                actual: ssm_bytes.len(),
            });
        }
        if conv_bytes.len() != self.config.conv_state_bytes {
            return Err(CacheError::SsmByteLengthMismatch {
                expected: self.config.conv_state_bytes,
                actual: conv_bytes.len(),
            });
        }
        let entry = self
            .slots
            .get_mut(slot_id.0 as usize)
            .ok_or(CacheError::InvalidSsmSlot(slot_id.0))?;
        if entry.refcount == 0 {
            return Err(CacheError::InvalidSsmSlot(slot_id.0));
        }
        entry.backing_bytes = Some((ssm_bytes.to_vec(), conv_bytes.to_vec()));
        Ok(())
    }

    /// Reads host-side test/reference bytes from `slot_id` if initialized.
    pub fn read_slot_bytes(&self, slot_id: SsmSlotId) -> Result<Option<SsmSlotBytes<'_>>, CacheError> {
        let entry = self.validate_allocated(slot_id)?;
        Ok(entry
            .backing_bytes
            .as_ref()
            .map(|(ssm, conv)| SsmSlotBytes {
                ssm_state: ssm.as_slice(),
                conv_state: conv.as_slice(),
            }))
    }

    pub fn retain(&mut self, slot_id: SsmSlotId) -> Result<u32, CacheError> {
        let entry = self
            .slots
            .get_mut(slot_id.0 as usize)
            .ok_or(CacheError::InvalidSsmSlot(slot_id.0))?;
        if entry.refcount == 0 {
            return Err(CacheError::InvalidSsmSlot(slot_id.0));
        }
        entry.refcount = entry
            .refcount
            .checked_add(1)
            .ok_or_else(|| CacheError::InvalidConfig("SSM slot refcount overflow".into()))?;
        Ok(entry.refcount)
    }

    pub fn release(&mut self, slot_id: SsmSlotId) -> Result<u32, CacheError> {
        let entry = self
            .slots
            .get_mut(slot_id.0 as usize)
            .ok_or(CacheError::InvalidSsmSlot(slot_id.0))?;
        if entry.refcount == 0 {
            return Err(CacheError::InvalidSsmSlot(slot_id.0));
        }
        entry.refcount -= 1;
        let remaining = entry.refcount;
        if remaining == 0 {
            entry.role = None;
            entry.backing_bytes = None;
            self.used_slots -= 1;
            self.free_list.push_back(slot_id);
        }
        Ok(remaining)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_ssm_pool_exact_30_mib_plus_conv_math() {
        let cfg = Qwen4Config::qwen4_35b_a3b();
        let pool = SsmStatePool::from_qwen4_config(&cfg, 32).unwrap();

        assert_eq!(pool.config().ssm_state_bytes, 30 * 1024 * 1024);
        assert_eq!(pool.config().conv_state_bytes, 1_966_080);
        assert_eq!(pool.config().bytes_per_slot(), 33_423_360);
        assert_eq!(pool.total_memory_bytes(), 32 * 33_423_360);
        assert_eq!(pool.free_slots(), 32);

        let s0_ssm = pool.ssm_state_byte_offset(SsmSlotId(0)).unwrap();
        let s0_conv = pool.conv_state_byte_offset(SsmSlotId(0)).unwrap();
        let s1_ssm = pool.ssm_state_byte_offset(SsmSlotId(1)).unwrap();
        assert_eq!(s0_ssm, 0);
        assert_eq!(s0_conv, 30 * 1024 * 1024);
        assert_eq!(s1_ssm, 33_423_360);
    }

    #[test]
    fn ssm_allocation_rollback_copy_and_slot_cap() {
        let cfg = SsmPoolConfig {
            max_slots: 3,
            ssm_state_bytes: 128,
            conv_state_bytes: 32,
        };
        let mut pool = SsmStatePool::new(cfg).unwrap();

        let active = pool.allocate(SsmSlotRole::Active).unwrap();
        let original_ssm = vec![0xABu8; 128];
        let original_conv = vec![0xCDu8; 32];
        pool.write_slot_bytes(active, &original_ssm, &original_conv)
            .unwrap();

        // Take a rollback snapshot before DFlash2 speculative decoding step
        let snap = pool
            .snapshot_from(active, SsmSlotRole::RollbackSnapshot)
            .unwrap();
        assert_eq!(pool.slot_role(snap).unwrap(), SsmSlotRole::RollbackSnapshot);

        // Mutate active slot during speculative step
        let mutated_ssm = vec![0x11u8; 128];
        let mutated_conv = vec![0x22u8; 32];
        pool.write_slot_bytes(active, &mutated_ssm, &mutated_conv)
            .unwrap();

        // Allocate 3rd slot (hits cap)
        let ckpt = pool
            .snapshot_from(snap, SsmSlotRole::PrefixCheckpoint)
            .unwrap();
        assert_eq!(pool.free_slots(), 0);

        // Strict slot cap enforcement
        assert_eq!(
            pool.allocate(SsmSlotRole::Active),
            Err(CacheError::OutOfSsmSlots {
                requested: 1,
                available: 0
            })
        );

        // Roll back active slot from snapshot -> exact pre-speculation bytes restored
        pool.restore_from_snapshot(active, snap).unwrap();
        let restored = pool.read_slot_bytes(active).unwrap().unwrap();
        assert_eq!(restored.ssm_state, original_ssm.as_slice());
        assert_eq!(restored.conv_state, original_conv.as_slice());

        // Retain & release checkpoint and free snapshot
        assert_eq!(pool.retain(ckpt).unwrap(), 2);
        assert_eq!(pool.release(ckpt).unwrap(), 1);
        assert_eq!(pool.free_slots(), 0);
        assert_eq!(pool.release(snap).unwrap(), 0);
        assert_eq!(pool.free_slots(), 1);
        assert_eq!(pool.release(ckpt).unwrap(), 0);
        assert_eq!(pool.release(active).unwrap(), 0);
        assert_eq!(pool.free_slots(), 3);
    }
}
