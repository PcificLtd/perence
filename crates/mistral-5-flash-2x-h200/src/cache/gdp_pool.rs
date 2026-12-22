use std::collections::BTreeMap;

use anyhow::{Result, anyhow, ensure};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::contracts::GdpSlotHandle;
use crate::model_config::MAX_MTP_DEPTH;

use super::Temperature;
use super::kv_pool::ScrubReport;
use super::radix::{CacheScope, CheckpointReason};

const DEFAULT_MAX_CHECKPOINTS: usize = 4_096;
const DEFAULT_MAX_CHECKPOINT_BYTES: usize = 64 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdpGeometry {
    pub layers: usize,
    pub qk_heads: usize,
    pub v_heads: usize,
    pub qk_dim: usize,
    pub v_dim: usize,
    pub householder_rank: usize,
    pub conv_kernel: usize,
    pub hidden_size: usize,
}

impl GdpGeometry {
    pub fn conv_len(&self, mtp_depth: u8) -> Result<usize> {
        ensure!(mtp_depth <= MAX_MTP_DEPTH, "MTP depth exceeds maximum");
        ensure!(self.conv_kernel > 0, "convolution kernel must be nonzero");
        Ok(self.conv_kernel - 1 + mtp_depth as usize)
    }

    fn recurrent_elements(&self) -> usize {
        self.layers * self.v_heads * self.v_dim * self.qk_dim
    }

    fn conv_elements(&self, mtp_depth: u8) -> Result<usize> {
        let qk_channels = self.qk_heads * self.qk_dim;
        let channels =
            qk_channels + self.householder_rank * (qk_channels + self.v_heads * self.v_dim);
        Ok(self.layers * channels * self.conv_len(mtp_depth)?)
    }

    fn state_byte_len(&self, mtp_depth: u8) -> Result<usize> {
        Ok(self.recurrent_elements() * std::mem::size_of::<f32>()
            + self.conv_elements(mtp_depth)? * std::mem::size_of::<u16>()
            + self.hidden_size * std::mem::size_of::<u16>())
    }
}

impl Default for GdpGeometry {
    fn default() -> Self {
        Self {
            layers: 40,
            qk_heads: 20,
            v_heads: 20,
            qk_dim: 128,
            v_dim: 64,
            householder_rank: 3,
            conv_kernel: 4,
            hidden_size: 5_632,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct GdpState {
    pub recurrent_fp32: Zeroizing<Vec<f32>>,
    pub conv_bf16: Zeroizing<Vec<u16>>,
    pub hidden_bf16: Zeroizing<Vec<u16>>,
}

impl GdpState {
    pub fn zeros(geometry: &GdpGeometry, mtp_depth: u8) -> Result<Self> {
        Ok(Self {
            recurrent_fp32: Zeroizing::new(vec![0.0; geometry.recurrent_elements()]),
            conv_bf16: Zeroizing::new(vec![0; geometry.conv_elements(mtp_depth)?]),
            hidden_bf16: Zeroizing::new(vec![0; geometry.hidden_size]),
        })
    }

    fn empty() -> Self {
        Self {
            recurrent_fp32: Zeroizing::new(Vec::new()),
            conv_bf16: Zeroizing::new(Vec::new()),
            hidden_bf16: Zeroizing::new(Vec::new()),
        }
    }

    fn byte_len(&self) -> usize {
        self.recurrent_fp32.len() * std::mem::size_of::<f32>()
            + self.conv_bf16.len() * std::mem::size_of::<u16>()
            + self.hidden_bf16.len() * std::mem::size_of::<u16>()
    }

    fn hidden_byte_len(&self) -> usize {
        self.hidden_bf16.len() * std::mem::size_of::<u16>()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdpRole {
    Active,
    ImmutableCheckpoint,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdpProjection {
    pub active_slots: usize,
    pub checkpoint_slots: usize,
    pub checkpoint_physical_bytes_per_rank: usize,
    pub rollback_slots: usize,
    pub rollback_steps: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdpCheckpointId {
    pub slot: u32,
    pub token_count: u64,
    pub generation: u64,
    pub reason: CheckpointReason,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdpAccounting {
    pub per_rank_physical_bytes: [u64; 2],
    pub aggregate_physical_bytes: u64,
    pub deduplicated_logical_bytes: u64,
    pub hidden_state_bytes: u64,
    pub checkpoint_bytes: u64,
    pub rollback_bytes: u64,
    pub reserve_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdpSlotSnapshot {
    pub slot: u32,
    pub scope: CacheScope,
    pub run_sequence: u64,
    pub generation: u64,
    pub temperature: Temperature,
    pub active: bool,
    pub active_refs: usize,
    pub role: GdpRole,
    pub checkpoint_count: usize,
    pub rank_state_bytes: [usize; 2],
    pub last_used: u64,
}

#[derive(Clone, Debug)]
struct Checkpoint {
    states: [GdpState; 2],
    physical: [Zeroizing<Vec<u8>>; 2],
    role: GdpRole,
}

#[derive(Clone, Debug)]
struct RankState {
    active: GdpState,
}

#[derive(Clone, Debug)]
struct Slot {
    scope: CacheScope,
    run_sequence: u64,
    generation: u64,
    temperature: Temperature,
    active: bool,
    active_refs: usize,
    role: GdpRole,
    ranks: [RankState; 2],
    checkpoints: BTreeMap<u64, Checkpoint>,
    last_used: u64,
}

#[derive(Debug)]
pub struct GdpPool {
    geometry: GdpGeometry,
    mtp_depth: u8,
    max_virtual_slots: u32,
    max_hbm_slots: u32,
    max_checkpoints: usize,
    max_checkpoint_bytes: usize,
    checkpoint_count: usize,
    checkpoint_bytes: usize,
    geometry_state_bytes: usize,
    slots: Vec<Option<Slot>>,
    free_ids: Vec<u32>,
    next_generation: u64,
    clock: u64,
}

impl GdpPool {
    pub fn new(max_virtual_slots: u32, max_hbm_slots: u32, mtp_depth: u8) -> Result<Self> {
        Self::with_geometry(
            max_virtual_slots,
            max_hbm_slots,
            mtp_depth,
            GdpGeometry::default(),
        )
    }

    pub fn with_geometry(
        max_virtual_slots: u32,
        max_hbm_slots: u32,
        mtp_depth: u8,
        geometry: GdpGeometry,
    ) -> Result<Self> {
        Self::with_limits(
            max_virtual_slots,
            max_hbm_slots,
            mtp_depth,
            geometry,
            DEFAULT_MAX_CHECKPOINTS,
            DEFAULT_MAX_CHECKPOINT_BYTES,
        )
    }

    pub fn with_limits(
        max_virtual_slots: u32,
        max_hbm_slots: u32,
        mtp_depth: u8,
        geometry: GdpGeometry,
        max_checkpoints: usize,
        max_checkpoint_bytes: usize,
    ) -> Result<Self> {
        ensure!(max_virtual_slots > 0, "virtual slot count must be nonzero");
        ensure!(
            max_hbm_slots <= max_virtual_slots,
            "HBM slots exceed virtual slots"
        );
        ensure!(mtp_depth <= MAX_MTP_DEPTH, "MTP depth exceeds maximum");
        ensure!(
            geometry.layers > 0
                && geometry.qk_heads > 0
                && geometry.v_heads > 0
                && geometry.qk_dim > 0
                && geometry.v_dim > 0
                && geometry.hidden_size > 0,
            "GDP geometry dimensions must be nonzero"
        );
        let geometry_state_bytes = geometry.state_byte_len(mtp_depth)?;
        Ok(Self {
            geometry,
            mtp_depth,
            max_virtual_slots,
            max_hbm_slots,
            max_checkpoints,
            max_checkpoint_bytes,
            checkpoint_count: 0,
            checkpoint_bytes: 0,
            geometry_state_bytes,
            slots: Vec::new(),
            free_ids: Vec::new(),
            next_generation: 1,
            clock: 0,
        })
    }

    pub fn allocate_slot(
        &mut self,
        scope: &CacheScope,
        run_sequence: u64,
        active: bool,
    ) -> Result<GdpSlotHandle> {
        ensure!(
            self.virtual_slot_count() < self.max_virtual_slots as usize,
            "virtual GDP slot capacity exceeded"
        );
        if active {
            ensure!(
                self.hot_slot_count() < self.max_hbm_slots as usize,
                "active HBM GDP slot capacity exceeded"
            );
        }
        let ranks = if active {
            [
                RankState {
                    active: GdpState::zeros(&self.geometry, self.mtp_depth)?,
                },
                RankState {
                    active: GdpState::zeros(&self.geometry, self.mtp_depth)?,
                },
            ]
        } else {
            std::array::from_fn(|_| RankState {
                active: GdpState::empty(),
            })
        };
        let generation = self.next_generation;
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .ok_or_else(|| anyhow!("GDP slot generation overflow"))?;
        self.clock = self.clock.saturating_add(1);
        let slot = Slot {
            scope: scope.clone(),
            run_sequence,
            generation,
            temperature: if active {
                Temperature::Hot
            } else {
                Temperature::Warm
            },
            active,
            active_refs: 0,
            role: GdpRole::Active,
            ranks,
            checkpoints: BTreeMap::new(),
            last_used: self.clock,
        };
        let id = self.free_ids.pop().unwrap_or(self.slots.len() as u32);
        if id as usize == self.slots.len() {
            self.slots.push(Some(slot));
        } else {
            self.slots[id as usize] = Some(slot);
        }
        Ok(GdpSlotHandle {
            slot: id,
            rank: 0,
            generation,
        })
    }

    pub fn virtual_slot_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    pub fn hot_slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter_map(Option::as_ref)
            .filter(|slot| slot.temperature == Temperature::Hot)
            .count()
    }

    pub fn active_slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter_map(Option::as_ref)
            .filter(|slot| slot.active || slot.active_refs > 0)
            .count()
    }

    pub fn temperature_counts(&self) -> [usize; 3] {
        let mut counts: [usize; 3] = [0; 3];
        for slot in self.slots.iter().filter_map(Option::as_ref) {
            let index = match slot.temperature {
                Temperature::Hot => 0,
                Temperature::Warm => 1,
                Temperature::Cold => 2,
            };
            counts[index] = counts[index].saturating_add(1);
        }
        counts
    }

    pub fn checkpoint_count(&self) -> usize {
        self.checkpoint_count
    }

    pub(crate) fn mtp_depth(&self) -> u8 {
        self.mtp_depth
    }

    pub fn checkpoint_bytes(&self) -> usize {
        self.checkpoint_bytes
    }

    pub fn projected_accounting(&self, projection: GdpProjection) -> Result<GdpAccounting> {
        let rollback_steps = projection
            .rollback_steps
            .checked_add(1)
            .ok_or_else(|| anyhow!("GDP rollback state count overflow"))?;
        let rollback_states = projection
            .rollback_slots
            .checked_mul(rollback_steps)
            .ok_or_else(|| anyhow!("GDP rollback state count overflow"))?;
        ensure!(
            projection.rollback_slots <= projection.active_slots,
            "GDP rollback slots must be active slots"
        );
        let total_slots = projection
            .active_slots
            .checked_add(projection.checkpoint_slots)
            .ok_or_else(|| anyhow!("GDP slot count overflow"))?;
        ensure!(
            total_slots <= self.max_virtual_slots as usize,
            "GDP virtual slot capacity exceeded"
        );
        let states_per_rank = projection
            .active_slots
            .checked_add(projection.checkpoint_slots)
            .and_then(|total| total.checked_add(rollback_states))
            .ok_or_else(|| anyhow!("GDP state count overflow"))?;
        let physical_checkpoint = projection
            .checkpoint_slots
            .checked_mul(projection.checkpoint_physical_bytes_per_rank)
            .ok_or_else(|| anyhow!("GDP physical checkpoint byte count overflow"))?;
        let state_bytes = states_per_rank
            .checked_mul(self.geometry_state_bytes)
            .and_then(|bytes| bytes.checked_add(physical_checkpoint))
            .ok_or_else(|| anyhow!("GDP state byte count overflow"))?;
        let aggregate = state_bytes
            .checked_mul(2)
            .ok_or_else(|| anyhow!("GDP aggregate byte count overflow"))?;
        let hidden_per_state = self.geometry.hidden_size * std::mem::size_of::<u16>();
        let hidden = states_per_rank
            .checked_mul(hidden_per_state)
            .and_then(|bytes| bytes.checked_mul(2))
            .ok_or_else(|| anyhow!("GDP hidden byte count overflow"))?;
        let checkpoint_states = projection
            .checkpoint_slots
            .checked_mul(self.geometry_state_bytes)
            .and_then(|bytes| bytes.checked_add(physical_checkpoint))
            .and_then(|bytes| bytes.checked_mul(2))
            .ok_or_else(|| anyhow!("GDP checkpoint byte count overflow"))?;
        let rollback = rollback_states
            .checked_mul(self.geometry_state_bytes)
            .and_then(|bytes| bytes.checked_mul(2))
            .ok_or_else(|| anyhow!("GDP rollback byte count overflow"))?;
        let reserve = (self.max_virtual_slots as usize - total_slots)
            .checked_mul(self.geometry_state_bytes)
            .and_then(|bytes| bytes.checked_mul(2))
            .ok_or_else(|| anyhow!("GDP reserve byte count overflow"))?;
        Ok(GdpAccounting {
            per_rank_physical_bytes: [state_bytes as u64; 2],
            aggregate_physical_bytes: aggregate as u64,
            deduplicated_logical_bytes: aggregate as u64,
            hidden_state_bytes: hidden as u64,
            checkpoint_bytes: checkpoint_states as u64,
            rollback_bytes: rollback as u64,
            reserve_bytes: reserve as u64,
        })
    }

    pub fn accounting(&self) -> GdpAccounting {
        let mut accounting = GdpAccounting::default();
        for slot in self.slots.iter().filter_map(Option::as_ref) {
            for rank in 0..2 {
                let rank_state = &slot.ranks[rank];
                let active_bytes = rank_state.active.byte_len();
                let checkpoint_bytes = slot
                    .checkpoints
                    .values()
                    .map(|checkpoint| {
                        checkpoint.states[rank].byte_len() + checkpoint.physical[rank].len()
                    })
                    .sum::<usize>();
                accounting.per_rank_physical_bytes[rank] +=
                    (active_bytes + checkpoint_bytes) as u64;
                accounting.hidden_state_bytes += rank_state.active.hidden_byte_len() as u64;
                accounting.hidden_state_bytes += slot
                    .checkpoints
                    .values()
                    .map(|checkpoint| checkpoint.states[rank].hidden_byte_len() as u64)
                    .sum::<u64>();
            }
        }
        accounting.aggregate_physical_bytes =
            accounting.per_rank_physical_bytes[0] + accounting.per_rank_physical_bytes[1];
        accounting.deduplicated_logical_bytes = accounting.aggregate_physical_bytes;
        accounting.checkpoint_bytes = self.checkpoint_bytes as u64;
        let free_slots =
            (self.max_virtual_slots as usize).saturating_sub(self.virtual_slot_count());
        accounting.reserve_bytes = (free_slots * 2 * self.geometry_state_bytes) as u64;
        accounting
    }

    pub fn slot(&self, slot_id: u32) -> Option<GdpSlotSnapshot> {
        let slot = self.slots.get(slot_id as usize)?.as_ref()?;
        Some(GdpSlotSnapshot {
            slot: slot_id,
            scope: slot.scope.clone(),
            run_sequence: slot.run_sequence,
            generation: slot.generation,
            temperature: slot.temperature,
            active: slot.active,
            active_refs: slot.active_refs,
            role: slot.role,
            checkpoint_count: slot.checkpoints.len(),
            rank_state_bytes: [0, 1].map(|rank| slot.ranks[rank].active.byte_len()),
            last_used: slot.last_used,
        })
    }

    pub fn attach(&mut self, handle: GdpSlotHandle) -> Result<GdpSlotHandle> {
        let slot = self.slot_mut(handle)?;
        slot.active_refs = slot
            .active_refs
            .checked_add(1)
            .ok_or_else(|| anyhow!("GDP attachment count overflow"))?;
        Ok(handle)
    }

    pub fn release(&mut self, handle: GdpSlotHandle) -> Result<()> {
        let slot = self.slot_mut(handle)?;
        slot.active_refs = slot
            .active_refs
            .checked_sub(1)
            .ok_or_else(|| anyhow!("GDP attachment count underflow"))?;
        Ok(())
    }

    pub fn release_slot(&mut self, handle: GdpSlotHandle) -> Result<bool> {
        let id = handle.slot as usize;
        let remove = {
            let slot = self.slot_ref(handle)?;
            slot.active_refs == 0 && !slot.active
        };
        if !remove {
            return Ok(false);
        }
        let Some(slot) = self.slots[id].take() else {
            return Ok(false);
        };
        let checkpoints = slot.checkpoints.len();
        let bytes = slot
            .checkpoints
            .values()
            .map(checkpoint_byte_len)
            .sum::<usize>();
        self.checkpoint_count = self.checkpoint_count.saturating_sub(checkpoints);
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(bytes);
        self.free_ids.push(handle.slot);
        Ok(true)
    }

    pub fn checkpoint(
        &mut self,
        handle: GdpSlotHandle,
        token_count: u64,
        reason: CheckpointReason,
    ) -> Result<GdpCheckpointId> {
        ensure!(token_count > 0, "checkpoint position must be nonzero");
        let states = {
            let slot = self.slot_ref(handle)?;
            ensure!(
                !slot.checkpoints.contains_key(&token_count),
                "immutable GDP checkpoint already exists"
            );
            [
                archive_state(&self.geometry, self.mtp_depth, &slot.ranks[0].active)?,
                archive_state(&self.geometry, self.mtp_depth, &slot.ranks[1].active)?,
            ]
        };
        let bytes = states.iter().map(GdpState::byte_len).sum::<usize>();
        ensure!(
            self.checkpoint_count < self.max_checkpoints,
            "global GDP checkpoint count capacity exceeded"
        );
        ensure!(
            bytes
                <= self
                    .max_checkpoint_bytes
                    .saturating_sub(self.checkpoint_bytes),
            "global GDP checkpoint byte capacity exceeded"
        );
        let slot = self.slot_mut(handle)?;
        slot.checkpoints.insert(
            token_count,
            Checkpoint {
                states,
                physical: std::array::from_fn(|_| Zeroizing::new(Vec::new())),
                role: GdpRole::ImmutableCheckpoint,
            },
        );
        self.checkpoint_count += 1;
        self.checkpoint_bytes += bytes;
        self.clock = self.clock.saturating_add(1);
        let clock = self.clock;
        let slot = self.slot_mut(handle)?;
        slot.last_used = clock;
        Ok(GdpCheckpointId {
            slot: handle.slot,
            token_count,
            generation: handle.generation,
            reason,
        })
    }

    pub fn release_checkpoint(&mut self, checkpoint: GdpCheckpointId) -> Result<bool> {
        let handle = GdpSlotHandle {
            slot: checkpoint.slot,
            rank: 0,
            generation: checkpoint.generation,
        };
        self.validate_handle(handle)?;
        let removed = self
            .slot_mut(handle)?
            .checkpoints
            .remove(&checkpoint.token_count);
        let Some(removed) = removed else {
            return Ok(false);
        };
        let bytes = checkpoint_byte_len(&removed);
        self.checkpoint_count -= 1;
        self.checkpoint_bytes -= bytes;
        drop(removed);
        self.clock = self.clock.saturating_add(1);
        let clock = self.clock;
        self.slot_mut(handle)?.last_used = clock;
        Ok(true)
    }

    pub fn write_physical_checkpoint(
        &mut self,
        checkpoint: GdpCheckpointId,
        rank: u32,
        bytes: &[u8],
    ) -> Result<()> {
        ensure!(rank < 2, "invalid GDP checkpoint rank");
        let handle = GdpSlotHandle {
            slot: checkpoint.slot,
            rank: 0,
            generation: checkpoint.generation,
        };
        let previous = self
            .slot_ref(handle)?
            .checkpoints
            .get(&checkpoint.token_count)
            .ok_or_else(|| anyhow!("unknown GDP checkpoint"))?
            .physical[rank as usize]
            .len();
        let total = self
            .checkpoint_bytes
            .checked_sub(previous)
            .and_then(|total| total.checked_add(bytes.len()))
            .ok_or_else(|| anyhow!("GDP checkpoint accounting overflow"))?;
        ensure!(
            total <= self.max_checkpoint_bytes,
            "global GDP checkpoint byte capacity exceeded"
        );
        let slot = self.slot_mut(handle)?;
        let stored = slot
            .checkpoints
            .get_mut(&checkpoint.token_count)
            .ok_or_else(|| anyhow!("unknown GDP checkpoint"))?;
        ensure!(
            stored.role == GdpRole::ImmutableCheckpoint,
            "GDP physical checkpoint role mismatch"
        );
        stored.physical[rank as usize] = Zeroizing::new(bytes.to_vec());
        self.checkpoint_bytes = total;
        Ok(())
    }

    pub fn read_physical_checkpoint(
        &self,
        checkpoint: GdpCheckpointId,
        rank: u32,
    ) -> Result<&[u8]> {
        ensure!(rank < 2, "invalid GDP checkpoint rank");
        let handle = GdpSlotHandle {
            slot: checkpoint.slot,
            rank: 0,
            generation: checkpoint.generation,
        };
        let slot = self.slot_ref(handle)?;
        let stored = slot
            .checkpoints
            .get(&checkpoint.token_count)
            .ok_or_else(|| anyhow!("unknown GDP checkpoint"))?;
        ensure!(
            stored.role == GdpRole::ImmutableCheckpoint,
            "GDP physical checkpoint role mismatch"
        );
        Ok(&stored.physical[rank as usize])
    }

    pub fn scrub_active_scope(&mut self, scope: &CacheScope) -> ScrubReport {
        let mut report = ScrubReport::default();
        for slot in self.slots.iter_mut().filter_map(Option::as_mut) {
            if !slot.scope.same_run(scope) {
                continue;
            }
            for rank in &mut slot.ranks {
                report.bytes = report.bytes.saturating_add(rank.active.byte_len());
                if rank.active.byte_len() > 0 {
                    rank.active = GdpState::empty();
                }
            }
            report.pages = report.pages.saturating_add(1);
        }
        report
    }

    pub fn purge_scope(&mut self, scope: &CacheScope) -> ScrubReport {
        let mut report = ScrubReport::default();
        for id in 0..self.slots.len() {
            let matches = self.slots[id]
                .as_ref()
                .is_some_and(|slot| slot.scope.same_run(scope));
            if !matches {
                continue;
            }
            let slot = self.slots[id].take().expect("matching slot exists");
            let checkpoint_count = slot.checkpoints.len();
            let checkpoint_bytes = slot
                .checkpoints
                .values()
                .map(checkpoint_byte_len)
                .sum::<usize>();
            report.pages += 1;
            report.bytes += slot_byte_len(&slot);
            self.checkpoint_count -= checkpoint_count;
            self.checkpoint_bytes -= checkpoint_bytes;
            self.free_ids.push(id as u32);
        }
        report
    }

    fn validate_handle(&self, handle: GdpSlotHandle) -> Result<()> {
        self.slot_ref(handle).map(|_| ())
    }

    fn slot_ref(&self, handle: GdpSlotHandle) -> Result<&Slot> {
        ensure!(handle.rank < 2, "invalid GDP rank");
        let slot = self
            .slots
            .get(handle.slot as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| anyhow::anyhow!("unknown GDP slot {}", handle.slot))?;
        ensure!(
            slot.generation == handle.generation,
            "stale GDP slot generation"
        );
        Ok(slot)
    }

    fn slot_mut(&mut self, handle: GdpSlotHandle) -> Result<&mut Slot> {
        ensure!(handle.rank < 2, "invalid GDP rank");
        let slot = self
            .slots
            .get_mut(handle.slot as usize)
            .and_then(Option::as_mut)
            .ok_or_else(|| anyhow::anyhow!("unknown GDP slot {}", handle.slot))?;
        ensure!(
            slot.generation == handle.generation,
            "stale GDP slot generation"
        );
        Ok(slot)
    }
}

fn archive_state(geometry: &GdpGeometry, mtp_depth: u8, state: &GdpState) -> Result<GdpState> {
    if state.byte_len() == 0 {
        GdpState::zeros(geometry, mtp_depth)
    } else {
        Ok(state.clone())
    }
}

fn checkpoint_byte_len(checkpoint: &Checkpoint) -> usize {
    checkpoint
        .states
        .iter()
        .map(GdpState::byte_len)
        .sum::<usize>()
        .saturating_add(
            checkpoint
                .physical
                .iter()
                .map(|physical| physical.len())
                .sum(),
        )
}

fn slot_byte_len(slot: &Slot) -> usize {
    let active: usize = slot.ranks.iter().map(|rank| rank.active.byte_len()).sum();
    let checkpoints: usize = slot.checkpoints.values().map(checkpoint_byte_len).sum();
    active + checkpoints
}

pub fn checkpoint_positions(
    context_len: u64,
    turn_boundaries: &[u64],
    fork_points: &[u64],
) -> std::collections::BTreeSet<u64> {
    let mut positions = std::collections::BTreeSet::new();
    if context_len == 0 {
        return positions;
    }
    let mut position = 1_024;
    while position < context_len {
        positions.insert(position);
        position = position.saturating_add(if position < 32_768 { 1_024 } else { 2_048 });
    }
    let final_aligned = (context_len - 1) / 64 * 64;
    if final_aligned > 0 {
        positions.insert(final_aligned);
    }
    for boundary in turn_boundaries.iter().chain(fork_points) {
        if *boundary > 0 && *boundary <= context_len {
            positions.insert(*boundary);
        }
    }
    positions
}
