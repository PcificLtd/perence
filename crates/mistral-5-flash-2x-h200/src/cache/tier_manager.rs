use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use anyhow::{Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use crate::contracts::{CacheTier, RunIdentity};

use super::radix::CacheScope;
use super::ssd_tier::{SsdSnapshot, SsdTier};
use super::{LeaseTier, RunAdmission, RunFence, RunLease, Temperature, WaitState};

#[derive(Clone, Debug)]
pub struct PagerConfig {
    pub max_hot_entries: usize,
    pub max_hot_bytes: u64,
    pub max_warm_bytes: u64,
    pub max_cold_bytes: u64,
    pub hysteresis_ticks: u64,
}

impl Default for PagerConfig {
    fn default() -> Self {
        Self {
            max_hot_entries: 128,
            max_hot_bytes: 48 * 1024 * 1024 * 1024,
            max_warm_bytes: 64 * 1024 * 1024 * 1024,
            max_cold_bytes: 0,
            hysteresis_ticks: 4,
        }
    }
}

#[derive(Clone, Debug)]
pub enum PrivacyDecision {
    Standard(RunLease),
    BlindRam(RunLease),
    TrueZdr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubPlan {
    pub kv: bool,
    pub scales: bool,
    pub gdp_recurrent: bool,
    pub gdp_conv: bool,
    pub mtp_rollback: bool,
    pub vision_slabs: bool,
    pub vision_scratch: bool,
    pub request_image_buffers: bool,
    pub host_temporaries: bool,
    pub blind_ram: bool,
    pub cold_ssd: bool,
    pub stream_ordered: bool,
}

impl ScrubPlan {
    pub const fn none() -> Self {
        Self {
            kv: false,
            scales: false,
            gdp_recurrent: false,
            gdp_conv: false,
            mtp_rollback: false,
            vision_slabs: false,
            vision_scratch: false,
            request_image_buffers: false,
            host_temporaries: false,
            blind_ram: false,
            cold_ssd: false,
            stream_ordered: false,
        }
    }

    pub const fn gpu() -> Self {
        Self {
            kv: true,
            scales: true,
            gdp_recurrent: true,
            gdp_conv: true,
            mtp_rollback: true,
            vision_slabs: true,
            vision_scratch: true,
            request_image_buffers: true,
            host_temporaries: true,
            blind_ram: false,
            cold_ssd: false,
            stream_ordered: true,
        }
    }

    pub const fn full() -> Self {
        Self {
            kv: true,
            scales: true,
            gdp_recurrent: true,
            gdp_conv: true,
            mtp_rollback: true,
            vision_slabs: true,
            vision_scratch: true,
            request_image_buffers: true,
            host_temporaries: true,
            blind_ram: true,
            cold_ssd: true,
            stream_ordered: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierHitRatios {
    pub hot: f64,
    pub warm: f64,
    pub cold: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TempMeterSnapshot {
    pub hot_count: usize,
    pub warm_count: usize,
    pub cold_count: usize,
    pub hot_bytes: u64,
    pub warm_bytes: u64,
    pub cold_bytes: u64,
    pub physical_bytes: u64,
    pub logical_bytes: u64,
    pub host_bytes: u64,
    pub hit_ratios: TierHitRatios,
    pub swap_ins: u64,
    pub swap_outs: u64,
    pub thrashing_events: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ConversationKey {
    lease: RunLease,
    conversation_id: String,
}

impl Drop for ConversationKey {
    fn drop(&mut self) {
        self.conversation_id.zeroize();
    }
}

impl ConversationKey {
    fn new(lease: &RunLease, conversation_id: &str) -> Self {
        Self {
            lease: lease.clone(),
            conversation_id: conversation_id.into(),
        }
    }

    fn same_run(&self, scope: &CacheScope) -> bool {
        self.lease.scope.same_run(scope)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct PagerEntry {
    lease: RunLease,
    payload: Option<Arc<Zeroizing<Vec<u8>>>>,
    payload_bytes: usize,
    bytes: usize,
    temperature: Temperature,
    waiting: WaitState,
    turns: u64,
    fanout: u64,
    last_access: u64,
    last_turn: u64,
    last_demoted: u64,
    last_promoted: u64,
}

#[derive(Clone, Copy, Default)]
struct PagerCounters {
    tick: u64,
    swap_ins: u64,
    swap_outs: u64,
    thrashing_events: u64,
    hits: [u64; 3],
    lookups: [u64; 3],
    epoch: u64,
}

enum PagerDelta {
    Entry(ConversationKey, Option<PagerEntry>),
    Auth(RunLease, Option<CacheTier>),
}

#[derive(Default)]
struct PagerInner {
    entries: HashMap<ConversationKey, PagerEntry>,
    authorizations: HashMap<RunLease, CacheTier>,
    tick: u64,
    swap_ins: u64,
    swap_outs: u64,
    thrashing_events: u64,
    hits: [u64; 3],
    lookups: [u64; 3],
    epoch: u64,
    delta_recording: usize,
    deltas: Vec<PagerDelta>,
}

impl PagerInner {
    fn counters(&self) -> PagerCounters {
        PagerCounters {
            tick: self.tick,
            swap_ins: self.swap_ins,
            swap_outs: self.swap_outs,
            thrashing_events: self.thrashing_events,
            hits: self.hits,
            lookups: self.lookups,
            epoch: self.epoch,
        }
    }

    fn restore_counters(&mut self, counters: PagerCounters) {
        self.tick = counters.tick;
        self.swap_ins = counters.swap_ins;
        self.swap_outs = counters.swap_outs;
        self.thrashing_events = counters.thrashing_events;
        self.hits = counters.hits;
        self.lookups = counters.lookups;
        self.epoch = counters.epoch;
    }

    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
    }

    fn begin_delta(&mut self) -> (usize, PagerCounters) {
        self.delta_recording = self.delta_recording.saturating_add(1);
        (self.deltas.len(), self.counters())
    }

    fn record_entry(&mut self, key: &ConversationKey) {
        if self.delta_recording > 0 {
            let prev = self.entries.get(key).cloned();
            self.deltas.push(PagerDelta::Entry(key.clone(), prev));
        }
    }

    fn record_auth(&mut self, lease: &RunLease) {
        if self.delta_recording > 0 {
            let prev = self.authorizations.get(lease).copied();
            self.deltas.push(PagerDelta::Auth(lease.clone(), prev));
        }
    }

    fn commit_delta(&mut self) {
        self.delta_recording = self.delta_recording.saturating_sub(1);
        if self.delta_recording == 0 {
            self.deltas.clear();
        }
    }

    fn rollback_delta(&mut self, cursor: usize, counters: PagerCounters) {
        for delta in self.deltas.drain(cursor..).rev() {
            match delta {
                PagerDelta::Entry(key, Some(entry)) => {
                    self.entries.insert(key, entry);
                }
                PagerDelta::Entry(key, None) => {
                    self.entries.remove(&key);
                }
                PagerDelta::Auth(lease, Some(tier)) => {
                    self.authorizations.insert(lease, tier);
                }
                PagerDelta::Auth(lease, None) => {
                    self.authorizations.remove(&lease);
                }
            }
        }
        self.restore_counters(counters);
        self.delta_recording = self.delta_recording.saturating_sub(1);
        if self.delta_recording == 0 {
            self.deltas.clear();
        }
    }
}

#[derive(Clone)]
pub struct TierManager {
    config: PagerConfig,
    ssd: SsdTier,
    fence: RunFence,
    inner: Arc<Mutex<PagerInner>>,
    operation: Arc<Mutex<()>>,
}

pub(crate) struct PhysicalBaseline {
    manager: TierManager,
    cursor: usize,
    counters: PagerCounters,
    ssd: Option<SsdSnapshot>,
    armed: bool,
}

impl Drop for PhysicalBaseline {
    fn drop(&mut self) {
        if self.armed
            && let Ok(mut inner) = self.manager.inner_lock()
        {
            inner.commit_delta();
        }
    }
}

pub(crate) struct PhysicalTransaction {
    manager: TierManager,
    cursor: usize,
    counters: PagerCounters,
    expected_epoch: u64,
    baseline_ssd: Option<SsdSnapshot>,
    expected_ssd: Option<SsdSnapshot>,
    armed: bool,
}

impl PhysicalTransaction {
    pub(crate) fn validate(&self) -> Result<()> {
        let _operation = self.manager.operation_lock()?;
        let inner = self.manager.inner_lock()?;
        ensure!(
            inner.epoch == self.expected_epoch,
            "pager state changed during checkpoint"
        );
        self.manager
            .ssd
            .validate_snapshot(self.expected_ssd.as_ref().expect("SSD expectation missing"))
    }

    pub(crate) fn commit(mut self) {
        if !self.armed {
            return;
        }
        self.expected_ssd.take();
        if let Some(baseline) = self.baseline_ssd.take() {
            self.manager.ssd.commit_snapshot(baseline);
        }
        if let Ok(mut inner) = self.manager.inner_lock() {
            inner.commit_delta();
        }
        self.armed = false;
    }

    pub(crate) fn rollback(mut self) -> Result<()> {
        self.rollback_inner()
    }

    fn rollback_inner(&mut self) -> Result<()> {
        if !self.armed {
            return Ok(());
        }
        let mut rolled_back = false;
        let result = (|| -> Result<()> {
            let _operation = self.manager.operation_lock()?;
            let mut inner = self.manager.inner_lock()?;
            ensure!(
                inner.epoch == self.expected_epoch,
                "pager state changed during checkpoint"
            );
            let baseline = self.baseline_ssd.take().expect("SSD baseline missing");
            let expected = self.expected_ssd.take().expect("SSD expectation missing");
            let ssd_result = self.manager.ssd.rollback_snapshot(baseline, expected);
            inner.rollback_delta(self.cursor, self.counters);
            rolled_back = true;
            ssd_result?;
            Ok(())
        })();
        if self.armed {
            self.armed = false;
            if result.is_err()
                && !rolled_back
                && let Ok(mut inner) = self.manager.inner_lock()
            {
                inner.commit_delta();
            }
        }
        result
    }
}

impl Drop for PhysicalTransaction {
    fn drop(&mut self) {
        let _ = self.rollback_inner();
    }
}

impl TierManager {
    pub fn new(config: PagerConfig, ssd: SsdTier, fence: RunFence) -> Self {
        Self {
            config,
            ssd,
            fence,
            inner: Arc::new(Mutex::new(PagerInner::default())),
            operation: Arc::new(Mutex::new(())),
        }
    }

    pub(crate) fn checkpoint_baseline(&self) -> Result<PhysicalBaseline> {
        let _operation = self.operation_lock()?;
        let ssd = self.ssd.snapshot()?;
        let mut inner = self.inner_lock()?;
        let (cursor, counters) = inner.begin_delta();
        Ok(PhysicalBaseline {
            manager: self.clone(),
            cursor,
            counters,
            ssd: Some(ssd),
            armed: true,
        })
    }

    pub(crate) fn finish_checkpoint_transaction(
        &self,
        mut baseline: PhysicalBaseline,
    ) -> Result<PhysicalTransaction> {
        let _operation = self.operation_lock()?;
        let inner = self.inner_lock()?;
        let expected_ssd = self.ssd.snapshot()?;
        let expected_epoch = inner.epoch;
        baseline.armed = false;
        Ok(PhysicalTransaction {
            manager: self.clone(),
            cursor: baseline.cursor,
            counters: baseline.counters,
            expected_epoch,
            baseline_ssd: baseline.ssd.take(),
            expected_ssd: Some(expected_ssd),
            armed: true,
        })
    }

    pub fn authorize(
        &self,
        identity: &RunIdentity,
        run_sequence: u64,
        tier: CacheTier,
    ) -> Result<PrivacyDecision> {
        let _operation = self.operation_lock()?;
        if tier == CacheTier::TrueZdr {
            ensure!(identity.no_store, "TrueZDR requires a no-store identity");
            self.fence.check_admission(identity, run_sequence)?;
            return Ok(PrivacyDecision::TrueZdr);
        }
        if tier == CacheTier::Standard {
            ensure!(
                !identity.no_store,
                "no-store requests cannot use Standard caching"
            );
        }
        let admission = self.fence.admit_with_tier(identity, run_sequence, tier)?;
        let RunAdmission::Live(lease) = admission else {
            bail!("run is deleted");
        };
        let mut inner = self.inner_lock()?;
        let retire = inner
            .authorizations
            .keys()
            .any(|current| current.scope.same_run(&lease.scope) && current != &lease)
            || inner
                .entries
                .keys()
                .any(|key| key.same_run(&lease.scope) && key.lease != lease);
        if retire {
            self.ssd.purge_run(&lease.scope)?;
            let entry_keys: Vec<ConversationKey> = inner
                .entries
                .keys()
                .filter(|key| key.same_run(&lease.scope))
                .cloned()
                .collect();
            for key in entry_keys {
                inner.record_entry(&key);
                inner.entries.remove(&key);
            }
            let auth_keys: Vec<RunLease> = inner
                .authorizations
                .keys()
                .filter(|current| current.scope.same_run(&lease.scope))
                .cloned()
                .collect();
            for current in auth_keys {
                inner.record_auth(&current);
                inner.authorizations.remove(&current);
            }
        }
        inner.record_auth(&lease);
        inner.authorizations.insert(lease.clone(), tier);
        inner.bump_epoch();
        Ok(match tier {
            CacheTier::Standard => PrivacyDecision::Standard(lease),
            CacheTier::ZdrBlindRam => PrivacyDecision::BlindRam(lease),
            CacheTier::TrueZdr => PrivacyDecision::TrueZdr,
        })
    }

    pub fn completion_scrub_plan(tier: CacheTier) -> ScrubPlan {
        match tier {
            CacheTier::TrueZdr => ScrubPlan::full(),
            CacheTier::ZdrBlindRam => ScrubPlan::gpu(),
            CacheTier::Standard => ScrubPlan::none(),
        }
    }

    pub(crate) fn put_physical_owned(
        &self,
        lease: &RunLease,
        conversation_id: &str,
        payload: Zeroizing<Vec<u8>>,
        physical_bytes: usize,
        waiting: WaitState,
    ) -> Result<()> {
        let _operation = self.operation_lock()?;
        self.fence.validate(lease)?;
        let mut inner = self.inner_lock()?;
        ensure_standard(&inner, lease)?;
        let (cursor, counters) = inner.begin_delta();
        let ssd_baseline = self.ssd.snapshot()?;
        let result = self.put_physical_locked(
            lease,
            conversation_id,
            payload,
            physical_bytes,
            waiting,
            &mut inner,
        );
        match result {
            Ok(()) => {
                inner.commit_delta();
                self.ssd.commit_snapshot(ssd_baseline);
                Ok(())
            }
            Err(error) => {
                let rollback = self
                    .ssd
                    .snapshot()
                    .and_then(|expected| self.ssd.rollback_snapshot(ssd_baseline, expected));
                inner.rollback_delta(cursor, counters);
                match rollback {
                    Ok(()) => Err(error),
                    Err(cleanup) => {
                        Err(error.context(format!("pager SSD rollback failed: {cleanup:#}")))
                    }
                }
            }
        }
    }

    fn put_physical_locked(
        &self,
        lease: &RunLease,
        conversation_id: &str,
        payload: Zeroizing<Vec<u8>>,
        physical_bytes: usize,
        waiting: WaitState,
        inner: &mut PagerInner,
    ) -> Result<()> {
        inner.tick = inner.tick.saturating_add(1);
        let tick = inner.tick;
        let key = ConversationKey::new(lease, conversation_id);
        let previous = inner.entries.get(&key).map(|entry| entry.temperature);
        let payload_bytes = payload.len();
        let payload = Some(Arc::new(payload));
        if previous == Some(Temperature::Cold) {
            make_hot_room(inner, &self.config, &self.ssd, physical_bytes, Some(&key))?;
            let object_id = cold_object_id(lease, conversation_id);
            self.ssd.remove(lease, &object_id)?;
            inner.record_entry(&key);
            let entry = inner.entries.get_mut(&key).expect("cold entry exists");
            entry.lease = lease.clone();
            entry.payload = payload;
            entry.payload_bytes = payload_bytes;
            entry.bytes = physical_bytes;
            entry.temperature = Temperature::Hot;
            entry.waiting = waiting;
            entry.last_access = tick;
            entry.last_promoted = tick;
            inner.swap_ins = inner.swap_ins.saturating_add(1);
            inner.bump_epoch();
            self.fence.validate(lease)?;
            return Ok(());
        }
        let mut promoted = false;
        inner.record_entry(&key);
        if let Some(entry) = inner.entries.get_mut(&key) {
            let previous = entry.temperature;
            entry.lease = lease.clone();
            entry.payload = payload;
            entry.payload_bytes = payload_bytes;
            entry.bytes = physical_bytes;
            entry.temperature = Temperature::Hot;
            entry.waiting = waiting;
            entry.last_access = tick;
            if previous != Temperature::Hot {
                entry.last_promoted = tick;
                promoted = true;
            }
        } else {
            inner.entries.insert(
                key,
                PagerEntry {
                    lease: lease.clone(),
                    payload,
                    payload_bytes,
                    bytes: physical_bytes,
                    temperature: Temperature::Hot,
                    waiting,
                    turns: 0,
                    fanout: 0,
                    last_access: tick,
                    last_turn: 0,
                    last_demoted: 0,
                    last_promoted: 0,
                },
            );
        }
        if promoted {
            inner.swap_ins = inner.swap_ins.saturating_add(1);
        }
        inner.bump_epoch();
        enforce_hot(inner, &self.config, &self.ssd)?;
        enforce_warm(inner, &self.config, &self.ssd, None)?;
        self.fence.validate(lease)?;
        Ok(())
    }

    pub fn remove(&self, lease: &RunLease, conversation_id: &str) -> Result<bool> {
        let _operation = self.operation_lock()?;
        self.fence.validate(lease)?;
        let mut inner = self.inner_lock()?;
        ensure_standard(&inner, lease)?;
        let key = ConversationKey::new(lease, conversation_id);
        let Some(entry) = inner.entries.get(&key).cloned() else {
            return Ok(false);
        };
        if entry.temperature == Temperature::Cold {
            self.ssd
                .remove(lease, &cold_object_id(lease, conversation_id))?;
        }
        inner.record_entry(&key);
        inner.entries.remove(&key);
        inner.bump_epoch();
        Ok(true)
    }

    fn inspect_payload<T>(
        &self,
        lease: &RunLease,
        conversation_id: &str,
        inspect: impl FnOnce(Option<&[u8]>) -> T,
    ) -> Result<T> {
        let _operation = self.operation_lock()?;
        self.fence.validate(lease)?;
        let inner = self.inner_lock()?;
        ensure_standard(&inner, lease)?;
        Ok(inspect(
            inner
                .entries
                .get(&ConversationKey::new(lease, conversation_id))
                .and_then(|entry| entry.payload.as_ref())
                .map(|bytes| bytes.as_slice()),
        ))
    }

    pub(crate) fn has_resident_payload(
        &self,
        lease: &RunLease,
        conversation_id: &str,
    ) -> Result<bool> {
        self.inspect_payload(lease, conversation_id, |payload| payload.is_some())
    }

    pub fn peek(
        &self,
        lease: &RunLease,
        conversation_id: &str,
    ) -> Result<Option<Zeroizing<Vec<u8>>>> {
        self.inspect_payload(lease, conversation_id, |payload| {
            payload.map(|bytes| Zeroizing::new(bytes.to_vec()))
        })
    }

    pub fn get(
        &self,
        lease: &RunLease,
        conversation_id: &str,
    ) -> Result<Option<Zeroizing<Vec<u8>>>> {
        Ok(self
            .get_inner(lease, conversation_id, true)?
            .map(Arc::unwrap_or_clone))
    }

    pub fn get_pending(
        &self,
        lease: &RunLease,
        conversation_id: &str,
    ) -> Result<Option<Arc<Zeroizing<Vec<u8>>>>> {
        self.get_inner(lease, conversation_id, false)
    }

    fn get_inner(
        &self,
        lease: &RunLease,
        conversation_id: &str,
        count_hit: bool,
    ) -> Result<Option<Arc<Zeroizing<Vec<u8>>>>> {
        let _operation = self.operation_lock()?;
        self.fence.validate(lease)?;
        let mut inner = self.inner_lock()?;
        ensure_standard(&inner, lease)?;
        inner.tick = inner.tick.saturating_add(1);
        let tick = inner.tick;
        let key = ConversationKey::new(lease, conversation_id);
        let Some(entry) = inner.entries.get(&key) else {
            return Ok(None);
        };
        let temperature = entry.temperature;
        if temperature != Temperature::Cold {
            let tier = tier_index(temperature);
            inner.lookups[tier] = inner.lookups[tier].saturating_add(1);
            let payload = inner
                .entries
                .get(&key)
                .and_then(|entry| entry.payload.clone());
            let Some(payload) = payload else {
                inner.record_entry(&key);
                inner.entries.remove(&key);
                inner.bump_epoch();
                return Ok(None);
            };
            if count_hit {
                inner.hits[tier] = inner.hits[tier].saturating_add(1);
            }
            inner.record_entry(&key);
            let entry = inner.entries.get_mut(&key).expect("entry exists");
            entry.last_access = tick;
            inner.bump_epoch();
            return Ok(Some(payload));
        }

        let object_id = cold_object_id(lease, conversation_id);
        let Some(read) = self.ssd.begin_read_if_live(lease, &object_id)? else {
            inner.lookups[2] = inner.lookups[2].saturating_add(1);
            inner.record_entry(&key);
            inner.entries.remove(&key);
            inner.bump_epoch();
            return Ok(None);
        };
        let Some(plaintext) = self.ssd.finish_read_if_live(read)? else {
            inner.lookups[2] = inner.lookups[2].saturating_add(1);
            inner.record_entry(&key);
            inner.entries.remove(&key);
            inner.bump_epoch();
            return Ok(None);
        };
        let expected = inner.entries.get(&key).expect("entry exists");
        let expected_bytes = expected.payload_bytes;
        let physical_bytes = expected.bytes;
        ensure!(
            plaintext.len() == expected_bytes,
            "cold pager payload length mismatch"
        );
        if physical_bytes as u64 > self.config.max_hot_bytes || self.config.max_hot_entries == 0 {
            inner.lookups[2] = inner.lookups[2].saturating_add(1);
            if count_hit {
                inner.hits[2] = inner.hits[2].saturating_add(1);
            }
            inner.record_entry(&key);
            let entry = inner.entries.get_mut(&key).expect("entry exists");
            entry.last_access = tick;
            inner.bump_epoch();
            return Ok(Some(Arc::new(plaintext)));
        }
        make_hot_room(
            &mut inner,
            &self.config,
            &self.ssd,
            physical_bytes,
            Some(&key),
        )?;
        self.ssd.remove(lease, &object_id)?;
        inner.lookups[2] = inner.lookups[2].saturating_add(1);
        if count_hit {
            inner.hits[2] = inner.hits[2].saturating_add(1);
        }
        inner.swap_ins = inner.swap_ins.saturating_add(1);
        inner.record_entry(&key);
        let entry = inner.entries.get_mut(&key).expect("entry exists");
        entry.payload = Some(Arc::new(plaintext));
        entry.temperature = Temperature::Hot;
        entry.last_access = tick;
        entry.last_promoted = tick;
        let payload = entry.payload.clone();
        inner.bump_epoch();
        self.fence.validate(lease)?;
        Ok(payload)
    }

    pub fn record_hit(
        &self,
        lease: &RunLease,
        conversation_id: &str,
        temperature: Temperature,
    ) -> Result<()> {
        let _operation = self.operation_lock()?;
        self.fence.validate(lease)?;
        let mut inner = self.inner_lock()?;
        ensure_standard(&inner, lease)?;
        let key = ConversationKey::new(lease, conversation_id);
        ensure!(
            inner.entries.contains_key(&key),
            "pager conversation is missing"
        );
        let tier = tier_index(temperature);
        inner.hits[tier] = inner.hits[tier].saturating_add(1);
        inner.bump_epoch();
        Ok(())
    }

    pub fn complete_turn(
        &self,
        lease: &RunLease,
        conversation_id: &str,
        waiting: WaitState,
    ) -> Result<()> {
        let _operation = self.operation_lock()?;
        self.fence.validate(lease)?;
        let mut inner = self.inner_lock()?;
        ensure_standard(&inner, lease)?;
        inner.tick = inner.tick.saturating_add(1);
        let tick = inner.tick;
        let key = ConversationKey::new(lease, conversation_id);
        ensure!(
            inner.entries.contains_key(&key),
            "unknown pager conversation"
        );
        inner.record_entry(&key);
        let entry = inner.entries.get_mut(&key).expect("entry exists");
        entry.turns = entry.turns.saturating_add(1);
        entry.last_turn = tick;
        entry.last_access = tick;
        entry.waiting = waiting;
        inner.bump_epoch();
        Ok(())
    }

    pub fn temperature(&self, lease: &RunLease, conversation_id: &str) -> Option<Temperature> {
        let _operation = self.operation_lock().ok()?;
        self.fence.validate(lease).ok()?;
        let inner = self.inner_lock().ok()?;
        ensure_standard(&inner, lease).ok()?;
        inner
            .entries
            .get(&ConversationKey::new(lease, conversation_id))
            .map(|entry| entry.temperature)
    }

    pub fn entry_count(&self) -> usize {
        self.inner.lock().map_or(0, |inner| inner.entries.len())
    }

    pub fn cold_byte_limit(&self) -> u64 {
        cold_byte_limit(&self.config, &self.ssd)
    }

    pub fn snapshot(&self) -> TempMeterSnapshot {
        let Ok(inner) = self.inner.lock() else {
            return TempMeterSnapshot {
                hot_count: 0,
                warm_count: 0,
                cold_count: 0,
                hot_bytes: 0,
                warm_bytes: 0,
                cold_bytes: 0,
                physical_bytes: 0,
                logical_bytes: 0,
                host_bytes: 0,
                hit_ratios: TierHitRatios::default(),
                swap_ins: 0,
                swap_outs: 0,
                thrashing_events: 0,
            };
        };
        let counts = [0, 1, 2].map(|tier| {
            inner
                .entries
                .values()
                .filter(|entry| tier_index(entry.temperature) == tier)
                .count()
        });
        let bytes = [0, 1, 2].map(|tier| {
            inner
                .entries
                .values()
                .filter(|entry| tier_index(entry.temperature) == tier)
                .map(|entry| entry.bytes as u64)
                .sum()
        });
        let physical_bytes = bytes.iter().sum();
        let logical_bytes = inner
            .entries
            .values()
            .map(|entry| entry.payload_bytes as u64)
            .sum();
        let host_bytes = inner
            .entries
            .values()
            .filter_map(|entry| entry.payload.as_ref())
            .map(|payload| payload.len() as u64)
            .sum();
        TempMeterSnapshot {
            hot_count: counts[0],
            warm_count: counts[1],
            cold_count: counts[2],
            hot_bytes: bytes[0],
            warm_bytes: bytes[1],
            cold_bytes: bytes[2],
            physical_bytes,
            logical_bytes,
            host_bytes,
            hit_ratios: TierHitRatios {
                hot: ratio(inner.hits[0], inner.lookups[0]),
                warm: ratio(inner.hits[1], inner.lookups[1]),
                cold: ratio(inner.hits[2], inner.lookups[2]),
            },
            swap_ins: inner.swap_ins,
            swap_outs: inner.swap_outs,
            thrashing_events: inner.thrashing_events,
        }
    }

    pub fn purge_run(&self, scope: &CacheScope) -> Result<usize> {
        let _operation = self.operation_lock()?;
        let removed_ssd = self.ssd.purge_run(scope)?;
        let mut inner = self.inner_lock()?;
        let entry_keys: Vec<ConversationKey> = inner
            .entries
            .keys()
            .filter(|key| key.same_run(scope))
            .cloned()
            .collect();
        let removed_entries = entry_keys.len();
        for key in entry_keys {
            inner.record_entry(&key);
            inner.entries.remove(&key);
        }
        let auth_keys: Vec<RunLease> = inner
            .authorizations
            .keys()
            .filter(|lease| lease.scope.same_run(scope))
            .cloned()
            .collect();
        for lease in auth_keys {
            inner.record_auth(&lease);
            inner.authorizations.remove(&lease);
        }
        inner.bump_epoch();
        Ok(removed_ssd.saturating_add(removed_entries))
    }

    pub fn delete_run(&self, identity: &RunIdentity, run_sequence: u64) -> Result<RunAdmission> {
        let _operation = self.operation_lock()?;
        let admission = self.ssd.delete_run(identity, run_sequence)?;
        let scope = CacheScope::from_identity(identity)?;
        let mut inner = self.inner_lock()?;
        let entry_keys: Vec<ConversationKey> = inner
            .entries
            .keys()
            .filter(|key| key.same_run(&scope))
            .cloned()
            .collect();
        for key in entry_keys {
            inner.record_entry(&key);
            inner.entries.remove(&key);
        }
        let auth_keys: Vec<RunLease> = inner
            .authorizations
            .keys()
            .filter(|lease| lease.scope.same_run(&scope))
            .cloned()
            .collect();
        for lease in auth_keys {
            inner.record_auth(&lease);
            inner.authorizations.remove(&lease);
        }
        inner.bump_epoch();
        Ok(admission)
    }

    fn operation_lock(&self) -> Result<MutexGuard<'_, ()>> {
        self.operation
            .lock()
            .map_err(|_| anyhow!("pager operation lock poisoned"))
    }

    fn inner_lock(&self) -> Result<MutexGuard<'_, PagerInner>> {
        self.inner
            .lock()
            .map_err(|_| anyhow!("pager metadata lock poisoned"))
    }
}

fn ensure_standard(inner: &PagerInner, lease: &RunLease) -> Result<()> {
    ensure!(
        inner.authorizations.get(lease) == Some(&CacheTier::Standard),
        "plaintext pager access requires Standard authorization"
    );
    Ok(())
}

fn tier_index(temperature: Temperature) -> usize {
    match temperature {
        Temperature::Hot => 0,
        Temperature::Warm => 1,
        Temperature::Cold => 2,
    }
}

fn ratio(hits: u64, lookups: u64) -> f64 {
    if lookups == 0 {
        0.0
    } else {
        hits as f64 / lookups as f64
    }
}

fn temperature_score(entry: &PagerEntry, tick: u64, hysteresis_ticks: u64) -> f64 {
    let idle = tick.saturating_sub(entry.last_access) as f64;
    let recency = 1.0 / (1.0 + idle);
    let turn_idle = tick.saturating_sub(entry.last_turn) as f64;
    let cadence = if entry.last_turn == 0 {
        0.0
    } else {
        1.0 / (1.0 + turn_idle)
    };
    let turn_frequency = entry.turns.min(20) as f64 / 20.0;
    let fanout = (entry.fanout as f64).ln_1p() / 4.0;
    let waiting_penalty = match entry.waiting {
        WaitState::Decoding => 0.0,
        WaitState::WaitingOnTool => 0.35,
        WaitState::WaitingOnUser => 0.2,
    };
    let active_bonus = if entry.waiting == WaitState::Decoding {
        0.1
    } else {
        0.0
    };
    let recent_demotion =
        if entry.last_demoted > 0 && tick.saturating_sub(entry.last_demoted) <= hysteresis_ticks {
            0.1
        } else {
            0.0
        };
    0.4 * recency + 0.2 * cadence + 0.1 * turn_frequency + 0.2 * fanout + active_bonus
        - waiting_penalty
        - recent_demotion
}

fn select_victim(
    inner: &PagerInner,
    config: &PagerConfig,
    temperature: Temperature,
    exclude: Option<&ConversationKey>,
) -> Option<ConversationKey> {
    inner
        .entries
        .iter()
        .filter(|(key, entry)| {
            entry.temperature == temperature && exclude.is_none_or(|excluded| *key != excluded)
        })
        .map(|(key, entry)| {
            let recent_promotion = entry.last_promoted > 0
                && inner.tick.saturating_sub(entry.last_promoted) <= config.hysteresis_ticks;
            let protection = if recent_promotion { 1.0 } else { 0.0 };
            (
                key.clone(),
                temperature_score(entry, inner.tick, config.hysteresis_ticks) + protection,
                entry.last_access,
            )
        })
        .min_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.2.cmp(&right.2))
                .then_with(|| left.0.cmp(&right.0))
        })
        .map(|candidate| candidate.0)
}

fn tier_bytes(inner: &PagerInner, temperature: Temperature) -> u64 {
    inner
        .entries
        .values()
        .filter(|entry| entry.temperature == temperature)
        .map(|entry| entry.bytes as u64)
        .sum()
}

fn tier_count(inner: &PagerInner, temperature: Temperature) -> usize {
    inner
        .entries
        .values()
        .filter(|entry| entry.temperature == temperature)
        .count()
}

fn make_hot_room(
    inner: &mut PagerInner,
    config: &PagerConfig,
    ssd: &SsdTier,
    incoming_bytes: usize,
    exclude: Option<&ConversationKey>,
) -> Result<()> {
    while tier_count(inner, Temperature::Hot) + 1 > config.max_hot_entries
        || tier_bytes(inner, Temperature::Hot) + incoming_bytes as u64 > config.max_hot_bytes
    {
        let key = select_victim(inner, config, Temperature::Hot, exclude)
            .ok_or_else(|| anyhow!("no hot pager victim for promotion"))?;
        demote_hot(inner, config, &key);
        enforce_warm(inner, config, ssd, exclude)?;
    }
    Ok(())
}

fn enforce_hot(inner: &mut PagerInner, config: &PagerConfig, ssd: &SsdTier) -> Result<()> {
    while tier_count(inner, Temperature::Hot) > config.max_hot_entries
        || tier_bytes(inner, Temperature::Hot) > config.max_hot_bytes
    {
        let key = select_victim(inner, config, Temperature::Hot, None)
            .ok_or_else(|| anyhow!("no hot pager victim"))?;
        demote_hot(inner, config, &key);
        enforce_warm(inner, config, ssd, None)?;
    }
    Ok(())
}

fn demote_hot(inner: &mut PagerInner, config: &PagerConfig, key: &ConversationKey) {
    let tick = inner.tick;
    inner.record_entry(key);
    let entry = inner.entries.get_mut(key).expect("victim exists");
    let thrashing = entry.last_promoted > 0
        && tick.saturating_sub(entry.last_promoted) <= config.hysteresis_ticks
        && entry.last_access <= entry.last_promoted;
    entry.temperature = Temperature::Warm;
    entry.last_demoted = tick;
    if thrashing {
        inner.thrashing_events = inner.thrashing_events.saturating_add(1);
    }
    inner.swap_outs = inner.swap_outs.saturating_add(1);
    inner.bump_epoch();
}

fn make_cold_room(
    inner: &mut PagerInner,
    config: &PagerConfig,
    ssd: &SsdTier,
    physical_bytes: usize,
    payload_bytes: usize,
    exclude: Option<&ConversationKey>,
) -> Result<()> {
    let cold_limit = cold_byte_limit(config, ssd);
    ensure!(
        physical_bytes as u64 <= cold_limit,
        "cold pager byte capacity exceeded"
    );
    ensure!(
        payload_bytes <= ssd.max_bytes(),
        "cold SSD byte capacity exceeded"
    );
    while tier_bytes(inner, Temperature::Cold).saturating_add(physical_bytes as u64) > cold_limit
        || ssd.metadata().bytes.saturating_add(payload_bytes) > ssd.max_bytes()
    {
        let Some(victim) = select_victim(inner, config, Temperature::Cold, exclude) else {
            bail!("cold SSD capacity exhausted with no evictable victim");
        };
        let object_id = cold_object_id(&victim.lease, &victim.conversation_id);
        let _ = ssd.remove_evicted(&victim.lease, &object_id)?;
        inner.record_entry(&victim);
        inner.entries.remove(&victim);
        inner.bump_epoch();
    }
    Ok(())
}

fn enforce_warm(
    inner: &mut PagerInner,
    config: &PagerConfig,
    ssd: &SsdTier,
    exclude: Option<&ConversationKey>,
) -> Result<()> {
    while tier_bytes(inner, Temperature::Warm) > config.max_warm_bytes {
        let key = select_victim(inner, config, Temperature::Warm, exclude)
            .ok_or_else(|| anyhow!("no warm pager victim"))?;
        let (lease, payload, bytes) = {
            let entry = inner.entries.get(&key).expect("victim exists");
            let payload = entry
                .payload
                .as_ref()
                .ok_or_else(|| anyhow!("warm pager payload missing"))?;
            (entry.lease.clone(), payload.clone(), entry.bytes)
        };
        make_cold_room(inner, config, ssd, bytes, payload.len(), exclude)?;
        let conversation_id = key.conversation_id.clone();
        spill_cold(ssd, &lease, &conversation_id, &payload)?;
        let tick = inner.tick;
        inner.record_entry(&key);
        let entry = inner.entries.get_mut(&key).expect("victim exists");
        let thrashing = entry.last_promoted > 0
            && tick.saturating_sub(entry.last_promoted) <= config.hysteresis_ticks
            && entry.last_access <= entry.last_promoted;
        entry.payload = None;
        entry.temperature = Temperature::Cold;
        entry.last_demoted = tick;
        if thrashing {
            inner.thrashing_events = inner.thrashing_events.saturating_add(1);
        }
        inner.swap_outs = inner.swap_outs.saturating_add(1);
        inner.bump_epoch();
    }
    Ok(())
}

fn cold_byte_limit(config: &PagerConfig, ssd: &SsdTier) -> u64 {
    if config.max_cold_bytes == 0 {
        ssd.max_bytes() as u64
    } else {
        config.max_cold_bytes.min(ssd.max_bytes() as u64)
    }
}

fn spill_cold(
    ssd: &SsdTier,
    lease: &RunLease,
    conversation_id: &str,
    payload: &Zeroizing<Vec<u8>>,
) -> Result<()> {
    let object_id = cold_object_id(lease, conversation_id);
    let plan = ssd
        .begin_spill(lease, &object_id, payload.as_slice(), Duration::ZERO)?
        .ok_or_else(|| anyhow!("cold SSD tier is disabled or item exceeds capacity"))?;
    ssd.finish_spill(plan)?;
    Ok(())
}

fn cold_object_id(lease: &RunLease, conversation_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(lease.scope.tenant.as_bytes());
    hasher.update([0]);
    hasher.update(lease.scope.run_id.as_bytes());
    hasher.update([0]);
    hasher.update(
        lease
            .scope
            .conversation_id
            .as_deref()
            .unwrap_or("")
            .as_bytes(),
    );
    hasher.update([0]);
    hasher.update(lease.run_sequence.to_le_bytes());
    hasher.update(lease.scope.deletion_generation.to_le_bytes());
    hasher.update([match lease.tier {
        LeaseTier::Unbound => 0,
        LeaseTier::Standard => 1,
        LeaseTier::ZdrBlindRam => 2,
        LeaseTier::TrueZdr => 3,
    }]);
    hasher.update(conversation_id.as_bytes());
    format!("pager-{:x}", hasher.finalize())
}
