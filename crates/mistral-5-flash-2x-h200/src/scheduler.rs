use std::collections::{BTreeMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use zeroize::Zeroize;

use crate::contracts::{
    CacheTier, DEFAULT_MAX_VIRTUAL_SLOTS, MAX_SLOTS, RequestPriority, RequestSpec, RunIdentity,
};
use crate::model_config::{MAX_POS, PAGE_TOKENS};

pub(crate) const IDLE_PREFILL_TOKENS: usize = 2_048;
const ALIGN_TOKENS: usize = PAGE_TOKENS as usize;
const MIXED_PREFILL_TOKENS: usize = 256;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_virtual_slots: usize,
    pub max_active_slots: usize,
    pub max_wait: Duration,
    pub decode_sla: Duration,
    pub predicted_decode: Duration,
    pub predicted_tp_barrier: Duration,
    pub safety: Duration,
    pub prefill_ms_per_token: f64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_virtual_slots: DEFAULT_MAX_VIRTUAL_SLOTS as usize,
            max_active_slots: MAX_SLOTS as usize,
            max_wait: Duration::from_millis(1_500),
            decode_sla: Duration::from_millis(8),
            predicted_decode: Duration::from_millis(2),
            predicted_tp_barrier: Duration::from_millis(1),
            safety: Duration::from_millis(1),
            prefill_ms_per_token: 0.01,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    HotHbm,
    #[default]
    WarmHostRam,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapDirection {
    SwapIn,
    SwapOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapReason {
    ActiveWindow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapDirective {
    pub request_id: u64,
    pub direction: SwapDirection,
    pub from: Residency,
    pub to: Residency,
    pub reason: SwapReason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleAction {
    Prefill {
        request_id: u64,
        chunk_tokens: usize,
        coalesced_with: Vec<u64>,
        swap_in: Option<SwapDirective>,
    },
    SwapOut(SwapDirective),
    Decode {
        request_ids: Vec<u64>,
    },
    Idle,
}

#[derive(Debug, Clone)]
pub struct WorkItem {
    pub id: u64,
    pub prompt_len: usize,
    pub priority: RequestPriority,
    pub cache_tier: CacheTier,
    pub run_identity: RunIdentity,
    pub compatibility_key: u64,
    pub prefix_key: u64,
    pub cached_prefix_tokens: usize,
    pub enqueued_at: Instant,
    pub residency: Residency,
}

impl Drop for WorkItem {
    fn drop(&mut self) {
        self.run_identity.zeroize();
    }
}

impl WorkItem {
    fn with_length(
        id: u64,
        prompt_len: usize,
        priority: RequestPriority,
        enqueued_at: Instant,
    ) -> Self {
        Self {
            id,
            prompt_len,
            priority,
            cache_tier: CacheTier::Standard,
            run_identity: RunIdentity::default(),
            compatibility_key: 0,
            prefix_key: 0,
            cached_prefix_tokens: 0,
            enqueued_at,
            residency: Residency::WarmHostRam,
        }
    }

    pub(crate) fn validated(id: u64, request: &RequestSpec, enqueued_at: Instant) -> Self {
        let mut work =
            Self::with_length(id, request.token_ids.len(), request.priority, enqueued_at);
        work.cache_tier = request.cache_tier;
        work.run_identity.no_store = request.run_identity.no_store;
        if work.is_coalesce_eligible() {
            work.run_identity = request.run_identity.clone();
            work.prefix_key = hash_tokens(&request.token_ids[..request.token_ids.len().min(128)]);
            if let Some(schema) = &request.json_schema {
                work.compatibility_key = hash_bytes(schema.to_string().as_bytes());
            }
        } else {
            work.run_identity
                .tenant
                .clone_from(&request.run_identity.tenant);
        }
        work
    }

    pub fn is_coalesce_eligible(&self) -> bool {
        self.cache_tier == CacheTier::Standard && !self.run_identity.no_store
    }
}

#[derive(Debug, Clone)]
struct Entry {
    work: WorkItem,
    prefilled: usize,
    active: bool,
    last_active: Instant,
}

impl Entry {
    fn new(work: WorkItem) -> Self {
        let last_active = work.enqueued_at;
        Self {
            work,
            prefilled: 0,
            active: false,
            last_active,
        }
    }

    fn remaining(&self) -> usize {
        self.work.prompt_len.saturating_sub(self.prefilled)
    }

    fn suffix_remaining(&self) -> usize {
        self.remaining()
            .saturating_sub(self.work.cached_prefix_tokens)
    }
}

#[derive(Debug, Clone)]
struct TenantUsage {
    turns: u64,
    pending: usize,
}

#[derive(Debug, Clone)]
pub struct Scheduler {
    config: SchedulerConfig,
    entries: BTreeMap<u64, Entry>,
    last_prefill_priority: Option<RequestPriority>,
    last_action_was_prefill: bool,
    interleave_decode: bool,
    idle_prefill_rows: usize,
    decode_burst_limit: u8,
    decode_window: Option<(u64, Instant, u8)>,
    tenant_served: BTreeMap<String, TenantUsage>,
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        for (mut tenant, _) in std::mem::take(&mut self.tenant_served) {
            tenant.zeroize();
        }
    }
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            entries: BTreeMap::new(),
            last_prefill_priority: None,
            last_action_was_prefill: false,
            interleave_decode: false,
            idle_prefill_rows: IDLE_PREFILL_TOKENS,
            decode_burst_limit: 1,
            decode_window: None,
            tenant_served: BTreeMap::new(),
        }
    }

    pub(crate) fn set_idle_prefill_rows(&mut self, rows: usize) {
        self.idle_prefill_rows = rows;
    }

    pub fn set_interleave_decode(&mut self, enabled: bool) {
        self.interleave_decode = enabled;
        self.decode_window = None;
    }

    pub fn set_decode_burst_limit(&mut self, rounds: u8) {
        self.decode_burst_limit = rounds.clamp(1, 4);
        self.decode_window = None;
    }

    pub fn enqueue(&mut self, work: WorkItem) -> Result<()> {
        ensure!(
            self.entries.len() < self.config.max_virtual_slots,
            "virtual slot capacity exceeded"
        );
        ensure!(
            (1..=MAX_POS).contains(&work.prompt_len),
            "prompt length is outside the context budget"
        );
        ensure!(
            !self.entries.contains_key(&work.id),
            "duplicate request id {}",
            work.id
        );
        let tenant = &work.run_identity.tenant;
        if let Some(usage) = self.tenant_served.get_mut(tenant) {
            usage.pending += 1;
        } else {
            let turns = self
                .tenant_served
                .values()
                .map(|usage| usage.turns)
                .min()
                .unwrap_or(0);
            self.tenant_served
                .insert(tenant.clone(), TenantUsage { turns, pending: 1 });
        }
        self.entries.insert(work.id, Entry::new(work));
        Ok(())
    }

    pub fn complete(&mut self, request_id: u64) -> Result<()> {
        let removed = self
            .entries
            .remove(&request_id)
            .ok_or_else(|| anyhow::anyhow!("unknown request id {request_id}"))?;
        let tenant = &removed.work.run_identity.tenant;
        let usage = self.tenant_served.get_mut(tenant).expect("admitted tenant");
        usage.pending -= 1;
        if usage.pending == 0
            && let Some((mut name, _)) = self.tenant_served.remove_entry(tenant)
        {
            name.zeroize();
        }
        Ok(())
    }

    pub fn record_prefill_at(
        &mut self,
        request_id: u64,
        tokens: usize,
        now: Instant,
    ) -> Result<()> {
        let entry = self.entry_mut(request_id)?;
        ensure!(tokens > 0, "prefill progress must be positive");
        ensure!(
            tokens <= entry.remaining(),
            "prefill progress exceeds remaining prompt"
        );
        let elapsed = now.saturating_duration_since(entry.last_active);
        entry.prefilled += tokens;
        entry.last_active = now;
        if entry.remaining() > 0 && self.interleave_decode && self.decode_burst_limit > 1 {
            self.decode_window = now
                .checked_add(elapsed.min(self.config.max_wait))
                .map(|until| (request_id, until, self.decode_burst_limit - 1));
        }
        Ok(())
    }

    pub fn record_decode_progress(&mut self, request_id: u64, now: Instant) -> Result<()> {
        self.entry_mut(request_id)?.last_active = now;
        Ok(())
    }

    pub fn active_slots(&self) -> usize {
        self.entries.values().filter(|entry| entry.active).count()
    }

    pub fn virtual_slots(&self) -> usize {
        self.entries.len()
    }

    pub fn prefill_in_flight_tokens(&self) -> usize {
        self.entries
            .values()
            .map(Entry::remaining)
            .fold(0, usize::saturating_add)
    }

    pub fn observe_prefill(&mut self, tokens: usize, elapsed: Duration) {
        if tokens < ALIGN_TOKENS || elapsed.is_zero() {
            return;
        }
        let measured = elapsed.as_secs_f64() * 1_000.0 / tokens as f64;
        let previous = self.config.prefill_ms_per_token;
        self.config.prefill_ms_per_token = if previous.is_finite() && previous > measured {
            previous * 0.75 + measured * 0.25
        } else {
            measured
        };
    }

    pub fn prefill_chunk_tokens(&self, remaining: usize, active_decode: usize) -> usize {
        if remaining == 0 {
            return 0;
        }
        if active_decode == 0 {
            return remaining.min(self.idle_prefill_rows);
        }
        let reserved = self
            .config
            .predicted_decode
            .saturating_add(self.config.predicted_tp_barrier)
            .saturating_add(self.config.safety);
        let available_ms = self
            .config
            .decode_sla
            .saturating_sub(reserved)
            .as_secs_f64()
            * 1_000.0;
        if available_ms <= 0.0 {
            return 1;
        }
        if self.interleave_decode {
            return remaining.min(MIXED_PREFILL_TOKENS);
        }
        let load_cap = match active_decode {
            1 if remaining < 2_048 => 256,
            1 | 2 => 512,
            3..=8 => 256,
            _ => 128,
        };
        let sla_cap = if self.config.prefill_ms_per_token.is_finite()
            && self.config.prefill_ms_per_token > 0.0
        {
            (available_ms / self.config.prefill_ms_per_token).floor() as usize
        } else {
            load_cap
        };
        let cap = load_cap.min(sla_cap.max(ALIGN_TOKENS));
        if remaining <= cap {
            remaining
        } else {
            align_chunk(cap)
        }
    }

    pub fn next_action(&mut self, now: Instant, active_decode: usize) -> ScheduleAction {
        let request_ids = self.decode_request_ids();
        let reserved = self
            .config
            .predicted_decode
            .saturating_add(self.config.predicted_tp_barrier)
            .saturating_add(self.config.safety);
        if (self.config.decode_sla.saturating_sub(reserved).is_zero()
            || (self.interleave_decode && self.last_action_was_prefill))
            && !request_ids.is_empty()
        {
            self.last_action_was_prefill = false;
            return ScheduleAction::Decode { request_ids };
        }

        let active_count = self.active_slots();
        let eligible: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                entry.remaining() > 0
                    && (entry.active || active_count < self.config.max_active_slots)
            })
            .map(|(id, _)| *id)
            .collect();

        if let Some(id) = self.select_candidate(&eligible, now) {
            if let Some((owner, until, left)) = &mut self.decode_window
                && *owner == id
                && *left > 0
                && now < *until
                && active_decode > 0
                && !request_ids.is_empty()
            {
                *left -= 1;
                return ScheduleAction::Decode { request_ids };
            }
            self.decode_window = None;
            self.last_prefill_priority = Some(self.entries[&id].work.priority);
            self.last_action_was_prefill = true;
            let tenant = &self.entries[&id].work.run_identity.tenant;
            let usage = self.tenant_served.get_mut(tenant).expect("admitted tenant");
            usage.turns = usage.turns.saturating_add(1);
            return self.prefill_action(id, &eligible, now, active_decode);
        }

        if active_count >= self.config.max_active_slots
            && self
                .entries
                .values()
                .any(|entry| !entry.active && entry.remaining() > 0)
            && let Some(victim) = self.oldest_active_id()
        {
            return self.swap_out(victim, SwapReason::ActiveWindow);
        }

        if request_ids.is_empty() {
            self.last_action_was_prefill = false;
            ScheduleAction::Idle
        } else {
            self.last_action_was_prefill = false;
            ScheduleAction::Decode { request_ids }
        }
    }

    pub(crate) fn pack_prefill(
        &mut self,
        first: u64,
        max_tokens: usize,
        now: Instant,
        compatible: impl Fn(u64) -> bool,
    ) -> Vec<u64> {
        let lead = &self.entries[&first].work;
        let mut remaining = max_tokens.saturating_sub(lead.prompt_len);
        let mut candidates: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(&id, entry)| {
                let work = &entry.work;
                (!entry.active
                    && entry.prefilled == 0
                    && work.prompt_len <= remaining
                    && work.priority == lead.priority
                    && work.cache_tier == lead.cache_tier
                    && work.run_identity.no_store == lead.run_identity.no_store
                    && compatible(id))
                .then_some(id)
            })
            .collect();
        let available = self
            .config
            .max_active_slots
            .saturating_sub(self.active_slots());
        let mut packed = Vec::new();
        while packed.len() < available {
            let Some(id) = self.best_fair_srpt(&candidates) else {
                break;
            };
            let entry = self.entries.get_mut(&id).expect("candidate exists");
            entry.active = true;
            entry.work.residency = Residency::HotHbm;
            entry.last_active = now;
            let usage = self
                .tenant_served
                .get_mut(&entry.work.run_identity.tenant)
                .expect("admitted tenant");
            usage.turns = usage.turns.saturating_add(1);
            packed.push(id);
            remaining -= entry.work.prompt_len;
            candidates
                .retain(|&other| other != id && self.entries[&other].work.prompt_len <= remaining);
        }
        packed
    }

    fn select_candidate(&self, eligible: &[u64], now: Instant) -> Option<u64> {
        let aged = |id: &u64| {
            now.saturating_duration_since(self.entries[id].work.enqueued_at) >= self.config.max_wait
        };
        let aged_background: Vec<u64> = eligible
            .iter()
            .copied()
            .filter(|id| self.entries[id].work.priority == RequestPriority::Background && aged(id))
            .collect();
        let interactive: Vec<u64> = eligible
            .iter()
            .copied()
            .filter(|id| self.entries[id].work.priority == RequestPriority::Interactive)
            .collect();
        let background = self.best_fair_srpt(&aged_background);
        let interactive = self.best_fair_srpt(&interactive);
        match (background, interactive) {
            (Some(background), Some(interactive)) => match self.last_prefill_priority {
                Some(RequestPriority::Background) => Some(interactive),
                Some(RequestPriority::Interactive) => Some(background),
                None => Some(background),
            },
            (Some(background), None) => Some(background),
            (None, Some(interactive)) => Some(interactive),
            (None, None) => self.best_fair_srpt(eligible),
        }
    }

    fn best_fair_srpt(&self, candidates: &[u64]) -> Option<u64> {
        candidates.iter().copied().min_by_key(|id| {
            let entry = &self.entries[id];
            let tenant_turns = self.tenant_served[&entry.work.run_identity.tenant].turns;
            (
                tenant_turns,
                entry.suffix_remaining(),
                entry.work.enqueued_at,
                *id,
            )
        })
    }

    fn prefill_action(
        &mut self,
        request_id: u64,
        eligible: &[u64],
        now: Instant,
        active_decode: usize,
    ) -> ScheduleAction {
        let selected = &self.entries[&request_id].work;
        let mut coalesced_with = Vec::new();
        if selected.is_coalesce_eligible() {
            for id in eligible {
                if *id == request_id || coalesced_with.len() == 7 {
                    continue;
                }
                let candidate = &self.entries[id].work;
                if candidate.is_coalesce_eligible()
                    && candidate.priority == selected.priority
                    && candidate.prefix_key == selected.prefix_key
                    && candidate.compatibility_key == selected.compatibility_key
                    && candidate.cache_tier == selected.cache_tier
                    && candidate.run_identity.tenant == selected.run_identity.tenant
                    && candidate.run_identity.run_id == selected.run_identity.run_id
                    && candidate.run_identity.conversation_id
                        == selected.run_identity.conversation_id
                {
                    coalesced_with.push(*id);
                }
            }
        }
        let remaining = self.entries[&request_id].remaining();
        let chunk_tokens = self.prefill_chunk_tokens(remaining, active_decode);
        let entry = self
            .entries
            .get_mut(&request_id)
            .expect("selected entry exists");
        entry.last_active = now;
        let swap_in = if entry.active {
            None
        } else {
            let from = entry.work.residency;
            entry.active = true;
            entry.work.residency = Residency::HotHbm;
            (from != Residency::HotHbm).then_some(SwapDirective {
                request_id,
                direction: SwapDirection::SwapIn,
                from,
                to: Residency::HotHbm,
                reason: SwapReason::ActiveWindow,
            })
        };
        ScheduleAction::Prefill {
            request_id,
            chunk_tokens,
            coalesced_with,
            swap_in,
        }
    }

    fn decode_request_ids(&self) -> Vec<u64> {
        self.entries
            .iter()
            .filter(|(_, entry)| entry.active && entry.remaining() == 0)
            .map(|(id, _)| *id)
            .collect()
    }

    fn oldest_active_id(&self) -> Option<u64> {
        self.entries
            .iter()
            .filter(|(_, entry)| entry.active)
            .min_by_key(|(id, entry)| (entry.last_active, **id))
            .map(|(id, _)| *id)
    }

    fn swap_out(&mut self, request_id: u64, reason: SwapReason) -> ScheduleAction {
        let entry = self
            .entries
            .get_mut(&request_id)
            .expect("active entry exists");
        let from = entry.work.residency;
        entry.active = false;
        entry.work.residency = Residency::WarmHostRam;
        ScheduleAction::SwapOut(SwapDirective {
            request_id,
            direction: SwapDirection::SwapOut,
            from,
            to: Residency::WarmHostRam,
            reason,
        })
    }

    fn entry_mut(&mut self, request_id: u64) -> Result<&mut Entry> {
        self.entries
            .get_mut(&request_id)
            .ok_or_else(|| anyhow::anyhow!("unknown request id {request_id}"))
    }
}

#[derive(Debug)]
pub struct PriorityLanes<T> {
    interactive: VecDeque<(Instant, T)>,
    background: VecDeque<(Instant, T)>,
    max_wait: Duration,
}

impl<T> PriorityLanes<T> {
    pub fn new(max_wait: Duration) -> Self {
        Self {
            interactive: VecDeque::new(),
            background: VecDeque::new(),
            max_wait,
        }
    }

    pub fn push(&mut self, priority: RequestPriority, enqueued_at: Instant, item: T) {
        match priority {
            RequestPriority::Interactive => self.interactive.push_back((enqueued_at, item)),
            RequestPriority::Background => self.background.push_back((enqueued_at, item)),
        }
    }

    pub fn pop_matching(&mut self, now: Instant, fits: impl Fn(&T) -> bool) -> Option<T> {
        let aged = |time: Instant| now.saturating_duration_since(time) >= self.max_wait;
        let (first, second) = if self.background.front().is_some_and(|(t, _)| aged(*t)) {
            (&mut self.background, &mut self.interactive)
        } else {
            (&mut self.interactive, &mut self.background)
        };
        if first
            .front()
            .is_some_and(|(time, item)| aged(*time) && !fits(item))
        {
            return None;
        }
        for lane in [first, second] {
            if let Some(index) = lane.iter().position(|(_, item)| fits(item)) {
                return lane.remove(index).map(|(_, item)| item);
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.interactive.len() + self.background.len()
    }

    pub fn is_empty(&self) -> bool {
        self.interactive.is_empty() && self.background.is_empty()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        self.interactive
            .iter()
            .chain(&self.background)
            .map(|(_, item)| item)
    }

    pub fn retain_mut(&mut self, mut keep: impl FnMut(&mut T) -> bool) {
        self.interactive.retain_mut(|(_, item)| keep(item));
        self.background.retain_mut(|(_, item)| keep(item));
    }
}

fn align_chunk(tokens: usize) -> usize {
    if tokens >= ALIGN_TOKENS {
        (tokens / ALIGN_TOKENS) * ALIGN_TOKENS
    } else {
        tokens
    }
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tokens.hash(&mut hasher);
    hasher.finish()
}
