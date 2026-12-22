use std::collections::{BTreeMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use zeroize::{Zeroize, Zeroizing};

use crate::cache::{CacheScope, LookupPolicy, VisionClaim, VisionDeviceBuffers, VisionLookup};
use crate::contracts::{
    AUTHENTICATED_TENANT_HEADER, BootTimingReport, CacheTier, FinishReason, ForwardBackend,
    GdpSlotHandle, ImageInput, KvPageHandle, KvPageWindow, PageId, ParallelMode,
    PhysicalCheckpoint, PrefillSequence, ProgressiveReadyState, RankSnapshot, ReasoningEffort,
    RequestSpec, RunIdentity, SamplingRequest, TokenEvent, TokenUsage, VisionEmbeddingOverride,
    VisionPatchBatch, VisionPlacement, VisionPrompt, push_sensitive,
};
use crate::grammar::{GrammarState, GrammarVocab, MaskBuilder, MaskCache};
use crate::model_config::{HIDDEN, MAX_POS, MAX_SLOTS, PAGE_TOKENS, PrecisionProfile, TensorGroup};
use crate::mtp_controller::{MtpController, MtpPlanMode, MtpRound, PromptLookupIndex};
use crate::scheduler::{
    IDLE_PREFILL_TOKENS, PriorityLanes, ScheduleAction, Scheduler, SchedulerConfig, WorkItem,
};
use crate::tokenizer::Tokenizer;

#[derive(Debug, thiserror::Error)]
#[error("request queue capacity exceeded")]
pub(crate) struct QueueFull;

pub const EVENT_CHANNEL_CAPACITY: usize = 64;
pub const MAX_ENGINE_PAGES: usize = MAX_POS / PAGE_TOKENS as usize;
const PREFIX_INTERVAL: usize = 16 * PAGE_TOKENS as usize;
pub const DEFAULT_EOS_TOKEN_IDS: &[u32] = &[2];
#[derive(Debug)]
struct PrefillCancelled {
    cached_tokens: u64,
    cache_hit_ratio: f32,
}

impl std::fmt::Display for PrefillCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("request cancelled during prefill")
    }
}

impl std::error::Error for PrefillCancelled {}

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SCHED_ID: AtomicU64 = AtomicU64::new(1);

pub type Backend = dyn ForwardBackend;
pub type EngineCallback = Box<dyn FnMut(EngineEvent) + Send>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOperation {
    Generate,
    Prewarm,
}

pub fn lookup_policy(request: &RequestSpec, operation: CacheOperation) -> LookupPolicy {
    LookupPolicy {
        allow_prefix_pin: request.allow_prefix_pin,
        read_only: request.cache_read_only || operation == CacheOperation::Prewarm,
        final_turn: request.is_final_turn,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    pub mode: ParallelMode,
    pub precision: PrecisionProfile,
    pub vision: VisionPlacement,
    pub mtp_max_depth: u8,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            mode: ParallelMode::Tp2,
            precision: PrecisionProfile::Baseline,
            vision: VisionPlacement::Resident,
            mtp_max_depth: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineEvent {
    TpBarrier,
    Doorbell { slot: u32, sequence: u64 },
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheStats {
    pub active_slots: u32,
    pub virtual_slots: u32,
    pub hot_slots: u32,
    pub warm_slots: u32,
    pub cold_slots: u32,
    pub lookups: u64,
    pub hits: u64,
    pub stores: u64,
    pub deletions: u64,
    pub physical_bytes: u64,
    pub logical_bytes: u64,
    pub hidden_state_bytes: u64,
    pub checkpoint_bytes: u64,
    pub rollback_bytes: u64,
    pub vision_bytes: u64,
    pub pager_host_bytes: u64,
    pub ssd_bytes: u64,
    pub reserve_bytes: u64,
}

#[derive(Debug, Default, Clone)]
pub struct PrefixLookup {
    pub matched_tokens: usize,
    pub pages: Vec<KvPageHandle>,
    pub slot: GdpSlotHandle,
}

#[derive(Clone, Debug)]
pub struct PhysicalPrefixLookup {
    pub lookup: PrefixLookup,
    pub logits_pending: bool,
    pub checkpoint: Option<PhysicalCheckpoint>,
    pub restore_error: Option<String>,
}

#[derive(Clone, Copy)]
pub struct UnsupportedCheckpoint<'a> {
    pub identity: &'a RunIdentity,
    pub tier: CacheTier,
    pub tokens: &'a [u32],
    pub images: &'a [ImageInput],
    pub pages: &'a [KvPageHandle],
    pub pin: bool,
    pub logits_pending: bool,
    pub error: &'a str,
}

#[derive(Debug)]
pub struct PhysicalStore<'a> {
    pub identity: &'a RunIdentity,
    pub tier: CacheTier,
    pub tokens: &'a [u32],
    pub images: &'a [ImageInput],
    pub pages: &'a [KvPageHandle],
    pub pin: bool,
    pub checkpoint: PhysicalCheckpoint,
}

pub trait CachePort: Send {
    fn deletion_ticket(&mut self, identity: &RunIdentity) -> Result<u64>;
    fn lookup(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
    ) -> Result<PrefixLookup>;
    fn lookup_with_logits(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
    ) -> Result<(PrefixLookup, bool)> {
        let lookup = self.lookup(identity, tier, tokens)?;
        let logits_pending = lookup.matched_tokens > 0;
        Ok((lookup, logits_pending))
    }
    fn store(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        pages: &[KvPageHandle],
        pin: bool,
    ) -> Result<()>;
    fn store_with_logits(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        pages: &[KvPageHandle],
        pin: bool,
        _logits_pending: bool,
    ) -> Result<()> {
        self.store(identity, tier, tokens, pages, pin)
    }
    fn lookup_physical(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        images: &[ImageInput],
        policy: LookupPolicy,
    ) -> Result<PhysicalPrefixLookup> {
        ensure!(
            images.is_empty(),
            "cache port must include image identity in physical lookups"
        );
        let _ = policy;
        let (lookup, logits_pending) = self.lookup_with_logits(identity, tier, tokens)?;
        Ok(PhysicalPrefixLookup {
            lookup,
            logits_pending,
            checkpoint: None,
            restore_error: None,
        })
    }
    fn store_physical(&mut self, store: PhysicalStore<'_>) -> Result<bool> {
        let PhysicalStore {
            identity,
            tier,
            tokens,
            images,
            pages,
            pin,
            checkpoint,
        } = store;
        ensure!(
            images.is_empty(),
            "cache port must include image identity in physical stores"
        );
        self.store_with_logits(
            identity,
            tier,
            tokens,
            pages,
            pin,
            checkpoint.logits_pending,
        )?;
        Ok(true)
    }
    fn store_unsupported(&mut self, _checkpoint: UnsupportedCheckpoint<'_>) -> Result<()> {
        Ok(())
    }
    fn commit_lookup(
        &mut self,
        _identity: &RunIdentity,
        _tier: CacheTier,
        _tokens: &[u32],
        _matched_tokens: usize,
        _verified: bool,
    ) -> Result<()> {
        Ok(())
    }
    fn release_lookup(&mut self, _identity: &RunIdentity, _tier: CacheTier) -> Result<()> {
        Ok(())
    }
    fn requires_physical_checkpoint(&self) -> bool {
        false
    }
    fn accepts_checkpoint(&self, request: &RequestSpec, _tokens: usize) -> bool {
        request.cache_tier != CacheTier::TrueZdr && !request.run_identity.no_store
    }
    fn admit_turn_checkpoint(&self, request: &RequestSpec, _busy: bool) -> bool {
        self.accepts_checkpoint(request, request.token_ids.len())
    }
    fn supports_shared_prefix_cache(&self) -> bool {
        false
    }
    fn run_sequence(&mut self, identity: &RunIdentity) -> Result<u64> {
        Ok(identity.expected_run_sequence.unwrap_or(1))
    }
    fn delete_run_if_matches(
        &mut self,
        tenant: &str,
        run_id: &str,
        expected_sequence: u64,
        expected_ticket: u64,
    ) -> Result<u64> {
        let identity = RunIdentity {
            tenant: tenant.into(),
            run_id: Some(run_id.into()),
            conversation_id: None,
            deletion_generation_ticket: expected_ticket,
            expected_run_sequence: Some(expected_sequence),
            no_store: false,
        };
        ensure!(
            self.deletion_ticket(&identity)? == expected_ticket,
            "stale run identity deletion fence"
        );
        self.delete_run(tenant, run_id)
    }
    fn delete_run_scoped_if_matches(
        &mut self,
        tenant: &str,
        run_id: &str,
        conversation_id_filter: Option<&str>,
        expected_sequence: u64,
        expected_ticket: u64,
    ) -> Result<u64> {
        if let Some(conversation_id) = conversation_id_filter {
            let identity = RunIdentity {
                tenant: tenant.into(),
                run_id: Some(run_id.into()),
                conversation_id: Some(conversation_id.into()),
                deletion_generation_ticket: expected_ticket,
                expected_run_sequence: Some(expected_sequence),
                no_store: false,
            };
            ensure!(
                self.deletion_ticket(&identity)? == expected_ticket,
                "stale run identity deletion fence"
            );
        }
        self.delete_run_if_matches(tenant, run_id, expected_sequence, expected_ticket)
    }
    fn disconnect_run(&mut self, _identity: &RunIdentity) -> Result<usize> {
        Ok(0)
    }
    fn wait_for_scrubs(&mut self) -> Result<()> {
        Ok(())
    }
    fn purge_expired(&mut self) -> Result<usize> {
        Ok(0)
    }
    fn lookup_vision(
        &mut self,
        _identity: &RunIdentity,
        _tier: CacheTier,
        _image: &ImageInput,
        _policy: LookupPolicy,
    ) -> Result<Option<VisionLookup>> {
        Ok(None)
    }
    fn store_vision(
        &mut self,
        _identity: &RunIdentity,
        _tier: CacheTier,
        _image: &ImageInput,
        _payload: &[u8],
        _buffers: VisionDeviceBuffers,
    ) -> Result<Option<VisionClaim>> {
        bail!("cache port does not support vision embedding stores")
    }
    fn delete_run(&mut self, tenant: &str, run_id: &str) -> Result<u64>;
    fn complete_turn(&mut self, _identity: &RunIdentity, _tier: CacheTier) -> Result<()> {
        Ok(())
    }
    fn stats(&self) -> CacheStats;
}

pub trait LoaderPort: Send {
    fn load_group(
        &mut self,
        group: TensorGroup,
        vision: VisionPlacement,
    ) -> Result<BootTimingReport>;
}

type LoaderHandle = Arc<Mutex<Box<dyn LoaderPort>>>;

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GenerationReport {
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cache_hit_ratio: f32,
    pub finish_reason: FinishReason,
    pub reasoning_effort: ReasoningEffort,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewarmReport {
    pub matched_tokens: usize,
    pub prefilled_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthSnapshot {
    pub ready_state: ProgressiveReadyState,
    pub mode: ParallelMode,
    pub precision: PrecisionProfile,
    pub boot: BootTimingReport,
    pub vision: VisionPlacement,
    pub cache: CacheStats,
    pub tokens_per_second: f64,
    pub tokens_per_watt: Option<f64>,
    #[serde(default)]
    pub generated_tokens: u64,
    #[serde(default)]
    pub prefilled_tokens: u64,
    #[serde(default)]
    pub prefill_batches: u64,
    #[serde(default)]
    pub prefill_sequences: u64,
    #[serde(default)]
    pub kv_used_pages: u32,
    #[serde(default)]
    pub kv_total_pages: u32,
    #[serde(default)]
    pub decode_sms: u32,
    #[serde(default)]
    pub prefill_sms: u32,
    #[serde(default)]
    pub decode_step_ms: f32,
    #[serde(default)]
    pub prefill_step_ms: f32,
    #[serde(default)]
    pub prefill_tok_per_s: f32,
    #[serde(default)]
    pub prefill_tokens_in_flight: u32,
    #[serde(default)]
    pub queue_wait_ms: f32,
    #[serde(default)]
    pub queue_depth: u32,
    #[serde(default)]
    pub wasted_prefill_tokens: u64,
    #[serde(default)]
    pub parallel_balance_ratio: f32,
    #[serde(default)]
    pub mtp_accept_hist: [u32; 6],
    #[serde(default)]
    pub mtp_depth_hist: [u32; 6],
    #[serde(default)]
    pub mtp_tail_resumes: u64,
    #[serde(default)]
    pub resident_prefix_hits: u64,
    #[serde(default)]
    pub resident_prefix_tokens: u64,
    #[serde(default)]
    pub mtp_pos_drafted: [u32; 5],
    #[serde(default)]
    pub mtp_pos_accepted: [u32; 5],
}

#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

#[derive(Debug, Clone)]
struct ResidentPrefix {
    tenant: Zeroizing<String>,
    slot: GdpSlotHandle,
    pages: Vec<KvPageHandle>,
    position: u64,
    logits_pending: bool,
    ranks: [Weak<RankSnapshot>; 2],
}

impl ResidentPrefix {
    fn capture(
        request: &RequestSpec,
        prepared: &Prepared,
        checkpoint: &PhysicalCheckpoint,
    ) -> Option<Self> {
        if prepared.position as u64 != checkpoint.position
            || prepared.logits_pending != checkpoint.logits_pending
            || prepared.slot.rank != 0
            || prepared.slot.generation == 0
            || prepared.position > request.token_ids.len()
            || checkpoint.format != 1
            || checkpoint.ranks.iter().any(|rank| rank.is_empty())
            || Arc::ptr_eq(&checkpoint.ranks[0], &checkpoint.ranks[1])
        {
            return None;
        }
        let count = prepared.position.div_ceil(PAGE_TOKENS as usize);
        let windows = prepared.windows(count).ok()?;
        let left = windows[0].ids_for(prepared.slot).ok()?;
        let right = windows[1].ids_for(slot_for_rank(prepared.slot, 1)).ok()?;
        if left != right
            || left.first() != Some(&(u64::from(prepared.slot.slot) + 1))
            || left.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return None;
        }
        Some(Self {
            tenant: Zeroizing::new(request.run_identity.tenant.clone()),
            slot: prepared.slot,
            pages: windows[0].to_vec(),
            position: checkpoint.position,
            logits_pending: checkpoint.logits_pending,
            ranks: checkpoint.ranks.each_ref().map(Arc::downgrade),
        })
    }

    fn matches(&self, tenant: &str, checkpoint: &PhysicalCheckpoint) -> bool {
        self.tenant.as_str() == tenant
            && self.position == checkpoint.position
            && self.logits_pending == checkpoint.logits_pending
            && self
                .ranks
                .iter()
                .zip(&checkpoint.ranks)
                .all(|(original, rank)| std::ptr::eq(original.as_ptr(), Arc::as_ptr(rank)))
    }

    fn live(&self) -> bool {
        self.ranks.iter().all(|rank| rank.strong_count() > 0)
    }
}

#[derive(Debug, Default, Clone)]
struct SlotState {
    owner: Option<CacheScope>,
    resident: Vec<ResidentPrefix>,
    scrub_on_finish: bool,
    generation: u64,
    backend_generation: u64,
    active: bool,
    used: bool,
    poisoned: bool,
    logits_pending: bool,
    last_used: u64,
    reserved_pages: usize,
}

#[derive(Default)]
struct ServiceRate {
    started: Option<Instant>,
    tokens: u64,
}

impl ServiceRate {
    fn observe(&mut self, start: Instant, end: Instant, tokens: u64, idle: bool) -> Option<f64> {
        let elapsed = end.saturating_duration_since(*self.started.get_or_insert(start));
        self.tokens = self.tokens.saturating_add(tokens);
        if !idle && elapsed < Duration::from_millis(100) {
            return None;
        }
        self.started = None;
        let tokens = std::mem::take(&mut self.tokens);
        (!elapsed.is_zero()).then(|| tokens as f64 / elapsed.as_secs_f64())
    }
}

#[derive(Default)]
struct EngineTelemetry {
    generated_tokens: u64,
    prefilled_tokens: u64,
    prefill_batches: u64,
    prefill_sequences: u64,
    prefill_tok_per_s: f32,
    decode_step_ms: f32,
    prefill_step_ms: f32,
    decode_sms: u32,
    prefill_sms: u32,
    prefill_tokens_in_flight: u32,
    queue_wait_ms: f32,
    queue_depth: u32,
    wasted_prefill_tokens: u64,
    kv_used_pages: u32,
    kv_total_pages: u32,
    parallel_balance_ratio: f32,
    mtp_accept_hist: [u32; 6],
    mtp_depth_hist: [u32; 6],
    mtp_tail_resumes: u64,
    resident_prefix_hits: u64,
    resident_prefix_tokens: u64,
    mtp_pos_drafted: [u32; 5],
    mtp_pos_accepted: [u32; 5],
}

pub struct Engine {
    config: EngineConfig,
    backend: Box<Backend>,
    cache: Box<dyn CachePort>,
    loader: LoaderHandle,
    callback: EngineCallback,
    ready: ProgressiveReadyState,
    boot: BootTimingReport,
    slots: Vec<SlotState>,
    max_virtual_slots: usize,
    next_aux_page: u64,
    clock: u64,
    mtp: MtpController,
    batch_plain_threshold: usize,
    packed_budget: PackedBudget,
    idle_prefill_rows: usize,
    tail_mtp_limit: usize,
    prompt_lookup_enabled: bool,
    verify_cache_restore: bool,
    resident_prefix: bool,
    prompt_lookups: BTreeMap<u64, PromptLookupIndex>,
    tokenizer: Option<Arc<Tokenizer>>,
    grammar_vocab: Option<Arc<GrammarVocab>>,
    mask_cache: Arc<MaskCache>,
    eos_token_ids: HashSet<u32>,
    paid_spec_slots: HashSet<u64>,
    tokens_per_second: f64,
    power_watts: Option<f64>,
    telemetry: EngineTelemetry,
}

fn shared_text(request: &RequestSpec) -> bool {
    request.cache_tier == CacheTier::Standard
        && !request.run_identity.no_store
        && request.run_identity.run_id.is_none()
        && request.run_identity.conversation_id.is_none()
        && request.images.is_empty()
}

fn queued_boundary<'a>(
    lead: &RequestSpec,
    waiting: impl IntoIterator<Item = &'a RequestSpec>,
    matched: usize,
) -> Option<usize> {
    if !shared_text(lead) || lead.cache_read_only {
        return None;
    }
    let page = PAGE_TOKENS as usize;
    let mut lengths: Vec<_> = waiting
        .into_iter()
        .filter(|other| shared_text(other) && other.run_identity.tenant == lead.run_identity.tenant)
        .filter_map(|other| {
            let len = lead.token_ids.len().min(other.token_ids.len());
            let block = lead.token_ids[..len]
                .chunks(page)
                .zip(other.token_ids[..len].chunks(page))
                .position(|(a, b)| a != b)
                .or_else(|| (len < lead.token_ids.len()).then(|| len.saturating_sub(1) / page))?;
            let boundary = block * page;
            (boundary >= PREFIX_INTERVAL / 2 && boundary > matched).then_some(boundary)
        })
        .collect();
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    lengths
        .into_iter()
        .enumerate()
        .max_by_key(|(i, prefix)| (i + 1) * prefix)
        .map(|(_, prefix)| prefix)
}

fn idle_prefill_rows(mode: ParallelMode, value: Option<&str>) -> usize {
    match (mode, value) {
        (ParallelMode::Tp2, Some("3072")) => 3072,
        _ => IDLE_PREFILL_TOKENS,
    }
}

fn tail_mtp_limit(value: Option<&str>, threshold: usize) -> usize {
    value
        .unwrap_or("6")
        .parse()
        .ok()
        .filter(|limit| *limit < threshold)
        .unwrap_or(0)
}

fn resident_prefix_enabled(value: Option<&str>) -> bool {
    matches!(value, None | Some("1"))
}

impl Engine {
    pub fn new(
        config: EngineConfig,
        backend: Box<Backend>,
        cache: Box<dyn CachePort>,
        loader: Box<dyn LoaderPort>,
        callback: EngineCallback,
    ) -> Result<Self> {
        ensure!(config.mtp_max_depth <= 5, "MTP depth exceeds five");
        let decode_sms = backend.device_info().sm_count;
        let mut mtp = MtpController::new(config.mtp_max_depth);
        mtp.set_fixed_depth(MtpController::fixed_depth_from_env());
        let batch_plain_threshold =
            if std::env::var_os("FLASH422B_MTP_FIXED_DEPTH").is_some() && mtp.fixed_depth() {
                usize::MAX
            } else {
                12
            };
        Ok(Self {
            mtp,
            batch_plain_threshold,
            idle_prefill_rows: idle_prefill_rows(
                config.mode,
                std::env::var("FLASH422B_PREFILL_ROWS").ok().as_deref(),
            ),
            packed_budget: PackedBudget::new(
                std::env::var("FLASH422B_MIXED_PACK_ROWS").ok().as_deref(),
            ),
            tail_mtp_limit: tail_mtp_limit(
                std::env::var("FLASH422B_TAIL_MTP").ok().as_deref(),
                batch_plain_threshold,
            ),
            prompt_lookup_enabled: PromptLookupIndex::enabled_from_env(),
            resident_prefix: resident_prefix_enabled(
                std::env::var("FLASH422B_RESIDENT_PREFIX").ok().as_deref(),
            ),
            verify_cache_restore: matches!(
                std::env::var("FLASH422B_VERIFY_CACHE_RESTORE")
                    .ok()
                    .as_deref(),
                Some("1" | "true" | "TRUE" | "yes" | "on")
            ),
            prompt_lookups: BTreeMap::new(),
            config,
            backend,
            cache,
            loader: Arc::new(Mutex::new(loader)),
            callback,
            ready: ProgressiveReadyState::LoadingCore,
            boot: BootTimingReport::default(),
            slots: vec![SlotState::default(); MAX_SLOTS as usize],
            max_virtual_slots: crate::contracts::DEFAULT_MAX_VIRTUAL_SLOTS as usize,
            next_aux_page: MAX_SLOTS + 1,
            clock: 0,
            tokenizer: None,
            grammar_vocab: None,
            mask_cache: Arc::new(MaskCache::default()),
            eos_token_ids: DEFAULT_EOS_TOKEN_IDS.iter().copied().collect(),
            paid_spec_slots: HashSet::new(),
            tokens_per_second: 0.0,
            power_watts: None,
            telemetry: EngineTelemetry {
                decode_sms,
                kv_total_pages: MAX_ENGINE_PAGES as u32,
                parallel_balance_ratio: 1.0,
                ..EngineTelemetry::default()
            },
        })
    }

    fn should_batch_plain(&self, ready: usize, demand: usize, sampled: bool) -> bool {
        sampled && ready >= 2 && demand >= self.batch_plain_threshold
    }

    fn adapt_draft(
        &mut self,
        job: &mut ActiveJob,
        plain_batch: bool,
        can_mtp: bool,
        demand: usize,
    ) -> Result<()> {
        let Some(prepared) = job.prepared.as_mut() else {
            return Ok(());
        };
        if prepared.suspended_depth > 0 && demand <= self.tail_mtp_limit && can_mtp && !plain_batch
        {
            let JobKind::Generate(state) = &mut job.kind else {
                bail!("non-generation job cannot resume speculation");
            };
            let reprime = !prepared.draft_ready;
            ensure!(
                !reprime || (state.sampling.retire_draft && !prepared.logits_pending),
                "cannot restart an unverified draft state"
            );
            if !prepared.logits_pending {
                self.advance_ranks(prepared, prepared.position, state.last_token, reprime)?;
                prepared.position += 1;
                prepared.logits_pending = true;
            }
            state.sampling.retire_draft = false;
            prepared.draft_ready = true;
            job.request.mtp_depth = std::mem::take(&mut prepared.suspended_depth);
            let slot = u64::from(prepared.slot.slot);
            self.mtp.remove_slot(slot);
            self.paid_spec_slots.remove(&slot);
            self.telemetry.mtp_tail_resumes = self.telemetry.mtp_tail_resumes.saturating_add(1);
        } else if !prepared.draft_ready {
            job.request.mtp_depth = 0;
        } else if plain_batch && job.request.temperature > 0.0 && job.request.seed.is_none() {
            if self.tail_mtp_limit > 0
                && can_mtp
                && self.backend.supports_draft_restart()
                && job.request.mtp_depth > 0
                && self.allows_mtp_for_request(&job.request)
            {
                prepared.suspended_depth = job.request.mtp_depth;
            }
            job.request.mtp_depth = 0;
        }
        Ok(())
    }

    pub fn with_runtime_capacity(mut self, hot_slots: u32, max_pages: u32) -> Result<Self> {
        ensure!(
            (1..=MAX_SLOTS).contains(&u64::from(hot_slots)),
            "invalid resident slot budget"
        );
        ensure!(
            (1..=MAX_ENGINE_PAGES).contains(&(max_pages as usize)),
            "invalid KV page budget"
        );
        ensure!(
            !self.slots.iter().any(|slot| slot.used),
            "cannot resize an active engine"
        );
        ensure!(
            hot_slots as usize <= self.max_virtual_slots,
            "too few virtual slots"
        );
        self.slots.resize(hot_slots as usize, SlotState::default());
        self.telemetry.kv_total_pages = max_pages;
        Ok(self)
    }

    pub fn with_virtual_slots(mut self, slots: usize) -> Result<Self> {
        ensure!(
            (self.slots.len()..=Semaphore::MAX_PERMITS.min(u32::MAX as usize)).contains(&slots),
            "invalid virtual slot capacity"
        );
        self.max_virtual_slots = slots;
        Ok(self)
    }

    fn page_requirement(&self, request: &RequestSpec, operation: CacheOperation) -> Result<usize> {
        let prompt = request.token_ids.len();
        ensure!(prompt > 0, "prompt cannot be empty");
        let capacity = self.telemetry.kv_total_pages as usize * PAGE_TOKENS as usize;
        let (output, drafts) = match operation {
            CacheOperation::Generate => (
                request.max_new_tokens as usize,
                if self.allows_mtp_for_request(request) {
                    usize::from(request.mtp_depth.min(self.config.mtp_max_depth))
                } else {
                    0
                },
            ),
            CacheOperation::Prewarm => (0, 0),
        };
        let required = prompt
            .checked_add(output)
            .filter(|&total| total <= capacity)
            .ok_or_else(|| anyhow::anyhow!("request exceeds the {capacity}-token KV budget"))?;
        Ok((required + drafts)
            .min(capacity)
            .div_ceil(PAGE_TOKENS as usize))
    }

    pub const fn ready_state(&self) -> ProgressiveReadyState {
        self.ready
    }

    pub const fn boot_timings(&self) -> BootTimingReport {
        self.boot
    }

    pub fn set_power_watts(&mut self, power_watts: Option<f64>) {
        self.power_watts = power_watts;
    }

    pub fn set_tokenizer(&mut self, tokenizer: Arc<Tokenizer>) {
        self.mask_cache.clear();
        self.grammar_vocab = Some(Arc::new(GrammarVocab::from_pieces(
            tokenizer.text_pieces(),
            tokenizer.vocab_size(),
        )));
        for id in tokenizer.eos_token_ids() {
            self.eos_token_ids.insert(id);
        }
        self.tokenizer = Some(tokenizer);
    }

    fn allows_mtp_for_request(&self, request: &RequestSpec) -> bool {
        if request.json_schema.is_some() && !self.backend.supports_per_token_draft_masks() {
            return false;
        }
        let needs_configured = request.json_schema.is_some()
            || request.seed.is_some()
            || (request.temperature != 1.0 && request.temperature != 0.0)
            || request.top_p != 1.0
            || request.min_p != 0.005;
        !needs_configured || self.backend.supports_configured_mtp()
    }

    fn boot_selection(&self) -> Option<(TensorGroup, VisionPlacement, ProgressiveReadyState)> {
        let group = match self.ready {
            ProgressiveReadyState::LoadingCore => TensorGroup::Core,
            ProgressiveReadyState::TextReady => TensorGroup::Mtp,
            ProgressiveReadyState::TextAndMtpReady => TensorGroup::Vision,
            ProgressiveReadyState::FullyReady => return None,
        };
        Some((group, self.config.vision, self.ready))
    }

    fn complete_boot(
        &mut self,
        group: TensorGroup,
        previous: ProgressiveReadyState,
        report: BootTimingReport,
    ) -> Result<ProgressiveReadyState> {
        ensure!(
            self.ready == previous,
            "boot readiness changed while the group was loading"
        );
        let expected = match previous {
            ProgressiveReadyState::LoadingCore => TensorGroup::Core,
            ProgressiveReadyState::TextReady => TensorGroup::Mtp,
            ProgressiveReadyState::TextAndMtpReady => TensorGroup::Vision,
            ProgressiveReadyState::FullyReady => bail!("boot is already complete"),
        };
        ensure!(group == expected, "boot group order changed while loading");
        self.boot.manifest_ms += report.manifest_ms;
        self.boot.alloc_ms += report.alloc_ms;
        self.boot.core_read_ms += report.core_read_ms;
        self.boot.core_h2d_ms += report.core_h2d_ms;
        self.boot.total_ready_ms += report.total_ready_ms;
        self.boot.io += report.io;
        self.boot.bytes_read_disk += report.bytes_read_disk;
        self.boot.bytes_h2d += report.bytes_h2d;
        self.boot.cold_or_warm = report.cold_or_warm;
        self.boot.used_keeper |= report.used_keeper;
        self.boot.used_gds |= report.used_gds;
        self.ready = match group {
            TensorGroup::Core => {
                self.boot.text_ready_ms = Some(self.boot.total_ready_ms);
                ProgressiveReadyState::TextReady
            }
            TensorGroup::Mtp => {
                self.boot.mtp_ready_ms = Some(self.boot.total_ready_ms);
                ProgressiveReadyState::TextAndMtpReady
            }
            TensorGroup::Vision => {
                self.boot.vision_ready_ms = Some(self.boot.total_ready_ms);
                ProgressiveReadyState::FullyReady
            }
        };
        Ok(self.ready)
    }

    pub fn boot_next(&mut self) -> Result<ProgressiveReadyState> {
        let Some((group, vision, previous)) = self.boot_selection() else {
            return Ok(self.ready);
        };
        let report = {
            let mut loader = self
                .loader
                .lock()
                .map_err(|_| anyhow::anyhow!("loader lock poisoned"))?;
            loader.load_group(group, vision)?
        };
        self.complete_boot(group, previous, report)
    }

    pub fn boot_all(&mut self) -> Result<ProgressiveReadyState> {
        while self.ready != ProgressiveReadyState::FullyReady {
            self.boot_next()?;
        }
        Ok(self.ready)
    }

    pub fn deletion_ticket(&mut self, identity: &RunIdentity) -> Result<u64> {
        self.cache.deletion_ticket(identity)
    }

    pub fn delete_run(&mut self, tenant: &str, run_id: &str) -> Result<u64> {
        self.delete_run_inner(tenant, run_id, None, None, |_| {})
    }

    pub fn run_sequence(&mut self, identity: &RunIdentity) -> Result<u64> {
        self.cache.run_sequence(identity)
    }

    pub fn delete_run_if_matches(
        &mut self,
        tenant: &str,
        run_id: &str,
        expected_sequence: u64,
        expected_ticket: u64,
    ) -> Result<u64> {
        self.delete_run_scoped_if_matches(tenant, run_id, None, expected_sequence, expected_ticket)
    }

    pub fn delete_run_scoped_if_matches(
        &mut self,
        tenant: &str,
        run_id: &str,
        conversation_id_filter: Option<&str>,
        expected_sequence: u64,
        expected_ticket: u64,
    ) -> Result<u64> {
        self.delete_run_inner(
            tenant,
            run_id,
            conversation_id_filter,
            Some((expected_sequence, expected_ticket)),
            |_| {},
        )
    }

    fn delete_run_inner(
        &mut self,
        tenant: &str,
        run_id: &str,
        conversation_id: Option<&str>,
        expected: Option<(u64, u64)>,
        cancel_jobs: impl FnOnce(&mut Self),
    ) -> Result<u64> {
        ensure!(
            !tenant.is_empty() && !run_id.is_empty(),
            "invalid run identity"
        );
        let generation = match expected {
            Some((sequence, ticket)) => self.cache.delete_run_scoped_if_matches(
                tenant,
                run_id,
                conversation_id,
                sequence,
                ticket,
            )?,
            None => self.cache.delete_run(tenant, run_id)?,
        };
        cancel_jobs(self);
        self.mask_cache
            .purge_partition(run_partition(tenant, Some(run_id)));
        let scope = CacheScope::canonical_with_conversation(
            Some(tenant),
            Some(run_id),
            conversation_id,
            expected.map_or(0, |(_, ticket)| ticket),
        );
        self.retire_slots(|owner| {
            owner.same_tenant_run(&scope)
                && (conversation_id.is_none() || owner.conversation_id == scope.conversation_id)
                && (expected.is_none() || owner.deletion_generation == scope.deletion_generation)
        })?;
        Ok(generation)
    }

    pub fn disconnect_run(&mut self, identity: &RunIdentity) -> Result<usize> {
        self.mask_cache
            .purge_partition(run_partition(&identity.tenant, identity.run_id.as_deref()));
        self.cache.disconnect_run(identity)
    }

    pub fn purge_expired(&mut self) -> Result<usize> {
        self.cache.purge_expired()
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    pub fn health(&self) -> HealthSnapshot {
        let tokens_per_watt = self
            .power_watts
            .filter(|power| *power > 0.0)
            .map(|power| self.tokens_per_second / power);
        HealthSnapshot {
            ready_state: self.ready,
            mode: self.config.mode,
            precision: self.config.precision,
            boot: self.boot,
            vision: self.config.vision,
            cache: self.cache.stats(),
            tokens_per_second: self.tokens_per_second,
            tokens_per_watt,
            generated_tokens: self.telemetry.generated_tokens,
            prefilled_tokens: self.telemetry.prefilled_tokens,
            prefill_batches: self.telemetry.prefill_batches,
            prefill_sequences: self.telemetry.prefill_sequences,
            kv_used_pages: self.telemetry.kv_used_pages,
            kv_total_pages: self.telemetry.kv_total_pages,
            decode_sms: self.telemetry.decode_sms,
            prefill_sms: self.telemetry.prefill_sms,
            decode_step_ms: self.telemetry.decode_step_ms,
            prefill_step_ms: self.telemetry.prefill_step_ms,
            prefill_tok_per_s: self.telemetry.prefill_tok_per_s,
            prefill_tokens_in_flight: self.telemetry.prefill_tokens_in_flight,
            queue_wait_ms: self.telemetry.queue_wait_ms,
            queue_depth: self.telemetry.queue_depth,
            wasted_prefill_tokens: self.telemetry.wasted_prefill_tokens,
            parallel_balance_ratio: self.telemetry.parallel_balance_ratio,
            mtp_accept_hist: self.telemetry.mtp_accept_hist,
            mtp_depth_hist: self.telemetry.mtp_depth_hist,
            mtp_tail_resumes: self.telemetry.mtp_tail_resumes,
            resident_prefix_hits: self.telemetry.resident_prefix_hits,
            resident_prefix_tokens: self.telemetry.resident_prefix_tokens,
            mtp_pos_drafted: self.telemetry.mtp_pos_drafted,
            mtp_pos_accepted: self.telemetry.mtp_pos_accepted,
        }
    }

    pub fn prewarm(&mut self, request: RequestSpec) -> Result<PrewarmReport> {
        self.prewarm_with_cancel(request, CancellationToken::new())
    }

    pub fn prewarm_with_cancel(
        &mut self,
        request: RequestSpec,
        cancellation: CancellationToken,
    ) -> Result<PrewarmReport> {
        let request = Zeroizing::new(request);
        request.validate()?;
        let identity = &request.run_identity;
        let tier = request.cache_tier;
        let vision_active = !request.images.is_empty();
        let mut active_slot = None;
        let mut vision = ActiveVision::default();
        let result = (|| {
            self.ensure_request_ready(&request)?;
            let prepared = self.prepare(
                &request,
                &mut active_slot,
                &mut vision,
                CacheOperation::Prewarm,
                &cancellation,
            )?;
            Ok(PrewarmReport {
                matched_tokens: prepared.matched_tokens,
                prefilled_tokens: request.token_ids.len() - prepared.matched_tokens,
            })
        })();
        let result = self.finish_turn(identity, tier, active_slot, vision_active, result);
        with_vision_release(result, &mut vision)
    }

    pub fn submit(
        &mut self,
        request: RequestSpec,
        cancellation: CancellationToken,
        emit: &mut dyn FnMut(TokenEvent),
    ) -> Result<GenerationReport> {
        let request = Zeroizing::new(request);
        request.validate()?;
        let identity = &request.run_identity;
        let tier = request.cache_tier;
        let vision_active = !request.images.is_empty();
        let mut active_slot = None;
        let mut vision = ActiveVision::default();
        let mut done_event = None;
        let result = self.submit_inner(
            &request,
            &cancellation,
            &mut active_slot,
            &mut vision,
            &mut |event| {
                if matches!(&event, TokenEvent::Done { .. }) {
                    done_event = Some(event);
                } else {
                    emit(event);
                }
            },
        );
        if cancellation.is_cancelled() {
            self.scrub_cancelled_slot(active_slot);
        }
        let result = self.finish_turn(identity, tier, active_slot, vision_active, result);
        if result.is_ok()
            && let Some(event) = done_event
        {
            emit(event);
        }
        with_vision_release(result, &mut vision)
    }

    fn grammar_state_for(request: &RequestSpec) -> Option<GrammarState> {
        let schema = request.json_schema.as_ref()?;
        let bypass_cache = matches!(
            request.cache_tier,
            CacheTier::TrueZdr | CacheTier::ZdrBlindRam
        ) || request.run_identity.no_store;
        let partition = run_partition(
            &request.run_identity.tenant,
            request.run_identity.run_id.as_deref(),
        );
        Some(GrammarState::new_scoped(
            schema,
            "",
            partition,
            bypass_cache,
        ))
    }

    fn sampling_with_mask(
        &self,
        request: &SamplingRequest,
        state: Option<&GrammarState>,
    ) -> Result<SamplingRequest> {
        let mut current = request.clone();
        let Some(state) = state else {
            return Ok(current);
        };
        let vocab = self
            .grammar_vocab
            .clone()
            .ok_or_else(|| anyhow::anyhow!("grammar requests require a tokenizer"))?;
        let eos = self.eos_token_ids.iter().copied().collect::<Vec<_>>();
        let builder = MaskBuilder::new(&vocab);
        current.mask = Some(if state.bypass_cache() {
            builder.build_for_sampling(state, &eos)
        } else {
            self.mask_cache
                .get_or_build(state, || builder.build_for_sampling(state, &eos))
        });
        Ok(current)
    }

    fn advance_token_state(
        tokenizer: &Option<Arc<Tokenizer>>,
        grammar: &mut Option<GrammarState>,
        sampling: &mut SamplingRequest,
        token_id: u32,
    ) -> Result<()> {
        if let Some(state) = grammar.as_mut() {
            let tokenizer = tokenizer
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("grammar requests require a tokenizer"))?;
            let bytes = tokenizer
                .decode_token_bytes(token_id)
                .ok_or_else(|| anyhow::anyhow!("unknown grammar token id {token_id}"))?;
            state.advance_mut(bytes)?;
        }
        *sampling = sampling.next(None);
        Ok(())
    }

    fn slot_active(&self, slot: GdpSlotHandle) -> bool {
        self.slots.get(slot.slot as usize).is_some_and(|state| {
            state.active && !state.poisoned && state.backend_generation == slot.generation
        })
    }

    fn other_speculation_paid(&self, slot_id: u64) -> bool {
        self.paid_spec_slots.len() > usize::from(self.paid_spec_slots.contains(&slot_id))
    }

    fn extend_prompt_lookup(&mut self, slot_id: u64, events: &[TokenEvent]) {
        if !self.prompt_lookup_enabled {
            return;
        }
        if let Some(index) = self.prompt_lookups.get_mut(&slot_id) {
            for event in events {
                if let Some(token_id) = event_token_id(event) {
                    index.push(token_id);
                }
            }
        }
    }

    fn record_prefill_rate(&mut self, tokens: usize, sequences: usize, elapsed_ms: f64) {
        self.telemetry.prefilled_tokens = self
            .telemetry
            .prefilled_tokens
            .saturating_add(tokens as u64);
        self.telemetry.prefill_batches = self.telemetry.prefill_batches.saturating_add(1);
        self.telemetry.prefill_sequences = self
            .telemetry
            .prefill_sequences
            .saturating_add(sequences as u64);
        if tokens > 0 && elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            self.telemetry.prefill_step_ms = elapsed_ms as f32;
            self.telemetry.prefill_tok_per_s = (tokens as f64 / (elapsed_ms / 1_000.0)) as f32;
        }
    }

    fn submit_inner(
        &mut self,
        request: &RequestSpec,
        cancellation: &CancellationToken,
        active_slot: &mut Option<GdpSlotHandle>,
        vision: &mut ActiveVision,
        emit: &mut dyn FnMut(TokenEvent),
    ) -> Result<GenerationReport> {
        self.ensure_request_ready(request)?;
        let mut sampling = SamplingRequest::new(request)?;
        let mut grammar = Self::grammar_state_for(request);
        let started = Instant::now();
        let prepared = match self.prepare(
            request,
            active_slot,
            vision,
            CacheOperation::Generate,
            cancellation,
        ) {
            Ok(prepared) => prepared,
            Err(error) => {
                if let Some(cancelled) = error.downcast_ref::<PrefillCancelled>() {
                    let prompt_tokens = request.token_ids.len() as u64;
                    let usage = TokenUsage {
                        prompt_tokens,
                        completion_tokens: 0,
                        total_tokens: prompt_tokens,
                        reasoning_tokens: 0,
                    };
                    emit(TokenEvent::Done {
                        finish_reason: FinishReason::Stop,
                        usage,
                        cached_tokens: cancelled.cached_tokens,
                        cache_hit_ratio: cancelled.cache_hit_ratio,
                        ttft_ms: None,
                        itl_ms: None,
                    });
                    return Ok(GenerationReport {
                        completion_tokens: 0,
                        cached_tokens: cancelled.cached_tokens,
                        cache_hit_ratio: cancelled.cache_hit_ratio,
                        finish_reason: FinishReason::Stop,
                        reasoning_effort: request.reasoning_effort,
                    });
                }
                return Err(error);
            }
        };
        let prompt_tokens = request.token_ids.len() as u64;
        let cached_tokens = prepared.matched_tokens as u64;
        let cache_hit_ratio = if prompt_tokens == 0 {
            0.0
        } else {
            cached_tokens as f32 / prompt_tokens as f32
        };
        let mut transformer = StreamTransformer::new(
            request.stop_sequences.clone(),
            request.reasoning_effort,
            self.tokenizer.as_deref(),
        );
        let tokenizer = self.tokenizer.clone();
        let mut pending_utf8 = Zeroizing::new(Vec::with_capacity(8));
        let mut completion_tokens = 0u64;
        let mut reasoning_tokens = 0u64;
        let mut finish_reason = FinishReason::Length;
        let mut first_token_at: Option<Instant> = None;
        let mut previous_token_at: Option<Instant> = None;
        let mut inter_token_total_ms = 0.0;
        let mut inter_token_count = 0u64;
        let mut last_token = request.token_ids.last().copied().unwrap_or(0);
        let mut sequence = 0u64;
        let slot_id = u64::from(prepared.slot.slot);
        let mut position = prepared.position;
        let mut logits_pending = prepared.logits_pending;

        let mut deliver = |events: Vec<TokenEvent>| {
            let mut events = Zeroizing::new(events);
            for event in events.iter_mut() {
                if cancellation.is_cancelled() {
                    break;
                }
                if matches!(event, TokenEvent::ReasoningToken { .. }) {
                    reasoning_tokens += 1;
                }
                emit(take_event(event));
            }
        };

        'decode: while completion_tokens < u64::from(request.max_new_tokens) {
            if cancellation.is_cancelled() {
                finish_reason = FinishReason::Stop;
                break;
            }
            let (produced, next_pos, next_pending, next_seq) =
                self.step_decode(DecodeStepInput {
                    request,
                    prepared: &prepared,
                    slot_id,
                    position,
                    last_token,
                    logits_pending,
                    sampling: &sampling,
                    grammar: grammar.as_ref(),
                    sequence,
                })?;
            position = next_pos;
            logits_pending = next_pending;
            sequence = next_seq;

            let mut produced = Zeroizing::new(produced);
            self.extend_prompt_lookup(slot_id, &produced);
            for event in produced.iter() {
                let Some(token_id) = event_token_id(event) else {
                    continue;
                };
                if self.eos_token_ids.contains(&token_id) {
                    break;
                }
                Self::advance_token_state(&self.tokenizer, &mut grammar, &mut sampling, token_id)?;
            }
            for event in produced.iter_mut() {
                if cancellation.is_cancelled() {
                    finish_reason = FinishReason::Stop;
                    break 'decode;
                }
                if matches!(event, TokenEvent::Done { .. }) {
                    finish_reason = FinishReason::Stop;
                    break 'decode;
                }
                let token_id = event_token_id(event);
                if token_id.is_some_and(|id| self.eos_token_ids.contains(&id)) {
                    finish_reason = FinishReason::Stop;
                    break 'decode;
                }
                let event = decode_native_event(
                    take_event(event),
                    tokenizer.as_deref(),
                    &mut pending_utf8,
                )?;
                if is_token_event(&event) {
                    let now = Instant::now();
                    if first_token_at.is_none() {
                        first_token_at = Some(now);
                    }
                    if let Some(previous) = previous_token_at {
                        inter_token_total_ms +=
                            now.duration_since(previous).as_secs_f64() * 1_000.0;
                        inter_token_count = inter_token_count.saturating_add(1);
                    }
                    previous_token_at = Some(now);
                    completion_tokens += 1;
                    self.telemetry.generated_tokens =
                        self.telemetry.generated_tokens.saturating_add(1);
                    if let Some(token_id) = token_id {
                        last_token = token_id;
                    }
                }
                let suppress_empty = tokenizer.is_some()
                    && match &event {
                        TokenEvent::Token { text, .. }
                        | TokenEvent::ReasoningToken { text, .. } => text.is_empty(),
                        _ => false,
                    };
                let (events, stopped) = if suppress_empty {
                    (Vec::new(), false)
                } else {
                    transformer.push(event)
                };
                deliver(events);
                if stopped || cancellation.is_cancelled() {
                    finish_reason = FinishReason::Stop;
                    break 'decode;
                }
                if completion_tokens >= u64::from(request.max_new_tokens) {
                    finish_reason = FinishReason::Length;
                    break 'decode;
                }
            }
        }

        if !cancellation.is_cancelled()
            && let Some(flushed) = flush_utf8_pending(&mut pending_utf8)
        {
            let (events, _) = transformer.push(TokenEvent::Token {
                token_id: 0,
                text: flushed,
                logprob: None,
            });
            deliver(events);
        }
        if !cancellation.is_cancelled() {
            deliver(transformer.finish());
        }
        if cancellation.is_cancelled() {
            finish_reason = FinishReason::Stop;
        }
        if let Some(first) = first_token_at
            && let Some(last) = previous_token_at
            && completion_tokens > 1
        {
            let elapsed = last.duration_since(first);
            if !elapsed.is_zero() {
                self.tokens_per_second = (completion_tokens - 1) as f64 / elapsed.as_secs_f64();
            }
        }
        let usage = TokenUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            reasoning_tokens,
        };
        let ttft_ms =
            first_token_at.map(|first| first.duration_since(started).as_secs_f64() * 1_000.0);
        let itl_ms =
            (inter_token_count > 0).then(|| inter_token_total_ms / inter_token_count as f64);
        emit(TokenEvent::Done {
            finish_reason,
            usage,
            cached_tokens,
            cache_hit_ratio,
            ttft_ms,
            itl_ms,
        });
        Ok(GenerationReport {
            completion_tokens,
            cached_tokens,
            cache_hit_ratio,
            finish_reason,
            reasoning_effort: request.reasoning_effort,
        })
    }

    fn step_decode(
        &mut self,
        input: DecodeStepInput<'_>,
    ) -> Result<(Vec<TokenEvent>, usize, bool, u64)> {
        let DecodeStepInput {
            request,
            prepared,
            slot_id,
            mut position,
            last_token,
            mut logits_pending,
            sampling,
            grammar,
            mut sequence,
        } = input;
        let mut produced = Zeroizing::new(Vec::new());
        let mut used_mtp = false;
        if prepared.draft_ready
            && request.mtp_depth > 0
            && self.config.mtp_max_depth > 0
            && self.allows_mtp_for_request(request)
        {
            ensure!(
                self.slot_active(prepared.slot),
                "active slot missing from MTP batch"
            );
            let plan = self.mtp.plan(slot_id, self.other_speculation_paid(slot_id));
            let depth =
                prepared.bounded_depth(position, logits_pending, plan.depth.min(request.mtp_depth));
            if plan.mode != MtpPlanMode::Plain && depth > 0 {
                if !logits_pending {
                    self.advance_ranks(prepared, position, last_token, false)?;
                    position = position.saturating_add(1);
                    logits_pending = true;
                }
                let round_started = Instant::now();
                let slots = [
                    slot_for_rank(prepared.slot, 0),
                    slot_for_rank(prepared.slot, 1),
                ];
                let page_len = (position + usize::from(depth)) / PAGE_TOKENS as usize + 1;
                ensure!(
                    page_len <= prepared.rank_pages[0].len()
                        && page_len <= prepared.rank_pages[1].len(),
                    "missing KV page window 0..={}",
                    page_len.saturating_sub(1)
                );
                let sampled = self.sampling_with_mask(sampling, grammar)?;
                let lookup_drafts =
                    if self.prompt_lookup_enabled && self.backend.supports_verify_drafts() {
                        self.prompt_lookups
                            .get(&slot_id)
                            .map(|index| index.draft_lookup(usize::from(depth)))
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                let lookup_drafts = Zeroizing::new(lookup_drafts);
                let effective_depth = if lookup_drafts.is_empty() {
                    depth
                } else {
                    lookup_drafts.len() as u8
                };
                let ranks = if lookup_drafts.is_empty() {
                    self.backend.mtp_ranks_windows(
                        slots,
                        prepared.windows(page_len)?,
                        depth,
                        &sampled,
                    )?
                } else {
                    self.backend.verify_drafts_ranks_with(
                        slots,
                        [
                            &prepared.rank_pages[0][..page_len],
                            &prepared.rank_pages[1][..page_len],
                        ],
                        &lookup_drafts,
                        &sampled,
                    )?
                };
                let rank0 = mirrored_rows(ranks, None, ensure_token_parity)?;
                if !rank0.is_empty() {
                    used_mtp = true;
                    let accepted = rank0
                        .iter()
                        .filter(|event| is_token_event(event))
                        .count()
                        .saturating_sub(1)
                        .min(u8::MAX as usize) as u8;
                    ensure!(
                        accepted <= effective_depth,
                        "MTP accepted count exceeds depth"
                    );
                    record_mtp_telemetry(&mut self.telemetry, effective_depth, accepted);
                    position = position.saturating_add(usize::from(accepted) + 1);
                    logits_pending = true;
                    let conf0 = rank0
                        .iter()
                        .find(|event| is_token_event(event))
                        .map(event_confidence)
                        .unwrap_or(f32::NAN);
                    let last_conf = rank0
                        .iter()
                        .rev()
                        .find(|event| is_token_event(event))
                        .map(event_confidence)
                        .unwrap_or(f32::NAN);
                    let round_ms = round_started.elapsed().as_secs_f64() * 1_000.0;
                    self.telemetry.decode_step_ms = round_ms as f32;
                    produced = rank0;
                    sequence += 1;
                    (self.callback)(EngineEvent::TpBarrier);
                    (self.callback)(EngineEvent::Doorbell {
                        slot: prepared.slot.slot,
                        sequence,
                    });
                    self.mtp.record_spec(
                        slot_id,
                        MtpRound {
                            depth: effective_depth,
                            accepted,
                            round_ms,
                            conf0,
                            last_conf,
                            plain_ms: self.mtp.slot(slot_id).ema_plain_ms,
                            power_watts: self.power_watts,
                        },
                    )?;
                    self.paid_spec_slots.insert(slot_id);
                }
            }
        }

        if !used_mtp {
            let round_started = Instant::now();
            if !logits_pending {
                self.advance_ranks(prepared, position, last_token, false)?;
                position = position.saturating_add(1);
            }
            let slots = [
                slot_for_rank(prepared.slot, 0),
                slot_for_rank(prepared.slot, 1),
            ];
            let sampled = self.sampling_with_mask(sampling, grammar)?;
            let event = if self.config.mode == ParallelMode::Dcp2 {
                let partials = self
                    .backend
                    .sample_current_partial_ranks_with(slots, &sampled)?;
                let combined = self
                    .backend
                    .dcp2_combine_ranks_with(slots, &partials, &sampled)?;
                let token_id = *combined
                    .topk_indices
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("DCP combine returned no token"))?;
                TokenEvent::Token {
                    token_id,
                    text: String::new(),
                    logprob: combined.topk_scores.first().copied(),
                }
            } else {
                let [rank0, rank1] = self.backend.sample_current_ranks_with(slots, &sampled)?;
                let mut rank0 = Zeroizing::new(rank0);
                let rank1 = Zeroizing::new(rank1);
                ensure_token_parity(&rank0, &rank1)?;
                take_event(&mut rank0)
            };
            logits_pending = false;
            produced.push(event);
            sequence += 1;
            (self.callback)(EngineEvent::TpBarrier);
            (self.callback)(EngineEvent::Doorbell {
                slot: prepared.slot.slot,
                sequence,
            });
            let elapsed_ms = round_started.elapsed().as_secs_f64() * 1_000.0;
            self.telemetry.decode_step_ms = elapsed_ms as f32;
            if elapsed_ms > 0.0 {
                self.mtp
                    .record_plain(slot_id, elapsed_ms, self.power_watts)?;
            }
        }

        Ok((
            std::mem::take(&mut *produced),
            position,
            logits_pending,
            sequence,
        ))
    }

    fn scrub_cancelled_slot(&mut self, slot: Option<GdpSlotHandle>) {
        if let Some(slot) = slot
            && let Some(state) = self.slots.get_mut(slot.slot as usize)
            && state.generation == slot.generation
        {
            state.scrub_on_finish = true;
        }
    }

    fn finish_turn<T>(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        active_slot: Option<GdpSlotHandle>,
        vision_active: bool,
        result: Result<T>,
    ) -> Result<T> {
        let mut failed = result.is_err();
        let mut failures = Vec::new();
        let zdr = matches!(tier, CacheTier::TrueZdr | CacheTier::ZdrBlindRam);
        let mut scrub_succeeded = true;
        if vision_active && let Err(error) = self.backend.scrub_vision_ranks() {
            failed = true;
            scrub_succeeded = false;
            failures.push(format!("vision scrub failed: {error:#}"));
        }
        if self.prompt_lookup_enabled
            && let Some(slot) = active_slot
        {
            self.prompt_lookups.remove(&u64::from(slot.slot));
        }
        let scrub = zdr
            || failed
            || active_slot.is_some_and(|slot| {
                let state = &self.slots[slot.slot as usize];
                state.generation == slot.generation && state.scrub_on_finish
            });
        if scrub
            && let Some(slot) = active_slot
            && let Err(error) = self
                .backend
                .scrub_ranks([slot_for_rank(slot, 0), slot_for_rank(slot, 1)])
        {
            scrub_succeeded = false;
            failures.push(format!("{error:#}"));
        }
        if zdr {
            self.mask_cache
                .purge_partition(run_partition(&identity.tenant, identity.run_id.as_deref()));
        }
        if let Err(error) = self.cache.release_lookup(identity, tier) {
            failures.push(format!("cache attachment release failed: {error:#}"));
        }
        if let Err(error) = self.cache.complete_turn(identity, tier) {
            failures.push(format!("cache completion failed: {error:#}"));
        }
        if let Some(slot) = active_slot {
            self.paid_spec_slots.remove(&u64::from(slot.slot));
            let clock = self.clock.saturating_add(1);
            self.clock = clock;
            if let Some(state) = self.slots.get_mut(slot.slot as usize)
                && state.generation == slot.generation
            {
                if scrub {
                    state.resident.clear();
                }
                if scrub && scrub_succeeded {
                    state.owner = None;
                    state.scrub_on_finish = false;
                    if let Some(generation) = state.backend_generation.checked_add(1) {
                        state.backend_generation = generation;
                        state.reserved_pages = 0;
                    } else {
                        state.poisoned = true;
                    }
                }
                let quarantine =
                    scrub && (!scrub_succeeded || !failures.is_empty() || state.poisoned);
                state.poisoned |= quarantine;
                state.active = quarantine;
                state.logits_pending = false;
                state.last_used = clock;
            }
        }
        if failures.is_empty() {
            return result;
        }
        let completion = failures.join("; ");
        match result {
            Ok(_) => Err(anyhow::anyhow!(completion)),
            Err(error) => Err(anyhow::anyhow!("{error:#}; {completion}")),
        }
    }

    fn ensure_request_ready(&self, request: &RequestSpec) -> Result<()> {
        ensure!(self.ready.allows_text(), "text weights are not ready");
        ensure!(
            request.images.is_empty() || self.ready.allows_vision(),
            "vision weights are not ready"
        );
        Ok(())
    }

    fn retire_slots(&mut self, matches: impl Fn(&CacheScope) -> bool) -> Result<()> {
        let mut victims = Vec::new();
        let mut quarantined = false;
        for (index, state) in self.slots.iter_mut().enumerate() {
            if !state.owner.as_ref().is_some_and(&matches) {
                continue;
            }
            if state.poisoned {
                quarantined = true;
            } else if state.active {
                state.scrub_on_finish = true;
            } else if state.reserved_pages > 0 {
                victims.push(index);
            }
        }
        self.evict_inactive_group(&victims)?;
        ensure!(!quarantined, "run scrub failed: quarantined slot");
        Ok(())
    }

    fn evict_inactive_group(&mut self, victims: &[usize]) -> Result<()> {
        if victims.len() < 2 || !self.backend.supports_scrub_batch() {
            let mut failures = Vec::new();
            for &index in victims {
                if let Err(error) = self.evict_inactive(index) {
                    failures.push(format!("{error:#}"));
                }
            }
            ensure!(
                failures.is_empty(),
                "eviction scrub failed: {}",
                failures.join("; ")
            );
            return Ok(());
        }
        let mut handles = Vec::with_capacity(victims.len());
        for &index in victims {
            let state = &self.slots[index];
            ensure!(
                !state.active && !state.poisoned && state.reserved_pages > 0,
                "slot is not evictable"
            );
            ensure!(
                state.backend_generation < u64::MAX,
                "slot generation exhausted"
            );
            handles.push(GdpSlotHandle {
                slot: index as u32,
                rank: 0,
                generation: state.backend_generation,
            });
        }
        let result = self.backend.scrub_batch_ranks(&handles);
        for &index in victims {
            let state = &mut self.slots[index];
            state.resident.clear();
            if result.is_ok() {
                state.backend_generation += 1;
                state.owner = None;
                state.reserved_pages = 0;
            } else {
                state.poisoned = true;
                state.active = true;
            }
        }
        result
    }

    fn reclaim_anonymous_slots(&mut self, needed: usize) -> Result<()> {
        let mut victims = Vec::new();
        let mut clean = 0;
        for (index, state) in self.slots.iter().enumerate() {
            if state.active || state.poisoned {
                continue;
            }
            if state.reserved_pages == 0 {
                clean += 1;
            } else if state.owner.is_none() && !state.resident.iter().any(ResidentPrefix::live) {
                victims.push(index);
            }
        }
        let count = needed.saturating_sub(clean).min(victims.len());
        if count < 2 {
            return Ok(());
        }
        victims.sort_unstable_by_key(|&index| (self.slots[index].last_used, index));
        self.evict_inactive_group(&victims[..count])
    }

    fn evict_inactive(&mut self, index: usize) -> Result<()> {
        let state = &mut self.slots[index];
        ensure!(!state.active && !state.poisoned, "slot is not evictable");
        if state.reserved_pages == 0 {
            return Ok(());
        }
        let handle = GdpSlotHandle {
            slot: index as u32,
            rank: 0,
            generation: state.backend_generation,
        };
        let next = state
            .backend_generation
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("slot generation exhausted"))?;
        state.resident.clear();
        if let Err(error) = self.backend.scrub_ranks([handle, slot_for_rank(handle, 1)]) {
            state.poisoned = true;
            state.active = true;
            bail!("eviction scrub failed for slot {index}: {error:#}");
        }
        state.backend_generation = next;
        state.owner = None;
        state.reserved_pages = 0;
        Ok(())
    }

    fn reserve_slot_pages(&mut self, slot: GdpSlotHandle, required: usize) -> Result<()> {
        let index = slot.slot as usize;
        let capacity = self.telemetry.kv_total_pages as usize;
        let reservation = required.max(self.slots[index].reserved_pages);
        let used = self
            .slots
            .iter()
            .map(|state| state.reserved_pages)
            .sum::<usize>()
            - self.slots[index].reserved_pages;
        let mut deficit = (used + reservation).saturating_sub(capacity);
        if deficit > 0 {
            let mut victims = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, state)| !state.active && !state.poisoned && state.reserved_pages > 0)
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            victims.sort_unstable_by_key(|&index| (self.slots[index].last_used, index));
            let mut count = 0;
            for &victim in &victims {
                deficit = deficit.saturating_sub(self.slots[victim].reserved_pages);
                count += 1;
                if deficit == 0 {
                    break;
                }
            }
            ensure!(deficit == 0, "no evictable KV pages remain");
            self.evict_inactive_group(&victims[..count])?;
        }
        self.slots[index].reserved_pages = reservation;
        Ok(())
    }

    fn allocate_fresh_slot(&mut self) -> Result<GdpSlotHandle> {
        let index = if let Some(index) = self.slots.iter().position(|state| !state.used) {
            index
        } else {
            self.slots
                .iter()
                .enumerate()
                .filter(|(_, state)| !state.active && !state.poisoned)
                .min_by_key(|(index, state)| (state.reserved_pages > 0, state.last_used, *index))
                .map(|(index, _)| index)
                .ok_or_else(|| anyhow::anyhow!("no generation-fenced slot is available"))?
        };
        self.evict_inactive(index)?;
        let generation = self.slots[index].backend_generation.max(1);
        self.mtp.remove_slot(index as u64);
        self.prompt_lookups.remove(&(index as u64));
        let clock = self.clock.saturating_add(1);
        self.clock = clock;
        self.slots[index] = SlotState {
            generation,
            backend_generation: generation,
            active: true,
            used: true,
            poisoned: false,
            logits_pending: false,
            last_used: clock,
            ..SlotState::default()
        };
        Ok(GdpSlotHandle {
            slot: index as u32,
            rank: 0,
            generation,
        })
    }

    fn activate_slot(
        &mut self,
        lookup: &mut PrefixLookup,
        logits_pending: bool,
        owner: Option<&CacheScope>,
    ) -> Result<GdpSlotHandle> {
        if lookup.matched_tokens == 0 {
            return self.allocate_fresh_slot();
        }
        let index = usize::try_from(lookup.slot.slot)
            .ok()
            .filter(|index| *index < self.slots.len())
            .ok_or_else(|| anyhow::anyhow!("cache slot exceeds engine capacity"))?;
        ensure!(lookup.slot.rank == 0, "cache slot rank must be zero");
        ensure!(
            lookup.slot.generation > 0,
            "cache slot generation must be nonzero"
        );
        let state = &self.slots[index];
        if state.poisoned
            || state.active
            || state.used
                && (state.owner.as_ref() != owner
                    || state.generation != lookup.slot.generation
                    || state.backend_generation != lookup.slot.generation)
        {
            *lookup = PrefixLookup::default();
            return self.allocate_fresh_slot();
        }
        ensure!(
            lookup
                .pages
                .iter()
                .all(|page| page.generation == lookup.slot.generation),
            "cache page generation mismatch"
        );
        let clock = self.clock.saturating_add(1);
        self.clock = clock;
        self.slots[index] = SlotState {
            generation: lookup.slot.generation,
            backend_generation: lookup.slot.generation,
            active: true,
            used: true,
            poisoned: false,
            logits_pending,
            last_used: clock,
            reserved_pages: state.reserved_pages,
            ..SlotState::default()
        };
        Ok(lookup.slot)
    }

    fn prepare_pages(
        &mut self,
        slot: GdpSlotHandle,
        existing: Vec<KvPageHandle>,
        required_pages: usize,
    ) -> Result<Vec<KvPageHandle>> {
        ensure!(
            required_pages <= MAX_ENGINE_PAGES && existing.len() <= MAX_ENGINE_PAGES,
            "request exceeds the {MAX_ENGINE_PAGES}-page context budget"
        );
        let mut pages = existing;
        pages.truncate(required_pages);
        if pages.is_empty() {
            pages.push(KvPageHandle {
                page_id: PageId(u64::from(slot.slot) + 1),
                rank: 0,
                generation: slot.generation,
            });
        }
        while pages.len() < required_pages {
            let page_id = self.next_aux_page;
            self.next_aux_page = self
                .next_aux_page
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("KV page ID space exhausted"))?;
            pages.push(KvPageHandle {
                page_id: PageId(page_id),
                rank: 0,
                generation: slot.generation,
            });
        }
        ensure!(
            pages.iter().all(|page| page.generation == slot.generation),
            "KV page generation mismatch"
        );
        let mut unique = HashSet::new();
        ensure!(
            pages.iter().all(|page| unique.insert(page.page_id)),
            "duplicate KV page handle"
        );
        Ok(pages)
    }

    fn allows_resident_prefix(&self, request: &RequestSpec) -> bool {
        self.resident_prefix
            && !self.verify_cache_restore
            && self.config.mode == ParallelMode::Tp2
            && shared_text(request)
            && self.cache.supports_shared_prefix_cache()
            && self.backend.supports_restore_resident()
    }

    fn find_resident_prefix(
        &self,
        request: &RequestSpec,
        checkpoint: &PhysicalCheckpoint,
    ) -> Option<&ResidentPrefix> {
        if !self.allows_resident_prefix(request) {
            return None;
        }
        self.slots.iter().enumerate().find_map(|(index, state)| {
            if !state.used
                || state.active
                || state.poisoned
                || state.scrub_on_finish
                || state.owner.is_some()
                || state.generation != state.backend_generation
            {
                return None;
            }
            state.resident.iter().find(|entry| {
                entry.slot.slot as usize == index
                    && entry.slot.generation == state.generation
                    && entry.pages.len() <= state.reserved_pages
                    && entry.matches(&request.run_identity.tenant, checkpoint)
            })
        })
    }

    fn prepare_header(
        &mut self,
        request: &RequestSpec,
        active_slot: &mut Option<GdpSlotHandle>,
        vision: &mut ActiveVision,
        operation: CacheOperation,
    ) -> Result<Prepared> {
        let required_pages = self.page_requirement(request, operation)?;
        let ticket = self.cache.deletion_ticket(&request.run_identity)?;
        ensure!(
            ticket == request.run_identity.deletion_generation_ticket,
            "stale run identity deletion fence"
        );
        let identity = &request.run_identity;
        let owner = (identity.run_id.is_some() || identity.conversation_id.is_some())
            .then(|| CacheScope::from_identity(identity))
            .transpose()?;
        if request.cache_tier == CacheTier::TrueZdr
            && let Some(scope) = &owner
        {
            if let Some(expected) = identity.expected_run_sequence {
                ensure!(
                    self.cache.run_sequence(identity)? == expected,
                    "stale run sequence"
                );
            }
            self.retire_slots(|owner| owner == scope)?;
        }
        let policy = lookup_policy(request, operation);
        let mut misses = Vec::new();
        let mut miss_indices = Vec::new();
        for (index, image) in request.images.iter().enumerate() {
            let layout =
                image.prompt_layout(&request.token_ids, request.vision_placeholder_token)?;
            if request.cache_tier == CacheTier::Standard
                && !request.run_identity.no_store
                && let Some(lookup) = self.cache.lookup_vision(
                    &request.run_identity,
                    request.cache_tier,
                    image,
                    policy,
                )?
            {
                let expected = image
                    .embedding_count
                    .checked_mul(HIDDEN)
                    .ok_or_else(|| anyhow::anyhow!("vision embedding length overflow"))?;
                let embedding = embedding_from_payload(lookup.payload, expected)?;
                vision.retain(layout, embedding, lookup.claim);
            } else {
                misses.push(image.clone());
                miss_indices.push((index, layout));
            }
        }
        if !misses.is_empty() {
            let patches: Vec<VisionPatchBatch> = self.backend.prepare_vision(misses)?;
            ensure!(
                patches.len() == miss_indices.len(),
                "vision preprocessing result count mismatch"
            );
            for (patches, (index, layout)) in patches.iter().zip(miss_indices) {
                let image = &request.images[index];
                ensure!(
                    patches.output_width == image.output_width
                        && patches.output_height == image.output_height
                        && patches.embedding_count() == image.embedding_count,
                    "vision preprocessing geometry mismatch"
                );
                let [embedding, peer] = self.backend.vision_encode_ranks(patches)?;
                ensure!(
                    embedding.as_slice() == peer.as_slice(),
                    "paired vision embedding mismatch"
                );
                let expected = image
                    .embedding_count
                    .checked_mul(HIDDEN)
                    .ok_or_else(|| anyhow::anyhow!("vision embedding length overflow"))?;
                ensure!(
                    embedding.len() == expected,
                    "vision encoder output length mismatch"
                );
                let claim = if request.cache_tier == CacheTier::Standard
                    && !request.run_identity.no_store
                    && !request.cache_read_only
                {
                    let payload = embedding_payload(&embedding)?;
                    self.cache.store_vision(
                        &request.run_identity,
                        request.cache_tier,
                        image,
                        &payload,
                        VisionDeviceBuffers::default(),
                    )?
                } else {
                    None
                };
                vision.retain(layout, embedding, claim);
            }
            vision
                .images
                .sort_unstable_by_key(|image| image.layout.start);
        }
        let physical = if request.cache_tier == CacheTier::TrueZdr {
            PhysicalPrefixLookup {
                lookup: PrefixLookup::default(),
                logits_pending: false,
                checkpoint: None,
                restore_error: None,
            }
        } else {
            self.cache.lookup_physical(
                &request.run_identity,
                request.cache_tier,
                &request.token_ids,
                &request.images,
                policy,
            )?
        };
        let PhysicalPrefixLookup {
            mut lookup,
            mut logits_pending,
            mut checkpoint,
            mut restore_error,
        } = physical;
        ensure!(
            lookup.matched_tokens <= request.token_ids.len(),
            "cache prefix exceeds prompt"
        );
        ensure!(
            lookup.matched_tokens > 0 || !logits_pending,
            "empty cache prefix cannot have pending logits"
        );
        let splits_image = vision.images.iter().any(|image| {
            lookup.matched_tokens > image.layout.start && lookup.matched_tokens < image.layout.end
        });
        if splits_image {
            self.cache.commit_lookup(
                &request.run_identity,
                request.cache_tier,
                &request.token_ids,
                lookup.matched_tokens,
                false,
            )?;
            lookup = PrefixLookup::default();
            logits_pending = false;
            checkpoint = None;
            restore_error = None;
        }
        let requires_physical = self.cache.requires_physical_checkpoint();
        let candidate = requires_physical && lookup.matched_tokens > 0;
        let restore_checkpoint = if candidate {
            checkpoint.filter(|checkpoint| {
                checkpoint.format == 1
                    && checkpoint.position == lookup.matched_tokens as u64
                    && checkpoint.logits_pending == logits_pending
                    && checkpoint.ranks.iter().all(|rank| !rank.is_empty())
            })
        } else {
            None
        };
        if candidate && restore_checkpoint.is_none() {
            self.cache.commit_lookup(
                &request.run_identity,
                request.cache_tier,
                &request.token_ids,
                lookup.matched_tokens,
                false,
            )?;
            if let Some(error) = restore_error {
                tracing::debug!(%error, "cache restore is unsupported");
            }
            lookup = PrefixLookup::default();
            logits_pending = false;
        }
        let mut shared_resident = false;
        if lookup.pages.is_empty()
            && lookup.slot == GdpSlotHandle::default()
            && let Some(checkpoint) = restore_checkpoint.as_ref()
            && let Some(entry) = self.find_resident_prefix(request, checkpoint)
        {
            lookup.slot = entry.slot;
            lookup.pages.clone_from(&entry.pages);
            shared_resident = true;
        }
        let try_resident = restore_checkpoint.is_some()
            && !self.verify_cache_restore
            && self.backend.supports_restore_resident()
            && request.cache_tier == CacheTier::Standard
            && !lookup.pages.is_empty()
            && (owner.is_some() || shared_resident || !self.cache.supports_shared_prefix_cache())
            && self
                .slots
                .get(lookup.slot.slot as usize)
                .is_some_and(|state| {
                    state.used
                        && !state.active
                        && !state.poisoned
                        && state.reserved_pages > 0
                        && state.owner == owner
                        && state.generation == lookup.slot.generation
                        && state.backend_generation == lookup.slot.generation
                });
        let retained = if shared_resident && try_resident {
            let mut captures = std::mem::take(&mut self.slots[lookup.slot.slot as usize].resident);
            captures.retain(|entry| entry.position <= lookup.matched_tokens as u64 && entry.live());
            captures
        } else {
            Vec::new()
        };
        let mut base_slot = if restore_checkpoint.is_some() && !try_resident {
            self.allocate_fresh_slot()?
        } else {
            self.activate_slot(&mut lookup, logits_pending, owner.as_ref())?
        };
        logits_pending &= lookup.matched_tokens > 0;
        *active_slot = Some(base_slot);
        self.reserve_slot_pages(base_slot, required_pages)?;
        let existing_pages = if restore_checkpoint.is_some() && !try_resident {
            Vec::new()
        } else {
            std::mem::take(&mut lookup.pages)
        };
        let mut pages = self.prepare_pages(base_slot, existing_pages, required_pages)?;
        let draft_ready = self.ready.allows_mtp()
            && (lookup.matched_tokens < request.token_ids.len()
                || restore_checkpoint.as_ref().is_none_or(|checkpoint| {
                    checkpoint.ranks.iter().all(|rank| {
                        crate::flash422b_ffi::checkpoint_has_draft(rank, checkpoint.position)
                    })
                }));
        if let Some(checkpoint) = restore_checkpoint {
            let mut slots = [slot_for_rank(base_slot, 0), slot_for_rank(base_slot, 1)];
            let mut restored_resident = false;
            if try_resident {
                let rank_pages = [
                    pages_for_rank_window(&pages, 0, 0, lookup.matched_tokens)?,
                    pages_for_rank_window(&pages, 1, 0, lookup.matched_tokens)?,
                ];
                match self.backend.restore_resident_shared_ranks(
                    slots,
                    [&rank_pages[0], &rank_pages[1]],
                    &checkpoint.ranks,
                ) {
                    Ok(()) => restored_resident = true,
                    Err(error) if is_resident_unsupported(&error) => {
                        let index = base_slot.slot as usize;
                        self.slots[index].active = false;
                        *active_slot = None;
                        self.evict_inactive(index)?;
                        base_slot = self.allocate_fresh_slot()?;
                        *active_slot = Some(base_slot);
                        self.reserve_slot_pages(base_slot, required_pages)?;
                        slots = [slot_for_rank(base_slot, 0), slot_for_rank(base_slot, 1)];
                        pages = self.prepare_pages(base_slot, Vec::new(), required_pages)?;
                    }
                    Err(error) => return Err(error),
                }
            }
            let restored = if restored_resident {
                Ok(())
            } else {
                let rank_pages = [
                    pages_for_rank_window(&pages, 0, 0, lookup.matched_tokens)?,
                    pages_for_rank_window(&pages, 1, 0, lookup.matched_tokens)?,
                ];
                if self.verify_cache_restore {
                    self.backend.restore_and_verify_shared_ranks(
                        slots,
                        [&rank_pages[0], &rank_pages[1]],
                        &checkpoint.ranks,
                    )
                } else {
                    self.backend.restore_shared_ranks(
                        slots,
                        [&rank_pages[0], &rank_pages[1]],
                        &checkpoint.ranks,
                    )
                }
            };
            if let Err(error) = restored {
                let mut failures = vec![format!("physical cache restore failed: {error:#}")];
                if let Err(commit) = self.cache.commit_lookup(
                    &request.run_identity,
                    request.cache_tier,
                    &request.token_ids,
                    lookup.matched_tokens,
                    false,
                ) {
                    failures.push(format!("cache quarantine failed: {commit:#}"));
                }
                return Err(anyhow::anyhow!(failures.join("; ")));
            }
            self.cache.commit_lookup(
                &request.run_identity,
                request.cache_tier,
                &request.token_ids,
                lookup.matched_tokens,
                true,
            )?;
            if restored_resident && shared_resident {
                let state = &mut self.slots[base_slot.slot as usize];
                state.resident = retained;
                state.reserved_pages = required_pages;
                self.telemetry.resident_prefix_hits =
                    self.telemetry.resident_prefix_hits.saturating_add(1);
                self.telemetry.resident_prefix_tokens = self
                    .telemetry
                    .resident_prefix_tokens
                    .saturating_add(lookup.matched_tokens as u64);
            }
            logits_pending = checkpoint.logits_pending;
        }
        self.slots[base_slot.slot as usize].owner = owner;
        if self.prompt_lookup_enabled
            && request.mtp_depth > 0
            && matches!(operation, CacheOperation::Generate)
            && self.backend.supports_verify_drafts()
        {
            let mut index = PromptLookupIndex::new();
            index.extend(&request.token_ids);
            self.prompt_lookups.insert(u64::from(base_slot.slot), index);
        }
        for page in &mut pages {
            page.rank = 0;
        }
        let rank0 = KvPageWindow::new(&Arc::from(pages), required_pages)?;
        let rank1 = rank0.for_rank(1);
        Ok(Prepared {
            slot: base_slot,
            draft_ready,
            suspended_depth: 0,
            rank_pages: [rank0, rank1],
            shared_prefix_at: self.shared_prefix_at(request, lookup.matched_tokens),
            matched_tokens: lookup.matched_tokens,
            position: lookup.matched_tokens,
            logits_pending,
        })
    }

    fn shared_prefix_at(&self, request: &RequestSpec, matched: usize) -> Option<usize> {
        let boundary =
            request.token_ids.len().saturating_sub(1) / PREFIX_INTERVAL * PREFIX_INTERVAL;
        (boundary > matched
            && shared_text(request)
            && !request.cache_read_only
            && self.cache.supports_shared_prefix_cache()
            && self.cache.accepts_checkpoint(request, boundary))
        .then_some(boundary)
    }

    fn store_checkpoint(
        &mut self,
        request: &RequestSpec,
        prepared: &Prepared,
        checkpoint: PhysicalCheckpoint,
    ) -> Result<()> {
        let offset = prepared.position;
        let pages = if offset == request.token_ids.len() {
            prepared.rank_pages[0].as_ref()
        } else {
            &prepared.rank_pages[0][..offset.div_ceil(PAGE_TOKENS as usize)]
        };
        let binding = if self.allows_resident_prefix(request) {
            ResidentPrefix::capture(request, prepared, &checkpoint)
        } else {
            None
        };
        let stored = self.cache.store_physical(PhysicalStore {
            identity: &request.run_identity,
            tier: request.cache_tier,
            tokens: &request.token_ids[..offset],
            images: &request.images,
            pages,
            pin: request.allow_prefix_pin,
            checkpoint,
        })?;
        if stored && let Some(binding) = binding {
            let resident = &mut self.slots[prepared.slot.slot as usize].resident;
            resident.retain(|previous| previous.position < binding.position && previous.live());
            resident.push(binding);
        }
        Ok(())
    }

    fn store_shared_prefix(&mut self, request: &RequestSpec, prepared: &Prepared) {
        let offset = prepared.position;
        if prepared.shared_prefix_at != Some(offset) {
            return;
        }
        let slots = [0, 1].map(|rank| slot_for_rank(prepared.slot, rank));
        let result = self
            .backend
            .checkpoint_ranks(slots, offset as u64, false)
            .and_then(|checkpoint| self.store_checkpoint(request, prepared, checkpoint));
        if let Err(error) = result {
            tracing::warn!(offset, %error, "shared prefix snapshot failed");
        }
    }

    fn prefill_one_chunk(
        &mut self,
        request: &RequestSpec,
        prepared: &mut Prepared,
        vision: &ActiveVision,
        start_offset: usize,
        requested_len: usize,
    ) -> Result<usize> {
        let total = request.token_ids.len();
        let remaining = total.saturating_sub(start_offset);
        if remaining == 0 {
            return Ok(0);
        }
        let end = start_offset + requested_len.min(remaining);
        let end = match prepared.shared_prefix_at {
            Some(boundary) if start_offset < boundary => end.min(boundary),
            _ => end,
        };
        let chunk_len = end - start_offset;
        let slots = [
            slot_for_rank(prepared.slot, 0),
            slot_for_rank(prepared.slot, 1),
        ];
        let rank_pages = prepared.windows(end.div_ceil(PAGE_TOKENS as usize))?;
        let overrides = vision.overrides(start_offset, end)?;
        let emit_logits = end == total;
        let started = Instant::now();
        self.backend.prefill_ranks_shared(
            slots,
            rank_pages,
            &request.token_ids[start_offset..end],
            overrides,
            emit_logits,
        )?;
        self.record_prefill_rate(chunk_len, 1, started.elapsed().as_secs_f64() * 1_000.0);
        (self.callback)(EngineEvent::TpBarrier);
        self.mark_prefilled(prepared, end, emit_logits);
        Ok(chunk_len)
    }

    fn mark_prefilled(&mut self, prepared: &mut Prepared, end: usize, emit_logits: bool) {
        prepared.position = end;
        prepared.logits_pending = emit_logits;
        if let Some(state) = self.slots.get_mut(prepared.slot.slot as usize)
            && state.generation == prepared.slot.generation
        {
            state.logits_pending = emit_logits;
        }
    }

    fn finalize_prefill(
        &mut self,
        request: &RequestSpec,
        prepared: &Prepared,
        busy: bool,
    ) -> Result<()> {
        if request.token_ids.len() > prepared.matched_tokens
            && !self.slots[prepared.slot.slot as usize].scrub_on_finish
            && !request.cache_read_only
            && request.cache_tier != CacheTier::TrueZdr
            && !request.run_identity.no_store
            && self.cache.admit_turn_checkpoint(request, busy)
        {
            let slots = [
                slot_for_rank(prepared.slot, 0),
                slot_for_rank(prepared.slot, 1),
            ];
            match self.backend.checkpoint_ranks(
                slots,
                request.token_ids.len() as u64,
                prepared.logits_pending,
            ) {
                Ok(checkpoint) => self.store_checkpoint(request, prepared, checkpoint)?,
                Err(error) => {
                    if self.cache.requires_physical_checkpoint() || !request.images.is_empty() {
                        let error = error.to_string();
                        self.cache.store_unsupported(UnsupportedCheckpoint {
                            identity: &request.run_identity,
                            tier: request.cache_tier,
                            tokens: &request.token_ids,
                            images: &request.images,
                            pages: &prepared.rank_pages[0],
                            pin: request.allow_prefix_pin,
                            logits_pending: prepared.logits_pending,
                            error: &error,
                        })?;
                    } else {
                        self.cache.store_with_logits(
                            &request.run_identity,
                            request.cache_tier,
                            &request.token_ids,
                            &prepared.rank_pages[0],
                            request.allow_prefix_pin,
                            prepared.logits_pending,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        request: &RequestSpec,
        active_slot: &mut Option<GdpSlotHandle>,
        vision: &mut ActiveVision,
        operation: CacheOperation,
        cancellation: &CancellationToken,
    ) -> Result<Prepared> {
        let mut prepared = self.prepare_header(request, active_slot, vision, operation)?;
        let mut offset = prepared.matched_tokens;
        let total = request.token_ids.len();
        loop {
            if cancellation.is_cancelled() {
                self.telemetry.wasted_prefill_tokens = self
                    .telemetry
                    .wasted_prefill_tokens
                    .saturating_add((offset - prepared.matched_tokens) as u64);
                let prompt_tokens = total as u64;
                let cached_tokens = prepared.matched_tokens as u64;
                let cache_hit_ratio = if prompt_tokens == 0 {
                    0.0
                } else {
                    cached_tokens as f32 / prompt_tokens as f32
                };
                return Err(anyhow::Error::new(PrefillCancelled {
                    cached_tokens,
                    cache_hit_ratio,
                }));
            }
            if offset == total {
                break;
            }
            let len = self.prefill_one_chunk(
                request,
                &mut prepared,
                vision,
                offset,
                self.idle_prefill_rows,
            )?;
            offset = offset.saturating_add(len);
            if !cancellation.is_cancelled() {
                self.store_shared_prefix(request, &prepared);
            }
        }
        if total > prepared.matched_tokens && !cancellation.is_cancelled() {
            self.finalize_prefill(request, &prepared, false)?;
        }
        prepared.position = total;
        Ok(prepared)
    }

    fn advance_ranks(
        &mut self,
        prepared: &Prepared,
        position: usize,
        token: u32,
        reprime: bool,
    ) -> Result<()> {
        ensure!(position > 0, "cannot advance without generation logits");
        let slots = [0, 1].map(|rank| slot_for_rank(prepared.slot, rank));
        let pages = [
            page_for_rank(&prepared.rank_pages[0], 0, position)?,
            page_for_rank(&prepared.rank_pages[0], 1, position)?,
        ];
        if reprime {
            self.backend.advance_with_draft_ranks(slots, pages, token)
        } else {
            self.backend.advance_ranks(slots, pages, token)
        }
    }
}

struct ActiveImage {
    layout: VisionPrompt,
    embedding: Zeroizing<Vec<u16>>,
    claim: Option<VisionClaim>,
}

#[derive(Default)]
struct ActiveVision {
    images: Vec<ActiveImage>,
}

impl ActiveVision {
    fn retain(
        &mut self,
        layout: VisionPrompt,
        embedding: Zeroizing<Vec<u16>>,
        claim: Option<VisionClaim>,
    ) {
        self.images.push(ActiveImage {
            layout,
            embedding,
            claim,
        });
    }

    fn overrides(&self, start: usize, end: usize) -> Result<Vec<VisionEmbeddingOverride>> {
        ensure!(start <= end, "invalid vision prefill range");
        let mut overrides = Vec::new();
        for image in &self.images {
            let layout = &image.layout;
            if layout.end <= start || layout.start >= end {
                continue;
            }
            for (row, values) in image
                .embedding
                .chunks_exact(layout.columns * HIDDEN)
                .enumerate()
            {
                let row_start = layout.start + row * layout.stride;
                let first = row_start.max(start);
                let last = (row_start + layout.columns).min(end);
                if first < last {
                    let slice = &values[(first - row_start) * HIDDEN..(last - row_start) * HIDDEN];
                    overrides.push(VisionEmbeddingOverride::new(
                        first - start,
                        Zeroizing::new(slice.to_vec()),
                    )?);
                }
            }
        }
        Ok(overrides)
    }

    fn release(&mut self) -> Result<()> {
        let mut failures = Vec::new();
        for mut image in std::mem::take(&mut self.images) {
            image.embedding.zeroize();
            if let Some(claim) = image.claim.take() {
                match claim.release() {
                    Ok(items) => {
                        for mut item in items {
                            item.bytes.zeroize();
                        }
                    }
                    Err(error) => failures.push(format!("vision claim release failed: {error:#}")),
                }
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            bail!(failures.join("; "))
        }
    }
}

fn embedding_from_payload(
    mut payload: Zeroizing<Vec<u8>>,
    expected_values: usize,
) -> Result<Zeroizing<Vec<u16>>> {
    let expected_bytes = expected_values
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("vision payload length overflow"))?;
    ensure!(
        payload.len() == expected_bytes,
        "vision cache payload length mismatch"
    );
    let mut embedding = Zeroizing::new(Vec::with_capacity(expected_values));
    for &chunk in payload.as_chunks::<2>().0 {
        embedding.push(u16::from_ne_bytes(chunk));
    }
    payload.zeroize();
    Ok(embedding)
}

fn embedding_payload(embedding: &[u16]) -> Result<Zeroizing<Vec<u8>>> {
    let capacity = embedding
        .len()
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("vision payload length overflow"))?;
    let mut payload = Zeroizing::new(Vec::with_capacity(capacity));
    for value in embedding {
        payload.extend_from_slice(&value.to_ne_bytes());
    }
    Ok(payload)
}

impl Drop for ActiveVision {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn with_vision_release<T>(result: Result<T>, vision: &mut ActiveVision) -> Result<T> {
    match (result, vision.release()) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(release)) => Err(anyhow::anyhow!(
            "{error:#}; vision request cleanup failed: {release:#}"
        )),
    }
}

struct Prepared {
    slot: GdpSlotHandle,
    draft_ready: bool,
    suspended_depth: u8,
    rank_pages: [KvPageWindow; 2],
    shared_prefix_at: Option<usize>,
    matched_tokens: usize,
    position: usize,
    logits_pending: bool,
}

impl Prepared {
    fn windows(&self, count: usize) -> Result<[KvPageWindow; 2]> {
        Ok([
            self.rank_pages[0].prefix(count)?,
            self.rank_pages[1].prefix(count)?,
        ])
    }

    fn bounded_depth(&self, position: usize, logits_pending: bool, depth: u8) -> u8 {
        let capacity = self.rank_pages[0].len() * PAGE_TOKENS as usize;
        let available = capacity.saturating_sub(position + 1 + usize::from(!logits_pending));
        available.min(usize::from(depth)) as u8
    }
}

struct DecodeStepInput<'a> {
    request: &'a RequestSpec,
    prepared: &'a Prepared,
    slot_id: u64,
    position: usize,
    last_token: u32,
    logits_pending: bool,
    sampling: &'a SamplingRequest,
    grammar: Option<&'a GrammarState>,
    sequence: u64,
}

fn slot_for_rank(slot: GdpSlotHandle, rank: u32) -> GdpSlotHandle {
    GdpSlotHandle { rank, ..slot }
}

fn pages_for_rank_window(
    pages: &[KvPageHandle],
    rank: u32,
    start_token: usize,
    token_count: usize,
) -> Result<Vec<KvPageHandle>> {
    ensure!(token_count > 0, "page window cannot be empty");
    let first = start_token / PAGE_TOKENS as usize;
    let last = start_token.saturating_add(token_count - 1) / PAGE_TOKENS as usize;
    let selected = pages
        .get(first..=last)
        .ok_or_else(|| anyhow::anyhow!("missing KV page window {first}..={last}"))?;
    Ok(selected
        .iter()
        .map(|page| KvPageHandle { rank, ..*page })
        .collect())
}

fn page_for_rank(pages: &[KvPageHandle], rank: u32, position: usize) -> Result<KvPageHandle> {
    pages
        .get(position / PAGE_TOKENS as usize)
        .map(|page| KvPageHandle { rank, ..*page })
        .ok_or_else(|| anyhow::anyhow!("missing KV page for position {position}"))
}

fn is_resident_unsupported(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.to_string().split(';').all(|part| {
            let text = part.trim().to_ascii_lowercase();
            text.ends_with("status 3") || text.contains("unsupported")
        })
    })
}

fn is_token_event(event: &TokenEvent) -> bool {
    matches!(
        event,
        TokenEvent::Token { .. } | TokenEvent::ReasoningToken { .. }
    )
}

fn event_token_id(event: &TokenEvent) -> Option<u32> {
    match event {
        TokenEvent::Token { token_id, .. } | TokenEvent::ReasoningToken { token_id, .. } => {
            Some(*token_id)
        }
        _ => None,
    }
}

fn record_mtp_telemetry(telemetry: &mut EngineTelemetry, depth: u8, accepted: u8) {
    let hist_idx = usize::from(accepted).min(telemetry.mtp_accept_hist.len() - 1);
    telemetry.mtp_accept_hist[hist_idx] = telemetry.mtp_accept_hist[hist_idx].saturating_add(1);
    let depth_idx = usize::from(depth).min(telemetry.mtp_depth_hist.len() - 1);
    telemetry.mtp_depth_hist[depth_idx] = telemetry.mtp_depth_hist[depth_idx].saturating_add(1);
    for pos in 0..usize::from(depth).min(telemetry.mtp_pos_drafted.len()) {
        if pos <= usize::from(accepted) {
            telemetry.mtp_pos_drafted[pos] = telemetry.mtp_pos_drafted[pos].saturating_add(1);
            if pos < usize::from(accepted) {
                telemetry.mtp_pos_accepted[pos] = telemetry.mtp_pos_accepted[pos].saturating_add(1);
            }
        }
    }
}

fn event_confidence(event: &TokenEvent) -> f32 {
    match event {
        TokenEvent::Token {
            logprob: Some(logprob),
            ..
        } if logprob.is_finite() && *logprob <= 0.0 => logprob.exp(),
        _ => f32::NAN,
    }
}

fn decode_native_event(
    event: TokenEvent,
    tokenizer: Option<&Tokenizer>,
    pending: &mut Vec<u8>,
) -> Result<TokenEvent> {
    match event {
        TokenEvent::Token {
            token_id,
            text,
            logprob,
        } => {
            let text = if text.is_empty() {
                match tokenizer {
                    Some(tok) => {
                        crate::tokenizer::decode_token_incremental(tok, pending, token_id)?
                    }
                    None => text,
                }
            } else {
                text
            };
            Ok(TokenEvent::Token {
                token_id,
                text,
                logprob,
            })
        }
        TokenEvent::ReasoningToken { token_id, text } => {
            let text = if text.is_empty() {
                match tokenizer {
                    Some(tok) => {
                        crate::tokenizer::decode_token_incremental(tok, pending, token_id)?
                    }
                    None => text,
                }
            } else {
                text
            };
            Ok(TokenEvent::ReasoningToken { token_id, text })
        }
        other => Ok(other),
    }
}

fn flush_utf8_pending(pending: &mut Vec<u8>) -> Option<String> {
    if pending.is_empty() {
        return None;
    }
    pending.zeroize();
    Some(String::from(char::REPLACEMENT_CHARACTER))
}

fn ensure_token_parity(rank0: &TokenEvent, rank1: &TokenEvent) -> Result<()> {
    ensure!(
        event_token_id(rank0) == event_token_id(rank1),
        "TP rank token mismatch"
    );
    if let (TokenEvent::Token { logprob: a, .. }, TokenEvent::Token { logprob: b, .. }) =
        (rank0, rank1)
    {
        ensure!(
            a.is_none_or(f32::is_finite) && a.map(f32::to_bits) == b.map(f32::to_bits),
            "TP rank logprob mismatch or nonfinite score"
        );
    }
    ensure!(rank0 == rank1, "TP rank event mismatch");
    Ok(())
}

fn mirrored_rows<T: Zeroize>(
    [primary, peer]: [Vec<T>; 2],
    expected: Option<usize>,
    check: impl Fn(&T, &T) -> Result<()>,
) -> Result<Zeroizing<Vec<T>>> {
    let primary = Zeroizing::new(primary);
    let peer = Zeroizing::new(peer);
    ensure!(
        primary.len() == peer.len() && expected.is_none_or(|n| n == primary.len()),
        "TP rank event length mismatch"
    );
    for (a, b) in primary.iter().zip(peer.iter()) {
        check(a, b)?;
    }
    Ok(primary)
}

fn take_event(event: &mut TokenEvent) -> TokenEvent {
    std::mem::replace(
        event,
        TokenEvent::Error {
            message: String::new(),
            retryable: false,
        },
    )
}

fn run_partition(tenant: &str, run_id: Option<&str>) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tenant.hash(&mut hasher);
    run_id.hash(&mut hasher);
    hasher.finish().max(1)
}

fn terminal_event(event: &TokenEvent) -> bool {
    matches!(event, TokenEvent::Done { .. } | TokenEvent::Error { .. })
}

enum EventSender {
    Api(mpsc::Sender<TokenEvent>),
    Transport(mpsc::Sender<Zeroizing<TokenEvent>>),
}

impl EventSender {
    fn is_closed(&self) -> bool {
        match self {
            Self::Api(sender) => sender.is_closed(),
            Self::Transport(sender) => sender.is_closed(),
        }
    }

    fn flush(
        &self,
        pending: &mut VecDeque<Zeroizing<TokenEvent>>,
        cancellation: &CancellationToken,
    ) -> bool {
        while let Some(event) = pending.pop_front() {
            if cancellation.is_cancelled() && !terminal_event(&event) {
                continue;
            }
            match self.try_send(event) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(event)) => {
                    pending.push_front(event);
                    return false;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    pending.clear();
                    break;
                }
            }
        }
        true
    }

    fn try_send(
        &self,
        mut event: Zeroizing<TokenEvent>,
    ) -> Result<(), mpsc::error::TrySendError<Zeroizing<TokenEvent>>> {
        use mpsc::error::TrySendError;
        let capacity = match self {
            Self::Api(sender) => sender.capacity(),
            Self::Transport(sender) => sender.capacity(),
        };
        if capacity <= 1 && !terminal_event(&event) && !self.is_closed() {
            return Err(TrySendError::Full(event));
        }
        match self {
            Self::Transport(sender) => sender.try_send(event),
            Self::Api(sender) => {
                let value = take_event(&mut event);
                sender.try_send(value).map_err(|error| match error {
                    TrySendError::Full(event) => TrySendError::Full(Zeroizing::new(event)),
                    TrySendError::Closed(event) => TrySendError::Closed(Zeroizing::new(event)),
                })
            }
        }
    }
}

struct PendingDelivery {
    _permit: OwnedSemaphorePermit,
    cancellation: CancellationToken,
    sender: EventSender,
    pending_events: VecDeque<Zeroizing<TokenEvent>>,
}

struct GenerateJob {
    sender: EventSender,
    sampling: SamplingRequest,
    grammar: Option<GrammarState>,
    transformer: StreamTransformer,
    pending_utf8: Zeroizing<Vec<u8>>,
    completion_tokens: u64,
    reasoning_tokens: u64,
    first_token_at: Option<Instant>,
    previous_token_at: Option<Instant>,
    inter_token_total_ms: f64,
    inter_token_count: u64,
    last_token: u32,
    sequence: u64,
}

enum JobKind {
    Generate(Box<GenerateJob>),
    Prewarm {
        reply: mpsc::Sender<Result<PrewarmReport>>,
    },
}

struct ActiveJob {
    _permit: OwnedSemaphorePermit,
    sched_id: u64,
    request: Zeroizing<RequestSpec>,
    cancellation: CancellationToken,
    started: Instant,
    active_slot: Option<GdpSlotHandle>,
    vision: ActiveVision,
    prepared: Option<Prepared>,
    prefill_offset: usize,
    reserved_pages: usize,
    pending_events: VecDeque<Zeroizing<TokenEvent>>,
    kind: JobKind,
}

impl ActiveJob {
    fn is_prewarm(&self) -> bool {
        matches!(self.kind, JobKind::Prewarm { .. })
    }

    fn cancelled(&self) -> bool {
        let closed = match &self.kind {
            JobKind::Generate(job) => job.sender.is_closed(),
            JobKind::Prewarm { reply } => reply.is_closed(),
        };
        if closed {
            self.cancellation.cancel();
        }
        self.cancellation.is_cancelled()
    }

    fn flush_pending_events(&mut self) -> bool {
        match &self.kind {
            JobKind::Generate(job) => job
                .sender
                .flush(&mut self.pending_events, &self.cancellation),
            JobKind::Prewarm { .. } => true,
        }
    }

    fn send_event(&mut self, event: TokenEvent) {
        let event = Zeroizing::new(event);
        let JobKind::Generate(job) = &self.kind else {
            return;
        };
        if !self.pending_events.is_empty() {
            self.pending_events.push_back(event);
            return;
        }
        match job.sender.try_send(event) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(event)) => self.pending_events.push_back(event),
            Err(mpsc::error::TrySendError::Closed(_)) => self.cancellation.cancel(),
        }
    }

    fn retire(self, draining: &mut Vec<PendingDelivery>) {
        if !self.pending_events.is_empty()
            && let JobKind::Generate(job) = self.kind
            && !job.sender.is_closed()
        {
            draining.push(PendingDelivery {
                _permit: self._permit,
                cancellation: self.cancellation,
                sender: job.sender,
                pending_events: self.pending_events,
            });
        }
    }

    fn send_prewarm(&self, result: Result<PrewarmReport>) {
        if let JobKind::Prewarm { reply } = &self.kind {
            let _ = reply.try_send(result);
        }
    }
}

enum ControlReply<T> {
    Send(std::sync::mpsc::SyncSender<Result<T>>),
}

enum SchedulerCommand {
    Submit {
        request: Zeroizing<RequestSpec>,
        cancellation: CancellationToken,
        events: EventSender,
        enqueued_at: Instant,
        permit: OwnedSemaphorePermit,
    },
    Prewarm {
        request: Zeroizing<RequestSpec>,
        cancellation: CancellationToken,
        reply: mpsc::Sender<Result<PrewarmReport>>,
        enqueued_at: Instant,
        permit: OwnedSemaphorePermit,
    },
    BootSelection(ControlReply<Option<(TensorGroup, VisionPlacement, ProgressiveReadyState)>>),
    CompleteBoot {
        group: TensorGroup,
        previous: ProgressiveReadyState,
        report: BootTimingReport,
        reply: ControlReply<ProgressiveReadyState>,
    },
    DeletionTicket {
        identity: RunIdentity,
        reply: ControlReply<u64>,
    },
    RunSequence {
        identity: RunIdentity,
        reply: ControlReply<u64>,
    },
    DeleteRun {
        tenant: String,
        run_id: String,
        conversation_id: Option<String>,
        expected: Option<(u64, u64)>,
        reply: ControlReply<u64>,
    },
    DisconnectRun {
        identity: Zeroizing<RunIdentity>,
        reply: ControlReply<usize>,
    },
    WaitForScrubs(ControlReply<()>),
    PurgeExpired {
        reply: ControlReply<usize>,
    },
    SetTokenizer {
        tokenizer: Arc<Tokenizer>,
        reply: ControlReply<()>,
    },
    SetPowerWatts {
        power_watts: Option<f64>,
    },
}

struct SchedulerMailbox {
    queue: Mutex<VecDeque<SchedulerCommand>>,
    cv: Condvar,
    shutdown: AtomicBool,
}

struct SchedulerStopper {
    mailbox: Arc<SchedulerMailbox>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for SchedulerStopper {
    fn drop(&mut self) {
        {
            let _guard = self
                .mailbox
                .queue
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            self.mailbox.shutdown.store(true, Ordering::Release);
            self.mailbox.cv.notify_all();
        }
        if let Some(worker) = self.worker.take()
            && worker.thread().id() != std::thread::current().id()
            && worker.join().is_err()
        {
            tracing::error!("scheduler thread panicked during shutdown");
        }
    }
}

#[derive(Clone)]
pub struct SharedEngine {
    capacity: Arc<Semaphore>,
    mailbox: Arc<SchedulerMailbox>,
    stopper: Arc<SchedulerStopper>,
    snapshot: Arc<RwLock<HealthSnapshot>>,
    power_bits: Arc<AtomicU64>,
    loader: LoaderHandle,
    boot_lock: Arc<tokio::sync::Mutex<()>>,
}

impl SharedEngine {
    pub fn new(engine: Engine) -> Self {
        Self::with_dispatch_core(engine, None)
    }

    pub fn with_dispatch_core(engine: Engine, core: Option<u32>) -> Self {
        let capacity = Arc::new(Semaphore::new(engine.max_virtual_slots));
        let loader = Arc::clone(&engine.loader);
        let initial_health = engine.health();
        let initial_power = engine.power_watts.map(f64::to_bits).unwrap_or(u64::MAX);
        let mailbox = Arc::new(SchedulerMailbox {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });
        let snapshot = Arc::new(RwLock::new(initial_health));
        let power_bits = Arc::new(AtomicU64::new(initial_power));
        let thread_mailbox = Arc::clone(&mailbox);
        let thread_snapshot = Arc::clone(&snapshot);
        let thread_power = Arc::clone(&power_bits);
        let worker = std::thread::Builder::new()
            .name("perence-sched".into())
            .spawn(move || {
                if let Some(core) = core
                    && !crate::host_runtime::pin_current_thread(core)
                {
                    tracing::warn!(core, "scheduler CPU affinity unavailable");
                }
                run_scheduler_loop(engine, thread_mailbox, thread_snapshot, thread_power)
            })
            .expect("failed to spawn perence-sched thread");
        let stopper = Arc::new(SchedulerStopper {
            mailbox: Arc::clone(&mailbox),
            worker: Some(worker),
        });
        Self {
            capacity,
            mailbox,
            stopper,
            snapshot,
            power_bits,
            loader,
            boot_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    fn reserve_job(&self) -> Result<OwnedSemaphorePermit> {
        self.capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| QueueFull.into())
    }

    fn enqueue(&self, command: SchedulerCommand) -> Result<()> {
        let mut queue = self
            .mailbox
            .queue
            .lock()
            .map_err(|_| anyhow::anyhow!("scheduler queue poisoned"))?;
        queue.push_back(command);
        drop(queue);
        self.mailbox.cv.notify_one();
        Ok(())
    }

    fn call<T: Send + 'static>(
        &self,
        make: impl FnOnce(ControlReply<T>) -> SchedulerCommand,
    ) -> Result<T> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.enqueue(make(ControlReply::Send(tx)))?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("scheduler thread stopped"))?
    }

    pub async fn boot_remaining(&self) -> Result<ProgressiveReadyState> {
        let _guard = self.boot_lock.lock().await;
        loop {
            let ready = self.boot_next_async_locked().await?;
            if ready == ProgressiveReadyState::FullyReady {
                return Ok(ready);
            }
        }
    }

    async fn boot_next_async_locked(&self) -> Result<ProgressiveReadyState> {
        let selection = self.call(SchedulerCommand::BootSelection)?;
        let Some((group, vision, previous)) = selection else {
            return Ok(ProgressiveReadyState::FullyReady);
        };
        let loader = Arc::clone(&self.loader);
        let report = tokio::task::spawn_blocking(move || {
            let mut loader = loader
                .lock()
                .map_err(|_| anyhow::anyhow!("loader lock poisoned"))?;
            loader.load_group(group, vision)
        })
        .await
        .map_err(|error| anyhow::anyhow!("progressive boot task failed: {error}"))??;
        self.call(|reply| SchedulerCommand::CompleteBoot {
            group,
            previous,
            report,
            reply,
        })
    }

    pub fn submit(
        &self,
        request: RequestSpec,
        cancellation: CancellationToken,
    ) -> Result<mpsc::Receiver<TokenEvent>> {
        let (events, receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY + 1);
        self.submit_to(
            Zeroizing::new(request),
            cancellation,
            EventSender::Api(events),
        )?;
        Ok(receiver)
    }

    pub(crate) fn submit_transport(
        &self,
        request: Zeroizing<RequestSpec>,
        cancellation: CancellationToken,
    ) -> Result<mpsc::Receiver<Zeroizing<TokenEvent>>> {
        let (events, receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY + 1);
        self.submit_to(request, cancellation, EventSender::Transport(events))?;
        Ok(receiver)
    }

    fn submit_to(
        &self,
        request: Zeroizing<RequestSpec>,
        cancellation: CancellationToken,
        events: EventSender,
    ) -> Result<()> {
        let permit = self.reserve_job()?;
        self.enqueue(SchedulerCommand::Submit {
            request,
            cancellation,
            events,
            enqueued_at: Instant::now(),
            permit,
        })
    }

    pub fn prewarm(&self, request: RequestSpec) -> Result<mpsc::Receiver<Result<PrewarmReport>>> {
        self.prewarm_with_cancel(request, CancellationToken::new())
    }

    pub fn prewarm_with_cancel(
        &self,
        request: RequestSpec,
        cancellation: CancellationToken,
    ) -> Result<mpsc::Receiver<Result<PrewarmReport>>> {
        let request = Zeroizing::new(request);
        let permit = self.reserve_job()?;
        let (reply, receiver) = mpsc::channel(1);
        self.enqueue(SchedulerCommand::Prewarm {
            request,
            cancellation,
            reply,
            enqueued_at: Instant::now(),
            permit,
        })?;
        Ok(receiver)
    }

    pub fn deletion_ticket(&self, identity: &RunIdentity) -> Result<u64> {
        let identity = identity.clone();
        self.call(|reply| SchedulerCommand::DeletionTicket { identity, reply })
    }

    pub fn delete_run(&self, tenant: &str, run_id: &str) -> Result<u64> {
        let tenant = tenant.to_string();
        let run_id = run_id.to_string();
        self.call(|reply| SchedulerCommand::DeleteRun {
            tenant,
            run_id,
            conversation_id: None,
            expected: None,
            reply,
        })
    }

    pub fn run_sequence(&self, identity: &RunIdentity) -> Result<u64> {
        let identity = identity.clone();
        self.call(|reply| SchedulerCommand::RunSequence { identity, reply })
    }

    pub fn delete_run_if_matches(
        &self,
        tenant: &str,
        run_id: &str,
        expected_sequence: u64,
        expected_ticket: u64,
    ) -> Result<u64> {
        let tenant = tenant.to_string();
        let run_id = run_id.to_string();
        self.call(|reply| SchedulerCommand::DeleteRun {
            tenant,
            run_id,
            conversation_id: None,
            expected: Some((expected_sequence, expected_ticket)),
            reply,
        })
    }

    pub fn delete_run_scoped(&self, identity: &RunIdentity) -> Result<(u64, u64)> {
        let run_id = identity.run_id.as_deref().unwrap_or("");
        let expected_sequence = match identity.expected_run_sequence {
            Some(seq) => seq,
            None => self.run_sequence(identity)?,
        };
        let tenant = identity.tenant.clone();
        let run_id_owned = run_id.to_string();
        let conversation_id = identity.conversation_id.clone();
        let expected_ticket = identity.deletion_generation_ticket;
        let ticket = self.call(|reply| SchedulerCommand::DeleteRun {
            tenant,
            run_id: run_id_owned,
            conversation_id,
            expected: Some((expected_sequence, expected_ticket)),
            reply,
        })?;
        Ok((expected_sequence, ticket))
    }

    pub fn disconnect_run(&self, identity: &RunIdentity) -> Result<usize> {
        let identity = Zeroizing::new(identity.clone());
        self.call(|reply| SchedulerCommand::DisconnectRun { identity, reply })
    }

    pub(crate) fn complete_disconnect(&self, identity: Option<RunIdentity>) -> Result<()> {
        match identity {
            Some(identity) => self.disconnect_run(&Zeroizing::new(identity)).map(|_| ()),
            None => self.call(SchedulerCommand::WaitForScrubs),
        }
    }

    pub fn purge_expired(&self) -> Result<usize> {
        self.call(|reply| SchedulerCommand::PurgeExpired { reply })
    }

    pub fn cache_stats(&self) -> Result<CacheStats> {
        Ok(self.health()?.cache)
    }

    pub fn health(&self) -> Result<HealthSnapshot> {
        let _ = &self.stopper;
        let mut health = self
            .snapshot
            .read()
            .map_err(|_| anyhow::anyhow!("health snapshot poisoned"))?
            .clone();
        let bits = self.power_bits.load(Ordering::Relaxed);
        let power = (bits != u64::MAX).then(|| f64::from_bits(bits));
        health.tokens_per_watt = power
            .filter(|watts| *watts > 0.0)
            .map(|watts| health.tokens_per_second / watts);
        Ok(health)
    }

    pub fn set_power_watts(&self, power_watts: Option<f64>) -> Result<()> {
        let bits = power_watts.map(f64::to_bits).unwrap_or(u64::MAX);
        self.power_bits.store(bits, Ordering::Relaxed);
        self.enqueue(SchedulerCommand::SetPowerWatts { power_watts })
    }

    pub fn set_tokenizer(&self, tokenizer: Arc<Tokenizer>) -> Result<()> {
        self.call(|reply| SchedulerCommand::SetTokenizer { tokenizer, reply })
    }
}

fn reply_send<T>(reply: ControlReply<T>, result: Result<T>) {
    let ControlReply::Send(tx) = reply;
    let _ = tx.send(result);
}

fn job_matches_identity(
    job: &ActiveJob,
    tenant: &str,
    run_id: Option<&str>,
    conversation_id: Option<&str>,
) -> bool {
    if job.request.run_identity.tenant != tenant {
        return false;
    }
    if let Some(expected_run) = run_id
        && job.request.run_identity.run_id.as_deref() != Some(expected_run)
    {
        return false;
    }
    if let Some(expected_conv) = conversation_id
        && job.request.run_identity.conversation_id.as_deref() != Some(expected_conv)
    {
        return false;
    }
    true
}

struct JobFilter<'a> {
    tenant: &'a str,
    run_id: Option<&'a str>,
    conversation_id: Option<&'a str>,
}

fn cancel_matching_jobs(
    engine: &mut Engine,
    scheduler: &mut Scheduler,
    lanes: &mut PriorityLanes<ActiveJob>,
    jobs: &mut BTreeMap<u64, ActiveJob>,
    draining_jobs: &mut Vec<PendingDelivery>,
    filter: JobFilter<'_>,
) {
    lanes.retain_mut(|job| {
        if !job_matches_identity(job, filter.tenant, filter.run_id, filter.conversation_id) {
            return true;
        }
        job.cancellation.cancel();
        if job.is_prewarm() {
            job.send_prewarm(Err(anyhow::anyhow!("prewarm cancelled by run delete")));
        } else {
            job.send_event(TokenEvent::Error {
                message: "run deleted".into(),
                retryable: false,
            });
        }
        false
    });
    let matched: Vec<u64> = jobs
        .iter()
        .filter(|(_, job)| {
            job_matches_identity(job, filter.tenant, filter.run_id, filter.conversation_id)
        })
        .map(|(id, _)| *id)
        .collect();
    for id in matched {
        if let Some(mut job) = jobs.remove(&id) {
            job.cancellation.cancel();
            finish_cancelled_job(engine, &mut job);
            job.retire(draining_jobs);
            let _ = scheduler.complete(id);
        }
    }
}

struct PackedBudget {
    fixed: Option<usize>,
    decode: Duration,
    row_us: u128,
}

impl PackedBudget {
    fn new(value: Option<&str>) -> Self {
        let fixed = (value != Some("auto")).then(|| {
            value
                .and_then(|value| value.parse().ok())
                .filter(|rows| (32..=256).contains(rows))
                .unwrap_or(128)
        });
        Self {
            fixed,
            decode: Duration::ZERO,
            row_us: 400,
        }
    }

    fn limit(&self, maximum: usize, decoding: usize) -> usize {
        if decoding == 0 {
            return maximum;
        }
        maximum.min(self.fixed.unwrap_or_else(|| {
            let available = Duration::from_millis(110).saturating_sub(self.decode);
            (available.as_micros() / self.row_us).clamp(96, 256) as usize
        }))
    }

    fn observe_pack(&mut self, rows: usize, elapsed: Duration) {
        if self.fixed.is_none() && rows >= 64 && !elapsed.is_zero() {
            let measured = (elapsed.as_micros() / rows as u128).clamp(1, 1500);
            self.row_us = (self.row_us * 3 + measured) / 4;
        }
    }

    fn observe_decode(&mut self, elapsed: Duration) {
        self.decode = elapsed;
    }
}

struct PrefillRound<'a> {
    engine: &'a mut Engine,
    scheduler: &'a mut Scheduler,
    jobs: &'a mut BTreeMap<u64, ActiveJob>,
    draining: &'a mut Vec<PendingDelivery>,
}

impl PrefillRound<'_> {
    fn dispatch(&mut self, id: u64, chunk: usize, decoding: usize, now: Instant) {
        let lead = &self.jobs[&id];
        let first = lead.request.token_ids.len();
        let eligible = |job: &ActiveJob| {
            job.prepared.is_none()
                && !job.is_prewarm()
                && job.request.images.is_empty()
                && !job.cancelled()
        };
        let anonymous = |job: &ActiveJob| {
            eligible(job)
                && job.request.run_identity.run_id.is_none()
                && job.request.run_identity.conversation_id.is_none()
        };
        if self.jobs.len() > 1 && anonymous(lead) && self.engine.backend.supports_scrub_batch() {
            let needed = self.jobs.values().filter(|job| anonymous(job)).count();
            if needed > 1
                && let Err(error) = self.engine.reclaim_anonymous_slots(needed)
            {
                let job = self.jobs.remove(&id).expect("prefill lead");
                self.finish(job, Err(error));
                return;
            }
        }
        let mut extra = Vec::new();
        if let Some(limits) = self.engine.backend.prefill_batch_limits()
            && self.engine.config.mode == ParallelMode::Tp2
            && eligible(lead)
            && first <= chunk
            && limits.compatible(first, first)
        {
            let budget = self.engine.packed_budget.limit(limits.max_rows, decoding);
            extra = self.scheduler.pack_prefill(id, budget, now, |other| {
                let candidate = &self.jobs[&other];
                eligible(candidate) && limits.compatible(first, candidate.request.token_ids.len())
            });
        }
        let grouped = !extra.is_empty();
        let mut pending = Vec::with_capacity(extra.len() + 1);
        for id in std::iter::once(id).chain(extra) {
            let mut job = self
                .jobs
                .remove(&id)
                .expect("scheduler references a queued job");
            if job.cancelled() {
                self.finish(job, Ok(()));
                continue;
            }
            if let Err(error) = self.prepare(&mut job, now) {
                self.finish(job, Err(error));
                continue;
            }
            if job.cancelled() || job.prefill_offset == job.request.token_ids.len() {
                self.finish(job, Ok(()));
            } else if grouped && job.prefill_offset > 0 {
                self.jobs.insert(id, job);
            } else {
                pending.push(job);
            }
        }
        let mut i = 0;
        while i < pending.len() {
            if pending[i].cancelled() {
                self.finish(pending.remove(i), Ok(()));
            } else {
                i += 1;
            }
        }
        match pending.len() {
            0 => {}
            1 => {
                let mut job = pending.pop().expect("one pending prefill");
                let limit = if grouped {
                    job.request.token_ids.len()
                } else {
                    chunk
                };
                let result = self.single(&mut job, limit);
                self.finish(job, result);
            }
            _ => self.packed(pending),
        }
    }

    fn prepare(&mut self, job: &mut ActiveJob, now: Instant) -> Result<()> {
        if job.prepared.is_none() {
            let operation = if job.is_prewarm() {
                CacheOperation::Prewarm
            } else {
                CacheOperation::Generate
            };
            let mut prepared = self.engine.prepare_header(
                &job.request,
                &mut job.active_slot,
                &mut job.vision,
                operation,
            )?;
            if job.request.token_ids.len() > PREFIX_INTERVAL / 2
                && !job.is_prewarm()
                && self.engine.cache.supports_shared_prefix_cache()
                && let Some(boundary) = queued_boundary(
                    &job.request,
                    self.jobs
                        .values()
                        .filter(|other| {
                            other.prepared.is_none() && !other.cancelled() && !other.is_prewarm()
                        })
                        .map(|other| &*other.request),
                    prepared.matched_tokens,
                )
                && self.engine.cache.accepts_checkpoint(&job.request, boundary)
            {
                prepared.shared_prefix_at = Some(boundary);
            }
            job.prefill_offset = prepared.matched_tokens;
            if job.prefill_offset > 0 {
                self.scheduler
                    .record_prefill_at(job.sched_id, job.prefill_offset, now)?;
            }
            job.prepared = Some(prepared);
        }
        Ok(())
    }

    fn single(&mut self, job: &mut ActiveJob, limit: usize) -> Result<()> {
        let prepared = job.prepared.as_mut().expect("prefill header");
        let started = Instant::now();
        let len = self.engine.prefill_one_chunk(
            &job.request,
            prepared,
            &job.vision,
            job.prefill_offset,
            limit,
        )?;
        job.prefill_offset += len;
        if !job.cancelled() {
            self.engine
                .store_shared_prefix(&job.request, job.prepared.as_ref().expect("prefill header"));
        }
        let finished = Instant::now();
        self.scheduler
            .observe_prefill(len, finished.duration_since(started));
        self.scheduler
            .record_prefill_at(job.sched_id, len, finished)
    }

    fn packed(&mut self, pending: Vec<ActiveJob>) {
        let rows = pending.iter().map(|job| job.request.token_ids.len()).sum();
        let prompts = pending
            .iter()
            .map(|job| {
                let prepared = job.prepared.as_ref().expect("prefill header");
                let tokens = &job.request.token_ids;
                Ok(PrefillSequence {
                    slots: [0, 1].map(|rank| slot_for_rank(prepared.slot, rank)),
                    pages: prepared.windows(tokens.len().div_ceil(PAGE_TOKENS as usize))?,
                    tokens: Zeroizing::new(tokens.clone()),
                })
            })
            .collect::<Result<Arc<[_]>>>();
        let started = Instant::now();
        if let Err(error) =
            prompts.and_then(|prompts| self.engine.backend.prefill_batch_ranks(prompts))
        {
            for job in pending {
                self.finish(job, Err(anyhow::anyhow!("{error:#}")));
            }
            return;
        }
        let finished = Instant::now();
        let elapsed = finished.duration_since(started);
        self.engine
            .record_prefill_rate(rows, pending.len(), elapsed.as_secs_f64() * 1_000.0);
        self.scheduler.observe_prefill(rows, elapsed);
        (self.engine.callback)(EngineEvent::TpBarrier);
        for mut job in pending {
            let len = job.request.token_ids.len();
            let prepared = job.prepared.as_mut().expect("prefill header");
            self.engine.mark_prefilled(prepared, len, true);
            job.prefill_offset = len;
            let result = self
                .scheduler
                .record_prefill_at(job.sched_id, len, finished);
            self.finish(job, result);
        }
        self.engine
            .packed_budget
            .observe_pack(rows, started.elapsed());
    }

    fn finish(&mut self, mut job: ActiveJob, result: Result<()>) {
        let id = job.sched_id;
        if result.is_ok() && job.cancelled() {
            finish_cancelled_job(self.engine, &mut job);
        } else {
            let done = job.prefill_offset == job.request.token_ids.len();
            let result = result.and_then(|()| {
                if done {
                    self.engine.finalize_prefill(
                        &job.request,
                        job.prepared.as_ref().expect("prefill header"),
                        !job.is_prewarm() && self.scheduler.virtual_slots() > 1,
                    )?;
                }
                Ok(())
            });
            if result.is_ok() && (!done || !job.is_prewarm()) {
                self.jobs.insert(id, job);
                return;
            }
            let matched = job.prepared.as_ref().map_or(0, |p| p.matched_tokens);
            let finished = self.engine.finish_turn(
                &job.request.run_identity,
                job.request.cache_tier,
                job.active_slot,
                !job.request.images.is_empty(),
                result.map(|()| PrewarmReport {
                    matched_tokens: matched,
                    prefilled_tokens: job.prefill_offset.saturating_sub(matched),
                }),
            );
            let finished = with_vision_release(finished, &mut job.vision);
            if job.is_prewarm() {
                job.send_prewarm(finished);
            } else if let Err(error) = finished {
                job.send_event(TokenEvent::Error {
                    message: error.to_string(),
                    retryable: false,
                });
            }
        }
        job.retire(self.draining);
        let _ = self.scheduler.complete(id);
    }
}

fn run_scheduler_loop(
    mut engine: Engine,
    mailbox: Arc<SchedulerMailbox>,
    snapshot: Arc<RwLock<HealthSnapshot>>,
    power_bits: Arc<AtomicU64>,
) {
    let sched_cfg = SchedulerConfig {
        max_virtual_slots: engine.slots.len(),
        max_active_slots: engine.slots.len(),
        ..SchedulerConfig::default()
    };
    let max_wait = sched_cfg.max_wait;
    let max_admitted = sched_cfg.max_active_slots;
    let mut scheduler = Scheduler::new(sched_cfg);
    scheduler.set_interleave_decode(true);
    scheduler.set_idle_prefill_rows(engine.idle_prefill_rows);
    if let Some(rounds) = std::env::var("FLASH422B_DECODE_BURST")
        .ok()
        .and_then(|s| s.parse::<u8>().ok())
    {
        scheduler.set_decode_burst_limit(rounds);
    }
    let mut lanes: PriorityLanes<ActiveJob> = PriorityLanes::new(max_wait);
    let mut jobs: BTreeMap<u64, ActiveJob> = BTreeMap::new();
    let mut draining_jobs: Vec<PendingDelivery> = Vec::new();
    let mut dirty = true;
    let mut backpressured = false;
    let mut rate = ServiceRate::default();

    loop {
        let drained = {
            let mut queue = match mailbox.queue.lock() {
                Ok(guard) => guard,
                Err(_) => break,
            };
            if jobs.is_empty() && lanes.is_empty() && draining_jobs.is_empty() {
                let Ok(guard) = mailbox.cv.wait_while(queue, |commands| {
                    commands.is_empty() && !mailbox.shutdown.load(Ordering::Acquire)
                }) else {
                    break;
                };
                queue = guard;
                if queue.is_empty() {
                    break;
                }
            } else if backpressured
                && queue.is_empty()
                && !mailbox.shutdown.load(Ordering::Acquire)
                && jobs.values().all(|job| !job.pending_events.is_empty())
            {
                if let Ok((guard, _)) = mailbox.cv.wait_timeout(queue, Duration::from_millis(1)) {
                    queue = guard;
                } else {
                    break;
                }
            }
            queue.drain(..).collect::<Vec<_>>()
        };
        backpressured = false;
        let round_started = Instant::now();
        let previous_tokens = engine.telemetry.generated_tokens;

        draining_jobs
            .retain_mut(|job| !job.sender.flush(&mut job.pending_events, &job.cancellation));
        for job in jobs.values_mut() {
            let _ = job.flush_pending_events();
        }

        let mut scrub_waiters = Vec::new();
        let mut disconnect_waiters = Vec::new();
        for command in drained {
            dirty = true;
            match command {
                SchedulerCommand::Submit {
                    request,
                    cancellation,
                    events,
                    enqueued_at,
                    permit,
                } => {
                    let sched_id = NEXT_SCHED_ID.fetch_add(1, Ordering::Relaxed);
                    let validation = request.validate().and_then(|_| {
                        engine.ensure_request_ready(&request)?;
                        let pages = engine.page_requirement(&request, CacheOperation::Generate)?;
                        Ok((SamplingRequest::new(&request)?, pages))
                    });
                    let (sampling, reserved_pages) = match validation {
                        Ok(validated) => validated,
                        Err(error) => {
                            let _ = events.try_send(Zeroizing::new(TokenEvent::Error {
                                message: error.to_string(),
                                retryable: false,
                            }));
                            continue;
                        }
                    };
                    let grammar = Engine::grammar_state_for(&request);
                    let transformer = StreamTransformer::new(
                        request.stop_sequences.clone(),
                        request.reasoning_effort,
                        engine.tokenizer.as_deref(),
                    );
                    let last_token = request.token_ids.last().copied().unwrap_or(0);
                    let priority = request.priority;
                    lanes.push(
                        priority,
                        enqueued_at,
                        ActiveJob {
                            _permit: permit,
                            sched_id,
                            request,
                            cancellation,
                            started: enqueued_at,
                            active_slot: None,
                            vision: ActiveVision::default(),
                            prepared: None,
                            prefill_offset: 0,
                            reserved_pages,
                            pending_events: VecDeque::new(),
                            kind: JobKind::Generate(Box::new(GenerateJob {
                                sender: events,
                                sampling,
                                grammar,
                                transformer,
                                pending_utf8: Zeroizing::new(Vec::with_capacity(8)),
                                completion_tokens: 0,
                                reasoning_tokens: 0,
                                first_token_at: None,
                                previous_token_at: None,
                                inter_token_total_ms: 0.0,
                                inter_token_count: 0,
                                last_token,
                                sequence: 0,
                            })),
                        },
                    );
                }
                SchedulerCommand::Prewarm {
                    request,
                    cancellation,
                    reply,
                    enqueued_at,
                    permit,
                } => {
                    let reserved_pages = match request
                        .validate()
                        .and_then(|_| engine.ensure_request_ready(&request))
                        .and_then(|_| engine.page_requirement(&request, CacheOperation::Prewarm))
                    {
                        Ok(required) => required,
                        Err(error) => {
                            let _ = reply.try_send(Err(error));
                            continue;
                        }
                    };
                    let sched_id = NEXT_SCHED_ID.fetch_add(1, Ordering::Relaxed);
                    let priority = request.priority;
                    lanes.push(
                        priority,
                        enqueued_at,
                        ActiveJob {
                            _permit: permit,
                            sched_id,
                            request,
                            cancellation,
                            started: enqueued_at,
                            active_slot: None,
                            vision: ActiveVision::default(),
                            prepared: None,
                            prefill_offset: 0,
                            reserved_pages,
                            pending_events: VecDeque::new(),
                            kind: JobKind::Prewarm { reply },
                        },
                    );
                }
                SchedulerCommand::BootSelection(reply) => {
                    reply_send(reply, Ok(engine.boot_selection()));
                }
                SchedulerCommand::CompleteBoot {
                    group,
                    previous,
                    report,
                    reply,
                } => {
                    reply_send(reply, engine.complete_boot(group, previous, report));
                }
                SchedulerCommand::DeletionTicket { identity, reply } => {
                    reply_send(reply, engine.deletion_ticket(&identity));
                }
                SchedulerCommand::RunSequence { identity, reply } => {
                    reply_send(reply, engine.run_sequence(&identity));
                }
                SchedulerCommand::DeleteRun {
                    tenant,
                    run_id,
                    conversation_id,
                    expected,
                    reply,
                } => {
                    let result = engine.delete_run_inner(
                        &tenant,
                        &run_id,
                        conversation_id.as_deref(),
                        expected,
                        |engine| {
                            cancel_matching_jobs(
                                engine,
                                &mut scheduler,
                                &mut lanes,
                                &mut jobs,
                                &mut draining_jobs,
                                JobFilter {
                                    tenant: &tenant,
                                    run_id: Some(&run_id),
                                    conversation_id: conversation_id.as_deref(),
                                },
                            )
                        },
                    );
                    reply_send(reply, result);
                }
                SchedulerCommand::DisconnectRun { identity, reply } => {
                    disconnect_waiters.push((identity, reply));
                }
                SchedulerCommand::WaitForScrubs(reply) => scrub_waiters.push(reply),
                SchedulerCommand::PurgeExpired { reply } => {
                    reply_send(reply, engine.purge_expired());
                }
                SchedulerCommand::SetTokenizer { tokenizer, reply } => {
                    engine.set_tokenizer(tokenizer);
                    reply_send(reply, Ok(()));
                }
                SchedulerCommand::SetPowerWatts { power_watts } => {
                    let bits = power_watts.map(f64::to_bits).unwrap_or(u64::MAX);
                    power_bits.store(bits, Ordering::Relaxed);
                    engine.set_power_watts(power_watts);
                }
            }
        }

        let shutting_down = mailbox.shutdown.load(Ordering::Acquire);
        lanes.retain_mut(|job| {
            if shutting_down {
                job.cancellation.cancel();
            }
            if !job.cancelled() {
                return true;
            }
            finish_cancelled_job(&mut engine, job);
            dirty = true;
            false
        });
        let cancelled: Vec<u64> = jobs
            .iter()
            .filter_map(|(&id, job)| {
                if shutting_down {
                    job.cancellation.cancel();
                }
                job.cancelled().then_some(id)
            })
            .collect();
        for id in cancelled {
            if let Some(mut job) = jobs.remove(&id) {
                finish_cancelled_job(&mut engine, &mut job);
                job.retire(&mut draining_jobs);
                let _ = scheduler.complete(id);
                dirty = true;
            }
        }

        for (identity, reply) in disconnect_waiters {
            let in_use = jobs.values().chain(lanes.iter()).any(|job| {
                job.request.run_identity.tenant == identity.tenant
                    && job.request.run_identity.run_id == identity.run_id
                    && job.request.run_identity.conversation_id == identity.conversation_id
                    && job.request.run_identity.deletion_generation_ticket
                        == identity.deletion_generation_ticket
            });
            let result = if in_use {
                Ok(0)
            } else {
                engine.disconnect_run(&identity)
            };
            reply_send(reply, result);
        }
        for reply in scrub_waiters {
            reply_send(reply, engine.cache.wait_for_scrubs());
        }
        if shutting_down {
            break;
        }

        let mut reserved_pages = jobs.values().map(|job| job.reserved_pages).sum::<usize>();
        let kv_total_pages = engine.telemetry.kv_total_pages as usize;
        let now = Instant::now();
        while scheduler.virtual_slots() < max_admitted && reserved_pages < kv_total_pages {
            let free_pages = kv_total_pages - reserved_pages;
            let Some(mut job) = lanes.pop_matching(now, |job| job.reserved_pages <= free_pages)
            else {
                break;
            };
            let wait_ms = now.saturating_duration_since(job.started).as_secs_f64() * 1_000.0;
            engine.telemetry.queue_wait_ms = wait_ms as f32;
            let work = WorkItem::validated(job.sched_id, &job.request, job.started);
            if scheduler.enqueue(work).is_ok() {
                reserved_pages += job.reserved_pages;
                jobs.insert(job.sched_id, job);
                dirty = true;
            } else if job.is_prewarm() {
                job.send_prewarm(Err(anyhow::anyhow!("scheduler queue capacity exceeded")));
            } else {
                job.send_event(TokenEvent::Error {
                    message: "scheduler queue capacity exceeded".into(),
                    retryable: true,
                });
                job.retire(&mut draining_jobs);
            }
        }

        engine.telemetry.queue_depth = lanes.len() as u32;
        engine.telemetry.prefill_tokens_in_flight = scheduler.prefill_in_flight_tokens() as u32;
        let active_decode = jobs
            .values()
            .filter(|job| {
                !job.is_prewarm()
                    && job.pending_events.is_empty()
                    && job.prepared.is_some()
                    && job.prefill_offset >= job.request.token_ids.len()
            })
            .count();

        let action = scheduler.next_action(now, active_decode);
        match action {
            ScheduleAction::Prefill {
                request_id,
                chunk_tokens,
                ..
            } => {
                dirty = true;
                PrefillRound {
                    engine: &mut engine,
                    scheduler: &mut scheduler,
                    jobs: &mut jobs,
                    draining: &mut draining_jobs,
                }
                .dispatch(request_id, chunk_tokens, active_decode, now);
            }
            ScheduleAction::Decode { request_ids } => {
                dirty = true;
                let mut mtp_ready: Vec<(u64, ActiveJob, u8)> = Vec::new();
                let mut sampled_ready: Vec<(u64, ActiveJob)> = Vec::new();
                let mut greedy_ready: Vec<(u64, ActiveJob)> = Vec::new();
                let mut single_ready: Vec<(u64, ActiveJob)> = Vec::new();
                let can_batch_tp2 = engine.config.mode == ParallelMode::Tp2;
                let can_sampled_batch =
                    can_batch_tp2 && engine.backend.supports_decode_batch_sampled();
                let can_greedy_batch = can_batch_tp2 && engine.backend.supports_decode_batch();
                let can_mtp_batch = engine.backend.supports_mtp_batch()
                    && engine.ready.allows_mtp()
                    && engine.config.mtp_max_depth > 0;
                let demand = jobs
                    .values()
                    .filter(|job| {
                        !job.is_prewarm() && job.pending_events.is_empty() && !job.cancelled()
                    })
                    .count();
                let plain_batch =
                    engine.should_batch_plain(request_ids.len(), demand, can_sampled_batch);
                for request_id in request_ids {
                    let Some(mut job) = jobs.remove(&request_id) else {
                        continue;
                    };
                    if !job.pending_events.is_empty() && !job.flush_pending_events() {
                        backpressured = true;
                        jobs.insert(request_id, job);
                        continue;
                    }
                    if job.is_prewarm() {
                        let matched = job.prepared.as_ref().map_or(0, |p| p.matched_tokens);
                        let report = PrewarmReport {
                            matched_tokens: matched,
                            prefilled_tokens: job.request.token_ids.len().saturating_sub(matched),
                        };
                        let finished = engine.finish_turn(
                            &job.request.run_identity,
                            job.request.cache_tier,
                            job.active_slot,
                            !job.request.images.is_empty(),
                            Ok(report),
                        );
                        let finished = with_vision_release(finished, &mut job.vision);
                        job.send_prewarm(finished);
                        let _ = scheduler.complete(request_id);
                        continue;
                    }
                    if job.cancellation.is_cancelled() {
                        single_ready.push((request_id, job));
                        continue;
                    }
                    let missing_draft = engine.config.mtp_max_depth > 0
                        && job
                            .prepared
                            .as_ref()
                            .is_some_and(|prepared| !prepared.draft_ready);
                    if missing_draft && !can_sampled_batch {
                        single_ready.push((request_id, job));
                        continue;
                    }
                    if let Err(error) =
                        engine.adapt_draft(&mut job, plain_batch, can_mtp_batch, demand)
                    {
                        finalize_decode_job(
                            &mut engine,
                            &mut scheduler,
                            &mut jobs,
                            &mut draining_jobs,
                            request_id,
                            job,
                            Err(error),
                        );
                        continue;
                    }
                    if can_mtp_batch
                        && job.request.mtp_depth > 0
                        && engine.allows_mtp_for_request(&job.request)
                        && let Some(prepared) = job.prepared.as_ref()
                        && prepared.logits_pending
                        && prepared.position > 0
                    {
                        let slot_id = u64::from(prepared.slot.slot);
                        if engine.slot_active(prepared.slot) {
                            let spec_paid = engine.other_speculation_paid(slot_id);
                            let plan = engine.mtp.plan(slot_id, spec_paid);
                            let depth = prepared.bounded_depth(
                                prepared.position,
                                true,
                                plan.depth.min(job.request.mtp_depth),
                            );
                            if plan.mode != MtpPlanMode::Plain && depth > 0 {
                                mtp_ready.push((request_id, job, depth));
                                continue;
                            }
                        }
                    }
                    let is_decode_ready = job
                        .prepared
                        .as_ref()
                        .is_some_and(|p| !p.logits_pending && p.position > 0);
                    if can_sampled_batch && is_decode_ready {
                        job.request.mtp_depth = 0;
                        sampled_ready.push((request_id, job));
                    } else if can_greedy_batch
                        && is_decode_ready
                        && job.request.mtp_depth == 0
                        && matches!(
                            &job.kind,
                            JobKind::Generate(state)
                                if state.sampling.greedy && state.grammar.is_none()
                        )
                    {
                        greedy_ready.push((request_id, job));
                    } else {
                        single_ready.push((request_id, job));
                    }
                }
                if mtp_ready.len() == 1 {
                    for (request_id, job, _) in mtp_ready.drain(..) {
                        single_ready.push((request_id, job));
                    }
                }
                if mtp_ready.len() >= 2 {
                    let round_started = Instant::now();
                    let batch_step = (|| -> Result<Zeroizing<Vec<Vec<TokenEvent>>>> {
                        let mut slots0 = Vec::with_capacity(mtp_ready.len());
                        let mut slots1 = Vec::with_capacity(mtp_ready.len());
                        let mut pages0 = Vec::with_capacity(mtp_ready.len());
                        let mut pages1 = Vec::with_capacity(mtp_ready.len());
                        let mut depths = Vec::with_capacity(mtp_ready.len());
                        let mut samplings = Vec::with_capacity(mtp_ready.len());
                        for (_, job, depth) in &mtp_ready {
                            let prepared = job
                                .prepared
                                .as_ref()
                                .ok_or_else(|| anyhow::anyhow!("MTP job missing prepared state"))?;
                            let JobKind::Generate(job_state) = &job.kind else {
                                bail!("non-generate job in MTP batch");
                            };
                            slots0.push(slot_for_rank(prepared.slot, 0));
                            slots1.push(slot_for_rank(prepared.slot, 1));
                            let page_len = (prepared.position + usize::from(*depth))
                                / PAGE_TOKENS as usize
                                + 1;
                            let [rank0, rank1] = prepared.windows(page_len)?;
                            pages0.push(rank0);
                            pages1.push(rank1);
                            depths.push(*depth);
                            samplings.push(engine.sampling_with_mask(
                                &job_state.sampling,
                                job_state.grammar.as_ref(),
                            )?);
                        }
                        let ranks = engine.backend.mtp_batch_ranks_shared(
                            [&slots0, &slots1],
                            [&pages0, &pages1],
                            &depths,
                            &samplings,
                        )?;
                        mirrored_rows(ranks, Some(mtp_ready.len()), |first, second| {
                            ensure!(first.len() == second.len(), "TP MTP event length mismatch");
                            for (a, b) in first.iter().zip(second) {
                                ensure_token_parity(a, b)?;
                            }
                            Ok(())
                        })
                    })();
                    let elapsed_ms = round_started.elapsed().as_secs_f64() * 1_000.0;
                    match batch_step {
                        Ok(mut all_events) => {
                            engine.telemetry.decode_step_ms = elapsed_ms as f32;
                            let mtp_batch_len = mtp_ready.len().max(1) as f64;
                            let per_slot_ms = elapsed_ms / mtp_batch_len;
                            (engine.callback)(EngineEvent::TpBarrier);
                            for ((request_id, mut job, depth), produced) in
                                mtp_ready.into_iter().zip(all_events.iter_mut())
                            {
                                if produced.is_empty() {
                                    single_ready.push((request_id, job));
                                    continue;
                                }
                                let accepted = produced
                                    .iter()
                                    .filter(|event| is_token_event(event))
                                    .count()
                                    .saturating_sub(1)
                                    .min(u8::MAX as usize)
                                    as u8;
                                if accepted > depth {
                                    finalize_decode_job(
                                        &mut engine,
                                        &mut scheduler,
                                        &mut jobs,
                                        &mut draining_jobs,
                                        request_id,
                                        job,
                                        Err(anyhow::anyhow!("MTP accepted count exceeds depth")),
                                    );
                                    continue;
                                }
                                record_mtp_telemetry(&mut engine.telemetry, depth, accepted);
                                let conf0 = produced
                                    .iter()
                                    .find(|event| is_token_event(event))
                                    .map(event_confidence)
                                    .unwrap_or(f32::NAN);
                                let last_conf = produced
                                    .iter()
                                    .rev()
                                    .find(|event| is_token_event(event))
                                    .map(event_confidence)
                                    .unwrap_or(f32::NAN);
                                let (slot_id, next_pos, next_seq, slot_num) = {
                                    let prepared = job.prepared.as_ref().expect("prepared checked");
                                    let JobKind::Generate(job_state) = &job.kind else {
                                        unreachable!()
                                    };
                                    (
                                        u64::from(prepared.slot.slot),
                                        prepared.position.saturating_add(usize::from(accepted) + 1),
                                        job_state.sequence + 1,
                                        prepared.slot.slot,
                                    )
                                };
                                (engine.callback)(EngineEvent::Doorbell {
                                    slot: slot_num,
                                    sequence: next_seq,
                                });
                                let _ = engine.mtp.record_spec(
                                    slot_id,
                                    MtpRound {
                                        depth,
                                        accepted,
                                        round_ms: per_slot_ms,
                                        conf0,
                                        last_conf,
                                        plain_ms: engine.mtp.slot(slot_id).ema_plain_ms,
                                        power_watts: engine.power_watts,
                                    },
                                );
                                engine.paid_spec_slots.insert(slot_id);
                                let done = finish_decode_produced(
                                    &mut engine,
                                    &mut job,
                                    std::mem::take(produced),
                                    next_pos,
                                    true,
                                    next_seq,
                                );
                                finalize_decode_job(
                                    &mut engine,
                                    &mut scheduler,
                                    &mut jobs,
                                    &mut draining_jobs,
                                    request_id,
                                    job,
                                    done,
                                );
                            }
                        }
                        Err(error) => {
                            let message = error.to_string();
                            for (request_id, job, _) in mtp_ready {
                                finalize_decode_job(
                                    &mut engine,
                                    &mut scheduler,
                                    &mut jobs,
                                    &mut draining_jobs,
                                    request_id,
                                    job,
                                    Err(anyhow::anyhow!("{message}")),
                                );
                            }
                        }
                    }
                }
                if sampled_ready.len() == 1 {
                    single_ready.append(&mut sampled_ready);
                }
                if sampled_ready.len() >= 2 {
                    for (_, job) in &mut sampled_ready {
                        if let JobKind::Generate(state) = &mut job.kind {
                            state.sampling.retire_draft = true;
                        }
                        if let Some(prepared) = &mut job.prepared {
                            prepared.draft_ready = false;
                        }
                    }
                    let round_started = Instant::now();
                    let batch_step = (|| -> Result<Zeroizing<Vec<TokenEvent>>> {
                        let mut slots0 = Vec::with_capacity(sampled_ready.len());
                        let mut slots1 = Vec::with_capacity(sampled_ready.len());
                        let mut pages0 = Vec::with_capacity(sampled_ready.len());
                        let mut pages1 = Vec::with_capacity(sampled_ready.len());
                        let mut tokens = Zeroizing::new(Vec::with_capacity(sampled_ready.len()));
                        let mut samplings = Vec::with_capacity(sampled_ready.len());
                        for (_, job) in &sampled_ready {
                            let prepared = job.prepared.as_ref().ok_or_else(|| {
                                anyhow::anyhow!("decode job missing prepared state")
                            })?;
                            let JobKind::Generate(job_state) = &job.kind else {
                                bail!("non-generate job in sampled decode batch");
                            };
                            slots0.push(slot_for_rank(prepared.slot, 0));
                            slots1.push(slot_for_rank(prepared.slot, 1));
                            pages0.push(page_for_rank(
                                &prepared.rank_pages[0],
                                0,
                                prepared.position,
                            )?);
                            pages1.push(page_for_rank(
                                &prepared.rank_pages[0],
                                1,
                                prepared.position,
                            )?);
                            tokens.push(job_state.last_token);
                            samplings.push(engine.sampling_with_mask(
                                &job_state.sampling,
                                job_state.grammar.as_ref(),
                            )?);
                        }
                        let ranks = engine.backend.decode_batch_sampled_ranks(
                            [&slots0, &slots1],
                            [&pages0, &pages1],
                            &tokens,
                            &samplings,
                        )?;
                        mirrored_rows(ranks, Some(sampled_ready.len()), ensure_token_parity)
                    })();
                    let elapsed_ms = round_started.elapsed().as_secs_f64() * 1_000.0;
                    match batch_step {
                        Ok(mut events) => {
                            engine.telemetry.decode_step_ms = elapsed_ms as f32;
                            let sampled_batch_len = sampled_ready.len().max(1) as f64;
                            let per_slot_ms = elapsed_ms / sampled_batch_len;
                            (engine.callback)(EngineEvent::TpBarrier);
                            for ((request_id, mut job), event) in sampled_ready
                                .into_iter()
                                .zip(events.iter_mut().map(take_event))
                            {
                                let (slot_id, next_pos, next_seq, slot_num) = {
                                    let prepared = job.prepared.as_ref().expect("prepared checked");
                                    let JobKind::Generate(job_state) = &job.kind else {
                                        unreachable!()
                                    };
                                    (
                                        u64::from(prepared.slot.slot),
                                        prepared.position.saturating_add(1),
                                        job_state.sequence + 1,
                                        prepared.slot.slot,
                                    )
                                };
                                (engine.callback)(EngineEvent::Doorbell {
                                    slot: slot_num,
                                    sequence: next_seq,
                                });
                                if per_slot_ms > 0.0 {
                                    let _ = engine.mtp.record_plain(
                                        slot_id,
                                        per_slot_ms,
                                        engine.power_watts,
                                    );
                                }
                                let done = finish_decode_produced(
                                    &mut engine,
                                    &mut job,
                                    vec![event],
                                    next_pos,
                                    false,
                                    next_seq,
                                );
                                finalize_decode_job(
                                    &mut engine,
                                    &mut scheduler,
                                    &mut jobs,
                                    &mut draining_jobs,
                                    request_id,
                                    job,
                                    done,
                                );
                            }
                        }
                        Err(error) => {
                            let message = error.to_string();
                            for (request_id, job) in sampled_ready {
                                finalize_decode_job(
                                    &mut engine,
                                    &mut scheduler,
                                    &mut jobs,
                                    &mut draining_jobs,
                                    request_id,
                                    job,
                                    Err(anyhow::anyhow!("{message}")),
                                );
                            }
                        }
                    }
                }
                if greedy_ready.len() == 1 {
                    single_ready.append(&mut greedy_ready);
                }
                if greedy_ready.len() >= 2 {
                    let round_started = Instant::now();
                    let batch_step = (|| -> Result<Zeroizing<Vec<TokenEvent>>> {
                        let mut slots0 = Vec::with_capacity(greedy_ready.len());
                        let mut slots1 = Vec::with_capacity(greedy_ready.len());
                        let mut pages0 = Vec::with_capacity(greedy_ready.len());
                        let mut pages1 = Vec::with_capacity(greedy_ready.len());
                        let mut tokens = Zeroizing::new(Vec::with_capacity(greedy_ready.len()));
                        for (_, job) in &greedy_ready {
                            let prepared = job.prepared.as_ref().ok_or_else(|| {
                                anyhow::anyhow!("decode job missing prepared state")
                            })?;
                            let JobKind::Generate(job_state) = &job.kind else {
                                bail!("non-generate job in decode batch");
                            };
                            slots0.push(slot_for_rank(prepared.slot, 0));
                            slots1.push(slot_for_rank(prepared.slot, 1));
                            pages0.push(page_for_rank(
                                &prepared.rank_pages[0],
                                0,
                                prepared.position,
                            )?);
                            pages1.push(page_for_rank(
                                &prepared.rank_pages[0],
                                1,
                                prepared.position,
                            )?);
                            tokens.push(job_state.last_token);
                        }
                        let ranks = engine.backend.decode_batch_ranks(
                            [&slots0, &slots1],
                            [&pages0, &pages1],
                            &tokens,
                        )?;
                        mirrored_rows(ranks, Some(greedy_ready.len()), ensure_token_parity)
                    })();
                    let elapsed_ms = round_started.elapsed().as_secs_f64() * 1_000.0;
                    match batch_step {
                        Ok(mut events) => {
                            engine.telemetry.decode_step_ms = elapsed_ms as f32;
                            let greedy_batch_len = greedy_ready.len().max(1) as f64;
                            let per_slot_ms = elapsed_ms / greedy_batch_len;
                            (engine.callback)(EngineEvent::TpBarrier);
                            for ((request_id, mut job), event) in greedy_ready
                                .into_iter()
                                .zip(events.iter_mut().map(take_event))
                            {
                                let (slot_id, next_pos, next_seq, slot_num) = {
                                    let prepared = job.prepared.as_ref().expect("prepared checked");
                                    let JobKind::Generate(job_state) = &job.kind else {
                                        unreachable!()
                                    };
                                    (
                                        u64::from(prepared.slot.slot),
                                        prepared.position.saturating_add(1),
                                        job_state.sequence + 1,
                                        prepared.slot.slot,
                                    )
                                };
                                (engine.callback)(EngineEvent::Doorbell {
                                    slot: slot_num,
                                    sequence: next_seq,
                                });
                                if per_slot_ms > 0.0 {
                                    let _ = engine.mtp.record_plain(
                                        slot_id,
                                        per_slot_ms,
                                        engine.power_watts,
                                    );
                                }
                                let done = finish_decode_produced(
                                    &mut engine,
                                    &mut job,
                                    vec![event],
                                    next_pos,
                                    false,
                                    next_seq,
                                );
                                finalize_decode_job(
                                    &mut engine,
                                    &mut scheduler,
                                    &mut jobs,
                                    &mut draining_jobs,
                                    request_id,
                                    job,
                                    done,
                                );
                            }
                        }
                        Err(error) => {
                            let message = error.to_string();
                            for (request_id, job) in greedy_ready {
                                finalize_decode_job(
                                    &mut engine,
                                    &mut scheduler,
                                    &mut jobs,
                                    &mut draining_jobs,
                                    request_id,
                                    job,
                                    Err(anyhow::anyhow!("{message}")),
                                );
                            }
                        }
                    }
                }
                for (request_id, mut job) in single_ready {
                    let done = step_active_decode_job(&mut engine, &mut job);
                    finalize_decode_job(
                        &mut engine,
                        &mut scheduler,
                        &mut jobs,
                        &mut draining_jobs,
                        request_id,
                        job,
                        done,
                    );
                }
                engine.packed_budget.observe_decode(now.elapsed());
            }
            ScheduleAction::SwapOut(directive) => {
                let _ = directive;
            }
            ScheduleAction::Idle => {
                if !draining_jobs.is_empty() {
                    backpressured = true;
                }
            }
        }

        if dirty {
            let generated = engine
                .telemetry
                .generated_tokens
                .saturating_sub(previous_tokens);
            let idle = jobs.is_empty() && lanes.is_empty();
            if (!idle || generated > 0 || rate.started.is_some())
                && let Some(sample) = rate.observe(round_started, Instant::now(), generated, idle)
            {
                engine.tokens_per_second = sample;
            }
            engine.telemetry.kv_used_pages =
                jobs.values().map(|job| job.reserved_pages as u32).sum();
            if let Ok(mut guard) = snapshot.write() {
                *guard = engine.health();
            }
            dirty = false;
        }
    }
}

fn finish_cancelled_job(engine: &mut Engine, job: &mut ActiveJob) {
    job.pending_events.clear();
    engine.scrub_cancelled_slot(job.active_slot);
    let is_prewarm = job.is_prewarm();
    if job.active_slot.is_some() {
        if let Some(prepared) = &job.prepared
            && job.prefill_offset < job.request.token_ids.len()
        {
            engine.telemetry.wasted_prefill_tokens = engine
                .telemetry
                .wasted_prefill_tokens
                .saturating_add(job.prefill_offset.saturating_sub(prepared.matched_tokens) as u64);
        }
        let result = engine.finish_turn(
            &job.request.run_identity,
            job.request.cache_tier,
            job.active_slot,
            !job.request.images.is_empty(),
            Ok(()),
        );
        if let Err(error) = with_vision_release(result, &mut job.vision) {
            if is_prewarm {
                job.send_prewarm(Err(error));
            } else {
                job.send_event(TokenEvent::Error {
                    message: error.to_string(),
                    retryable: false,
                });
            }
            return;
        }
    }
    if is_prewarm {
        job.send_prewarm(Err(anyhow::anyhow!("prewarm cancelled")));
    } else if let JobKind::Generate(job_state) = &job.kind {
        let GenerateJob {
            completion_tokens,
            reasoning_tokens,
            first_token_at,
            inter_token_total_ms,
            inter_token_count,
            ..
        } = job_state.as_ref();
        let prompt_tokens = job.request.token_ids.len() as u64;
        let cached_tokens = job.prepared.as_ref().map_or(0, |p| p.matched_tokens as u64);
        let cache_hit_ratio = if prompt_tokens == 0 {
            0.0
        } else {
            cached_tokens as f32 / prompt_tokens as f32
        };
        job.send_event(TokenEvent::Done {
            finish_reason: FinishReason::Stop,
            usage: TokenUsage {
                prompt_tokens,
                completion_tokens: *completion_tokens,
                total_tokens: prompt_tokens + *completion_tokens,
                reasoning_tokens: *reasoning_tokens,
            },
            cached_tokens,
            cache_hit_ratio,
            ttft_ms: first_token_at
                .map(|first| first.duration_since(job.started).as_secs_f64() * 1_000.0),
            itl_ms: (*inter_token_count > 0)
                .then(|| *inter_token_total_ms / *inter_token_count as f64),
        });
    }
}

fn finalize_decode_job(
    engine: &mut Engine,
    scheduler: &mut Scheduler,
    jobs: &mut BTreeMap<u64, ActiveJob>,
    draining_jobs: &mut Vec<PendingDelivery>,
    request_id: u64,
    mut job: ActiveJob,
    done: Result<bool>,
) {
    match done {
        Ok(false) => {
            let _ = scheduler.record_decode_progress(request_id, Instant::now());
            jobs.insert(request_id, job);
        }
        Ok(true) => {
            job.retire(draining_jobs);
            let _ = scheduler.complete(request_id);
        }
        Err(error) => {
            let finished = engine.finish_turn(
                &job.request.run_identity,
                job.request.cache_tier,
                job.active_slot,
                !job.request.images.is_empty(),
                Err::<(), _>(error),
            );
            let finished = with_vision_release(finished, &mut job.vision);
            if let Err(error) = finished {
                job.send_event(TokenEvent::Error {
                    message: error.to_string(),
                    retryable: false,
                });
                job.retire(draining_jobs);
            }
            let _ = scheduler.complete(request_id);
        }
    }
}

fn step_active_decode_job(engine: &mut Engine, job: &mut ActiveJob) -> Result<bool> {
    if job.cancellation.is_cancelled() {
        finish_cancelled_job(engine, job);
        return Ok(true);
    }
    let prepared = job
        .prepared
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("decode job missing prepared state"))?;
    let slot_id = u64::from(prepared.slot.slot);
    let step_res = match &job.kind {
        JobKind::Generate(job_state) => engine.step_decode(DecodeStepInput {
            request: &job.request,
            prepared,
            slot_id,
            position: prepared.position,
            last_token: job_state.last_token,
            logits_pending: prepared.logits_pending,
            sampling: &job_state.sampling,
            grammar: job_state.grammar.as_ref(),
            sequence: job_state.sequence,
        }),
        JobKind::Prewarm { .. } => return Ok(true),
    };
    let (produced, next_pos, next_pending, next_seq) = step_res?;
    finish_decode_produced(engine, job, produced, next_pos, next_pending, next_seq)
}

fn finish_decode_produced(
    engine: &mut Engine,
    job: &mut ActiveJob,
    produced: Vec<TokenEvent>,
    next_pos: usize,
    next_pending: bool,
    next_seq: u64,
) -> Result<bool> {
    let mut produced = Zeroizing::new(produced);
    if job.cancelled() {
        finish_cancelled_job(engine, job);
        return Ok(true);
    }
    let tokenizer = engine.tokenizer.clone();
    let mut finish_reason = None;
    if let Some(prepared_mut) = job.prepared.as_mut() {
        prepared_mut.position = next_pos;
        prepared_mut.logits_pending = next_pending;
        engine.extend_prompt_lookup(u64::from(prepared_mut.slot.slot), &produced);
    }
    let mut emitted_events = Zeroizing::new(Vec::with_capacity(produced.len()));
    let mut done_event = None;
    if let JobKind::Generate(job_state) = &mut job.kind {
        let GenerateJob {
            sampling,
            grammar,
            transformer,
            pending_utf8,
            completion_tokens,
            reasoning_tokens,
            first_token_at,
            previous_token_at,
            inter_token_total_ms,
            inter_token_count,
            last_token,
            sequence,
            ..
        } = job_state.as_mut();
        *sequence = next_seq;
        for event in produced.iter() {
            let Some(token_id) = event_token_id(event) else {
                continue;
            };
            if engine.eos_token_ids.contains(&token_id) {
                break;
            }
            Engine::advance_token_state(&tokenizer, grammar, sampling, token_id)?;
        }
        for event in produced.iter_mut() {
            if job.cancellation.is_cancelled() || matches!(event, TokenEvent::Done { .. }) {
                finish_reason = Some(FinishReason::Stop);
                break;
            }
            let token_id = event_token_id(event);
            if token_id.is_some_and(|id| engine.eos_token_ids.contains(&id)) {
                finish_reason = Some(FinishReason::Stop);
                break;
            }
            let event = decode_native_event(take_event(event), tokenizer.as_deref(), pending_utf8)?;
            if is_token_event(&event) {
                let now = Instant::now();
                if first_token_at.is_none() {
                    *first_token_at = Some(now);
                }
                if let Some(previous) = *previous_token_at {
                    *inter_token_total_ms += now.duration_since(previous).as_secs_f64() * 1_000.0;
                    *inter_token_count = inter_token_count.saturating_add(1);
                }
                *previous_token_at = Some(now);
                *completion_tokens += 1;
                if let Some(token_id) = token_id {
                    *last_token = token_id;
                }
                engine.telemetry.generated_tokens =
                    engine.telemetry.generated_tokens.saturating_add(1);
            }
            let suppress_empty = tokenizer.is_some()
                && match &event {
                    TokenEvent::Token { text, .. } | TokenEvent::ReasoningToken { text, .. } => {
                        text.is_empty()
                    }
                    _ => false,
                };
            let (events, stopped) = if suppress_empty {
                (Vec::new(), false)
            } else {
                transformer.push(event)
            };
            for emitted in &events {
                if matches!(emitted, TokenEvent::ReasoningToken { .. }) {
                    *reasoning_tokens += 1;
                }
            }
            emitted_events.extend(events);
            if stopped {
                finish_reason = Some(FinishReason::Stop);
                break;
            }
            if *completion_tokens >= u64::from(job.request.max_new_tokens) {
                finish_reason = Some(FinishReason::Length);
                break;
            }
        }
        if let Some(reason) = finish_reason {
            if let Some(flushed) = flush_utf8_pending(pending_utf8) {
                let (events, _) = transformer.push(TokenEvent::Token {
                    token_id: 0,
                    text: flushed,
                    logprob: None,
                });
                for emitted in &events {
                    if matches!(emitted, TokenEvent::ReasoningToken { .. }) {
                        *reasoning_tokens += 1;
                    }
                }
                emitted_events.extend(events);
            }
            let tail = transformer.finish();
            for emitted in &tail {
                if matches!(emitted, TokenEvent::ReasoningToken { .. }) {
                    *reasoning_tokens += 1;
                }
            }
            emitted_events.extend(tail);
            let prompt_tokens = job.request.token_ids.len() as u64;
            let cached_tokens = job.prepared.as_ref().map_or(0, |p| p.matched_tokens as u64);
            let cache_hit_ratio = if prompt_tokens == 0 {
                0.0
            } else {
                cached_tokens as f32 / prompt_tokens as f32
            };
            done_event = Some(TokenEvent::Done {
                finish_reason: reason,
                usage: TokenUsage {
                    prompt_tokens,
                    completion_tokens: *completion_tokens,
                    total_tokens: prompt_tokens + *completion_tokens,
                    reasoning_tokens: *reasoning_tokens,
                },
                cached_tokens,
                cache_hit_ratio,
                ttft_ms: first_token_at
                    .map(|first| first.duration_since(job.started).as_secs_f64() * 1_000.0),
                itl_ms: (*inter_token_count > 0)
                    .then(|| *inter_token_total_ms / *inter_token_count as f64),
            });
        }
    }
    for event in emitted_events.iter_mut() {
        if job.cancellation.is_cancelled() {
            break;
        }
        job.send_event(take_event(event));
    }
    if job.cancelled() {
        finish_cancelled_job(engine, job);
        return Ok(true);
    }
    if let Some(done) = done_event {
        let finished = engine.finish_turn(
            &job.request.run_identity,
            job.request.cache_tier,
            job.active_slot,
            !job.request.images.is_empty(),
            Ok(()),
        );
        let finished = with_vision_release(finished, &mut job.vision);
        if let Err(error) = finished {
            job.send_event(TokenEvent::Error {
                message: error.to_string(),
                retryable: false,
            });
        } else {
            job.send_event(done);
        }
        return Ok(true);
    }
    Ok(false)
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedDelta {
    pub reasoning_content: String,
    pub content: String,
}

impl Zeroize for ParsedDelta {
    fn zeroize(&mut self) {
        self.content.zeroize();
        self.reasoning_content.zeroize();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningState {
    Detecting,
    Reasoning { close_tag: &'static str },
    Content,
}

const REASONING_TAGS: [(&str, &str); 2] = [("[THINK]", "[/THINK]"), ("<think>", "</think>")];

#[derive(Debug, Clone)]
pub struct ReasoningTagParser {
    state: ReasoningState,
    buffer: String,
    remaining_reasoning_tokens: usize,
    budget_exhausted: bool,
}

impl Drop for ReasoningTagParser {
    fn drop(&mut self) {
        self.buffer.zeroize();
    }
}

impl ReasoningTagParser {
    pub fn new(effort: ReasoningEffort) -> Self {
        let remaining_reasoning_tokens = match effort {
            ReasoningEffort::Low => 512,
            ReasoningEffort::Medium => 2_048,
            ReasoningEffort::High => 4_096,
            ReasoningEffort::Max => 16_384,
        };
        Self {
            state: ReasoningState::Detecting,
            buffer: String::new(),
            remaining_reasoning_tokens,
            budget_exhausted: false,
        }
    }

    pub const fn budget_exhausted(&self) -> bool {
        self.budget_exhausted
    }

    pub fn push(&mut self, chunk: &str) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        push_sensitive(&mut self.buffer, chunk);
        loop {
            match self.state {
                ReasoningState::Detecting => {
                    let trimmed = self.buffer.trim_start_matches(char::is_whitespace);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((open, close)) = REASONING_TAGS
                        .iter()
                        .copied()
                        .find(|(open, _)| trimmed.starts_with(open))
                    {
                        let consumed = self.buffer.len() - trimmed.len() + open.len();
                        self.buffer.drain(..consumed);
                        self.state = ReasoningState::Reasoning { close_tag: close };
                        continue;
                    }
                    if REASONING_TAGS
                        .iter()
                        .any(|(open, _)| open.starts_with(trimmed))
                    {
                        break;
                    }
                    delta.content.push_str(&self.buffer);
                    self.buffer.clear();
                    self.state = ReasoningState::Content;
                    break;
                }
                ReasoningState::Reasoning { close_tag } => {
                    if let Some(end) = self.buffer.find(close_tag) {
                        let text = Zeroizing::new(self.buffer[..end].to_string());
                        self.buffer.drain(..end + close_tag.len());
                        self.emit_reasoning(&text, &mut delta);
                        self.state = ReasoningState::Content;
                        continue;
                    }
                    let hold = longest_suffix_prefix(&self.buffer, close_tag);
                    let emit = self.buffer.len() - hold;
                    if emit > 0 {
                        let text = Zeroizing::new(self.buffer[..emit].to_string());
                        self.buffer.drain(..emit);
                        self.emit_reasoning(&text, &mut delta);
                    }
                    break;
                }
                ReasoningState::Content => {
                    delta.content.push_str(&self.buffer);
                    self.buffer.clear();
                    break;
                }
            }
        }
        delta
    }

    pub fn finish(&mut self) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        let buffer = std::mem::take(&mut self.buffer);
        match self.state {
            ReasoningState::Reasoning { .. } => {
                self.emit_reasoning(&Zeroizing::new(buffer), &mut delta)
            }
            ReasoningState::Detecting | ReasoningState::Content => delta.content = buffer,
        }
        delta
    }

    fn emit_reasoning(&mut self, text: &str, delta: &mut ParsedDelta) {
        if text.is_empty() {
            return;
        }
        self.remaining_reasoning_tokens = self.remaining_reasoning_tokens.saturating_sub(1);
        self.budget_exhausted = self.remaining_reasoning_tokens == 0;
        delta.reasoning_content.push_str(text);
    }
}

#[derive(Debug, Clone)]
pub struct StopStringFilter {
    stops: Vec<String>,
    buffer: String,
    matched: bool,
}

impl Drop for StopStringFilter {
    fn drop(&mut self) {
        self.stops.zeroize();
        self.buffer.zeroize();
    }
}

impl StopStringFilter {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|stop| !stop.is_empty()).collect(),
            buffer: String::new(),
            matched: false,
        }
    }

    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.matched {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        push_sensitive(&mut self.buffer, text);
        let earliest = self
            .stops
            .iter()
            .filter_map(|stop| self.buffer.find(stop))
            .min();
        if let Some(end) = earliest {
            let prefix = self.buffer[..end].to_string();
            self.buffer.clear();
            self.matched = true;
            return (prefix, true);
        }
        let hold = self
            .stops
            .iter()
            .map(|stop| longest_suffix_prefix(&self.buffer, stop))
            .max()
            .unwrap_or(0);
        let mut emit = self.buffer.len() - hold;
        while emit > 0 && !self.buffer.is_char_boundary(emit) {
            emit -= 1;
        }
        let prefix = self.buffer[..emit].to_string();
        self.buffer.drain(..emit);
        (prefix, false)
    }

    pub fn finish(&mut self) -> String {
        if self.matched {
            self.buffer.clear();
            String::new()
        } else {
            std::mem::take(&mut self.buffer)
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub name: String,
    pub arguments: String,
    pub completed: bool,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ToolFrameDelta {
    pub content: String,
    pub calls: Vec<ToolCallDelta>,
}

#[derive(Debug, Default, Clone)]
struct ArgStreamState {
    started: bool,
    done: bool,
    is_string: bool,
    offset: usize,
    escaped: bool,
    unicode_buf: String,
    high_surrogate: Option<u16>,
}

impl ArgStreamState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn drain(&mut self, full: &str, complete: bool) -> String {
        if self.done || full.is_empty() {
            return String::new();
        }
        let first = full.as_bytes()[0];
        if !self.started {
            self.started = true;
            self.is_string = first == b'"';
            self.offset = usize::from(self.is_string);
        }
        if self.is_string {
            return self.drain_json_string(full, complete);
        }
        let mut emitted = String::new();
        if first == b'{' || first == b'[' {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut escaped = false;
            let mut end = full.len();
            for (idx, byte) in full.bytes().enumerate() {
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if byte == b'\\' {
                        escaped = true;
                    } else if byte == b'"' {
                        in_str = false;
                    }
                } else {
                    match byte {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                end = idx + 1;
                                self.done = true;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
            let target = if self.done {
                end
            } else {
                let mut safe = full.len();
                while safe > 0 && !full.is_char_boundary(safe) {
                    safe -= 1;
                }
                safe
            };
            if target > self.offset {
                emitted.push_str(&full[self.offset..target]);
                self.offset = target;
            }
        } else if complete {
            let tail = full.get(self.offset..).unwrap_or("").trim();
            emitted.push_str(tail);
            self.offset = full.len();
            self.done = true;
        }
        emitted
    }

    fn drain_json_string(&mut self, full: &str, complete: bool) -> String {
        let mut emitted = String::new();
        let slice = full.get(self.offset..).unwrap_or("");
        let mut consumed = 0usize;
        let mut chars = slice.char_indices();
        while let Some((idx, ch)) = chars.next() {
            let next_pos = idx + ch.len_utf8();
            if !self.unicode_buf.is_empty() {
                if ch.is_ascii_hexdigit() {
                    self.unicode_buf.push(ch);
                    consumed = next_pos;
                    if self.unicode_buf.len() == 4 {
                        if let Ok(unit) = u16::from_str_radix(&self.unicode_buf, 16) {
                            if let Some(high) = self.high_surrogate.take() {
                                if (0xDC00..=0xDFFF).contains(&unit) {
                                    let combined = 0x10000
                                        + ((u32::from(high) - 0xD800) << 10)
                                        + (u32::from(unit) - 0xDC00);
                                    if let Some(decoded) = char::from_u32(combined) {
                                        emitted.push(decoded);
                                    }
                                } else {
                                    emitted.push(char::REPLACEMENT_CHARACTER);
                                    if let Some(decoded) = char::from_u32(u32::from(unit)) {
                                        emitted.push(decoded);
                                    }
                                }
                            } else if (0xD800..=0xDBFF).contains(&unit) {
                                self.high_surrogate = Some(unit);
                            } else if let Some(decoded) = char::from_u32(u32::from(unit)) {
                                emitted.push(decoded);
                            }
                        }
                        self.unicode_buf.clear();
                    }
                    continue;
                }
                self.unicode_buf.clear();
                self.high_surrogate = None;
            }
            if self.escaped {
                self.escaped = false;
                consumed = next_pos;
                if let Some(high) = self.high_surrogate.take()
                    && ch != 'u'
                {
                    let _ = high;
                    emitted.push(char::REPLACEMENT_CHARACTER);
                }
                match ch {
                    '"' => emitted.push('"'),
                    '\\' => emitted.push('\\'),
                    '/' => emitted.push('/'),
                    'b' => emitted.push('\x08'),
                    'f' => emitted.push('\x0c'),
                    'n' => emitted.push('\n'),
                    'r' => emitted.push('\r'),
                    't' => emitted.push('\t'),
                    'u' => {
                        self.unicode_buf.clear();
                        let mut hex_count = 0usize;
                        let mut hex_chars = ['\0'; 4];
                        let mut peek = chars.clone();
                        while hex_count < 4 {
                            let Some((_, hx)) = peek.next() else {
                                break;
                            };
                            if !hx.is_ascii_hexdigit() {
                                break;
                            }
                            hex_chars[hex_count] = hx;
                            hex_count += 1;
                        }
                        if hex_count == 4 {
                            for hx in hex_chars {
                                self.unicode_buf.push(hx);
                            }
                            for _ in 0..4 {
                                if let Some((hidx, hch)) = chars.next() {
                                    consumed = hidx + hch.len_utf8();
                                }
                            }
                            if let Ok(unit) = u16::from_str_radix(&self.unicode_buf, 16) {
                                if let Some(high) = self.high_surrogate.take() {
                                    if (0xDC00..=0xDFFF).contains(&unit) {
                                        let combined = 0x10000
                                            + ((u32::from(high) - 0xD800) << 10)
                                            + (u32::from(unit) - 0xDC00);
                                        if let Some(decoded) = char::from_u32(combined) {
                                            emitted.push(decoded);
                                        }
                                    } else {
                                        emitted.push(char::REPLACEMENT_CHARACTER);
                                        if let Some(decoded) = char::from_u32(u32::from(unit)) {
                                            emitted.push(decoded);
                                        }
                                    }
                                } else if (0xD800..=0xDBFF).contains(&unit) {
                                    self.high_surrogate = Some(unit);
                                } else if let Some(decoded) = char::from_u32(u32::from(unit)) {
                                    emitted.push(decoded);
                                }
                            }
                            self.unicode_buf.clear();
                        } else if !complete {
                            self.escaped = true;
                            consumed = idx;
                            break;
                        } else {
                            emitted.push(char::REPLACEMENT_CHARACTER);
                        }
                    }
                    other => emitted.push(other),
                }
            } else if ch == '\\' {
                self.escaped = true;
                consumed = next_pos;
            } else if ch == '"' {
                if self.high_surrogate.take().is_some() {
                    emitted.push(char::REPLACEMENT_CHARACTER);
                }
                consumed = next_pos;
                self.done = true;
                break;
            } else {
                if self.high_surrogate.take().is_some() {
                    emitted.push(char::REPLACEMENT_CHARACTER);
                }
                emitted.push(ch);
                consumed = next_pos;
            }
        }
        self.offset += consumed;
        if complete {
            self.done = true;
        }
        emitted
    }
}

#[derive(Debug, Default, Clone)]
pub struct ToolCallFramer {
    buffer: String,
    json: String,
    active_tag: Option<ToolTagStyle>,
    streamed_name: Option<String>,
    streamed_any: bool,
    obj_emitted: bool,
    array_cursor: usize,
    in_array: bool,
    arg_stream: ArgStreamState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolTagStyle {
    Xml,
    Mistral,
}

impl Drop for ToolCallFramer {
    fn drop(&mut self) {
        self.buffer.zeroize();
        self.json.zeroize();
        self.streamed_name.zeroize();
        self.arg_stream.unicode_buf.zeroize();
    }
}

impl ToolCallFramer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, text: &str) -> ToolFrameDelta {
        self.push_inner(text, false)
    }

    pub fn push_streaming(&mut self, text: &str) -> ToolFrameDelta {
        self.push_inner(text, true)
    }

    fn push_inner(&mut self, text: &str, streaming: bool) -> ToolFrameDelta {
        let mut delta = ToolFrameDelta::default();
        push_sensitive(&mut self.buffer, text);
        loop {
            match self.active_tag {
                Some(ToolTagStyle::Xml) => {
                    if let Some(end) = self.buffer.find("</tool_call>") {
                        let raw = Zeroizing::new(format!("{}{}", self.json, &self.buffer[..end]));
                        self.buffer.drain(..end + "</tool_call>".len());
                        if streaming {
                            self.flush_object_delta(&raw, true, &mut delta);
                            if !self.obj_emitted {
                                match parse_tool_call(&raw) {
                                    Ok(call) => {
                                        self.streamed_any = true;
                                        delta.calls.push(call);
                                    }
                                    Err(_) if !self.streamed_any => {
                                        delta.content.push_str("<tool_call>");
                                        delta.content.push_str(&raw);
                                        delta.content.push_str("</tool_call>");
                                    }
                                    Err(_) => {}
                                }
                            } else if let Some(name) = self.streamed_name.clone() {
                                delta.calls.push(ToolCallDelta {
                                    name,
                                    arguments: String::new(),
                                    completed: true,
                                });
                            }
                        } else {
                            match parse_tool_call(&raw) {
                                Ok(call) => delta.calls.push(call),
                                Err(_) => {
                                    delta.content.push_str("<tool_call>");
                                    delta.content.push_str(&raw);
                                    delta.content.push_str("</tool_call>");
                                }
                            }
                        }
                        self.reset_active();
                        continue;
                    }
                    let hold = longest_suffix_prefix(&self.buffer, "</tool_call>");
                    let emit = self.buffer.len() - hold;
                    push_sensitive(&mut self.json, &self.buffer[..emit]);
                    self.buffer.drain(..emit);
                    if streaming {
                        let raw = Zeroizing::new(self.json.clone());
                        self.flush_object_delta(&raw, false, &mut delta);
                    }
                    break;
                }
                Some(ToolTagStyle::Mistral) => {
                    push_sensitive(&mut self.json, &self.buffer);
                    self.buffer.clear();
                    if streaming {
                        self.flush_mistral_streaming(&mut delta);
                    }
                    if let Some(consumed) = mistral_json_end(&self.json) {
                        let raw = Zeroizing::new(self.json[..consumed].to_string());
                        let rest = self.json[consumed..].to_string();
                        self.json.clear();
                        self.buffer = rest;
                        if streaming {
                            if !self.streamed_any {
                                match parse_mistral_tool_calls(&raw) {
                                    Ok(calls) => delta.calls.extend(calls),
                                    Err(_) => {
                                        delta.content.push_str("[TOOL_CALLS]");
                                        delta.content.push_str(&raw);
                                    }
                                }
                            }
                        } else {
                            match parse_mistral_tool_calls(&raw) {
                                Ok(calls) => delta.calls.extend(calls),
                                Err(_) => {
                                    delta.content.push_str("[TOOL_CALLS]");
                                    delta.content.push_str(&raw);
                                }
                            }
                        }
                        self.reset_active();
                        continue;
                    }
                    break;
                }
                None => {
                    let xml = self.buffer.find("<tool_call>");
                    let mistral = self.buffer.find("[TOOL_CALLS]");
                    let chosen = match (xml, mistral) {
                        (Some(a), Some(b)) if a <= b => Some((a, "<tool_call>", ToolTagStyle::Xml)),
                        (Some(_), Some(b)) => Some((b, "[TOOL_CALLS]", ToolTagStyle::Mistral)),
                        (Some(a), None) => Some((a, "<tool_call>", ToolTagStyle::Xml)),
                        (None, Some(b)) => Some((b, "[TOOL_CALLS]", ToolTagStyle::Mistral)),
                        (None, None) => None,
                    };
                    if let Some((start, tag, style)) = chosen {
                        delta.content.push_str(&self.buffer[..start]);
                        self.buffer.drain(..start + tag.len());
                        self.reset_active();
                        self.active_tag = Some(style);
                        continue;
                    }
                    let hold = longest_suffix_prefix(&self.buffer, "<tool_call>")
                        .max(longest_suffix_prefix(&self.buffer, "[TOOL_CALLS]"));
                    let mut emit = self.buffer.len() - hold;
                    while emit > 0 && !self.buffer.is_char_boundary(emit) {
                        emit -= 1;
                    }
                    delta.content.push_str(&self.buffer[..emit]);
                    self.buffer.drain(..emit);
                    break;
                }
            }
        }
        delta
    }

    fn flush_mistral_streaming(&mut self, delta: &mut ToolFrameDelta) {
        if !self.in_array && self.array_cursor == 0 {
            let trimmed = self.json.trim_start();
            let leading = self.json.len() - trimmed.len();
            if trimmed.starts_with('[') {
                self.in_array = true;
                self.array_cursor = leading + 1;
            } else if !trimmed.starts_with('{') {
                return;
            } else {
                self.array_cursor = leading;
            }
        }
        loop {
            let snapshot = self.json.clone();
            let Some((obj_start, obj_end, closed)) =
                top_level_object_span(&snapshot, self.array_cursor)
            else {
                break;
            };
            let obj_slice = &snapshot[obj_start..obj_end];
            self.flush_object_delta(obj_slice, closed, delta);
            if !closed {
                break;
            }
            if !self.obj_emitted {
                if let Ok(call) = parse_tool_call(obj_slice) {
                    self.streamed_any = true;
                    delta.calls.push(call);
                }
            } else if let Some(name) = self.streamed_name.clone() {
                delta.calls.push(ToolCallDelta {
                    name,
                    arguments: String::new(),
                    completed: true,
                });
            }
            self.array_cursor = obj_end;
            self.reset_object();
            if !self.in_array {
                break;
            }
        }
    }

    fn flush_object_delta(&mut self, obj: &str, complete: bool, delta: &mut ToolFrameDelta) {
        if self.streamed_name.is_none()
            && let Some(name) = extract_top_level_tool_name(obj)
        {
            self.streamed_name = Some(name);
        }
        let Some(name) = self.streamed_name.clone() else {
            return;
        };
        if let Some(val_start) = find_top_level_json_field(obj, "arguments") {
            let tail = self.arg_stream.drain(&obj[val_start..], complete);
            if !tail.is_empty() {
                self.streamed_any = true;
                self.obj_emitted = true;
                delta.calls.push(ToolCallDelta {
                    name,
                    arguments: tail,
                    completed: complete && self.arg_stream.done,
                });
            }
        }
    }

    fn reset_object(&mut self) {
        self.streamed_name = None;
        self.obj_emitted = false;
        self.arg_stream.reset();
    }

    fn reset_active(&mut self) {
        self.json.clear();
        self.active_tag = None;
        self.streamed_any = false;
        self.array_cursor = 0;
        self.in_array = false;
        self.reset_object();
    }

    pub fn finish(&mut self) -> ToolFrameDelta {
        let mut delta = ToolFrameDelta::default();
        match self.active_tag {
            Some(ToolTagStyle::Xml) => {
                if !self.streamed_any {
                    delta.content.push_str("<tool_call>");
                    delta.content.push_str(&self.json);
                }
            }
            Some(ToolTagStyle::Mistral) if !self.streamed_any => {
                match parse_mistral_tool_calls(&self.json) {
                    Ok(calls) => delta.calls.extend(calls),
                    Err(_) => {
                        delta.content.push_str("[TOOL_CALLS]");
                        delta.content.push_str(&self.json);
                    }
                }
            }
            Some(ToolTagStyle::Mistral) | None => {}
        }
        delta.content.push_str(&self.buffer);
        self.buffer.clear();
        self.reset_active();
        delta
    }
}

fn top_level_object_span(raw: &str, from: usize) -> Option<(usize, usize, bool)> {
    let bytes = raw.as_bytes();
    let mut pos = from;
    while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] != b'{' {
        return None;
    }
    let start = pos;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    while pos < bytes.len() {
        let byte = bytes[pos];
        if in_str {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_str = false;
            }
        } else {
            match byte {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some((start, pos + 1, true));
                    }
                }
                _ => {}
            }
        }
        pos += 1;
    }
    Some((start, raw.len(), false))
}

fn find_top_level_json_field(obj: &str, field: &str) -> Option<usize> {
    let bytes = obj.as_bytes();
    let mut pos = 0usize;
    let mut depth = 0usize;
    while pos < bytes.len() {
        let byte = bytes[pos];
        if byte == b'"' {
            let key_start = pos + 1;
            let mut key_end = key_start;
            let mut escaped = false;
            let mut closed = false;
            while key_end < bytes.len() {
                let kb = bytes[key_end];
                if escaped {
                    escaped = false;
                } else if kb == b'\\' {
                    escaped = true;
                } else if kb == b'"' {
                    closed = true;
                    break;
                }
                key_end += 1;
            }
            if !closed {
                return None;
            }
            if depth == 1 && &obj[key_start..key_end] == field {
                let mut cursor = key_end + 1;
                while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                    cursor += 1;
                }
                if cursor < bytes.len() && bytes[cursor] == b':' {
                    cursor += 1;
                    while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                        cursor += 1;
                    }
                    return (cursor < bytes.len()).then_some(cursor);
                }
                return None;
            }
            pos = key_end + 1;
            continue;
        }
        match byte {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        pos += 1;
    }
    None
}

fn extract_top_level_tool_name(obj: &str) -> Option<String> {
    let val_start = find_top_level_json_field(obj, "name")?;
    let rest = obj.get(val_start..)?.strip_prefix('"')?;
    let mut name = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            match ch {
                '"' => name.push('"'),
                '\\' => name.push('\\'),
                '/' => name.push('/'),
                'n' => name.push('\n'),
                'r' => name.push('\r'),
                't' => name.push('\t'),
                other => name.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return (!name.is_empty()).then_some(name);
        } else {
            name.push(ch);
        }
    }
    None
}

fn mistral_json_end(raw: &str) -> Option<usize> {
    let trimmed = raw.trim_start();
    let leading = raw.len() - trimmed.len();
    let first = *trimmed.as_bytes().first()?;
    let (open_pos, open_ch) = if first == b'[' || first == b'{' {
        (leading, first)
    } else {
        let pos = trimmed.find('{')?;
        (leading + pos, b'{')
    };
    let close_ch = if open_ch == b'[' { b']' } else { b'}' };
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, byte) in raw[open_pos..].bytes().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_str = false;
            }
        } else {
            match byte {
                b'"' => in_str = true,
                b if b == open_ch => depth += 1,
                b if b == close_ch => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(open_pos + idx + 1);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn parse_mistral_tool_calls(raw: &str) -> Result<Vec<ToolCallDelta>> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        let values: Vec<Value> = serde_json::from_str(trimmed)?;
        let mut calls = Vec::with_capacity(values.len());
        for value in values {
            calls.push(parse_tool_value(&value)?);
        }
        return Ok(calls);
    }
    if trimmed.starts_with('{') {
        return Ok(vec![parse_tool_call(trimmed)?]);
    }
    let brace = trimmed
        .find('{')
        .ok_or_else(|| anyhow::anyhow!("Mistral tool call missing JSON arguments"))?;
    let raw_name = trimmed[..brace].trim();
    let name = raw_name.strip_suffix("[ARGS]").unwrap_or(raw_name).trim();
    ensure!(!name.is_empty(), "Mistral tool call missing name");
    let args = trimmed[brace..].trim();
    let _: Value = serde_json::from_str(args)?;
    Ok(vec![ToolCallDelta {
        name: name.to_string(),
        arguments: args.to_string(),
        completed: true,
    }])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum V15Part {
    Text,
    Reasoning,
    Delimiter,
    ToolCall,
}

struct V15Stream {
    think_start: u32,
    think_end: u32,
    tool_calls: u32,
    thinking: bool,
    pending: VecDeque<(V15Part, usize)>,
}

impl V15Stream {
    fn new(tokenizer: &Tokenizer) -> Option<Self> {
        if !tokenizer.has_settings() {
            return None;
        }
        Some(Self {
            think_start: tokenizer.think_start_id()?,
            think_end: tokenizer.think_end_id()?,
            tool_calls: tokenizer.tool_calls_id()?,
            thinking: false,
            pending: VecDeque::new(),
        })
    }

    fn classify(&mut self, id: u32, reasoning: bool) -> V15Part {
        if reasoning {
            V15Part::Reasoning
        } else if id == self.think_start || id == self.think_end {
            self.thinking = id == self.think_start;
            V15Part::Delimiter
        } else if self.thinking {
            V15Part::Reasoning
        } else if id == self.tool_calls {
            V15Part::ToolCall
        } else {
            V15Part::Text
        }
    }

    fn defer(&mut self, part: V15Part, len: usize) {
        if let Some((last, bytes)) = self.pending.back_mut()
            && *last == part
        {
            *bytes += len;
        } else {
            self.pending.push_back((part, len));
        }
    }

    fn take(&mut self, available: usize) -> Option<(V15Part, usize)> {
        if available == 0 {
            return None;
        }
        let (part, bytes) = self.pending.front_mut()?;
        if *bytes <= available {
            return self.pending.pop_front();
        }
        *bytes -= available;
        Some((*part, available))
    }
}

struct StreamTransformer {
    stop: StopStringFilter,
    v15: Option<V15Stream>,
    reasoning: ReasoningTagParser,
    tools: ToolCallFramer,
    next_tool_index: usize,
    active_tool_key: Option<(String, String)>,
}

impl Drop for StreamTransformer {
    fn drop(&mut self) {
        self.active_tool_key.zeroize();
    }
}

impl StreamTransformer {
    fn new(stops: Vec<String>, effort: ReasoningEffort, tokenizer: Option<&Tokenizer>) -> Self {
        Self {
            stop: StopStringFilter::new(stops),
            v15: tokenizer.and_then(V15Stream::new),
            reasoning: ReasoningTagParser::new(effort),
            tools: ToolCallFramer::new(),
            next_tool_index: 0,
            active_tool_key: None,
        }
    }

    fn push(&mut self, event: TokenEvent) -> (Vec<TokenEvent>, bool) {
        let (token_id, text, logprob, reasoning) = match event {
            TokenEvent::Token {
                token_id,
                text,
                logprob,
            } if !text.is_empty() => (token_id, text, logprob, false),
            TokenEvent::ReasoningToken { token_id, text } => {
                if text.is_empty() {
                    return (Vec::new(), false);
                }
                (token_id, text, None, true)
            }
            other => return (vec![other], false),
        };
        if let Some(native) = &mut self.v15 {
            let part = native.classify(token_id, reasoning);
            if self.stop.stops.is_empty() {
                return (self.v15_events(part, token_id, logprob, text), false);
            }
            native.defer(part, text.len());
        }
        let (text, stopped) = self.stop.push(&Zeroizing::new(text));
        let text = Zeroizing::new(text);
        let mut events = if reasoning && self.v15.is_none() {
            self.reasoning_events(token_id, &text)
        } else {
            self.transform_text(token_id, logprob, &text)
        };
        if stopped {
            events.extend(self.finish());
        }
        (events, stopped)
    }

    fn v15_events(
        &mut self,
        part: V15Part,
        token_id: u32,
        logprob: Option<f32>,
        mut text: String,
    ) -> Vec<TokenEvent> {
        match part {
            V15Part::Delimiter => {
                text.zeroize();
                Vec::new()
            }
            V15Part::Reasoning => vec![TokenEvent::ReasoningToken { token_id, text }],
            V15Part::Text if self.tools.active_tag.is_none() => {
                vec![TokenEvent::Token {
                    token_id,
                    text,
                    logprob,
                }]
            }
            V15Part::ToolCall => {
                let tools = self.tools.push_streaming(&Zeroizing::new(text));
                self.tool_events(token_id, logprob, tools)
            }
            V15Part::Text => {
                let text = Zeroizing::new(text);
                let mut events = Vec::new();
                for piece in text.split_inclusive(['}', ']']) {
                    if self.tools.active_tag.is_some() {
                        let tools = self.tools.push_streaming(piece);
                        events.extend(self.tool_events(token_id, logprob, tools));
                    } else {
                        events.push(TokenEvent::Token {
                            token_id,
                            text: piece.into(),
                            logprob,
                        });
                    }
                }
                events
            }
        }
    }

    fn finish(&mut self) -> Vec<TokenEvent> {
        let trailing = Zeroizing::new(self.stop.finish());
        let mut events = self.transform_text(0, None, &trailing);
        let reasoning = Zeroizing::new(self.reasoning.finish());
        let tools = self.tools.push_streaming(&reasoning.content);
        events.extend(self.reasoning_events(0, &reasoning.reasoning_content));
        events.extend(self.tool_events(0, None, tools));
        let tools = self.tools.finish();
        events.extend(self.tool_events(0, None, tools));
        self.active_tool_key = None;
        events
    }

    fn transform_text(
        &mut self,
        token_id: u32,
        logprob: Option<f32>,
        text: &str,
    ) -> Vec<TokenEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.v15.is_some() {
            let mut visible = text;
            let mut events = Vec::new();
            while let Some((part, len)) = self.v15.as_mut().and_then(|v| v.take(visible.len())) {
                let (piece, rest) = visible.split_at(len);
                events.extend(self.v15_events(part, token_id, logprob, piece.into()));
                visible = rest;
            }
            return events;
        }
        let parsed = Zeroizing::new(self.reasoning.push(text));
        let tools = self.tools.push_streaming(&parsed.content);
        let mut events = self.reasoning_events(token_id, &parsed.reasoning_content);
        events.extend(self.tool_events(token_id, logprob, tools));
        events
    }

    fn reasoning_events(&self, token_id: u32, text: &str) -> Vec<TokenEvent> {
        if text.is_empty() {
            Vec::new()
        } else {
            vec![TokenEvent::ReasoningToken {
                token_id,
                text: text.to_string(),
            }]
        }
    }

    fn tool_events(
        &mut self,
        token_id: u32,
        logprob: Option<f32>,
        delta: ToolFrameDelta,
    ) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        if !delta.content.is_empty() {
            self.active_tool_key = None;
            events.push(TokenEvent::Token {
                token_id,
                text: delta.content,
                logprob,
            });
        }
        for call in delta.calls {
            if call.completed && call.arguments.is_empty() {
                self.active_tool_key = None;
                continue;
            }
            let call_id = match &self.active_tool_key {
                Some((active_name, active_id)) if *active_name == call.name => active_id.clone(),
                _ => {
                    let index = self.next_tool_index;
                    self.next_tool_index = self.next_tool_index.saturating_add(1);
                    let sequence = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
                    let id = format!("{index}:{sequence}:{}", call.name);
                    self.active_tool_key = Some((call.name.clone(), id.clone()));
                    id
                }
            };
            events.push(TokenEvent::ToolCallDelta {
                call_id,
                arguments_delta: call.arguments,
            });
            if call.completed {
                self.active_tool_key = None;
            }
        }
        events
    }
}

pub fn split_tool_call_id(call_id: &str) -> Option<(usize, &str)> {
    let (index, rest) = call_id.split_once(':')?;
    let (sequence, name) = rest.split_once(':')?;
    if name.is_empty() {
        return None;
    }
    let index = index.parse().ok()?;
    sequence.parse::<u64>().ok()?;
    Some((index, name))
}

fn parse_tool_value(value: &Value) -> Result<ToolCallDelta> {
    let name = value
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| anyhow::anyhow!("tool call missing name"))?;
    let arguments = value.get("arguments").unwrap_or(&Value::Null);
    let arguments = match arguments {
        Value::String(arguments) => arguments.clone(),
        value => serde_json::to_string(value)?,
    };
    Ok(ToolCallDelta {
        name: name.to_string(),
        arguments,
        completed: true,
    })
}

fn parse_tool_call(raw: &str) -> Result<ToolCallDelta> {
    let value: Value = serde_json::from_str(raw)?;
    parse_tool_value(&value)
}

fn longest_suffix_prefix(haystack: &str, needle: &str) -> usize {
    let maximum = needle.len().saturating_sub(1).min(haystack.len());
    for length in (1..=maximum).rev() {
        let start = haystack.len() - length;
        if haystack.is_char_boundary(start) && needle.starts_with(&haystack[start..]) {
            return length;
        }
    }
    0
}

pub const fn cache_tier_name(tier: CacheTier) -> &'static str {
    match tier {
        CacheTier::TrueZdr => "true-zdr",
        CacheTier::ZdrBlindRam => "zdr-blind-ram",
        CacheTier::Standard => "standard",
    }
}

pub fn parse_cache_tier(value: &str) -> Result<CacheTier> {
    let normalized = value.trim().to_ascii_lowercase().replace(['_', ' '], "-");
    match normalized.as_str() {
        "true-zdr" | "truezdr" => Ok(CacheTier::TrueZdr),
        "zdr-blind-ram" | "zdrblindram" => Ok(CacheTier::ZdrBlindRam),
        "standard" => Ok(CacheTier::Standard),
        _ => bail!("unknown cache tier: {value}"),
    }
}

#[derive(Default)]
pub(crate) struct CacheDirectives {
    tier: Option<CacheTier>,
    no_store: bool,
}

impl CacheDirectives {
    pub(crate) fn parse(headers: &[(String, String)], body: Option<&Value>) -> Result<Self> {
        let mut policy = Self::default();
        for (name, value) in headers {
            if name.eq_ignore_ascii_case("cache-control") {
                policy.no_store |= value
                    .split(',')
                    .any(|v| v.trim().eq_ignore_ascii_case("no-store"));
            } else if name.eq_ignore_ascii_case("x-perence-zdr") {
                if parse_bool(value).map_err(|_| anyhow::anyhow!("invalid x-perence-zdr"))? {
                    policy.set_tier("true-zdr")?;
                }
            } else if name.eq_ignore_ascii_case("no_store")
                || name.eq_ignore_ascii_case("x-no-store")
                || name.eq_ignore_ascii_case("x-perence-no-store")
            {
                policy.no_store |=
                    parse_bool(value).map_err(|_| anyhow::anyhow!("invalid no-store header"))?;
            } else if name.eq_ignore_ascii_case("x-cache-tier")
                || name.eq_ignore_ascii_case("x-perence-cache-tier")
            {
                policy.set_tier(value)?;
            }
        }
        if let Some(fields) = body.and_then(Value::as_object) {
            policy.merge_fields(fields)?;
        }
        Ok(policy)
    }

    fn set_tier(&mut self, value: &str) -> Result<()> {
        let tier = parse_cache_tier(value).map_err(|_| anyhow::anyhow!("invalid cache tier"))?;
        ensure!(
            self.tier.is_none_or(|other| other == tier),
            "conflicting cache tiers"
        );
        self.tier = Some(tier);
        Ok(())
    }

    pub(crate) fn merge_fields(&mut self, fields: &serde_json::Map<String, Value>) -> Result<()> {
        for (name, value) in fields {
            if name.eq_ignore_ascii_case("cache_tier") {
                self.set_tier(value.as_str().context("cache_tier must be a string")?)?;
            } else if name.eq_ignore_ascii_case("no_store") {
                self.no_store |= value.as_bool().context("no_store must be a boolean")?;
            } else if name.eq_ignore_ascii_case("store") {
                self.no_store |= !value.as_bool().context("store must be a boolean")?;
            }
        }
        Ok(())
    }

    fn denied(&self) -> bool {
        self.no_store || self.tier == Some(CacheTier::TrueZdr)
    }

    pub(crate) fn apply(
        &self,
        fields: &mut serde_json::Map<String, Value>,
        default: Option<CacheTier>,
    ) {
        let tier = self.tier.or_else(|| {
            default.map(|fallback| {
                if self.no_store && fallback == CacheTier::Standard {
                    CacheTier::TrueZdr
                } else {
                    fallback
                }
            })
        });
        if let Some(tier) = tier {
            fields
                .entry("cache_tier")
                .or_insert_with(|| Value::String(cache_tier_name(tier).into()));
        }
        if self.denied() || tier == Some(CacheTier::TrueZdr) {
            fields.insert("no_store".into(), Value::Bool(true));
        }
    }
}

pub(crate) fn parse_cache_mode(
    headers: &[(String, String)],
    body: Option<&Value>,
) -> Result<(CacheTier, bool)> {
    let header = |name: &str| {
        headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    };
    if let Some(cache_key) = header("x-perence-cache-key") {
        ensure!(
            !cache_key.is_empty()
                && cache_key.len() <= 256
                && cache_key.trim() == cache_key
                && !cache_key.chars().any(char::is_control),
            "invalid x-perence-cache-key"
        );
    }
    if let Some(cache_turn) = header("x-perence-cache-turn") {
        let _: u64 = cache_turn.parse()?;
    }
    if let Some(final_turn) = header("x-perence-final-turn") {
        let _ = parse_bool(final_turn)?;
    }
    let policy = CacheDirectives::parse(headers, body)?;
    let no_store = policy.denied();
    let tier = policy.tier.unwrap_or(if no_store {
        CacheTier::TrueZdr
    } else {
        CacheTier::Standard
    });
    if no_store && tier == CacheTier::Standard {
        bail!("no-store requests require a ZDR cache tier");
    }
    Ok((tier, no_store))
}

pub fn parse_cache_policy(
    headers: &[(String, String)],
    body: Option<&Value>,
) -> Result<(CacheTier, RunIdentity)> {
    let header = |name: &str| {
        headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    };
    let body_string = |key: &str| body.and_then(|body| body.get(key)).and_then(Value::as_str);
    let (tier, no_store) = parse_cache_mode(headers, body)?;
    let authenticated = header(AUTHENTICATED_TENANT_HEADER);
    if let Some(tenant) = authenticated {
        ensure!(
            header("x-tenant-id")
                .or_else(|| header("x-perence-tenant-id"))
                .is_none_or(|claimed| claimed == tenant),
            "caller tenant does not match authenticated identity"
        );
        ensure!(
            body_string("tenant_id").is_none_or(|claimed| claimed == tenant),
            "body tenant does not match authenticated identity"
        );
    }
    let tenant = authenticated
        .or_else(|| header("x-tenant-id"))
        .or_else(|| header("x-perence-tenant-id"))
        .or_else(|| body_string("tenant_id"))
        .unwrap_or("anonymous");
    let run_id = header("x-run-id")
        .or_else(|| header("x-perence-run-id"))
        .or_else(|| body_string("run_id"));
    let conversation_header =
        header("x-conversation-id").or_else(|| header("x-perence-conversation-id"));
    let conversation_body = body_string("conversation_id");
    if let (Some(header), Some(body)) = (conversation_header, conversation_body) {
        ensure!(header == body, "conflicting conversation identifiers");
    }
    let conversation_id = conversation_header.or(conversation_body);
    let ticket_header = header("x-deletion-generation-ticket")
        .or_else(|| header("x-perence-deletion-generation-ticket"))
        .or_else(|| header("deletion_generation_ticket"));
    let ticket_body = body
        .and_then(|body| body.get("deletion_generation_ticket"))
        .and_then(|value| {
            value
                .as_str()
                .map(str::to_string)
                .or_else(|| value.as_u64().map(|value| value.to_string()))
        });
    let deletion_generation_ticket = match (ticket_header, ticket_body.as_deref()) {
        (Some(header), Some(body)) => {
            ensure!(header == body, "conflicting deletion generation tickets");
            header.parse()?
        }
        (Some(value), None) | (None, Some(value)) => value.parse()?,
        (None, None) => 0,
    };
    let sequence_header = header("x-expected-run-sequence")
        .or_else(|| header("x-perence-expected-run-sequence"))
        .or_else(|| header("expected_run_sequence"));
    let sequence_body = body
        .and_then(|body| body.get("expected_run_sequence"))
        .and_then(|value| {
            value
                .as_str()
                .map(str::to_string)
                .or_else(|| value.as_u64().map(|value| value.to_string()))
        });
    let expected_run_sequence = match (sequence_header, sequence_body.as_deref()) {
        (Some(header), Some(body)) => {
            ensure!(header == body, "conflicting expected run sequences");
            Some(header.parse()?)
        }
        (Some(value), None) | (None, Some(value)) => Some(value.parse()?),
        (None, None) => None,
    };
    let mut identity = RunIdentity {
        tenant: tenant.to_string(),
        run_id: run_id.map(str::to_string),
        conversation_id: conversation_id.map(str::to_string),
        deletion_generation_ticket,
        expected_run_sequence,
        no_store,
    };
    if let Err(error) = identity.validate() {
        identity.zeroize();
        return Err(error);
    }
    Ok((tier, identity))
}

fn parse_bool(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("invalid boolean: {value}"),
    }
}
