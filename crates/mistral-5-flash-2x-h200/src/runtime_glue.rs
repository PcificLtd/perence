use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::fd::AsRawFd;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use crate::cache::{
    CacheAccounting, CacheScope, CheckpointId, CheckpointReason, GdpCheckpointId, LeaseTier,
    LookupPolicy, PageAccess, PrefixIdentity, RADIX_PAGE_TOKENS, RunAdmission, RunLease, ScrubPlan,
    TempMeterSnapshot, Temperature, UnifiedCache, VisionClaim, VisionDeviceBuffers, VisionKey,
    VisionLookup, WaitState,
};
use crate::contracts::{
    BootTemperature, BootTimingReport, CacheTier, GdpSlotHandle, ImageInput, KvPageHandle,
    PhysicalCheckpoint, ProgressiveReadyState, RankSnapshot, RunIdentity, VisionPlacement,
    vision_prefix_identity,
};
use crate::engine::{
    CachePort, CacheStats, LoaderPort, PhysicalPrefixLookup, PhysicalStore,
    PrefixLookup as EnginePrefixLookup, UnsupportedCheckpoint,
};
#[cfg(all(target_os = "linux", feature = "io-uring"))]
use crate::loader::IoUring;
use crate::loader::{
    ArenaHandle, BootOptions, DmaSink, GdsCuFile, GdsReadKind, MemoryRegistrar, PreadDirect,
    ProgressiveSession, ReadBackend, RuntimeBouncePool, WarmBootReport, plan_group_chunks,
};
use crate::model_config::{DraftKvPrecision, ParallelMode, PrecisionProfile, TensorGroup};
use crate::mxfp4::KvDtype;
use crate::ncbin::{self, NcbinManifest};
use crate::weight_keeper::{
    AllocationHandle, UnixKeeperClient, WeightImport, WeightKeeperClient, WeightKeeperManifest,
};

fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex
        .lock()
        .map_err(|_| anyhow!("runtime glue lock poisoned"))
}

fn lock_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

#[derive(Clone, Copy, Debug)]
pub struct CacheGlueConfig {
    pub weights_fingerprint: [u8; 32],
    pub precision: PrecisionProfile,
    pub parallel_mode: ParallelMode,
    pub kv_dtype: KvDtype,
    pub draft_kv_precision: DraftKvPrecision,
    pub max_virtual_slots: u32,
}

impl Default for CacheGlueConfig {
    fn default() -> Self {
        Self {
            weights_fingerprint: [0; 32],
            precision: PrecisionProfile::Baseline,
            parallel_mode: ParallelMode::Tp2,
            kv_dtype: KvDtype::Fp8E4M3,
            draft_kv_precision: DraftKvPrecision::Fp8,
            max_virtual_slots: 256,
        }
    }
}

impl CacheGlueConfig {
    fn shared_checkpoint_bytes(&self, tokens: usize, depth: u8) -> u64 {
        use crate::model_config::{HIDDEN, MAX_POS, PAGE_TOKENS, VOCAB, VramBudget};
        const SWAP_HEADER_BYTES: u64 = 96;
        const PAGE_REF_BYTES: u64 = 24;
        if tokens > MAX_POS {
            return u64::MAX;
        }
        let count = tokens as u64;
        let budget = VramBudget::new(self.precision, self.parallel_mode)
            .with_kv_dtype(self.kv_dtype)
            .with_draft_kv_precision(self.draft_kv_precision);
        let Ok(active) = budget.active_sequence_bytes(count, depth) else {
            return u64::MAX;
        };
        let metadata = SWAP_HEADER_BYTES + count.div_ceil(PAGE_TOKENS) * PAGE_REF_BYTES;
        let hidden_and_logits = (2 * HIDDEN * size_of::<u16>() + VOCAB * size_of::<f32>()) as u64;
        2 * (metadata + active + hidden_and_logits) + count * size_of::<u32>() as u64
    }

    pub fn from_manifest(manifest: &NcbinManifest, max_virtual_slots: u32) -> Result<Self> {
        ensure!(
            manifest.weights_fingerprint.len() == 64,
            "invalid weights fingerprint length"
        );
        let mut weights_fingerprint = [0u8; 32];
        for (index, byte) in weights_fingerprint.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&manifest.weights_fingerprint[index * 2..index * 2 + 2], 16)
                .context("invalid weights fingerprint")?;
        }
        Ok(Self {
            weights_fingerprint,
            precision: manifest.precision_profile,
            parallel_mode: manifest.parallel_mode,
            max_virtual_slots,
            ..Self::default()
        })
    }
}

#[derive(Clone, Debug)]
pub struct DetailedPrefixLookup {
    pub lookup: EnginePrefixLookup,
    pub checkpoint: Option<CheckpointId>,
    pub scrub_plan: Option<ScrubPlan>,
    pub logits_pending: bool,
    pub physical: Option<PhysicalCheckpoint>,
    pub restore_error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RuntimeCacheStats {
    pub stats: CacheStats,
    pub hit_ratio: f64,
    pub meter: TempMeterSnapshot,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RuntimeCheckpointState {
    pub stored: Vec<CheckpointManifest>,
    pub pending: bool,
    pub attachments: bool,
    pub stores: u64,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct RunKey {
    scope: CacheScope,
    conversation: String,
}

impl Drop for RunKey {
    fn drop(&mut self) {
        self.conversation.zeroize();
    }
}

impl RunKey {
    fn from_identity(identity: &RunIdentity) -> Result<Self> {
        Ok(Self {
            scope: CacheScope::from_identity(identity)?,
            conversation: conversation_id(identity),
        })
    }

    fn from_lease(lease: &RunLease, conversation: &str) -> Self {
        Self {
            scope: lease.scope.clone(),
            conversation: conversation.to_string(),
        }
    }
}

fn conversation_id(identity: &RunIdentity) -> String {
    let tenant = identity.tenant.as_str();
    match (
        identity.run_id.as_deref(),
        identity.conversation_id.as_deref(),
    ) {
        (_, Some("")) | (None, None) => String::new(),
        (Some(run), None) => [&tenant.len().to_string(), ":", tenant, ":run:", run].concat(),
        (None, Some(id)) => [&tenant.len().to_string(), ":", tenant, ":chat:", id].concat(),
        (Some(run), Some(id)) => [
            &tenant.len().to_string(),
            ":",
            tenant,
            ":pair:",
            &run.len().to_string(),
            ":",
            run,
            ":",
            id,
        ]
        .concat(),
    }
}

fn effective_identity(identity: &RunIdentity) -> Result<Option<RunIdentity>> {
    if identity.run_id.is_none() && identity.conversation_id.is_none() {
        return Ok(None);
    }
    identity.validate()?;
    Ok(Some(identity.clone()))
}

#[derive(Clone)]
struct RunState {
    sequence: u64,
    ticket: u64,
    lease: Option<RunLease>,
    raw_run_id: Option<String>,
    raw_conversation_id: Option<String>,
    scope: Option<CacheScope>,
}

impl Drop for RunState {
    fn drop(&mut self) {
        self.raw_run_id.zeroize();
        self.raw_conversation_id.zeroize();
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub checkpoint: CheckpointId,
    pub gdp_checkpoint: GdpCheckpointId,
    pub position: u64,
    pub logits_pending: bool,
    pub tokens: Vec<u32>,
    pub pages: Vec<KvPageHandle>,
    pub slot: GdpSlotHandle,
    pub cache_pages: Vec<KvPageHandle>,
    pub cache_slot: GdpSlotHandle,
    #[serde(default)]
    pub physical: Option<PhysicalCheckpoint>,
    #[serde(default)]
    pub accounting: CacheAccounting,
    #[serde(default)]
    pub restore_error: Option<String>,
    #[serde(default)]
    pub quarantined: bool,
}

impl Drop for CheckpointManifest {
    fn drop(&mut self) {
        self.tokens.zeroize();
    }
}

const MANIFEST_BIN_MAGIC: &[u8; 8] = b"NCKM0001";
const MANIFEST_BIN_HEADER_FIXED_BYTES: usize = 8 + 4 + 4 + 8 + 1 + 8 + 8;

fn physical_digest(physical: &PhysicalCheckpoint) -> String {
    let mut hasher = Sha256::new();
    hasher.update(physical.format.to_le_bytes());
    hasher.update(physical.position.to_le_bytes());
    hasher.update([u8::from(physical.logits_pending)]);
    hasher.update((physical.ranks[0].len() as u64).to_le_bytes());
    hasher.update((physical.ranks[1].len() as u64).to_le_bytes());
    hasher.update(physical.ranks[0].as_slice());
    hasher.update(physical.ranks[1].as_slice());
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn manifest_header_json(manifest: &CheckpointManifest) -> Result<Zeroizing<Vec<u8>>> {
    let header = CheckpointManifest {
        checkpoint: manifest.checkpoint,
        gdp_checkpoint: manifest.gdp_checkpoint,
        position: manifest.position,
        logits_pending: manifest.logits_pending,
        tokens: manifest.tokens.clone(),
        pages: manifest.pages.clone(),
        slot: manifest.slot,
        cache_pages: manifest.cache_pages.clone(),
        cache_slot: manifest.cache_slot,
        physical: None,
        accounting: manifest.accounting.clone(),
        restore_error: manifest.restore_error.clone(),
        quarantined: manifest.quarantined,
    };
    Ok(Zeroizing::new(serde_json::to_vec(&header)?))
}

pub(crate) fn encode_checkpoint_manifest(
    manifest: &mut CheckpointManifest,
    base_accounting: &CacheAccounting,
    tier: CacheTier,
    predict_accounting: bool,
) -> Result<Zeroizing<Vec<u8>>> {
    let Some(physical) = manifest.physical.as_ref() else {
        let mut payload = Zeroizing::new(serde_json::to_vec(manifest)?);
        if predict_accounting {
            for _ in 0..4 {
                let mut predicted = base_accounting.clone();
                match tier {
                    CacheTier::Standard => {
                        let added = payload.len() as u64;
                        predicted.pager_host_bytes =
                            predicted.pager_host_bytes.saturating_add(added);
                        predicted.aggregate_physical_bytes =
                            predicted.aggregate_physical_bytes.saturating_add(added);
                        predicted.deduplicated_logical_bytes =
                            predicted.deduplicated_logical_bytes.saturating_add(added);
                    }
                    CacheTier::ZdrBlindRam => {
                        let added = (payload.len() as u64).saturating_add(16);
                        predicted.blind_ram_bytes = predicted.blind_ram_bytes.saturating_add(added);
                        predicted.aggregate_physical_bytes =
                            predicted.aggregate_physical_bytes.saturating_add(added);
                    }
                    CacheTier::TrueZdr => bail!("TrueZDR cannot store a prefix"),
                }
                manifest.accounting = predicted;
                let next = Zeroizing::new(serde_json::to_vec(manifest)?);
                if next.len() == payload.len() {
                    payload = next;
                    break;
                }
                payload = next;
            }
        }
        return Ok(payload);
    };
    let tail_len = physical.ranks[0]
        .len()
        .checked_add(physical.ranks[1].len())
        .context("physical checkpoint size overflow")?;
    let mut header_json = manifest_header_json(manifest)?;
    let mut total_len = MANIFEST_BIN_HEADER_FIXED_BYTES
        .checked_add(header_json.len())
        .and_then(|len| len.checked_add(tail_len))
        .context("checkpoint manifest size overflow")?;
    if predict_accounting {
        for _ in 0..4 {
            let mut predicted = base_accounting.clone();
            match tier {
                CacheTier::Standard => {
                    let added = total_len as u64;
                    predicted.pager_host_bytes = predicted.pager_host_bytes.saturating_add(added);
                    predicted.aggregate_physical_bytes =
                        predicted.aggregate_physical_bytes.saturating_add(added);
                    predicted.deduplicated_logical_bytes =
                        predicted.deduplicated_logical_bytes.saturating_add(added);
                }
                CacheTier::ZdrBlindRam => {
                    let added = (total_len as u64).saturating_add(16);
                    predicted.blind_ram_bytes = predicted.blind_ram_bytes.saturating_add(added);
                    predicted.aggregate_physical_bytes =
                        predicted.aggregate_physical_bytes.saturating_add(added);
                }
                CacheTier::TrueZdr => bail!("TrueZDR cannot store a prefix"),
            }
            manifest.accounting = predicted;
            let next_header = manifest_header_json(manifest)?;
            let next_total = MANIFEST_BIN_HEADER_FIXED_BYTES
                .checked_add(next_header.len())
                .and_then(|len| len.checked_add(tail_len))
                .context("checkpoint manifest size overflow")?;
            header_json = next_header;
            if next_total == total_len {
                total_len = next_total;
                break;
            }
            total_len = next_total;
        }
    }
    let json_len = u32::try_from(header_json.len()).context("manifest header exceeds u32")?;
    let mut out = Zeroizing::new(Vec::with_capacity(total_len));
    out.extend_from_slice(MANIFEST_BIN_MAGIC);
    out.extend_from_slice(&json_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(&physical.format.to_le_bytes());
    out.extend_from_slice(&physical.position.to_le_bytes());
    out.push(u8::from(physical.logits_pending));
    out.extend_from_slice(&(physical.ranks[0].len() as u64).to_le_bytes());
    out.extend_from_slice(&(physical.ranks[1].len() as u64).to_le_bytes());
    out.extend_from_slice(&physical.ranks[0]);
    out.extend_from_slice(&physical.ranks[1]);
    Ok(out)
}

pub(crate) fn decode_checkpoint_manifest(bytes: &[u8]) -> Result<CheckpointManifest> {
    if !bytes.starts_with(MANIFEST_BIN_MAGIC) {
        return Ok(serde_json::from_slice(bytes)?);
    }
    ensure!(
        bytes.len() >= MANIFEST_BIN_HEADER_FIXED_BYTES,
        "truncated binary checkpoint manifest header"
    );
    let json_len = usize::try_from(u32::from_le_bytes(bytes[8..12].try_into()?))?;
    let json_end = 12usize
        .checked_add(json_len)
        .context("binary manifest header length overflow")?;
    let meta_end = json_end
        .checked_add(4 + 8 + 1 + 8 + 8)
        .context("binary manifest metadata overflow")?;
    ensure!(
        meta_end <= bytes.len(),
        "truncated binary checkpoint manifest metadata"
    );
    let mut manifest: CheckpointManifest = serde_json::from_slice(&bytes[12..json_end])?;
    let mut cursor = json_end;
    let format = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into()?);
    cursor += 4;
    let position = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into()?);
    cursor += 8;
    let logits_pending = match bytes[cursor] {
        0 => false,
        1 => true,
        other => bail!("invalid binary manifest logits_pending byte: {other}"),
    };
    cursor += 1;
    let r0_len = usize::try_from(u64::from_le_bytes(bytes[cursor..cursor + 8].try_into()?))?;
    cursor += 8;
    let r1_len = usize::try_from(u64::from_le_bytes(bytes[cursor..cursor + 8].try_into()?))?;
    cursor += 8;
    let r0_end = cursor
        .checked_add(r0_len)
        .context("binary manifest rank 0 overflow")?;
    let r1_end = r0_end
        .checked_add(r1_len)
        .context("binary manifest rank 1 overflow")?;
    ensure!(
        r1_end == bytes.len(),
        "binary checkpoint manifest length mismatch"
    );
    manifest.physical = Some(PhysicalCheckpoint {
        format,
        position,
        logits_pending,
        ranks: [
            Arc::new(RankSnapshot(bytes[cursor..r0_end].to_vec())),
            Arc::new(RankSnapshot(bytes[r0_end..r1_end].to_vec())),
        ],
    });
    Ok(manifest)
}

type StoredPrefix = CheckpointManifest;

enum HitPreparation {
    Ready(DetailedPrefixLookup),
    Miss(Option<String>),
}

#[derive(Clone, Copy)]
struct PrepareInputs<'a> {
    key: &'a RunKey,
    conversation: &'a str,
    lease: &'a RunLease,
    tokens: &'a [u32],
    policy: LookupPolicy,
}

#[derive(Clone, Copy)]
pub struct StoreInputs<'a> {
    pub identity: &'a RunIdentity,
    pub tier: CacheTier,
    pub tokens: &'a [u32],
    pub images: &'a [ImageInput],
    pub pages: &'a [KvPageHandle],
    pub reason: CheckpointReason,
    pub logits_pending: bool,
}

#[derive(Clone)]
struct PendingLookup {
    lease: RunLease,
    checkpoint: CheckpointId,
    matched_tokens: usize,
    conversation_id: String,
    pager_temperature: Option<Temperature>,
}

#[derive(Clone, Copy)]
struct AttachedPage {
    handle: KvPageHandle,
    pin_acquired: bool,
}

struct LookupAttachment {
    pages: Vec<AttachedPage>,
    private_pages: Vec<AttachedPage>,
    slot: GdpSlotHandle,
    slot_refs: usize,
}

mod prefix_erase;

const SHARED_PREFIX_MAX_ENTRIES: usize = 16;
const SHARED_PREFIX_MAX_TOTAL_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[derive(PartialEq, Eq)]
struct SharedPrefixScope {
    tenant: Zeroizing<String>,
    weights_fingerprint: [u8; 32],
    precision: PrecisionProfile,
    parallel_mode: ParallelMode,
    kv_dtype: KvDtype,
    draft_kv_precision: DraftKvPrecision,
}

impl SharedPrefixScope {
    fn new(tenant: &str, config: &CacheGlueConfig) -> Self {
        Self {
            tenant: Zeroizing::new(tenant.to_string()),
            weights_fingerprint: config.weights_fingerprint,
            precision: config.precision,
            parallel_mode: config.parallel_mode,
            kv_dtype: config.kv_dtype,
            draft_kv_precision: config.draft_kv_precision,
        }
    }
}

struct SharedPrefixEntry {
    scope: SharedPrefixScope,
    tokens: Zeroizing<Vec<u32>>,
    checkpoint: PhysicalCheckpoint,
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct SharedPrefixStore {
    eraser: Option<prefix_erase::PrefixEraser<Arc<RankSnapshot>>>,
    entries: Vec<SharedPrefixEntry>,
    hash: RandomState,
    probation: Zeroizing<Vec<u64>>,
    cursor: usize,
    total_bytes: usize,
    next_tick: u64,
}

impl SharedPrefixStore {
    fn seen_recently(&mut self, tenant: &str, tokens: &[u32]) -> bool {
        const WINDOW: usize = 2 * crate::contracts::DEFAULT_MAX_VIRTUAL_SLOTS as usize;
        let key = self.hash.hash_one((tenant, tokens));
        if self.probation.contains(&key) {
            return true;
        }
        if self.probation.is_empty() {
            self.probation.reserve_exact(WINDOW);
        }
        if self.probation.len() < WINDOW {
            self.probation.push(key);
        } else {
            self.probation[self.cursor] = key;
            self.cursor = (self.cursor + 1) % WINDOW;
        }
        false
    }

    fn remove_at(&mut self, index: usize) {
        let removed = self.entries.swap_remove(index);
        self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
        if let Some(eraser) = &mut self.eraser {
            eraser.release(removed.checkpoint.ranks);
        }
    }

    fn lookup_longest(
        &mut self,
        scope: &SharedPrefixScope,
        tokens: &[u32],
    ) -> Option<PhysicalCheckpoint> {
        let index = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.scope == *scope
                    && tokens.starts_with(&entry.tokens)
                    && (entry.tokens.len() < tokens.len() || entry.checkpoint.logits_pending)
            })
            .max_by_key(|(_, entry)| (entry.tokens.len(), entry.last_used))
            .map(|(index, _)| index)?;
        self.next_tick = self.next_tick.saturating_add(1);
        let entry = &mut self.entries[index];
        entry.last_used = self.next_tick;
        Some(entry.checkpoint.clone())
    }

    fn insert(
        &mut self,
        scope: SharedPrefixScope,
        tokens: &[u32],
        checkpoint: PhysicalCheckpoint,
        byte_limit: usize,
    ) -> bool {
        let bytes = checkpoint.ranks[0]
            .len()
            .saturating_add(checkpoint.ranks[1].len())
            .saturating_add(std::mem::size_of_val(tokens));
        if tokens.is_empty()
            || bytes == 0
            || bytes > byte_limit
            || checkpoint.format != 1
            || checkpoint.position != tokens.len() as u64
            || checkpoint.ranks.iter().any(|rank| rank.is_empty())
        {
            return false;
        }
        if let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.scope == scope && entry.tokens.as_slice() == tokens)
        {
            self.remove_at(position);
        }
        self.next_tick = self.next_tick.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push(SharedPrefixEntry {
            scope,
            tokens: Zeroizing::new(tokens.to_vec()),
            checkpoint,
            bytes,
            last_used: self.next_tick,
        });
        while self.entries.len() > SHARED_PREFIX_MAX_ENTRIES || self.total_bytes > byte_limit {
            let Some(evict_index) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(index, _)| index)
            else {
                break;
            };
            self.remove_at(evict_index);
        }
        true
    }

    fn remove_matching(&mut self, scope: &SharedPrefixScope, prefix: &[u32]) {
        if let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.scope == *scope && entry.tokens.as_slice() == prefix)
        {
            self.remove_at(position);
        }
    }
}

#[derive(Default)]
struct CachePortState {
    runs: HashMap<String, RunState>,
    version_key: crate::cache::VersionKey,
    retired_versions: HashMap<[u8; 32], (u64, u64)>,
    run_id_index: HashMap<(String, String), Vec<String>>,
    stored: HashMap<RunKey, Vec<StoredPrefix>>,
    blind_digests: HashMap<RunKey, String>,
    pending: HashMap<RunKey, PendingLookup>,
    attachments: HashMap<RunKey, LookupAttachment>,
    shared_prefix: SharedPrefixStore,
    lookups: u64,
    hits: u64,
    stores: u64,
    deletions: u64,
}

#[derive(Clone)]
pub struct UnifiedCachePort {
    cache: Arc<Mutex<UnifiedCache>>,
    state: Arc<Mutex<CachePortState>>,
    config: CacheGlueConfig,
    shared_prefix_limit: usize,
}

impl UnifiedCachePort {
    pub fn new(cache: Arc<Mutex<UnifiedCache>>, config: CacheGlueConfig) -> Self {
        Self {
            cache,
            state: Arc::new(Mutex::new(CachePortState::default())),
            config,
            shared_prefix_limit: 0,
        }
    }

    pub fn with_shared_prefix_limit(mut self, bytes: usize) -> Self {
        self.shared_prefix_limit = bytes.min(SHARED_PREFIX_MAX_TOTAL_BYTES);
        if self.shared_prefix_limit != 0 {
            let mut state = lock_recover(&self.state);
            if state.shared_prefix.eraser.is_none() {
                state.shared_prefix.eraser = prefix_erase::PrefixEraser::start();
            }
        }
        self
    }

    fn uses_shared_prefix(
        &self,
        identity: &RunIdentity,
        tier: CacheTier,
        images: &[ImageInput],
    ) -> bool {
        self.shared_prefix_limit > 0
            && tier == CacheTier::Standard
            && !identity.no_store
            && identity.run_id.is_none()
            && identity.conversation_id.is_none()
            && images.is_empty()
    }

    fn prefix(
        config: &CacheGlueConfig,
        scope: CacheScope,
        conversation: &str,
        images: &[ImageInput],
    ) -> Result<PrefixIdentity> {
        let mut prefix = PrefixIdentity::new(scope, config.weights_fingerprint);
        prefix.conversation_id = Some(crate::contracts::sha256_hex(conversation.as_bytes()));
        prefix.precision = config.precision;
        prefix.parallel_mode = config.parallel_mode;
        prefix.kv_dtype = config.kv_dtype;
        prefix.draft_kv_precision = config.draft_kv_precision;
        let (image_digest, mrope_positions) = vision_prefix_identity(images)?;
        prefix.image_digest = image_digest;
        prefix.mrope_positions = mrope_positions;
        Ok(prefix)
    }

    fn retire_version(state: &mut CachePortState, conversation: &str, sequence: u64, ticket: u64) {
        if let Some((mut name, _)) = state.runs.remove_entry(conversation) {
            name.zeroize();
        }
        state
            .retired_versions
            .insert(state.version_key.stamp(conversation), (sequence, ticket));
    }

    fn remove_from_index(
        state: &mut CachePortState,
        tenant: &str,
        run_id: &str,
        matches: impl Fn(&str) -> bool,
    ) {
        let index = Zeroizing::new((tenant.to_owned(), run_id.to_owned()));
        if let Some(conversations) = state.run_id_index.get_mut(&*index) {
            conversations.retain_mut(|entry| {
                if matches(entry) {
                    entry.zeroize();
                    false
                } else {
                    true
                }
            });
            if conversations.is_empty()
                && let Some((mut old, _)) = state.run_id_index.remove_entry(&*index)
            {
                old.zeroize();
            }
        }
    }

    fn version(state: &CachePortState, conversation: &str) -> Option<(u64, u64)> {
        if let Some(run) = state.runs.get(conversation) {
            return Some((run.sequence, run.ticket));
        }
        if state.retired_versions.is_empty() {
            return None;
        }
        let digest = state.version_key.stamp(conversation);
        state.retired_versions.get(&digest).copied()
    }

    fn sequence(state: &CachePortState, conversation: &str) -> u64 {
        Self::version(state, conversation).map_or(1, |(sequence, _)| sequence.max(1))
    }

    fn check_ticket(
        state: &CachePortState,
        conversation: &str,
        identity: &RunIdentity,
    ) -> Result<()> {
        if let Some((_, ticket)) = Self::version(state, conversation) {
            ensure!(
                identity.deletion_generation_ticket == ticket,
                "stale run identity deletion fence"
            );
        }
        Ok(())
    }

    fn record_lookup(
        state: &mut CachePortState,
        conversation: &str,
        lease: RunLease,
    ) -> Result<()> {
        let run = state
            .runs
            .get_mut(conversation)
            .context("cache lookup without a live run")?;
        run.ticket = lease.scope.deletion_generation;
        run.lease = Some(lease);
        state.lookups = state.lookups.saturating_add(1);
        Ok(())
    }

    fn admit(
        state: &mut CachePortState,
        cache: &UnifiedCache,
        conversation: &str,
        identity: &RunIdentity,
        tier: CacheTier,
    ) -> Result<RunLease> {
        Self::check_ticket(state, conversation, identity)?;
        let sequence = Self::sequence(state, conversation);
        if let Some(expected) = identity.expected_run_sequence {
            ensure!(expected == sequence, "stale run sequence");
        }
        let admission = cache.fence().admit_with_tier(identity, sequence, tier)?;
        let RunAdmission::Live(lease) = admission else {
            bail!("run is deleted");
        };
        if !state.retired_versions.is_empty() {
            let digest = state.version_key.stamp(conversation);
            state.retired_versions.remove(&digest);
        }
        if let Some(run) = state.runs.get_mut(conversation) {
            run.sequence = sequence;
            run.ticket = lease.scope.deletion_generation;
            run.lease = Some(lease.clone());
            if run.scope.is_none() {
                run.raw_run_id.clone_from(&identity.run_id);
                run.raw_conversation_id
                    .clone_from(&identity.conversation_id);
                run.scope = Some(lease.scope.clone());
            }
        } else {
            state.runs.insert(
                conversation.to_owned(),
                RunState {
                    sequence,
                    ticket: lease.scope.deletion_generation,
                    lease: Some(lease.clone()),
                    raw_run_id: identity.run_id.clone(),
                    raw_conversation_id: identity.conversation_id.clone(),
                    scope: Some(lease.scope.clone()),
                },
            );
            if let Some(id) = &identity.run_id {
                state
                    .run_id_index
                    .entry((identity.tenant.clone(), id.clone()))
                    .or_default()
                    .push(conversation.to_owned());
            }
        }
        Ok(lease)
    }

    pub fn lookup_detailed(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
    ) -> Result<DetailedPrefixLookup> {
        self.lookup_detailed_with_policy(identity, tier, tokens, LookupPolicy::default())
    }

    pub fn lookup_detailed_with_policy(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        policy: LookupPolicy,
    ) -> Result<DetailedPrefixLookup> {
        self.lookup_detailed_with_images(identity, tier, tokens, &[], policy)
    }

    pub fn lookup_detailed_with_images(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        images: &[ImageInput],
        policy: LookupPolicy,
    ) -> Result<DetailedPrefixLookup> {
        let effective = if tier == CacheTier::TrueZdr {
            identity.clone()
        } else if self.uses_shared_prefix(identity, tier, images) {
            identity.validate()?;
            let scope = SharedPrefixScope::new(&identity.tenant, &self.config);
            let mut state = lock(&self.state)?;
            let mut cache = lock(&self.cache)?;
            state.lookups = state.lookups.saturating_add(1);
            if let Some(checkpoint) = state.shared_prefix.lookup_longest(&scope, tokens) {
                let matched_tokens = usize::try_from(checkpoint.position)?;
                let logits_pending = checkpoint.logits_pending;
                return Ok(DetailedPrefixLookup {
                    lookup: EnginePrefixLookup {
                        matched_tokens,
                        pages: Vec::new(),
                        slot: GdpSlotHandle::default(),
                    },
                    checkpoint: None,
                    scrub_plan: None,
                    logits_pending,
                    physical: Some(checkpoint),
                    restore_error: None,
                });
            }
            cache.record_miss();
            return Ok(DetailedPrefixLookup {
                lookup: EnginePrefixLookup::default(),
                checkpoint: None,
                scrub_plan: None,
                logits_pending: false,
                physical: None,
                restore_error: None,
            });
        } else {
            let Some(effective) = effective_identity(identity)? else {
                return Ok(DetailedPrefixLookup {
                    lookup: EnginePrefixLookup::default(),
                    checkpoint: None,
                    scrub_plan: (tier == CacheTier::ZdrBlindRam).then(ScrubPlan::gpu),
                    logits_pending: false,
                    physical: None,
                    restore_error: Some("cache bypass: missing conversation identity".into()),
                });
            };
            effective
        };
        let identity = &effective;
        let key = RunKey::from_identity(identity)?;
        let conversation = &key.conversation;
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        let sequence = Self::sequence(&state, conversation);
        let prefix = if tier == CacheTier::TrueZdr {
            Self::check_ticket(&state, conversation, identity)?;
            let scope = CacheScope::from_identity(identity)?;
            Self::prefix(&self.config, scope, conversation, images)?
        } else {
            let lease = Self::admit(&mut state, &cache, conversation, identity, tier)?;
            Self::prefix(&self.config, lease.scope, conversation, images)?
        };
        let lookup = cache.lookup_prefix(identity, sequence, tier, &prefix, tokens, policy)?;
        match lookup {
            crate::cache::PrefixLookup::Hit { lease, matched } => {
                let inputs = PrepareInputs {
                    key: &key,
                    conversation,
                    lease: &lease,
                    tokens,
                    policy,
                };
                let preparation =
                    self.prepare_standard_hit(&mut state, &mut cache, inputs, &matched);
                cache.radix.release(&matched);
                Self::record_lookup(&mut state, conversation, lease)?;
                match preparation? {
                    HitPreparation::Ready(detailed) => Ok(detailed),
                    HitPreparation::Miss(error) => Ok(DetailedPrefixLookup {
                        lookup: EnginePrefixLookup::default(),
                        checkpoint: matched.checkpoint,
                        scrub_plan: None,
                        logits_pending: false,
                        physical: None,
                        restore_error: error,
                    }),
                }
            }
            crate::cache::PrefixLookup::Miss { lease } => {
                Self::record_lookup(&mut state, conversation, lease)?;
                cache.record_miss();
                Ok(DetailedPrefixLookup {
                    lookup: EnginePrefixLookup::default(),
                    checkpoint: None,
                    scrub_plan: None,
                    logits_pending: false,
                    physical: None,
                    restore_error: None,
                })
            }
            crate::cache::PrefixLookup::Bypass {
                decision,
                scrub_plan,
            } => match decision {
                crate::cache::PrivacyDecision::BlindRam(lease) => {
                    let key = RunKey::from_lease(&lease, conversation);
                    let inputs = PrepareInputs {
                        key: &key,
                        conversation,
                        lease: &lease,
                        tokens,
                        policy,
                    };
                    let preparation =
                        self.prepare_blind_hit(&mut state, &mut cache, inputs, scrub_plan);
                    Self::record_lookup(&mut state, conversation, lease)?;
                    match preparation? {
                        HitPreparation::Ready(mut detailed) => {
                            detailed.scrub_plan = Some(scrub_plan);
                            Ok(detailed)
                        }
                        HitPreparation::Miss(error) => Ok(DetailedPrefixLookup {
                            lookup: EnginePrefixLookup::default(),
                            checkpoint: None,
                            scrub_plan: Some(scrub_plan),
                            logits_pending: false,
                            physical: None,
                            restore_error: error,
                        }),
                    }
                }
                crate::cache::PrivacyDecision::TrueZdr => Ok(DetailedPrefixLookup {
                    lookup: EnginePrefixLookup::default(),
                    checkpoint: None,
                    scrub_plan: Some(scrub_plan),
                    logits_pending: false,
                    physical: None,
                    restore_error: None,
                }),
                crate::cache::PrivacyDecision::Standard(_) => {
                    bail!("standard lookup returned a bypass")
                }
            },
        }
    }

    fn quarantine_manifest(
        state: &mut CachePortState,
        key: &RunKey,
        checkpoint: CheckpointId,
        error: Option<String>,
    ) -> HitPreparation {
        if let Some(entries) = state.stored.get_mut(key) {
            for entry in entries
                .iter_mut()
                .filter(|entry| entry.checkpoint == checkpoint)
            {
                entry.quarantined = true;
                entry.restore_error = error.clone();
            }
        }
        HitPreparation::Miss(error)
    }

    fn prepare_standard_hit(
        &self,
        state: &mut CachePortState,
        cache: &mut UnifiedCache,
        inputs: PrepareInputs<'_>,
        matched: &crate::cache::RadixMatch,
    ) -> Result<HitPreparation> {
        let PrepareInputs {
            key,
            conversation,
            lease,
            tokens,
            ..
        } = inputs;
        let Some(checkpoint) = matched.checkpoint else {
            return Ok(HitPreparation::Miss(Some(
                "radix hit has no checkpoint identity".into(),
            )));
        };
        let temperature = cache.tier_manager.temperature(lease, conversation);
        let Some(payload) = cache.tier_manager.get_pending(lease, conversation)? else {
            if let Some(entries) = state.stored.get_mut(key) {
                entries.retain(|entry| entry.checkpoint != checkpoint);
            }
            return Ok(HitPreparation::Miss(Some(
                "pager checkpoint metadata is missing".into(),
            )));
        };
        if temperature == Some(Temperature::Hot)
            && let Some(existing) = state
                .stored
                .get(key)
                .and_then(|entries| entries.iter().find(|entry| entry.checkpoint == checkpoint))
                .cloned()
        {
            if existing.position != matched.matched_tokens as u64
                || existing.tokens.as_slice() != &tokens[..matched.matched_tokens]
            {
                return Ok(Self::quarantine_manifest(
                    state,
                    key,
                    checkpoint,
                    Some("pager checkpoint identity mismatch".into()),
                ));
            }
            if existing.physical.is_some() && !existing.quarantined {
                return self.prepare_manifest(state, cache, inputs, existing, temperature, None);
            }
        }
        let decoded = decode_checkpoint_manifest(&payload)?;
        if decoded.checkpoint != checkpoint
            || decoded.position != matched.matched_tokens as u64
            || decoded.tokens.as_slice() != &tokens[..matched.matched_tokens]
        {
            return Ok(Self::quarantine_manifest(
                state,
                key,
                checkpoint,
                Some("pager checkpoint identity mismatch".into()),
            ));
        }
        if let Some(existing) = state
            .stored
            .get(key)
            .and_then(|entries| entries.iter().find(|entry| entry.checkpoint == checkpoint))
            && existing != &decoded
        {
            return Ok(Self::quarantine_manifest(
                state,
                key,
                checkpoint,
                Some("pager and runtime checkpoint manifests differ".into()),
            ));
        }
        if !state
            .stored
            .get(key)
            .is_some_and(|entries| entries.iter().any(|entry| entry.checkpoint == checkpoint))
        {
            state
                .stored
                .entry(key.clone())
                .or_default()
                .push(decoded.clone());
        }
        self.prepare_manifest(state, cache, inputs, decoded, temperature, None)
    }

    fn prepare_blind_hit(
        &self,
        state: &mut CachePortState,
        cache: &mut UnifiedCache,
        inputs: PrepareInputs<'_>,
        scrub_plan: ScrubPlan,
    ) -> Result<HitPreparation> {
        let PrepareInputs {
            key, lease, tokens, ..
        } = inputs;
        if !cache.blind_ram.contains(lease, "engine-prefix")? {
            let _ = cache.kv_pool.purge_scope(&lease.scope);
            let _ = cache.gdp_pool.purge_scope(&lease.scope);
            state.stored.remove(key);
            state.blind_digests.remove(key);
            return Ok(HitPreparation::Miss(None));
        }
        let open = cache.blind_ram.begin_open(lease, "engine-prefix")?;
        let payload = cache.blind_ram.finish_open(open)?;
        let decoded = decode_checkpoint_manifest(&payload)?;
        let position = usize::try_from(decoded.position)?;
        if position > tokens.len() || decoded.tokens.as_slice() != &tokens[..position] {
            cache.blind_ram.purge_run(&lease.scope)?;
            let _ = cache.kv_pool.purge_scope(&lease.scope);
            let _ = cache.gdp_pool.purge_scope(&lease.scope);
            state.blind_digests.remove(key);
            return Ok(Self::quarantine_manifest(
                state,
                key,
                decoded.checkpoint,
                Some("blind checkpoint token identity mismatch".into()),
            ));
        }
        if let Some(expected_digest) = state.blind_digests.get(key) {
            let actual_digest = decoded.physical.as_ref().map(physical_digest);
            if actual_digest.as_deref() != Some(expected_digest.as_str()) {
                cache.blind_ram.purge_run(&lease.scope)?;
                let _ = cache.kv_pool.purge_scope(&lease.scope);
                let _ = cache.gdp_pool.purge_scope(&lease.scope);
                state.blind_digests.remove(key);
                return Ok(Self::quarantine_manifest(
                    state,
                    key,
                    decoded.checkpoint,
                    Some("blind physical checkpoint digest mismatch".into()),
                ));
            }
        }
        let prepared =
            self.prepare_manifest(state, cache, inputs, decoded, None, Some(scrub_plan))?;
        if matches!(prepared, HitPreparation::Miss(Some(_))) {
            let _ = cache.blind_ram.purge_run(&lease.scope);
            let _ = cache.kv_pool.purge_scope(&lease.scope);
            let _ = cache.gdp_pool.purge_scope(&lease.scope);
            state.blind_digests.remove(key);
        }
        Ok(prepared)
    }

    fn prepare_manifest(
        &self,
        state: &mut CachePortState,
        cache: &mut UnifiedCache,
        inputs: PrepareInputs<'_>,
        manifest: CheckpointManifest,
        pager_temperature: Option<Temperature>,
        scrub_plan: Option<ScrubPlan>,
    ) -> Result<HitPreparation> {
        let PrepareInputs {
            key,
            conversation,
            lease,
            tokens,
            policy,
        } = inputs;
        let checkpoint = manifest.checkpoint;
        let position = match usize::try_from(manifest.position) {
            Ok(position) => position,
            Err(_) => {
                return Ok(Self::quarantine_manifest(
                    state,
                    key,
                    checkpoint,
                    Some("checkpoint position does not fit memory".into()),
                ));
            }
        };
        let page_count = manifest.tokens.len().div_ceil(RADIX_PAGE_TOKENS);
        let geometry_valid = position > 0
            && position <= tokens.len()
            && manifest.tokens.len() == position
            && manifest.tokens.as_slice() == &tokens[..position]
            && checkpoint.token_count == position
            && manifest.gdp_checkpoint.token_count == position as u64
            && manifest.gdp_checkpoint.slot == manifest.cache_slot.slot
            && manifest.gdp_checkpoint.generation == manifest.cache_slot.generation
            && manifest.gdp_checkpoint.reason == checkpoint.reason
            && manifest.slot.rank == 0
            && manifest.slot.generation > 0
            && !manifest.pages.is_empty()
            && manifest
                .pages
                .iter()
                .all(|page| page.rank == 0 && page.generation == manifest.slot.generation)
            && manifest.cache_pages.len() == page_count
            && manifest.cache_slot.rank == 0
            && !manifest.quarantined
            && manifest.restore_error.is_none();
        if !geometry_valid {
            return Ok(Self::quarantine_manifest(
                state,
                key,
                checkpoint,
                Some("checkpoint token or handle geometry mismatch".into()),
            ));
        }
        let slot = cache.gdp_pool.slot(manifest.cache_slot.slot);
        let slot_valid = slot.is_some_and(|slot| {
            slot.scope == lease.scope
                && slot.run_sequence == lease.run_sequence
                && slot.generation == manifest.cache_slot.generation
                && slot.checkpoint_count > 0
        });
        if !slot_valid {
            return Ok(Self::quarantine_manifest(
                state,
                key,
                checkpoint,
                Some("GDP checkpoint generation or scope mismatch".into()),
            ));
        }
        for (index, page) in manifest.cache_pages.iter().enumerate() {
            let expected_tokens = manifest.tokens[index * RADIX_PAGE_TOKENS
                ..manifest.tokens.len().min((index + 1) * RADIX_PAGE_TOKENS)]
                .len();
            let valid = cache.kv_pool.page(page.page_id).is_some_and(|snapshot| {
                snapshot.scope == lease.scope
                    && snapshot.generation == page.generation
                    && snapshot.token_start == (index * RADIX_PAGE_TOKENS) as u64
                    && snapshot.token_count == expected_tokens
                    && snapshot.full == (expected_tokens == RADIX_PAGE_TOKENS)
                    && !snapshot.quarantined
            });
            if !valid {
                return Ok(Self::quarantine_manifest(
                    state,
                    key,
                    checkpoint,
                    Some("KV checkpoint generation, scope, or token geometry mismatch".into()),
                ));
            }
        }
        let Some(physical) = manifest.physical.clone() else {
            return Ok(Self::quarantine_manifest(
                state,
                key,
                checkpoint,
                Some(
                    manifest
                        .restore_error
                        .clone()
                        .unwrap_or_else(|| "physical restore is unsupported".into()),
                ),
            ));
        };
        if physical.format != 1
            || physical.position != manifest.position
            || physical.logits_pending != manifest.logits_pending
        {
            return Ok(Self::quarantine_manifest(
                state,
                key,
                checkpoint,
                Some("physical checkpoint manifest mismatch".into()),
            ));
        }
        if lease.tier != LeaseTier::ZdrBlindRam {
            let (kv_shares, gdp_shares) = physical_shares(&physical);
            for rank in 0..2 {
                for (index, page) in manifest.cache_pages.iter().enumerate() {
                    let handle = KvPageHandle {
                        rank: rank as u32,
                        ..*page
                    };
                    let expected = physical_chunk(kv_shares[rank], index, page_count);
                    if !verify_fenced_share(cache, handle, expected)? {
                        return Ok(Self::quarantine_manifest(
                            state,
                            key,
                            checkpoint,
                            Some("KV physical restore readback mismatch".into()),
                        ));
                    }
                }
                let gdp = cache
                    .gdp_pool
                    .read_physical_checkpoint(manifest.gdp_checkpoint, rank as u32)?;
                if gdp != gdp_shares[rank] {
                    return Ok(Self::quarantine_manifest(
                        state,
                        key,
                        checkpoint,
                        Some("GDP physical restore readback mismatch".into()),
                    ));
                }
            }
        }
        if let Some(previous) = state.attachments.remove(key) {
            release_attachment(cache, &previous)?;
        }
        let mut attachment = LookupAttachment {
            pages: Vec::new(),
            private_pages: Vec::new(),
            slot: manifest.cache_slot,
            slot_refs: 0,
        };
        let attached = (|| -> Result<()> {
            for page in &manifest.cache_pages {
                for rank in 0..2 {
                    let handle = KvPageHandle {
                        rank: rank as u32,
                        ..*page
                    };
                    let snapshot = cache.kv_pool.page(handle.page_id).context("source page")?;
                    let pin_acquired = policy.allow_prefix_pin
                        && !policy.read_only
                        && !policy.final_turn
                        && snapshot.full
                        && snapshot.shared_rows == snapshot.token_count;
                    cache.kv_pool.attach(
                        handle,
                        rank as u32,
                        PageAccess {
                            allow_prefix_pin: policy.allow_prefix_pin,
                            read_only: policy.read_only,
                            final_turn: policy.final_turn,
                        },
                    )?;
                    attachment.pages.push(AttachedPage {
                        handle,
                        pin_acquired,
                    });
                }
                let private = cache.kv_pool.privatize_page(*page)?;
                for rank in 0..2 {
                    let handle = KvPageHandle {
                        rank: rank as u32,
                        ..private
                    };
                    let snapshot = cache.kv_pool.page(handle.page_id).context("private page")?;
                    let pin_acquired = policy.allow_prefix_pin
                        && !policy.read_only
                        && !policy.final_turn
                        && snapshot.full
                        && snapshot.shared_rows == snapshot.token_count;
                    cache.kv_pool.attach(
                        handle,
                        rank as u32,
                        PageAccess {
                            allow_prefix_pin: policy.allow_prefix_pin,
                            read_only: policy.read_only,
                            final_turn: policy.final_turn,
                        },
                    )?;
                    attachment.private_pages.push(AttachedPage {
                        handle,
                        pin_acquired,
                    });
                }
            }
            for rank in 0..2 {
                cache.gdp_pool.attach(GdpSlotHandle {
                    rank: rank as u32,
                    ..manifest.cache_slot
                })?;
                attachment.slot_refs += 1;
            }
            Ok(())
        })();
        if let Err(error) = attached {
            release_attachment(cache, &attachment)?;
            return Err(error);
        }
        state.attachments.insert(key.clone(), attachment);
        state.pending.insert(
            key.clone(),
            PendingLookup {
                lease: lease.clone(),
                checkpoint,
                matched_tokens: position,
                conversation_id: conversation.to_string(),
                pager_temperature,
            },
        );
        Ok(HitPreparation::Ready(DetailedPrefixLookup {
            lookup: EnginePrefixLookup {
                matched_tokens: position,
                pages: manifest.pages.clone(),
                slot: manifest.slot,
            },
            checkpoint: Some(checkpoint),
            scrub_plan,
            logits_pending: manifest.logits_pending,
            physical: Some(physical),
            restore_error: None,
        }))
    }

    pub fn store_checkpoint(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        pages: &[KvPageHandle],
        reason: CheckpointReason,
        logits_pending: bool,
    ) -> Result<()> {
        self.store_checkpoint_inner(
            StoreInputs {
                identity,
                tier,
                tokens,
                images: &[],
                pages,
                reason,
                logits_pending,
            },
            None,
            Some("physical checkpoint snapshot was not supplied".into()),
        )
    }

    pub fn store_physical_checkpoint_with_images(
        &mut self,
        inputs: StoreInputs<'_>,
        checkpoint: PhysicalCheckpoint,
    ) -> Result<()> {
        ensure!(
            inputs.logits_pending == checkpoint.logits_pending,
            "physical checkpoint pending-logits mismatch"
        );
        self.store_checkpoint_inner(inputs, Some(checkpoint), None)
    }

    fn reject_unsupported_checkpoint(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        error: &str,
    ) -> Result<()> {
        let Some(effective) = effective_identity(identity)? else {
            return Ok(());
        };
        let identity = &effective;
        let key = RunKey::from_identity(identity)?;
        let conversation = &key.conversation;
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        Self::check_ticket(&state, conversation, identity)?;
        if let Some(attachment) = state.attachments.remove(&key) {
            release_attachment(&mut cache, &attachment)?;
        }
        state.pending.remove(&key);
        let mut pages = Vec::new();
        if let Some(entries) = state.stored.get_mut(&key) {
            for entry in entries.iter_mut().filter(|entry| {
                entry.position == tokens.len() as u64 && entry.tokens.as_slice() == tokens
            }) {
                entry.quarantined = true;
                entry.restore_error = Some(error.to_string());
                pages.extend(entry.cache_pages.iter().copied());
            }
        }
        for page in pages {
            cache.kv_pool.quarantine_page(page)?;
        }
        if tier == CacheTier::ZdrBlindRam {
            cache.blind_ram.purge_run(&key.scope)?;
        }
        Ok(())
    }

    fn store_checkpoint_inner(
        &mut self,
        inputs: StoreInputs<'_>,
        physical: Option<PhysicalCheckpoint>,
        restore_error: Option<String>,
    ) -> Result<()> {
        let StoreInputs {
            identity,
            tier,
            tokens,
            images,
            pages,
            reason,
            logits_pending,
        } = inputs;
        ensure!(!tokens.is_empty(), "cannot checkpoint an empty prefix");
        ensure!(tier != CacheTier::TrueZdr, "TrueZDR cannot store a prefix");
        let Some(effective) = effective_identity(identity)? else {
            return Ok(());
        };
        let identity = &effective;
        let conversation = Zeroizing::new(conversation_id(identity));
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        Self::check_ticket(&state, &conversation, identity)?;
        let lease = state
            .runs
            .get(conversation.as_str())
            .and_then(|run| run.lease.clone())
            .context("checkpoint store requires an admitted lookup")?;
        let key = RunKey::from_lease(&lease, &conversation);
        let engine_slot = engine_slot(pages)?;
        let before = cache.accounting().geometry_owned_bytes();
        let mut cache_slot = None;
        let mut gdp_checkpoint = None;
        let mut cache_pages = Vec::new();
        let mut inserted = None;
        let mut pager_transaction = None;
        let mut blind_transaction = None;
        let mut manifest_committed = false;
        let result = (|| -> Result<()> {
            let allocated_slot =
                cache
                    .gdp_pool
                    .allocate_slot(&lease.scope, lease.run_sequence, false)?;
            cache_slot = Some(allocated_slot);
            let checkpoint =
                cache
                    .gdp_pool
                    .checkpoint(allocated_slot, u64::try_from(tokens.len())?, reason)?;
            gdp_checkpoint = Some(checkpoint);
            for (index, chunk) in tokens.chunks(RADIX_PAGE_TOKENS).enumerate() {
                let page = cache.kv_pool.allocate_page(
                    &lease.scope,
                    u64::try_from(index * RADIX_PAGE_TOKENS)?,
                    chunk,
                    chunk.len() == RADIX_PAGE_TOKENS,
                )?;
                cache_pages.push(page);
            }
            let checkpoint_id = if tier == CacheTier::Standard {
                ensure!(
                    !identity.no_store,
                    "Standard caching requires a store identity"
                );
                if let Some(physical) = &physical {
                    let (kv_shares, gdp_shares) = physical_shares(physical);
                    for (index, page) in cache_pages.iter().enumerate() {
                        for (rank, share) in kv_shares.iter().enumerate() {
                            cache.kv_pool.write_physical_checkpoint(
                                KvPageHandle {
                                    rank: rank as u32,
                                    ..*page
                                },
                                physical_chunk(share, index, cache_pages.len()),
                            )?;
                        }
                    }
                    for (rank, share) in gdp_shares.iter().enumerate() {
                        cache
                            .gdp_pool
                            .write_physical_checkpoint(checkpoint, rank as u32, share)?;
                    }
                }
                let prefix =
                    Self::prefix(&self.config, lease.scope.clone(), &conversation, images)?;
                let inserted_value = cache.radix.insert(&prefix, tokens, Some(reason))?;
                inserted = Some(inserted_value);
                ensure!(
                    inserted
                        .as_ref()
                        .is_some_and(|value| value.checkpoint.is_some()),
                    "radix checkpoint was not created"
                );
                inserted
                    .as_ref()
                    .and_then(|value| value.checkpoint)
                    .context("radix checkpoint identity is missing")?
            } else {
                CheckpointId {
                    node_id: None,
                    token_count: tokens.len(),
                    generation: checkpoint.generation,
                    reason,
                }
            };
            let base_accounting = cache.accounting();
            let physical_bytes = base_accounting
                .geometry_owned_bytes()
                .saturating_sub(before);
            let mut manifest = CheckpointManifest {
                checkpoint: checkpoint_id,
                gdp_checkpoint: checkpoint,
                position: u64::try_from(tokens.len())?,
                logits_pending,
                tokens: tokens.to_vec(),
                pages: pages.to_vec(),
                slot: engine_slot,
                cache_pages: cache_pages.clone(),
                cache_slot: allocated_slot,
                physical: physical.clone(),
                accounting: base_accounting.clone(),
                restore_error: restore_error.clone(),
                quarantined: false,
            };
            let pager_exists = tier == CacheTier::Standard
                && cache
                    .tier_manager
                    .has_resident_payload(&lease, &conversation)?;
            let blind_exists = tier == CacheTier::ZdrBlindRam
                && cache
                    .blind_ram
                    .contains(&lease, "engine-prefix")
                    .unwrap_or(false);
            let predict_accounting = !pager_exists && !blind_exists;
            let payload = encode_checkpoint_manifest(
                &mut manifest,
                &base_accounting,
                tier,
                predict_accounting,
            )?;
            match tier {
                CacheTier::Standard => {
                    let baseline = cache.tier_manager.checkpoint_baseline()?;
                    let put_result = cache.tier_manager.put_physical_owned(
                        &lease,
                        &conversation,
                        payload,
                        usize::try_from(physical_bytes)?,
                        WaitState::Decoding,
                    );
                    let transaction = cache.tier_manager.finish_checkpoint_transaction(baseline)?;
                    pager_transaction = Some(transaction);
                    put_result?;
                }
                CacheTier::ZdrBlindRam => {
                    let baseline = cache.blind_ram.checkpoint_baseline()?;
                    let seal_result = (|| -> Result<()> {
                        let generation = cache
                            .blind_ram
                            .generation_floor(&lease, "engine-prefix")
                            .unwrap_or(0)
                            .checked_add(1)
                            .context("blind RAM generation overflow")?;
                        let plan = cache
                            .blind_ram
                            .begin_seal(
                                &lease,
                                "engine-prefix",
                                &payload,
                                Duration::default(),
                                generation,
                            )?
                            .context("blind RAM cache is disabled")?;
                        cache.blind_ram.finish_seal(plan)?;
                        Ok(())
                    })();
                    let transaction = cache.blind_ram.finish_checkpoint_transaction(baseline)?;
                    blind_transaction = Some(transaction);
                    seal_result?;
                }
                CacheTier::TrueZdr => bail!("TrueZDR cannot store a prefix"),
            }
            for page in &cache_pages {
                if cache
                    .kv_pool
                    .page(page.page_id)
                    .is_some_and(|snapshot| snapshot.full)
                {
                    cache.kv_pool.share_full_page(*page, true)?;
                } else {
                    cache.kv_pool.seal_page(*page, true)?;
                }
            }
            let actual_accounting = cache.accounting();
            if manifest.accounting != actual_accounting && (pager_exists || blind_exists) {
                manifest.accounting = actual_accounting;
            }
            if tier == CacheTier::Standard {
                state.stored.entry(key.clone()).or_default().push(manifest);
                manifest_committed = true;
            } else if tier == CacheTier::ZdrBlindRam {
                if let Some(physical) = &manifest.physical {
                    state
                        .blind_digests
                        .insert(key.clone(), physical_digest(physical));
                } else {
                    state.blind_digests.remove(&key);
                }
            }
            if let Some(transaction) = pager_transaction.as_ref() {
                transaction.validate()?;
            }
            if let Some(transaction) = blind_transaction.as_ref() {
                transaction.validate()?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            let mut failures = Vec::new();
            if manifest_committed {
                let remove_key = if let Some(entries) = state.stored.get_mut(&key) {
                    entries.pop();
                    entries.is_empty()
                } else {
                    false
                };
                if remove_key {
                    state.stored.remove(&key);
                }
            }
            if tier == CacheTier::ZdrBlindRam {
                state.blind_digests.remove(&key);
            }
            if let Some(transaction) = pager_transaction.take()
                && let Err(cleanup) = transaction.rollback()
            {
                failures.push(format!("pager rollback failed: {cleanup:#}"));
            }
            if let Some(transaction) = blind_transaction.take()
                && let Err(cleanup) = transaction.rollback()
            {
                failures.push(format!("blind rollback failed: {cleanup:#}"));
            }
            if let Some(inserted) = inserted.take()
                && let Err(cleanup) = cache.radix.rollback_insert(&inserted)
            {
                failures.push(format!("radix rollback failed: {cleanup:#}"));
            }
            for page in cache_pages.iter().rev() {
                if let Err(cleanup) = cache.kv_pool.rollback_page(*page) {
                    failures.push(format!("KV rollback failed: {cleanup:#}"));
                }
            }
            if let Some(checkpoint) = gdp_checkpoint
                && let Err(cleanup) = cache.gdp_pool.release_checkpoint(checkpoint)
            {
                failures.push(format!("GDP checkpoint rollback failed: {cleanup:#}"));
            }
            if let Some(slot) = cache_slot
                && let Err(cleanup) = cache.gdp_pool.release_slot(slot)
            {
                failures.push(format!("GDP slot rollback failed: {cleanup:#}"));
            }
            if failures.is_empty() {
                return Err(error);
            }
            return Err(error.context(format!(
                "checkpoint rollback failed: {}",
                failures.join("; ")
            )));
        }
        if let Some(transaction) = pager_transaction.take() {
            transaction.commit();
        }
        if let Some(transaction) = blind_transaction.take() {
            transaction.commit();
        }
        state.stores = state.stores.saturating_add(1);
        Ok(())
    }

    pub fn complete_turn(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        waiting: WaitState,
    ) -> Result<ScrubPlan> {
        if tier != CacheTier::TrueZdr
            && identity.run_id.is_none()
            && identity.conversation_id.is_none()
        {
            return Ok(if tier == CacheTier::ZdrBlindRam {
                ScrubPlan::gpu()
            } else {
                ScrubPlan::none()
            });
        }
        let key = RunKey::from_identity(identity)?;
        let conversation = key.conversation.as_str();
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        Self::check_ticket(&state, conversation, identity)?;
        let sequence = Self::sequence(&state, conversation);
        if tier == CacheTier::Standard {
            let lease = state
                .runs
                .get(conversation)
                .and_then(|run| run.lease.clone())
                .context("turn completion requires an admitted lookup")?;
            if cache
                .tier_manager
                .temperature(&lease, conversation)
                .is_some()
            {
                cache
                    .tier_manager
                    .complete_turn(&lease, conversation, waiting)?;
            }
        }
        if tier == CacheTier::TrueZdr
            && let Some(expected) = identity.expected_run_sequence
        {
            ensure!(expected == sequence, "stale run sequence");
        }
        let plan = cache.complete_turn(identity, sequence, tier)?;
        let released = state.attachments.remove(&key).map_or(Ok(()), |attachment| {
            release_attachment(&mut cache, &attachment)
        });
        if state.pending.remove(&key).is_some() {
            cache.record_miss();
        }
        match tier {
            CacheTier::TrueZdr => {
                state.stored.remove(&key);
                state.blind_digests.remove(&key);
                if let Some(run) = state.runs.get(conversation)
                    && run.scope.as_ref().is_none_or(|scope| scope == &key.scope)
                {
                    let next = sequence.checked_add(1).context("run sequence exhausted")?;
                    let ticket = run.ticket;
                    Self::retire_version(&mut state, conversation, next, ticket);
                    if let Some(id) = &identity.run_id {
                        Self::remove_from_index(&mut state, &identity.tenant, id, |entry| {
                            entry == conversation
                        });
                    }
                }
                cache.purge_deleted_run(&key.scope)?;
            }
            CacheTier::ZdrBlindRam => scrub_blind_turn(&mut cache, &key.scope)?,
            CacheTier::Standard => {}
        }
        released?;
        Ok(plan)
    }

    pub fn checkpoint_state(&self, identity: &RunIdentity) -> Result<RuntimeCheckpointState> {
        let Some(effective) = effective_identity(identity)? else {
            return Ok(RuntimeCheckpointState::default());
        };
        let key = RunKey::from_identity(&effective)?;
        let state = lock(&self.state)?;
        Ok(RuntimeCheckpointState {
            stored: state.stored.get(&key).cloned().unwrap_or_default(),
            pending: state.pending.contains_key(&key),
            attachments: state.attachments.contains_key(&key),
            stores: state.stores,
        })
    }

    pub fn snapshot(&self) -> RuntimeCacheStats {
        let state = lock_recover(&self.state);
        let cache = lock_recover(&self.cache);
        let metrics = cache.metrics();
        let meter = cache.temp_meter();
        let accounting = cache.accounting();
        let temperatures = cache.gdp_pool.temperature_counts();
        let shared = state.shared_prefix.total_bytes as u64;
        RuntimeCacheStats {
            stats: CacheStats {
                active_slots: cache.gdp_pool.active_slot_count() as u32,
                virtual_slots: cache.gdp_pool.virtual_slot_count() as u32,
                hot_slots: temperatures[0] as u32,
                warm_slots: temperatures[1] as u32,
                cold_slots: temperatures[2] as u32,
                lookups: state.lookups,
                hits: state.hits,
                stores: state.stores,
                deletions: state.deletions,
                physical_bytes: accounting.aggregate_physical_bytes.saturating_add(shared),
                logical_bytes: accounting.deduplicated_logical_bytes.saturating_add(shared),
                hidden_state_bytes: accounting.hidden_state_bytes,
                checkpoint_bytes: accounting.checkpoint_bytes.saturating_add(shared),
                rollback_bytes: accounting.rollback_bytes,
                vision_bytes: accounting.vision_bytes,
                pager_host_bytes: accounting.pager_host_bytes.saturating_add(shared),
                ssd_bytes: accounting.ssd_bytes,
                reserve_bytes: accounting.reserve_bytes,
            },
            hit_ratio: metrics.hit_ratio,
            meter,
        }
    }
}

fn parse_digest(value: &str) -> Result<[u8; 32]> {
    ensure!(value.len() == 64, "invalid SHA-256 digest length");
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .context("invalid SHA-256 digest")?;
    }
    Ok(digest)
}

fn validate_image_metadata(image: &ImageInput) -> Result<[u8; 32]> {
    ensure!(
        image.mime == "image/jpeg" || image.mime == "image/png",
        "unsupported image MIME: {}",
        image.mime
    );
    ensure!(
        image.width > 0 && image.height > 0,
        "image dimensions must be nonzero"
    );
    ensure!(
        image.source == format!("memory://{}", image.digest),
        "image source must be a verified memory reference"
    );
    parse_digest(&image.digest)
}

fn vision_key_from_digest(
    config: &CacheGlueConfig,
    identity: &RunIdentity,
    image: &ImageInput,
    digest: [u8; 32],
) -> Result<VisionKey> {
    VisionKey::new(
        identity,
        digest,
        config.weights_fingerprint,
        config.weights_fingerprint,
        format!(
            "{}:{}:{}x{}",
            config.precision.as_str(),
            config.parallel_mode.as_str(),
            image.width,
            image.height
        ),
    )
}

fn physical_shares(physical: &PhysicalCheckpoint) -> ([&[u8]; 2], [&[u8]; 2]) {
    let [(kv0, gdp0), (kv1, gdp1)] = physical
        .ranks
        .each_ref()
        .map(|rank| rank.split_at(rank.len() / 2));
    ([kv0, kv1], [gdp0, gdp1])
}

fn physical_chunk(bytes: &[u8], index: usize, count: usize) -> &[u8] {
    if count == 0 {
        return &[];
    }
    let chunk = bytes.len().div_ceil(count);
    let start = index.saturating_mul(chunk).min(bytes.len());
    let end = start.saturating_add(chunk).min(bytes.len());
    &bytes[start..end]
}

fn verify_fenced_share(
    cache: &mut UnifiedCache,
    handle: KvPageHandle,
    expected: &[u8],
) -> Result<bool> {
    let Ok(ticket) = cache.kv_pool.begin_dma(handle) else {
        return Ok(false);
    };
    if !cache
        .kv_pool
        .read_physical_checkpoint(handle)
        .is_ok_and(|actual| actual == expected)
    {
        cache.kv_pool.quarantine_page(handle)?;
        return Ok(false);
    }
    cache.kv_pool.complete_dma(handle, ticket)?;
    Ok(true)
}

fn release_attachment(cache: &mut UnifiedCache, attachment: &LookupAttachment) -> Result<()> {
    let mut failures = Vec::new();
    for page in attachment.pages.iter().chain(&attachment.private_pages) {
        if let Err(error) = cache.kv_pool.release(page.handle, page.pin_acquired) {
            failures.push(format!("{error:#}"));
        }
    }
    for page in attachment
        .private_pages
        .iter()
        .filter(|page| page.handle.rank == 0)
    {
        if let Err(error) = cache.kv_pool.rollback_page(page.handle) {
            failures.push(format!("private KV release failed: {error:#}"));
        }
    }
    for rank in 0..attachment.slot_refs {
        if let Err(error) = cache.gdp_pool.release(GdpSlotHandle {
            rank: rank as u32,
            ..attachment.slot
        }) {
            failures.push(format!("{error:#}"));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        bail!(failures.join("; "))
    }
}

fn engine_slot(pages: &[KvPageHandle]) -> Result<GdpSlotHandle> {
    let first = pages
        .first()
        .context("checkpoint requires an engine page")?;
    ensure!(
        pages.iter().all(|page| page.generation == first.generation),
        "engine page generation mismatch"
    );
    let slot = first
        .page_id
        .0
        .checked_sub(1)
        .context("invalid engine page id")?;
    Ok(GdpSlotHandle {
        slot: u32::try_from(slot)?,
        rank: 0,
        generation: first.generation,
    })
}

fn scrub_blind_turn(cache: &mut UnifiedCache, scope: &CacheScope) -> Result<()> {
    let mut failures = Vec::new();
    if let Err(error) = cache.kv_pool.scrub_private_scope(scope) {
        failures.push(format!("KV scrub failed: {error:#}"));
    }
    cache.gdp_pool.scrub_active_scope(scope);
    match cache.vision_cache.scrub_run(scope) {
        Ok(items) => {
            for mut item in items {
                item.bytes.zeroize();
            }
        }
        Err(error) => failures.push(format!("vision scrub failed: {error:#}")),
    }
    if failures.is_empty() {
        Ok(())
    } else {
        bail!(failures.join("; "))
    }
}

impl CachePort for UnifiedCachePort {
    fn deletion_ticket(&mut self, identity: &RunIdentity) -> Result<u64> {
        let conversation = Zeroizing::new(conversation_id(identity));
        if conversation.is_empty() {
            return Ok(0);
        }
        let state = lock(&self.state)?;
        Ok(Self::version(&state, &conversation).map_or(0, |(_, ticket)| ticket))
    }

    fn lookup(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
    ) -> Result<EnginePrefixLookup> {
        Ok(self.lookup_detailed(identity, tier, tokens)?.lookup)
    }

    fn lookup_with_logits(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
    ) -> Result<(EnginePrefixLookup, bool)> {
        let detailed = self.lookup_detailed(identity, tier, tokens)?;
        Ok((detailed.lookup, detailed.logits_pending))
    }

    fn lookup_physical(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        images: &[ImageInput],
        policy: LookupPolicy,
    ) -> Result<PhysicalPrefixLookup> {
        let detailed = self.lookup_detailed_with_images(identity, tier, tokens, images, policy)?;
        Ok(PhysicalPrefixLookup {
            lookup: detailed.lookup,
            logits_pending: detailed.logits_pending,
            checkpoint: detailed.physical,
            restore_error: detailed.restore_error,
        })
    }

    fn requires_physical_checkpoint(&self) -> bool {
        true
    }

    fn accepts_checkpoint(&self, request: &crate::contracts::RequestSpec, tokens: usize) -> bool {
        let identity = &request.run_identity;
        if request.cache_tier == CacheTier::TrueZdr || identity.no_store {
            return false;
        }
        if identity.run_id.is_some() || identity.conversation_id.is_some() {
            return true;
        }
        if !self.uses_shared_prefix(identity, request.cache_tier, &request.images) {
            return false;
        }
        let depth = lock_recover(&self.cache).gdp_pool.mtp_depth();
        let limit = self.shared_prefix_limit as u64;
        let bytes = self.config.shared_checkpoint_bytes(tokens, depth);
        if bytes > limit {
            return false;
        }
        let full = request.token_ids.len();
        if tokens < full {
            let final_bytes = self.config.shared_checkpoint_bytes(full, depth);
            if final_bytes <= limit && bytes > limit - final_bytes {
                return false;
            }
        }
        true
    }

    fn admit_turn_checkpoint(&self, request: &crate::contracts::RequestSpec, busy: bool) -> bool {
        let tokens = &request.token_ids;
        if request.cache_read_only || !self.accepts_checkpoint(request, tokens.len()) {
            return false;
        }
        if !busy
            || request.allow_prefix_pin
            || !request.is_final_turn
            || tokens.len() > 4 * crate::model_config::PAGE_TOKENS as usize
            || !self.uses_shared_prefix(&request.run_identity, request.cache_tier, &request.images)
        {
            return true;
        }
        lock_recover(&self.state)
            .shared_prefix
            .seen_recently(&request.run_identity.tenant, tokens)
    }

    fn supports_shared_prefix_cache(&self) -> bool {
        self.shared_prefix_limit > 0
    }

    fn store(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        pages: &[KvPageHandle],
        pin: bool,
    ) -> Result<()> {
        self.store_with_logits(identity, tier, tokens, pages, pin, true)
    }

    fn store_with_logits(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        pages: &[KvPageHandle],
        pin: bool,
        logits_pending: bool,
    ) -> Result<()> {
        let reason = if pin {
            CheckpointReason::Hybrid
        } else {
            CheckpointReason::TurnBoundary
        };
        self.store_checkpoint(identity, tier, tokens, pages, reason, logits_pending)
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
        if self.uses_shared_prefix(identity, tier, images) {
            identity.validate()?;
            let scope = SharedPrefixScope::new(&identity.tenant, &self.config);
            let mut state = lock(&self.state)?;
            if state
                .shared_prefix
                .insert(scope, tokens, checkpoint, self.shared_prefix_limit)
            {
                state.stores = state.stores.saturating_add(1);
                return Ok(true);
            }
            return Ok(false);
        }
        let reason = if pin {
            CheckpointReason::Hybrid
        } else {
            CheckpointReason::TurnBoundary
        };
        let logits_pending = checkpoint.logits_pending;
        self.store_physical_checkpoint_with_images(
            StoreInputs {
                identity,
                tier,
                tokens,
                images,
                pages,
                reason,
                logits_pending,
            },
            checkpoint,
        )?;
        Ok(true)
    }

    fn store_unsupported(&mut self, checkpoint: UnsupportedCheckpoint<'_>) -> Result<()> {
        let UnsupportedCheckpoint {
            identity,
            tier,
            tokens,
            error,
            ..
        } = checkpoint;
        self.reject_unsupported_checkpoint(identity, tier, tokens, error)
    }

    fn commit_lookup(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        matched_tokens: usize,
        verified: bool,
    ) -> Result<()> {
        if self.uses_shared_prefix(identity, tier, &[]) {
            identity.validate()?;
            ensure!(
                matched_tokens <= tokens.len(),
                "cache prefix exceeds prompt"
            );
            let scope = SharedPrefixScope::new(&identity.tenant, &self.config);
            let mut state = lock(&self.state)?;
            let mut cache = lock(&self.cache)?;
            if verified {
                state.hits = state.hits.saturating_add(1);
                cache.record_hit(matched_tokens);
            } else {
                state
                    .shared_prefix
                    .remove_matching(&scope, &tokens[..matched_tokens]);
                cache.record_miss();
            }
            return Ok(());
        }
        let Some(effective) = effective_identity(identity)? else {
            return Ok(());
        };
        let identity = &effective;
        let key = RunKey::from_identity(identity)?;
        let conversation = &key.conversation;
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        Self::check_ticket(&state, conversation, identity)?;
        let pending = state
            .pending
            .remove(&key)
            .context("lookup candidate is not pending")?;
        ensure!(
            pending.matched_tokens == matched_tokens
                && matched_tokens <= tokens.len()
                && pending.lease.tier == LeaseTier::from(tier),
            "lookup candidate identity mismatch"
        );
        if verified {
            state.hits = state.hits.saturating_add(1);
            cache.record_hit(matched_tokens);
            if let Some(temperature) = pending.pager_temperature {
                cache.tier_manager.record_hit(
                    &pending.lease,
                    &pending.conversation_id,
                    temperature,
                )?;
            }
            return Ok(());
        }
        cache.record_miss();
        if let Some(attachment) = state.attachments.remove(&key) {
            release_attachment(&mut cache, &attachment)?;
        }
        let mut pages = Vec::new();
        if let Some(entries) = state.stored.get_mut(&key) {
            for entry in entries
                .iter_mut()
                .filter(|entry| entry.checkpoint == pending.checkpoint)
            {
                entry.quarantined = true;
                entry.restore_error = Some("physical restore verification failed".into());
                pages.extend(entry.cache_pages.iter().copied());
            }
        }
        for page in pages {
            cache.kv_pool.quarantine_page(page)?;
        }
        if tier == CacheTier::ZdrBlindRam {
            cache.blind_ram.purge_run(&pending.lease.scope)?;
        }
        Ok(())
    }

    fn release_lookup(&mut self, identity: &RunIdentity, tier: CacheTier) -> Result<()> {
        if tier == CacheTier::TrueZdr
            || (identity.run_id.is_none() && identity.conversation_id.is_none())
        {
            return Ok(());
        }
        let key = RunKey::from_identity(identity)?;
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        if let Some(attachment) = state.attachments.remove(&key) {
            release_attachment(&mut cache, &attachment)?;
        }
        if state.pending.remove(&key).is_some() {
            cache.record_miss();
        }
        Ok(())
    }

    fn run_sequence(&mut self, identity: &RunIdentity) -> Result<u64> {
        let conversation = Zeroizing::new(conversation_id(identity));
        if conversation.is_empty() {
            return Ok(1);
        }
        let state = lock(&self.state)?;
        Ok(Self::sequence(&state, &conversation))
    }

    fn delete_run_if_matches(
        &mut self,
        tenant: &str,
        run_id: &str,
        expected_sequence: u64,
        expected_ticket: u64,
    ) -> Result<u64> {
        self.delete_run_inner(tenant, run_id, None, expected_sequence, expected_ticket)
    }

    fn delete_run_scoped_if_matches(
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
            expected_sequence,
            expected_ticket,
        )
    }

    fn delete_run(&mut self, tenant: &str, run_id: &str) -> Result<u64> {
        let identity = RunIdentity {
            tenant: tenant.into(),
            run_id: Some(run_id.into()),
            ..RunIdentity::default()
        };
        let default_conversation = Zeroizing::new(conversation_id(&identity));
        let state = lock(&self.state)?;
        let selected_conv = state
            .run_id_index
            .get(&(tenant.to_string(), run_id.to_string()))
            .and_then(|list| list.first())
            .filter(|conv| state.runs.contains_key(*conv))
            .unwrap_or(&default_conversation);
        let sequence = Self::sequence(&state, selected_conv);
        let ticket = Self::version(&state, selected_conv).map_or(0, |(_, ticket)| ticket);
        drop(state);
        match self.delete_run_inner(tenant, run_id, None, sequence, ticket) {
            Ok(generation) => Ok(generation),
            Err(error) if ticket == 0 && error.to_string().contains("run is not live") => {
                let scope = CacheScope::from_identity(&identity)?;
                let mut cache = lock(&self.cache)?;
                cache.purge_deleted_run(&scope)?;
                Ok(0)
            }
            Err(error) => Err(error),
        }
    }

    fn wait_for_scrubs(&mut self) -> Result<()> {
        drop(lock(&self.cache)?);
        Ok(())
    }

    fn disconnect_run(&mut self, identity: &RunIdentity) -> Result<usize> {
        let Some(effective) = effective_identity(identity)? else {
            return Ok(0);
        };
        let identity = &effective;
        let key = RunKey::from_identity(identity)?;
        let conversation = &key.conversation;
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        if let Some(attachment) = state.attachments.remove(&key) {
            release_attachment(&mut cache, &attachment)?;
        }
        state.pending.remove(&key);
        state.stored.remove(&key);
        state.blind_digests.remove(&key);
        for mut item in cache.vision_cache.scrub_run(&key.scope)? {
            item.bytes.zeroize();
        }
        let destroyed = cache.disconnect_run(&key.scope)?;
        if let Some(run) = state.runs.get_mut(conversation) {
            run.lease = None;
        }
        Ok(destroyed)
    }

    fn purge_expired(&mut self) -> Result<usize> {
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        let blind = cache.blind_ram.purge_expired()?;
        let ssd = cache.ssd_tier.cleanup_expired()?;
        let expired_runs: Vec<(String, RunLease)> = state
            .runs
            .iter()
            .filter_map(|(conv, run)| {
                let lease = run.lease.as_ref()?;
                (lease.tier == LeaseTier::ZdrBlindRam
                    && !cache
                        .blind_ram
                        .contains(lease, "engine-prefix")
                        .unwrap_or(false))
                .then(|| (conv.clone(), lease.clone()))
            })
            .collect();
        let mut failures = Vec::new();
        for (conv, lease) in expired_runs {
            let key = RunKey::from_lease(&lease, &conv);
            if let Some(attachment) = state.attachments.remove(&key)
                && let Err(error) = release_attachment(&mut cache, &attachment)
            {
                failures.push(format!("attachment release failed: {error:#}"));
            }
            state.pending.remove(&key);
            state.stored.remove(&key);
            state.blind_digests.remove(&key);
            if let Err(error) = cache.kv_pool.purge_scope(&lease.scope) {
                failures.push(format!("expired KV purge failed: {error:#}"));
            }
            let _ = cache.gdp_pool.purge_scope(&lease.scope);
            if let Some(run) = state.runs.get_mut(&conv) {
                run.lease = None;
                run.raw_run_id.zeroize();
                run.raw_conversation_id.zeroize();
                run.scope = None;
            }
        }
        if !failures.is_empty() {
            bail!(failures.join("; "));
        }
        Ok(blind.saturating_add(ssd))
    }

    fn lookup_vision(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        image: &ImageInput,
        policy: LookupPolicy,
    ) -> Result<Option<VisionLookup>> {
        if tier != CacheTier::Standard || identity.no_store {
            return Ok(None);
        }
        let digest = validate_image_metadata(image)?;
        let Some(effective) = effective_identity(identity)? else {
            return Ok(None);
        };
        let identity = &effective;
        let conversation = Zeroizing::new(conversation_id(identity));
        let mut state = lock(&self.state)?;
        let cache = lock(&self.cache)?;
        let sequence = Self::sequence(&state, &conversation);
        Self::admit(&mut state, &cache, &conversation, identity, tier)?;
        let key = vision_key_from_digest(&self.config, identity, image, digest)?;
        cache
            .vision_cache
            .lookup_with_policy(identity, sequence, tier, &key, policy)
    }

    fn store_vision(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        image: &ImageInput,
        payload: &[u8],
        buffers: VisionDeviceBuffers,
    ) -> Result<Option<VisionClaim>> {
        if tier != CacheTier::Standard || identity.no_store {
            return Ok(None);
        }
        let digest = validate_image_metadata(image)?;
        let Some(effective) = effective_identity(identity)? else {
            return Ok(None);
        };
        let identity = &effective;
        let conversation = Zeroizing::new(conversation_id(identity));
        let mut state = lock(&self.state)?;
        let cache = lock(&self.cache)?;
        let sequence = Self::sequence(&state, &conversation);
        Self::admit(&mut state, &cache, &conversation, identity, tier)?;
        let key = vision_key_from_digest(&self.config, identity, image, digest)?;
        cache
            .vision_cache
            .insert_persistent(identity, sequence, tier, &key, payload, buffers)
    }

    fn complete_turn(&mut self, identity: &RunIdentity, tier: CacheTier) -> Result<()> {
        UnifiedCachePort::complete_turn(self, identity, tier, WaitState::WaitingOnUser).map(|_| ())
    }

    fn stats(&self) -> CacheStats {
        self.snapshot().stats
    }
}

impl UnifiedCachePort {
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
            expected_sequence,
            expected_ticket,
        )
    }

    fn delete_run_inner(
        &mut self,
        tenant: &str,
        run_id: &str,
        conversation_id_filter: Option<&str>,
        expected_sequence: u64,
        expected_ticket: u64,
    ) -> Result<u64> {
        let default_identity = RunIdentity {
            tenant: tenant.into(),
            run_id: Some(run_id.into()),
            conversation_id: conversation_id_filter.map(str::to_string),
            deletion_generation_ticket: expected_ticket,
            expected_run_sequence: Some(expected_sequence),
            no_store: false,
        };
        default_identity.validate()?;
        let default_conversation = conversation_id(&default_identity);
        let mut state = lock(&self.state)?;
        let mut cache = lock(&self.cache)?;
        let matched_conversations = if conversation_id_filter.is_some() {
            vec![default_conversation.clone()]
        } else {
            let mut list = state
                .run_id_index
                .get(&(tenant.to_string(), run_id.to_string()))
                .cloned()
                .unwrap_or_default();
            if !list.iter().any(|conv| conv == &default_conversation)
                && (list.is_empty() || state.runs.contains_key(&default_conversation))
            {
                list.push(default_conversation.clone());
            }
            list
        };
        let mut targets = Vec::new();
        for conv in &matched_conversations {
            let run_state = state.runs.get(conv).cloned();
            let target_identity = match (&run_state, conversation_id_filter) {
                (_, Some(explicit_conv)) => RunIdentity {
                    tenant: tenant.into(),
                    run_id: Some(run_id.into()),
                    conversation_id: Some(explicit_conv.to_string()),
                    deletion_generation_ticket: expected_ticket,
                    expected_run_sequence: Some(expected_sequence),
                    no_store: false,
                },
                (Some(run), None) => RunIdentity {
                    tenant: tenant.into(),
                    run_id: run.raw_run_id.clone().or_else(|| Some(run_id.into())),
                    conversation_id: run.raw_conversation_id.clone(),
                    deletion_generation_ticket: expected_ticket,
                    expected_run_sequence: Some(expected_sequence),
                    no_store: false,
                },
                (None, None) => default_identity.clone(),
            };
            let target_scope = CacheScope::from_identity(&target_identity)?;
            targets.push((conv.clone(), target_identity, target_scope));
        }
        let mut latest_generation = 0u64;
        let mut purged_scopes = Vec::new();
        let mut fenced_convs = Vec::new();
        let mut errors = Vec::new();
        for (conv, target_identity, target_scope) in &targets {
            match cache.fence_delete_if_matches(target_identity, expected_sequence) {
                Ok(RunAdmission::Deleted { generation }) => {
                    latest_generation = latest_generation.max(generation);
                    Self::retire_version(
                        &mut state,
                        conv,
                        expected_sequence.saturating_add(1),
                        generation,
                    );
                    fenced_convs.push(conv.clone());
                    purged_scopes.push(target_scope.clone());
                }
                Ok(RunAdmission::Live(_)) => {
                    errors.push("run deletion returned a live lease".to_string());
                }
                Err(error) => {
                    errors.push(format!("{error:#}"));
                }
            }
        }
        if purged_scopes.is_empty() {
            if !errors.is_empty() {
                bail!(errors.join("; "));
            }
            bail!("run is not live");
        }
        for scope in &purged_scopes {
            let attachment_keys: Vec<RunKey> = state
                .attachments
                .keys()
                .filter(|key| key.scope.same_run(scope))
                .cloned()
                .collect();
            for key in attachment_keys {
                if let Some(attachment) = state.attachments.remove(&key)
                    && let Err(error) = release_attachment(&mut cache, &attachment)
                {
                    errors.push(format!("attachment release failed: {error:#}"));
                }
            }
            state.pending.retain(|key, _| !key.scope.same_run(scope));
            match cache.purge_deleted_run(scope) {
                Ok(()) => {
                    state.stored.retain(|key, _| !key.scope.same_run(scope));
                    state
                        .blind_digests
                        .retain(|key, _| !key.scope.same_run(scope));
                }
                Err(error) => {
                    for (stored_key, entries) in &mut state.stored {
                        if stored_key.scope.same_run(scope) {
                            for entry in entries {
                                entry.quarantined = true;
                                entry.restore_error =
                                    Some(format!("delete purge failed: {error:#}"));
                            }
                        }
                    }
                    errors.push(format!("delete purge failed: {error:#}"));
                }
            }
        }
        Self::remove_from_index(&mut state, tenant, run_id, |conv| {
            fenced_convs.iter().any(|item| item == conv)
        });
        if !errors.is_empty() {
            bail!(errors.join("; "));
        }
        state.deletions = state.deletions.saturating_add(1);
        Ok(latest_generation)
    }
}

#[derive(Clone, Debug)]
pub struct BootImage {
    pub path: PathBuf,
    pub manifest: NcbinManifest,
    manifest_ms: f64,
    file_len: u64,
}

#[derive(Clone, Debug)]
pub struct BootImages {
    pub ranks: [BootImage; 2],
    pub vision: Option<BootImage>,
}

impl BootImages {
    fn validate_pair(ranks: &[BootImage; 2]) -> Result<()> {
        ensure!(
            ranks
                .iter()
                .enumerate()
                .all(|(rank, image)| image.manifest.rank == rank as u32
                    && image.manifest.world_size == 2)
                && ranks[0].manifest.section == ranks[1].manifest.section,
            "rank image topology mismatch"
        );
        ensure!(
            ranks[0].manifest.model_id == ranks[1].manifest.model_id
                && ranks[0].manifest.precision_profile == ranks[1].manifest.precision_profile
                && ranks[0].manifest.parallel_mode == ranks[1].manifest.parallel_mode
                && ranks[0].manifest.source_revision == ranks[1].manifest.source_revision
                && ranks[0].manifest.source_index_sha256 == ranks[1].manifest.source_index_sha256
                && ranks[0].manifest.source_shards == ranks[1].manifest.source_shards
                && ranks
                    .iter()
                    .all(|image| image.manifest.section != ncbin::Section::Vision),
            "rank image metadata mismatch"
        );
        ensure!(
            ranks[0].manifest.vision_sidecar == ranks[1].manifest.vision_sidecar,
            "rank vision sidecar declarations mismatch"
        );
        Ok(())
    }

    pub fn discover(model_dir: &Path) -> Result<Self> {
        Self::discover_hot(model_dir, true)
    }

    pub fn discover_hot(model_dir: &Path, verify_sidecar_sha256: bool) -> Result<Self> {
        let ranks = [
            read_boot_image(&model_dir.join("rank0.ncbin"), 0, 2)?,
            read_boot_image(&model_dir.join("rank1.ncbin"), 1, 2)?,
        ];
        Self::validate_pair(&ranks)?;
        let declaration = ranks[0].manifest.vision_sidecar.clone();
        let vision = if let Some(sidecar) = declaration {
            let relative = Path::new(&sidecar.file);
            let mut components = relative.components();
            ensure!(
                matches!(components.next(), Some(std::path::Component::Normal(_)))
                    && components.next().is_none(),
                "vision sidecar filename must be one plain path component"
            );
            let image = read_boot_image(&model_dir.join(relative), 0, 1)?;
            ensure!(
                image.manifest.section == ncbin::Section::Vision
                    && image.manifest.vision_sidecar.is_none(),
                "invalid vision image section"
            );
            ensure!(
                image.file_len == sidecar.byte_len,
                "vision sidecar full-file length mismatch"
            );
            if verify_sidecar_sha256 {
                let actual = ncbin::sha256_file(&image.path)?;
                ensure!(
                    actual == sidecar.sha256,
                    "vision sidecar full-file SHA-256 mismatch"
                );
            }
            ensure!(
                image.manifest.model_id == ranks[0].manifest.model_id
                    && image.manifest.precision_profile == ranks[0].manifest.precision_profile
                    && image.manifest.parallel_mode == ranks[0].manifest.parallel_mode
                    && image.manifest.source_revision == ranks[0].manifest.source_revision
                    && image.manifest.source_index_sha256 == ranks[0].manifest.source_index_sha256
                    && image.manifest.source_shards == ranks[0].manifest.source_shards,
                "vision image metadata mismatch"
            );
            Some(image)
        } else {
            ensure!(
                !model_dir.join("vision.ncbin").exists(),
                "vision sidecar is present but not declared by rank images"
            );
            None
        };
        Ok(Self { ranks, vision })
    }

    pub fn validate_for(&self, precision: PrecisionProfile, mode: ParallelMode) -> Result<()> {
        for image in self.iter() {
            ensure!(
                image.manifest.precision_profile == precision
                    && image.manifest.parallel_mode == mode,
                "boot image precision or parallel mode does not match CLI configuration"
            );
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        2 + usize::from(self.vision.is_some())
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn iter(&self) -> impl Iterator<Item = &BootImage> {
        self.ranks.iter().chain(self.vision.iter())
    }
}

fn read_boot_image(path: &Path, rank: u32, world_size: u32) -> Result<BootImage> {
    let started = Instant::now();
    let header = ncbin::parse_header(path)?;
    ensure!(
        header.manifest.rank == rank && header.manifest.world_size == world_size,
        "unexpected rank metadata in {}",
        path.display()
    );
    ensure!(
        !header.manifest.source_revision.is_empty()
            && !header.manifest.source_index_sha256.is_empty()
            && !header.manifest.source_shards.is_empty(),
        "missing source provenance in {}",
        path.display()
    );
    Ok(BootImage {
        path: path.to_path_buf(),
        manifest: header.manifest,
        manifest_ms: started.elapsed().as_secs_f64() * 1_000.0,
        file_len: header.file_len,
    })
}

fn probe_file_warm(path: &Path) -> BootTemperature {
    if !crate::loader::classify_filesystem(path).is_ok_and(|kind| kind.is_warm_zero_copy()) {
        return BootTemperature::Cold;
    }
    #[cfg(unix)]
    {
        let Ok(file) = std::fs::File::open(path) else {
            return BootTemperature::Cold;
        };
        let Ok(meta) = file.metadata() else {
            return BootTemperature::Cold;
        };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 || meta.len() < page_size as u64 {
            return BootTemperature::Cold;
        }
        let page_size = page_size as usize;
        let total_pages = (meta.len() / page_size as u64) as usize;
        let sample_count = total_pages.min(16);
        let mut resident = 0usize;
        let mut sampled = 0usize;
        let fd = file.as_raw_fd();
        for i in 0..sample_count {
            let page_idx = if sample_count == 1 {
                0
            } else {
                i * (total_pages - 1) / (sample_count - 1)
            };
            let offset = (page_idx as u64).saturating_mul(page_size as u64) as libc::off_t;
            let addr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    page_size,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    offset,
                )
            };
            if addr == libc::MAP_FAILED {
                continue;
            }
            #[cfg(target_os = "linux")]
            let mut vec_byte = 0u8;
            #[cfg(not(target_os = "linux"))]
            let mut vec_byte = 0i8;
            let status = unsafe { libc::mincore(addr, page_size, &mut vec_byte) };
            unsafe {
                libc::munmap(addr, page_size);
            }
            if status == 0 {
                sampled += 1;
                if (vec_byte & 1) != 0 {
                    resident += 1;
                }
            }
        }
        if (WarmBootReport {
            sampled_pages: sampled,
            resident_pages: resident,
            threshold: 0.8,
        })
        .is_warm()
        {
            BootTemperature::Warm
        } else {
            BootTemperature::Cold
        }
    }
    #[cfg(not(unix))]
    {
        BootTemperature::Cold
    }
}

pub trait ReadBackendFactory: Send + Sync {
    fn open(&self, path: &Path, readers: usize) -> Result<Arc<dyn ReadBackend>>;
}

pub trait DirectMappedSink: Send + Sync {
    fn pin_readonly(&self, data: &[u8]) -> bool {
        let _ = data;
        false
    }

    fn unpin_readonly(&self, data: &[u8]) {
        let _ = data;
    }

    fn copy_mapped_chunks(
        &self,
        manifest: &NcbinManifest,
        group: TensorGroup,
        data: &[u8],
    ) -> Result<(u64, f64)>;
}

struct MappedBootFile {
    mmap: memmap2::Mmap,
    sink: Arc<dyn DirectMappedSink>,
}

impl Drop for MappedBootFile {
    fn drop(&mut self) {
        self.sink.unpin_readonly(&self.mmap);
    }
}

pub struct SystemReadBackendFactory;

impl ReadBackendFactory for SystemReadBackendFactory {
    fn open(&self, path: &Path, readers: usize) -> Result<Arc<dyn ReadBackend>> {
        if probe_file_warm(path) == BootTemperature::Warm {
            return Ok(Arc::new(PreadDirect::resident(path, readers)?));
        }
        #[cfg(all(target_os = "linux", feature = "io-uring"))]
        {
            Ok(Arc::new(IoUring::open(
                path,
                readers,
                readers.clamp(1, 64),
            )?))
        }
        #[cfg(not(all(target_os = "linux", feature = "io-uring")))]
        {
            let _ = readers;
            Ok(Arc::new(PreadDirect::open(path, readers)?))
        }
    }
}

pub trait ActivatedAllocation: Send + Sync {
    fn verify_payload(&self, manifest: &WeightKeeperManifest) -> Result<()>;
    fn device_ptr(&self) -> *mut u8;
    fn byte_len(&self) -> usize;
}

pub trait KeeperActivation: Send + Sync {
    fn import_allocation(
        &self,
        manifest: &NcbinManifest,
        device: i32,
        fd: i32,
    ) -> Result<Arc<dyn ActivatedAllocation>>;

    fn replacement_sink(
        &self,
        device: i32,
        allocation: &Arc<dyn ActivatedAllocation>,
    ) -> Result<Arc<dyn DmaSink>>;
}

pub struct ActivatedImport {
    sink: Arc<dyn DmaSink>,
    allocation: Arc<dyn ActivatedAllocation>,
    import: WeightImport,
}

impl ActivatedImport {
    pub fn new(
        sink: Arc<dyn DmaSink>,
        allocation: Arc<dyn ActivatedAllocation>,
        import: WeightImport,
    ) -> Self {
        Self {
            sink,
            allocation,
            import,
        }
    }

    pub fn device_ptr(&self) -> *mut u8 {
        self.allocation.device_ptr()
    }

    pub fn byte_len(&self) -> usize {
        self.allocation.byte_len()
    }

    pub fn sink(&self) -> Arc<dyn DmaSink> {
        self.sink.clone()
    }
}

#[derive(Clone)]
pub enum BootAllocationOwner {
    Sink(Arc<dyn DmaSink>),
    Import(Arc<ActivatedImport>),
}

impl BootAllocationOwner {
    pub fn device_ptr(&self) -> *mut u8 {
        match self {
            Self::Sink(sink) => sink.device_ptr(),
            Self::Import(import) => import.device_ptr(),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Sink(sink) => sink.byte_len(),
            Self::Import(import) => import.byte_len(),
        }
    }
}

#[derive(Clone)]
pub struct BootTensorBinding {
    pub manifest: NcbinManifest,
    pub targets: Vec<u32>,
    pub owner: BootAllocationOwner,
}

pub trait BootGroupBinder: Send + Sync {
    fn bind_group(&self, group: TensorGroup, bindings: &[BootTensorBinding]) -> Result<()>;
}

#[derive(Clone)]
pub struct BootLoaderConfig {
    pub options: BootOptions,
    pub keeper_socket: Option<PathBuf>,
    pub readers: usize,
    pub gpu_numa_nodes: [Option<u32>; 2],
    pub loader_cpus: [Vec<u32>; 2],
    pub device_ordinals: [i32; 2],
    pub backend_factory: Arc<dyn ReadBackendFactory>,
    pub keeper_activation: Option<Arc<dyn KeeperActivation>>,
    pub gds: Option<Arc<dyn GdsCuFile>>,
    pub gds_sinks: Vec<Arc<dyn DmaSink>>,
    pub direct_mapped_sinks: Vec<Option<Arc<dyn DirectMappedSink>>>,
    pub group_binder: Option<Arc<dyn BootGroupBinder>>,
}

impl BootLoaderConfig {
    pub fn can_pin_mapped(&self, bytes: usize) -> bool {
        bytes != 0
            && self
                .options
                .slot_count
                .checked_mul(self.options.chunk_bytes)
                .is_some_and(|budget| bytes <= budget)
    }
}

impl Default for BootLoaderConfig {
    fn default() -> Self {
        #[cfg(feature = "cuda")]
        let keeper_activation: Option<Arc<dyn KeeperActivation>> =
            Some(Arc::new(CudaKeeperActivation));
        #[cfg(not(feature = "cuda"))]
        let keeper_activation: Option<Arc<dyn KeeperActivation>> = None;
        Self {
            options: BootOptions {
                verify_payload_sha256: false,
                ..BootOptions::default()
            },
            keeper_socket: None,
            readers: crate::loader::readers_from_env().unwrap_or(8),
            gpu_numa_nodes: [None; 2],
            loader_cpus: [Vec::new(), Vec::new()],
            device_ordinals: [0, 1],
            backend_factory: Arc::new(SystemReadBackendFactory),
            keeper_activation,
            gds: None,
            gds_sinks: Vec::new(),
            direct_mapped_sinks: Vec::new(),
            group_binder: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageBootMode {
    Undecided,
    Progressive,
    Gds,
    Keeper,
}

struct BootLoaderState {
    images: BootImages,
    config: BootLoaderConfig,
    keeper_client: Option<Arc<dyn WeightKeeperClient>>,
    keeper_connect_attempted: bool,
    registrar: Arc<dyn MemoryRegistrar>,
    sinks: Vec<Arc<dyn DmaSink>>,
    sessions: Vec<Option<ProgressiveSession<'static>>>,
    mapped_files: Vec<Option<Arc<MappedBootFile>>>,
    modes: Vec<ImageBootMode>,
    bounce_pools: Vec<RuntimeBouncePool>,
    activated_imports: Vec<Option<Arc<ActivatedImport>>>,
    ready_states: Vec<ProgressiveReadyState>,
    group_reports: [BootTimingReport; 3],
    aggregate: Option<BootTimingReport>,
    next_group: usize,
    vision: Option<VisionPlacement>,
}

#[derive(Clone)]
pub struct BootLoaderPort {
    inner: Arc<Mutex<BootLoaderState>>,
}

impl BootLoaderPort {
    pub fn probe_keeper_pair(
        images: &BootImages,
        keeper_socket: Option<&Path>,
        client: Option<Arc<dyn WeightKeeperClient>>,
        activation: Option<Arc<dyn KeeperActivation>>,
        device_ordinals: [i32; 2],
    ) -> Result<Option<[Arc<ActivatedImport>; 2]>> {
        let client = match client {
            Some(client) => client,
            None => match keeper_socket {
                Some(path) => match UnixKeeperClient::connect(path) {
                    Ok(client) => Arc::new(client) as Arc<dyn WeightKeeperClient>,
                    Err(error) => {
                        eprintln!(
                            "weight keeper unavailable at {}: {error}; falling back to cold load",
                            path.display()
                        );
                        tracing::warn!(
                            socket = %path.display(),
                            %error,
                            "weight keeper unavailable before sink allocation; falling back to cold load"
                        );
                        return Ok(None);
                    }
                },
                None => return Ok(None),
            },
        };
        let Some(activation) = activation else {
            tracing::warn!(
                socket = ?keeper_socket,
                "weight keeper activation hook missing; falling back to cold load"
            );
            return Ok(None);
        };
        let imported = try_import_keeper_pair(&images.ranks, &client, &activation, device_ordinals);
        if imported.is_none() {
            eprintln!(
                "weight keeper pair import returned none for {:?}; falling back to cold load",
                keeper_socket
            );
            tracing::warn!(
                socket = ?keeper_socket,
                "weight keeper pair import returned none; falling back to cold load"
            );
        }
        Ok(imported)
    }

    pub fn probe_keeper_vision(
        images: &BootImages,
        keeper_socket: Option<&Path>,
        client: Option<Arc<dyn WeightKeeperClient>>,
        activation: Option<Arc<dyn KeeperActivation>>,
        device_ordinals: [i32; 2],
    ) -> Result<Option<Arc<ActivatedImport>>> {
        let (Some(image), Some(activation)) = (&images.vision, activation) else {
            return Ok(None);
        };
        let device = *device_ordinals
            .get(image.manifest.rank as usize)
            .context("vision sidecar has no local device")?;
        let client = match (client, keeper_socket) {
            (Some(client), _) => client,
            (_, Some(path)) => match UnixKeeperClient::connect(path) {
                Ok(client) => Arc::new(client),
                Err(_) => return Ok(None),
            },
            _ => return Ok(None),
        };
        let expected = WeightKeeperManifest::from(&image.manifest);
        match client
            .import(&expected)
            .and_then(|import| activate_import(&activation, image, device, import))
        {
            Ok(import) => Ok(Some(Arc::new(import))),
            Err(error) => {
                tracing::warn!(%error, "loading vision from its verified file");
                Ok(None)
            }
        }
    }

    pub fn from_resident_keeper(
        images: BootImages,
        config: BootLoaderConfig,
        registrar: Arc<dyn MemoryRegistrar>,
        imports: [Arc<ActivatedImport>; 2],
        vision: Arc<ActivatedImport>,
    ) -> Result<Self> {
        let expected = &images
            .vision
            .as_ref()
            .context("missing vision sidecar")?
            .manifest;
        ensure!(
            vision.import.manifest == WeightKeeperManifest::from(expected),
            "vision keeper manifest mismatch"
        );
        let port =
            Self::from_keeper_imports(images, config, registrar, imports, Some(vision.sink()))?;
        {
            let mut state = lock(&port.inner)?;
            state.modes[2] = ImageBootMode::Keeper;
            state.activated_imports[2] = Some(vision);
        }
        Ok(port)
    }

    pub fn from_keeper_imports(
        images: BootImages,
        config: BootLoaderConfig,
        registrar: Arc<dyn MemoryRegistrar>,
        imports: [Arc<ActivatedImport>; 2],
        vision_sink: Option<Arc<dyn DmaSink>>,
    ) -> Result<Self> {
        let mut sinks = vec![imports[0].sink(), imports[1].sink()];
        let mut vision = None;
        if images.vision.is_some() {
            if let Some(sink) = vision_sink {
                sinks.push(sink);
            } else {
                vision = Some(VisionPlacement::OffloadHost);
            }
        }
        let port = Self::new(images, config, registrar, sinks)?;
        {
            let mut state = lock(&port.inner)?;
            state.modes[0] = ImageBootMode::Keeper;
            state.modes[1] = ImageBootMode::Keeper;
            state.activated_imports[0] = Some(imports[0].clone());
            state.activated_imports[1] = Some(imports[1].clone());
            if vision.is_some() {
                state.vision = vision;
            }
        }
        Ok(port)
    }

    pub fn new(
        images: BootImages,
        config: BootLoaderConfig,
        registrar: Arc<dyn MemoryRegistrar>,
        sinks: Vec<Arc<dyn DmaSink>>,
    ) -> Result<Self> {
        ensure!(config.readers > 0, "reader count must be nonzero");
        let image_count = images.len();
        let rank_count = images.ranks.len();
        ensure!(
            sinks.len() == image_count || (images.vision.is_some() && sinks.len() == rank_count),
            "one DMA sink is required per loaded boot image"
        );
        ensure!(
            config.gds.is_some() || config.gds_sinks.is_empty(),
            "GDS sinks require a GDS reader"
        );
        ensure!(
            config.gds.is_none() || config.gds_sinks.len() == sinks.len(),
            "one GDS sink is required per loaded boot image"
        );
        ensure!(
            config.direct_mapped_sinks.is_empty()
                || config.direct_mapped_sinks.len() == sinks.len(),
            "direct mapped sinks must match sink count"
        );
        let initial_vision = (images.vision.is_some() && sinks.len() == rank_count)
            .then_some(VisionPlacement::OffloadHost);
        let sink_count = sinks.len();
        Ok(Self {
            inner: Arc::new(Mutex::new(BootLoaderState {
                images,
                config,
                keeper_client: None,
                keeper_connect_attempted: false,
                registrar,
                sinks,
                sessions: std::iter::repeat_with(|| None).take(sink_count).collect(),
                mapped_files: std::iter::repeat_with(|| None).take(sink_count).collect(),
                modes: vec![ImageBootMode::Undecided; sink_count],
                bounce_pools: Vec::new(),
                activated_imports: std::iter::repeat_with(|| None).take(sink_count).collect(),
                ready_states: Vec::new(),
                group_reports: empty_reports(),
                aggregate: None,
                next_group: 0,
                vision: initial_vision,
            })),
        })
    }

    pub fn report(&self) -> Option<BootTimingReport> {
        lock_recover(&self.inner).aggregate
    }

    pub fn ready_states(&self) -> Vec<ProgressiveReadyState> {
        lock_recover(&self.inner).ready_states.clone()
    }
}

fn empty_report() -> BootTimingReport {
    BootTimingReport {
        cold_or_warm: BootTemperature::Warm,
        ..BootTimingReport::default()
    }
}

fn empty_reports() -> [BootTimingReport; 3] {
    std::array::from_fn(|_| empty_report())
}

fn accumulate_sequential(target: &mut BootTimingReport, source: &BootTimingReport) {
    target.manifest_ms += source.manifest_ms;
    target.alloc_ms += source.alloc_ms;
    target.core_read_ms += source.core_read_ms;
    target.core_h2d_ms += source.core_h2d_ms;
    target.total_ready_ms += source.total_ready_ms;
    if source.text_ready_ms.is_some() {
        target.text_ready_ms = Some(target.total_ready_ms);
    }
    if source.mtp_ready_ms.is_some() {
        target.mtp_ready_ms = Some(target.total_ready_ms);
    }
    if source.vision_ready_ms.is_some() {
        target.vision_ready_ms = Some(target.total_ready_ms);
    }
    target.io += source.io;
    target.bytes_read_disk = target
        .bytes_read_disk
        .saturating_add(source.bytes_read_disk);
    target.bytes_h2d = target.bytes_h2d.saturating_add(source.bytes_h2d);
    if source.cold_or_warm == BootTemperature::Cold {
        target.cold_or_warm = BootTemperature::Cold;
    }
    target.used_keeper |= source.used_keeper;
    target.used_gds |= source.used_gds;
}

fn accumulate_parallel(target: &mut BootTimingReport, source: &BootTimingReport) {
    target.manifest_ms = target.manifest_ms.max(source.manifest_ms);
    target.alloc_ms = target.alloc_ms.max(source.alloc_ms);
    target.core_read_ms = target.core_read_ms.max(source.core_read_ms);
    target.core_h2d_ms = target.core_h2d_ms.max(source.core_h2d_ms);
    if let Some(value) = source.text_ready_ms {
        target.text_ready_ms = Some(target.text_ready_ms.map_or(value, |cur| cur.max(value)));
    }
    if let Some(value) = source.mtp_ready_ms {
        target.mtp_ready_ms = Some(target.mtp_ready_ms.map_or(value, |cur| cur.max(value)));
    }
    if let Some(value) = source.vision_ready_ms {
        target.vision_ready_ms = Some(target.vision_ready_ms.map_or(value, |cur| cur.max(value)));
    }
    target.total_ready_ms = target.total_ready_ms.max(source.total_ready_ms);
    target.io += source.io;
    target.bytes_read_disk = target
        .bytes_read_disk
        .saturating_add(source.bytes_read_disk);
    target.bytes_h2d = target.bytes_h2d.saturating_add(source.bytes_h2d);
    if source.cold_or_warm == BootTemperature::Cold {
        target.cold_or_warm = BootTemperature::Cold;
    }
    target.used_keeper |= source.used_keeper;
    target.used_gds |= source.used_gds;
}

fn verify_boot_image(image: &BootImage, options: &BootOptions) -> Result<()> {
    let meta = std::fs::metadata(&image.path)
        .with_context(|| format!("stat boot image {}", image.path.display()))?;
    ensure!(
        meta.len() == image.file_len,
        "boot image length changed after discovery"
    );
    if options.verify_payload_sha256 {
        let header = ncbin::parse_header(&image.path)?;
        ensure!(
            header.manifest.weights_fingerprint == image.manifest.weights_fingerprint,
            "boot image changed after discovery"
        );
        ncbin::verify_file(&image.path).context("payload SHA-256 verification failed")?;
    }
    if let Some(expected) = options.expected_file_sha256.as_deref() {
        let actual = ncbin::sha256_file(&image.path)?;
        ensure!(actual == expected, "full-file SHA-256 mismatch");
    }
    Ok(())
}

fn ready_for_group(group: TensorGroup) -> ProgressiveReadyState {
    match group {
        TensorGroup::Core => ProgressiveReadyState::TextReady,
        TensorGroup::Mtp => ProgressiveReadyState::TextAndMtpReady,
        TensorGroup::Vision => ProgressiveReadyState::FullyReady,
    }
}

fn set_group_ready(report: &mut BootTimingReport, group: TensorGroup, elapsed: f64) {
    report.total_ready_ms = elapsed;
    match group {
        TensorGroup::Core => report.text_ready_ms = Some(elapsed),
        TensorGroup::Mtp => report.mtp_ready_ms = Some(elapsed),
        TensorGroup::Vision => report.vision_ready_ms = Some(elapsed),
    }
}

fn image_indices(state: &BootLoaderState, group: TensorGroup) -> Vec<usize> {
    match group {
        TensorGroup::Core | TensorGroup::Mtp => vec![0, 1],
        TensorGroup::Vision if state.vision == Some(VisionPlacement::OffloadHost) => Vec::new(),
        TensorGroup::Vision if state.images.vision.is_some() => vec![2],
        TensorGroup::Vision => vec![0, 1],
    }
}

fn tensor_binding(state: &BootLoaderState, index: usize) -> Result<BootTensorBinding> {
    let image = state
        .images
        .iter()
        .nth(index)
        .context("boot image index out of bounds")?
        .clone();
    let owner = match state.activated_imports.get(index).and_then(Option::as_ref) {
        Some(import) => BootAllocationOwner::Import(import.clone()),
        None => BootAllocationOwner::Sink(
            state
                .sinks
                .get(index)
                .context("DMA sink index out of bounds")?
                .clone(),
        ),
    };
    ensure!(!owner.device_ptr().is_null(), "tensor binding base is null");
    ensure!(
        u64::try_from(owner.byte_len())? >= image.manifest.payload_byte_len,
        "tensor binding allocation is too small"
    );
    let targets = if index == state.images.ranks.len() {
        vec![0, 1]
    } else {
        vec![image.manifest.rank]
    };
    ensure!(
        targets.iter().all(|rank| *rank < 2),
        "tensor binding rank is outside the world"
    );
    Ok(BootTensorBinding {
        manifest: image.manifest,
        targets,
        owner,
    })
}

fn last_group_for_image(state: &BootLoaderState, index: usize) -> TensorGroup {
    if index < state.images.ranks.len() && state.images.vision.is_some() {
        TensorGroup::Mtp
    } else {
        TensorGroup::Vision
    }
}

fn keeper_client(state: &mut BootLoaderState) -> Option<Arc<dyn WeightKeeperClient>> {
    if state.keeper_connect_attempted {
        return state.keeper_client.clone();
    }
    state.keeper_connect_attempted = true;
    let client = match &state.config.keeper_socket {
        Some(path) => match UnixKeeperClient::connect(path) {
            Ok(client) => Some(Arc::new(client) as Arc<dyn WeightKeeperClient>),
            Err(error) => {
                tracing::warn!(%error, "weight keeper unavailable; using another boot mode");
                None
            }
        },
        None => None,
    };
    state.keeper_client = client.clone();
    client
}

fn boot_gds_parts(
    config: &BootLoaderConfig,
    image: &BootImage,
    sink: &Arc<dyn DmaSink>,
    initial_mode: ImageBootMode,
    group: TensorGroup,
) -> Result<BootTimingReport> {
    let reader = config.gds.as_ref().context("GDS reader is missing")?;
    verify_boot_image(image, &config.options)?;
    sink.activate()?;
    ensure!(!sink.device_ptr().is_null(), "GDS destination is null");
    let temperature = probe_file_warm(&image.path);
    let file = std::fs::File::open(&image.path)?;
    let started = Instant::now();
    let mut report = BootTimingReport {
        cold_or_warm: temperature,
        ..BootTimingReport::default()
    };
    if initial_mode == ImageBootMode::Undecided {
        report.manifest_ms = image.manifest_ms;
    }
    for chunk in plan_group_chunks(&image.manifest, group, config.options.chunk_bytes)? {
        let device_offset = chunk
            .file_offset
            .checked_sub(image.manifest.payload_offset)
            .context("GDS chunk precedes the payload")?;
        let end = device_offset
            .checked_add(chunk.byte_len as u64)
            .context("GDS device range overflow")?;
        ensure!(
            end <= sink.byte_len() as u64,
            "GDS destination is too small"
        );
        let device_ptr = (sink.device_ptr() as usize)
            .checked_add(device_offset as usize)
            .context("GDS device offset overflow")? as *mut u8;
        let completion =
            reader.read_to_device(&file, chunk.file_offset, device_ptr, chunk.byte_len)?;
        ensure!(
            completion.byte_len == chunk.byte_len,
            "short GDS read at file offset {}",
            chunk.file_offset
        );
        let complete_direct = completion.kind == GdsReadKind::Direct;
        report.used_gds |= complete_direct;
        report.bytes_read_disk = report
            .bytes_read_disk
            .checked_add(completion.byte_len as u64)
            .context("GDS disk byte counter overflow")?;
        report.bytes_h2d = report
            .bytes_h2d
            .checked_add(completion.byte_len as u64)
            .context("GDS H2D byte counter overflow")?;
    }
    let elapsed = started.elapsed().as_secs_f64() * 1_000.0;
    if group == TensorGroup::Core {
        report.core_read_ms = elapsed;
        report.core_h2d_ms = elapsed;
    }
    set_group_ready(&mut report, group, elapsed);
    Ok(report)
}

fn boot_warm_tmpfs_direct(
    image: &BootImage,
    config: &BootLoaderConfig,
    direct: &Arc<dyn DirectMappedSink>,
    mapped_slot: &mut Option<Arc<MappedBootFile>>,
    last_group: TensorGroup,
    group: TensorGroup,
) -> Result<Option<BootTimingReport>> {
    if mapped_slot.is_none() {
        if probe_file_warm(&image.path) != BootTemperature::Warm {
            return Ok(None);
        }
        let file = std::fs::File::open(&image.path)?;
        let len = usize::try_from(file.metadata()?.len())?;
        if !config.can_pin_mapped(len) {
            return Ok(None);
        }
        verify_boot_image(image, &config.options)?;
        let mmap = unsafe { memmap2::MmapOptions::new().len(len).map(&file)? };
        if !direct.pin_readonly(&mmap) {
            return Ok(None);
        }
        *mapped_slot = Some(Arc::new(MappedBootFile {
            mmap,
            sink: direct.clone(),
        }));
    }
    let started = Instant::now();
    let mapped = mapped_slot
        .as_ref()
        .context("mapped tmpfs boot file missing")?;
    let (bytes, h2d_ms) = direct.copy_mapped_chunks(&image.manifest, group, &mapped.mmap)?;
    if group == last_group {
        mapped_slot.take();
    }
    let elapsed = started.elapsed().as_secs_f64() * 1_000.0;
    let mut report = BootTimingReport {
        manifest_ms: image.manifest_ms,
        bytes_h2d: bytes,
        cold_or_warm: BootTemperature::Warm,
        ..BootTimingReport::default()
    };
    if group == TensorGroup::Core {
        report.core_h2d_ms = h2d_ms;
    }
    set_group_ready(&mut report, group, elapsed);
    Ok(Some(report))
}

struct ProgressiveSlotCtx<'a> {
    config: &'a BootLoaderConfig,
    sink: Arc<dyn DmaSink>,
    registrar: Arc<dyn MemoryRegistrar>,
    direct: Option<Arc<dyn DirectMappedSink>>,
}

fn boot_progressive_slot(
    ctx: ProgressiveSlotCtx<'_>,
    image: &BootImage,
    session_slot: &mut Option<ProgressiveSession<'static>>,
    mapped_slot: &mut Option<Arc<MappedBootFile>>,
    last_group: TensorGroup,
    group: TensorGroup,
) -> Result<(BootTimingReport, Option<RuntimeBouncePool>)> {
    let ProgressiveSlotCtx {
        config,
        sink,
        registrar,
        direct,
    } = ctx;
    if session_slot.is_none()
        && let Some(direct_sink) = direct
        && let Some(report) =
            boot_warm_tmpfs_direct(image, config, &direct_sink, mapped_slot, last_group, group)?
    {
        return Ok((report, None));
    }
    if session_slot.is_none() {
        let readers = config.readers.min(config.options.slot_count);
        let backend = config.backend_factory.open(&image.path, readers)?;
        let numa_node = config
            .gpu_numa_nodes
            .get(image.manifest.rank as usize)
            .copied()
            .flatten();
        let session = ProgressiveSession::with_shared_on_numa(
            &image.path,
            backend,
            sink,
            registrar,
            config.options.clone(),
            numa_node,
        )?;
        *session_slot = Some(session);
    }
    let report = session_slot
        .as_mut()
        .context("progressive session is missing")?
        .load_group(group, |_| {})?;
    let bounce_pool = if group == last_group {
        let session = session_slot
            .take()
            .context("progressive session is missing")?;
        Some(session.finish()?.bounce_pool)
    } else {
        None
    };
    Ok((report, bounce_pool))
}

fn activate_import(
    activation: &Arc<dyn KeeperActivation>,
    image: &BootImage,
    device: i32,
    import: WeightImport,
) -> Result<ActivatedImport> {
    let expected = WeightKeeperManifest::from(&image.manifest);
    ensure!(
        import.manifest == expected,
        "weight keeper manifest mismatch"
    );
    match &import.handle {
        AllocationHandle::Token(_) => {
            bail!("token keeper handles cannot activate production device memory")
        }
        #[cfg(unix)]
        AllocationHandle::Fd(fd) => {
            let allocation =
                activation.import_allocation(&image.manifest, device, fd.as_raw_fd())?;
            ensure!(
                !allocation.device_ptr().is_null(),
                "activated allocation is null"
            );
            ensure!(
                allocation.byte_len() as u64 >= image.manifest.payload_byte_len,
                "activated allocation is too small"
            );
            let sink = activation.replacement_sink(device, &allocation)?;
            ensure!(
                sink.device_ptr() == allocation.device_ptr()
                    && sink.byte_len() >= allocation.byte_len(),
                "replacement DMA sink does not cover the activated allocation"
            );
            Ok(ActivatedImport::new(sink, allocation, import))
        }
    }
}

fn try_import_keeper_pair(
    ranks: &[BootImage; 2],
    client: &Arc<dyn WeightKeeperClient>,
    activation: &Arc<dyn KeeperActivation>,
    device_ordinals: [i32; 2],
) -> Option<[Arc<ActivatedImport>; 2]> {
    if let Err(error) = BootImages::validate_pair(ranks) {
        tracing::warn!(%error, "invalid keeper image pair");
        return None;
    }
    let expected0 = WeightKeeperManifest::from(&ranks[0].manifest);
    let expected1 = WeightKeeperManifest::from(&ranks[1].manifest);
    let import0 = match client.import(&expected0) {
        Ok(import) => import,
        Err(error) => {
            eprintln!("weight keeper rank 0 import failed: {error}; falling back both ranks");
            tracing::warn!(%error, "weight keeper rank 0 import failed; falling back both ranks");
            return None;
        }
    };
    let import1 = match client.import(&expected1) {
        Ok(import) => import,
        Err(error) => {
            drop(import0);
            eprintln!("weight keeper rank 1 import failed: {error}; falling back both ranks");
            tracing::warn!(%error, "weight keeper rank 1 import failed; falling back both ranks");
            return None;
        }
    };
    if import0.manifest != expected0 || import1.manifest != expected1 {
        tracing::warn!("weight keeper rank manifest mismatch");
        return None;
    }
    let activated0 = match activate_import(activation, &ranks[0], device_ordinals[0], import0) {
        Ok(activated) => Arc::new(activated),
        Err(error) => {
            drop(import1);
            eprintln!("weight keeper rank 0 activation failed: {error}; falling back both ranks");
            tracing::warn!(%error, "weight keeper rank 0 activation failed; falling back both ranks");
            return None;
        }
    };
    let activated1 = match activate_import(activation, &ranks[1], device_ordinals[1], import1) {
        Ok(activated) => Arc::new(activated),
        Err(error) => {
            drop(activated0);
            eprintln!("weight keeper rank 1 activation failed: {error}; falling back both ranks");
            tracing::warn!(%error, "weight keeper rank 1 activation failed; falling back both ranks");
            return None;
        }
    };
    Some([activated0, activated1])
}

impl LoaderPort for BootLoaderPort {
    fn load_group(
        &mut self,
        group: TensorGroup,
        vision: VisionPlacement,
    ) -> Result<BootTimingReport> {
        let mut state = lock(&self.inner)?;
        if let Some(previous) = state.vision {
            ensure!(previous == vision, "vision placement changed during boot");
        } else {
            state.vision = Some(vision);
        }
        let group_index = match group {
            TensorGroup::Core => 0,
            TensorGroup::Mtp => 1,
            TensorGroup::Vision => 2,
        };
        ensure!(
            state.next_group == group_index,
            "boot groups must be loaded in Core, Mtp, Vision order"
        );
        if group == TensorGroup::Vision
            && vision == VisionPlacement::Resident
            && state.images.vision.is_some()
            && state.sinks.len() < state.images.len()
        {
            bail!("resident vision requested without a vision DMA sink");
        }
        let indices = image_indices(&state, group);
        let mut combined = empty_report();
        if indices.is_empty() {
            set_group_ready(&mut combined, group, 0.0);
            state.group_reports[group_index] = combined;
            let aggregate = state.aggregate.get_or_insert_with(empty_report);
            accumulate_sequential(aggregate, &combined);
            state.ready_states.push(ready_for_group(group));
            state.next_group = group_index + 1;
            return Ok(combined);
        }
        if group == TensorGroup::Core
            && state.modes[0] == ImageBootMode::Undecided
            && state.modes[1] == ImageBootMode::Undecided
            && let Some(client) = keeper_client(&mut state)
            && let Some(activation) = state.config.keeper_activation.clone()
        {
            let started = Instant::now();
            if let Some([act0, act1]) = try_import_keeper_pair(
                &state.images.ranks,
                &client,
                &activation,
                state.config.device_ordinals,
            ) {
                let elapsed = started.elapsed().as_secs_f64() * 1_000.0;
                for (index, activated) in [act0, act1].into_iter().enumerate() {
                    state.sinks[index] = activated.sink();
                    state.activated_imports[index] = Some(activated);
                    state.modes[index] = ImageBootMode::Keeper;
                }
                let mut report = BootTimingReport {
                    manifest_ms: state.images.ranks[0]
                        .manifest_ms
                        .max(state.images.ranks[1].manifest_ms),
                    alloc_ms: elapsed,
                    cold_or_warm: BootTemperature::Warm,
                    used_keeper: true,
                    ..BootTimingReport::default()
                };
                set_group_ready(&mut report, group, elapsed);
                accumulate_parallel(&mut combined, &report);
                if let Some(binder) = state.config.group_binder.clone() {
                    let bindings = indices
                        .iter()
                        .copied()
                        .map(|index| tensor_binding(&state, index))
                        .collect::<Result<Vec<_>>>()?;
                    binder.bind_group(group, &bindings)?;
                }
                state.group_reports[group_index] = combined;
                let aggregate = state.aggregate.get_or_insert_with(empty_report);
                accumulate_sequential(aggregate, &combined);
                state.ready_states.push(ready_for_group(group));
                state.next_group = group_index + 1;
                return Ok(combined);
            }
        }
        let config = state.config.clone();
        let registrar = state.registrar.clone();
        let mut work_items = Vec::with_capacity(indices.len());
        for &index in &indices {
            let image = state
                .images
                .iter()
                .nth(index)
                .expect("image index valid")
                .clone();
            let sink = state.sinks[index].clone();
            let gds_sink = config.gds_sinks.get(index).cloned();
            let direct_sink = config.direct_mapped_sinks.get(index).and_then(Clone::clone);
            let mode = state.modes[index];
            let session = state.sessions[index].take();
            let mapped = state.mapped_files[index].take();
            let last_group = last_group_for_image(&state, index);
            let device = if index < config.device_ordinals.len() {
                config.device_ordinals[index]
            } else {
                config.device_ordinals[0]
            };
            work_items.push((
                index,
                device,
                image,
                sink,
                gds_sink,
                direct_sink,
                mode,
                session,
                mapped,
                last_group,
            ));
        }
        type SlotOutcome = (
            usize,
            ImageBootMode,
            Option<ProgressiveSession<'static>>,
            Option<Arc<MappedBootFile>>,
            Result<(BootTimingReport, Option<RuntimeBouncePool>)>,
        );
        let outcomes: Vec<SlotOutcome> = std::thread::scope(|scope| {
            let handles: Vec<_> = work_items
                .into_iter()
                .map(
                    |(
                        index,
                        device,
                        image,
                        sink,
                        gds_sink,
                        direct_sink,
                        mode,
                        mut session,
                        mut mapped,
                        last_group,
                    )| {
                        let config = &config;
                        let registrar = &registrar;
                        scope.spawn(move || {
                            let rank = image.manifest.rank as usize;
                            if let Some(cpus) = config.loader_cpus.get(rank)
                                && !cpus.is_empty()
                                && !crate::host_runtime::pin_current_thread_mask(cpus)
                            {
                                tracing::warn!(device, "loader CPU affinity unavailable");
                            }
                            if let Some(Some(numa)) = config.gpu_numa_nodes.get(rank)
                                && !crate::host_runtime::set_numa_mempolicy(*numa)
                            {
                                tracing::warn!(
                                    device,
                                    numa,
                                    "failed to bind NUMA mempolicy for loader thread"
                                );
                            }
                            match mode {
                                ImageBootMode::Keeper => {
                                    let started = Instant::now();
                                    let mut report = BootTimingReport {
                                        cold_or_warm: BootTemperature::Warm,
                                        used_keeper: true,
                                        ..BootTimingReport::default()
                                    };
                                    set_group_ready(
                                        &mut report,
                                        group,
                                        started.elapsed().as_secs_f64() * 1_000.0,
                                    );
                                    (index, mode, session, mapped, Ok((report, None)))
                                }
                                ImageBootMode::Progressive => {
                                    let result = boot_progressive_slot(
                                        ProgressiveSlotCtx {
                                            config,
                                            sink,
                                            registrar: registrar.clone(),
                                            direct: direct_sink,
                                        },
                                        &image,
                                        &mut session,
                                        &mut mapped,
                                        last_group,
                                        group,
                                    );
                                    (index, ImageBootMode::Progressive, session, mapped, result)
                                }
                                ImageBootMode::Gds => {
                                    let sink_ref = gds_sink.as_ref().unwrap_or(&sink);
                                    let result =
                                        boot_gds_parts(config, &image, sink_ref, mode, group)
                                            .map(|report| (report, None));
                                    (index, ImageBootMode::Gds, session, mapped, result)
                                }
                                ImageBootMode::Undecided => {
                                    if config.gds.is_some() {
                                        let sink_ref = gds_sink.as_ref().unwrap_or(&sink);
                                        match boot_gds_parts(config, &image, sink_ref, mode, group)
                                        {
                                            Ok(report) => (
                                                index,
                                                ImageBootMode::Gds,
                                                session,
                                                mapped,
                                                Ok((report, None)),
                                            ),
                                            Err(error) => {
                                                tracing::warn!(
                                                    %error,
                                                    path = %image.path.display(),
                                                    "GDS boot failed; using progressive boot"
                                                );
                                                let result = boot_progressive_slot(
                                                    ProgressiveSlotCtx {
                                                        config,
                                                        sink,
                                                        registrar: registrar.clone(),
                                                        direct: direct_sink,
                                                    },
                                                    &image,
                                                    &mut session,
                                                    &mut mapped,
                                                    last_group,
                                                    group,
                                                );
                                                (
                                                    index,
                                                    ImageBootMode::Progressive,
                                                    session,
                                                    mapped,
                                                    result,
                                                )
                                            }
                                        }
                                    } else {
                                        let result = boot_progressive_slot(
                                            ProgressiveSlotCtx {
                                                config,
                                                sink,
                                                registrar: registrar.clone(),
                                                direct: direct_sink,
                                            },
                                            &image,
                                            &mut session,
                                            &mut mapped,
                                            last_group,
                                            group,
                                        );
                                        (index, ImageBootMode::Progressive, session, mapped, result)
                                    }
                                }
                            }
                        })
                    },
                )
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("rank loader thread panicked"))
                .collect()
        });
        for (index, mode, session, mapped, outcome) in outcomes {
            state.modes[index] = mode;
            state.sessions[index] = session;
            state.mapped_files[index] = mapped;
            let (report, bounce_pool) = outcome?;
            if let Some(pool) = bounce_pool {
                state.bounce_pools.push(pool);
            }
            accumulate_parallel(&mut combined, &report);
        }
        if let Some(binder) = state.config.group_binder.clone() {
            let bindings = indices
                .iter()
                .copied()
                .map(|index| tensor_binding(&state, index))
                .collect::<Result<Vec<_>>>()?;
            binder.bind_group(group, &bindings)?;
        }
        state.group_reports[group_index] = combined;
        let aggregate = state.aggregate.get_or_insert_with(empty_report);
        accumulate_sequential(aggregate, &combined);
        state.ready_states.push(ready_for_group(group));
        state.next_group = group_index + 1;
        Ok(combined)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaEventQuery {
    Ready,
    NotReady,
}

pub trait CudaEventApi: Send + Sync {
    fn query(&self, event: usize) -> Result<CudaEventQuery>;
    fn record(&self, event: usize, stream: usize) -> Result<()>;
    fn synchronize(&self, event: usize) -> Result<()>;
    fn destroy(&self, event: usize) -> Result<()>;
    fn synchronize_stream(&self, stream: usize) -> Result<()>;
}

#[derive(Clone)]
pub struct PendingCudaEvent {
    ptr: usize,
    stream: usize,
    device_offset: u64,
    byte_len: usize,
    arena: ArenaHandle,
    recorded: bool,
}

impl PendingCudaEvent {
    pub fn new(
        ptr: usize,
        stream: usize,
        device_offset: u64,
        byte_len: usize,
        arena: ArenaHandle,
    ) -> Self {
        Self {
            ptr,
            stream,
            device_offset,
            byte_len,
            arena,
            recorded: false,
        }
    }

    pub fn arena(&self) -> &ArenaHandle {
        &self.arena
    }

    pub fn stream(&self) -> usize {
        self.stream
    }

    pub fn device_offset(&self) -> u64 {
        self.device_offset
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
}

pub struct CudaEventRegistry {
    events: HashMap<u64, PendingCudaEvent>,
    quarantined: bool,
}

impl CudaEventRegistry {
    pub fn new() -> Self {
        Self {
            events: HashMap::new(),
            quarantined: false,
        }
    }

    pub fn insert(&mut self, id: u64, pending: PendingCudaEvent) -> Result<()> {
        ensure!(!self.quarantined, "CUDA event registry is quarantined");
        ensure!(id != 0 && pending.ptr != 0, "invalid CUDA event");
        ensure!(!self.events.contains_key(&id), "duplicate CUDA event id");
        self.events.insert(id, pending);
        Ok(())
    }

    pub fn get(&self, id: u64) -> Result<PendingCudaEvent> {
        self.events
            .get(&id)
            .cloned()
            .context("DMA event is not owned by this sink")
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn ids(&self) -> Vec<u64> {
        self.events.keys().copied().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    pub fn mark_quarantined(&mut self) {
        self.quarantined = true;
    }

    fn quarantine(&mut self, error: anyhow::Error) -> anyhow::Error {
        self.quarantined = true;
        error
    }

    fn ensure_usable(&self) -> Result<()> {
        ensure!(!self.quarantined, "CUDA event registry is quarantined");
        Ok(())
    }

    pub fn record(&mut self, api: &dyn CudaEventApi, id: u64, stream: usize) -> Result<()> {
        self.ensure_usable()?;
        let pending = self.get(id)?;
        ensure!(!pending.recorded, "DMA event was already recorded");
        if let Err(error) = api.record(pending.ptr, stream) {
            return Err(self.quarantine(error.context("cudaEventRecord")));
        }
        if let Some(stored) = self.events.get_mut(&id) {
            stored.recorded = true;
        }
        Ok(())
    }

    pub fn synchronize(
        &mut self,
        api: &dyn CudaEventApi,
        id: u64,
        stream: usize,
        defer: bool,
    ) -> Result<()> {
        self.ensure_usable()?;
        let pending = self.get(id)?;
        if !defer {
            ensure!(pending.recorded, "DMA event has not been recorded");
        }
        let query = match api.query(pending.ptr) {
            Ok(query) => query,
            Err(error) => return Err(self.quarantine(error.context("cudaEventQuery"))),
        };
        if defer
            && (!pending.recorded || query == CudaEventQuery::NotReady)
            && let Err(error) = api.synchronize_stream(stream)
        {
            return Err(self.quarantine(error.context("cudaStreamSynchronize")));
        }
        if let Err(error) = api.synchronize(pending.ptr) {
            return Err(self.quarantine(error.context("cudaEventSynchronize")));
        }
        if let Err(error) = api.destroy(pending.ptr) {
            return Err(self.quarantine(error.context("cudaEventDestroy")));
        }
        self.events.remove(&id);
        Ok(())
    }

    pub fn abort(&mut self, api: &dyn CudaEventApi, id: u64, stream: usize) -> Result<()> {
        self.ensure_usable()?;
        let pending = self.get(id)?;
        if let Err(error) = api.synchronize_stream(stream) {
            return Err(self.quarantine(error.context("cudaStreamSynchronize")));
        }
        if let Err(error) = api.destroy(pending.ptr) {
            return Err(self.quarantine(error.context("cudaEventDestroy")));
        }
        self.events.remove(&id);
        Ok(())
    }
}

impl Default for CudaEventRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CudaEventRegistry {
    fn drop(&mut self) {
        for (_, pending) in self.events.drain() {
            std::mem::forget(pending);
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_runtime_glue {
    use std::ffi::{c_int, c_uint, c_void};
    #[cfg(feature = "gds")]
    use std::fs::File;
    #[cfg(all(feature = "gds", not(unix)))]
    use std::io::{Read, Seek, SeekFrom};
    #[cfg(all(feature = "gds", unix))]
    use std::os::fd::AsRawFd;
    #[cfg(all(feature = "gds", unix))]
    use std::os::unix::fs::{FileExt, MetadataExt};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use anyhow::{Context, Result, anyhow, bail, ensure};
    use sha2::{Digest, Sha256};

    use super::{
        ActivatedAllocation, CudaEventApi, CudaEventQuery, CudaEventRegistry, DirectMappedSink,
        KeeperActivation, PendingCudaEvent, lock, lock_recover,
    };
    use crate::loader::{DmaEvent, DmaRequest, DmaSink, MemoryRegistrar, plan_group_chunks};
    #[cfg(feature = "gds")]
    use crate::loader::{GdsCuFile, GdsReadCompletion, GdsReadKind, GdsStats};
    use crate::model_config::TensorGroup;
    use crate::ncbin::NcbinManifest;
    use crate::weight_keeper::{AllocationHandle, KeeperAllocation, WeightKeeperManifest};

    #[cfg(unix)]
    use std::os::fd::RawFd;
    #[cfg(any(target_os = "linux", all(feature = "gds", unix)))]
    use std::os::fd::{FromRawFd, OwnedFd};
    #[cfg(not(unix))]
    type RawFd = c_int;

    const CUDA_SUCCESS: c_int = 0;
    const CUDA_ERROR_NOT_READY: c_int = 600;
    const CUDA_HOST_REGISTER_PORTABLE: c_uint = 1;
    const CUDA_HOST_REGISTER_READ_ONLY: c_uint = 8;
    const CUDA_STREAM_NON_BLOCKING: c_uint = 1;
    const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;
    const CUDA_MEMCPY_DEFAULT: c_int = 4;
    const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
    const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
    const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: c_uint = 1;
    const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
    const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;
    const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;
    const DIRECT_MAPPED_CHUNK_BYTES: usize = 64 * 1024 * 1024;
    const VMM_VERIFY_CHUNK_BYTES: usize = 16 * 1024 * 1024;
    #[cfg(feature = "gds")]
    const DIRECT_IO_ALIGNMENT: u64 = 4_096;
    #[cfg(feature = "gds")]
    const CUDA_HOST_ALLOC_PORTABLE: c_uint = 1;
    #[cfg(feature = "gds")]
    const CU_FILE_HANDLE_TYPE_OPAQUE_FD: c_int = 1;
    #[cfg(feature = "gds")]
    const GDS_STAGING_BYTES: usize = 16 * 1024 * 1024;
    #[cfg(feature = "gds")]
    const GDS_CHUNK_BYTES: usize = 16 * 1024 * 1024;
    #[cfg(feature = "gds")]
    const GDS_THREADS: usize = 8;

    fn check_cuda(status: c_int, operation: &str) -> Result<()> {
        if status == CUDA_SUCCESS {
            Ok(())
        } else {
            bail!("{operation} failed with CUDA runtime status {status}")
        }
    }

    fn check_driver(status: c_int, operation: &str) -> Result<()> {
        if status == CUDA_SUCCESS {
            Ok(())
        } else {
            bail!("{operation} failed with CUDA driver status {status}")
        }
    }

    pub(super) fn checked_device_range(
        offset: u64,
        byte_len: usize,
        capacity: usize,
    ) -> Result<usize> {
        let start = usize::try_from(offset).context("device offset does not fit in usize")?;
        let end = start
            .checked_add(byte_len)
            .context("device range overflow")?;
        ensure!(end <= capacity, "device range exceeds allocation");
        Ok(start)
    }

    pub(super) fn aligned_len(byte_len: usize, granularity: usize) -> Result<usize> {
        ensure!(byte_len > 0, "allocation cannot be empty");
        ensure!(granularity > 0, "allocation granularity cannot be zero");
        let units = byte_len
            .checked_add(granularity - 1)
            .context("allocation rounding overflow")?
            / granularity;
        units
            .checked_mul(granularity)
            .context("allocation length overflow")
    }

    #[cfg(feature = "gds")]
    pub(super) fn direct_aligned(offset: u64, device_ptr: usize, byte_len: usize) -> bool {
        byte_len > 0
            && offset.is_multiple_of(DIRECT_IO_ALIGNMENT)
            && (device_ptr as u64).is_multiple_of(DIRECT_IO_ALIGNMENT)
            && (byte_len as u64).is_multiple_of(DIRECT_IO_ALIGNMENT)
    }

    fn record_error(slot: &mut Option<String>, error: &anyhow::Error) {
        let message = format!("{error:#}");
        match slot {
            Some(existing) => {
                existing.push_str("; ");
                existing.push_str(&message);
            }
            None => *slot = Some(message),
        }
    }

    fn take_recorded_error(slot: &mut Option<String>) -> Result<()> {
        match slot.take() {
            Some(error) => Err(anyhow!(error)),
            None => Ok(()),
        }
    }

    fn combine_failures(failures: Vec<String>) -> Result<()> {
        if failures.is_empty() {
            Ok(())
        } else {
            Err(anyhow!(failures.join("; ")))
        }
    }

    #[link(name = "cudart")]
    unsafe extern "C" {
        fn cudaHostRegister(ptr: *mut c_void, byte_len: usize, flags: c_uint) -> c_int;
        fn cudaHostUnregister(ptr: *mut c_void) -> c_int;
        fn cudaMalloc(ptr: *mut *mut c_void, byte_len: usize) -> c_int;
        fn cudaFree(ptr: *mut c_void) -> c_int;
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
        fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
        fn cudaMemcpyAsync(
            destination: *mut c_void,
            source: *const c_void,
            byte_len: usize,
            kind: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaMemcpy(
            destination: *mut c_void,
            source: *const c_void,
            byte_len: usize,
            kind: c_int,
        ) -> c_int;
        fn cudaMemcpyPeer(
            destination: *mut c_void,
            destination_device: c_int,
            source: *const c_void,
            source_device: c_int,
            byte_len: usize,
        ) -> c_int;
        fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
        fn cudaEventQuery(event: *mut c_void) -> c_int;
        fn cudaEventSynchronize(event: *mut c_void) -> c_int;
        fn cudaEventDestroy(event: *mut c_void) -> c_int;
    }

    #[cfg(feature = "gds")]
    #[link(name = "cudart")]
    unsafe extern "C" {
        fn cudaHostAlloc(ptr: *mut *mut c_void, byte_len: usize, flags: c_uint) -> c_int;
        fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemLocation {
        location_type: c_uint,
        id: c_int,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemAllocationPropAllocFlags {
        compression_type: u8,
        gpu_direct_rdma_capable: u8,
        usage: u16,
        reserved: [u8; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemAllocationProp {
        alloc_type: c_uint,
        requested_handle_types: c_uint,
        location: CuMemLocation,
        win32_handle_metadata: *mut c_void,
        alloc_flags: CuMemAllocationPropAllocFlags,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemAccessDesc {
        location: CuMemLocation,
        flags: c_uint,
    }

    #[link(name = "cuda")]
    unsafe extern "C" {
        fn cuInit(flags: c_uint) -> c_int;
        fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
        fn cuDevicePrimaryCtxRetain(context: *mut *mut c_void, device: c_int) -> c_int;
        #[link_name = "cuDevicePrimaryCtxRelease_v2"]
        fn cuDevicePrimaryCtxRelease(device: c_int) -> c_int;
        fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
        fn cuMemGetAllocationGranularity(
            granularity: *mut usize,
            prop: *const CuMemAllocationProp,
            option: c_uint,
        ) -> c_int;
        fn cuMemAddressReserve(
            ptr: *mut u64,
            byte_len: usize,
            alignment: usize,
            address: u64,
            flags: u64,
        ) -> c_int;
        fn cuMemAddressFree(ptr: u64, byte_len: usize) -> c_int;
        fn cuMemCreate(
            handle: *mut u64,
            byte_len: usize,
            prop: *const CuMemAllocationProp,
            flags: u64,
        ) -> c_int;
        fn cuMemRelease(handle: u64) -> c_int;
        fn cuMemMap(ptr: u64, byte_len: usize, offset: usize, handle: u64, flags: u64) -> c_int;
        fn cuMemUnmap(ptr: u64, byte_len: usize) -> c_int;
        fn cuMemSetAccess(
            ptr: u64,
            byte_len: usize,
            descriptors: *const CuMemAccessDesc,
            count: usize,
        ) -> c_int;
        #[cfg(target_os = "linux")]
        fn cuMemExportToShareableHandle(
            output: *mut c_void,
            handle: u64,
            handle_type: c_uint,
            flags: u64,
        ) -> c_int;
        fn cuMemImportFromShareableHandle(
            handle: *mut u64,
            input: *mut c_void,
            handle_type: c_uint,
        ) -> c_int;
        fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        #[link_name = "cuMemcpyHtoD_v2"]
        fn cuMemcpyHtoD(destination: u64, source: *const c_void, byte_len: usize) -> c_int;
        #[link_name = "cuMemcpyDtoH_v2"]
        fn cuMemcpyDtoH(destination: *mut c_void, source: u64, byte_len: usize) -> c_int;
        #[cfg(feature = "gds")]
        fn cuMemGetAddressRange_v2(base: *mut u64, size: *mut usize, dptr: u64) -> c_int;
    }

    pub struct CudaHostRegistrar {
        error: Mutex<Option<String>>,
    }

    impl CudaHostRegistrar {
        pub fn new() -> Self {
            Self {
                error: Mutex::new(None),
            }
        }

        pub fn register(&self, ptr: *mut u8, byte_len: usize) -> Result<()> {
            ensure!(!ptr.is_null(), "cannot register a null host pointer");
            ensure!(byte_len > 0, "cannot register an empty host range");
            check_cuda(
                unsafe { cudaHostRegister(ptr.cast(), byte_len, CUDA_HOST_REGISTER_PORTABLE) },
                "cudaHostRegister",
            )
        }

        pub fn unregister(&self, ptr: *mut u8, byte_len: usize) -> Result<()> {
            ensure!(!ptr.is_null(), "cannot unregister a null host pointer");
            ensure!(byte_len > 0, "cannot unregister an empty host range");
            check_cuda(
                unsafe { cudaHostUnregister(ptr.cast()) },
                "cudaHostUnregister",
            )
        }

        pub fn take_error(&self) -> Result<()> {
            let mut error = lock(&self.error)?;
            take_recorded_error(&mut error)
        }
    }

    impl Default for CudaHostRegistrar {
        fn default() -> Self {
            Self::new()
        }
    }

    impl MemoryRegistrar for CudaHostRegistrar {
        fn register(&self, ptr: *mut u8, byte_len: usize) -> Result<()> {
            CudaHostRegistrar::register(self, ptr, byte_len)
        }

        fn unregister(&self, ptr: *mut u8, byte_len: usize) -> Result<()> {
            let result = CudaHostRegistrar::unregister(self, ptr, byte_len);
            if let Err(error) = &result {
                record_error(&mut lock_recover(&self.error), error);
            }
            result
        }
    }

    struct CudaRuntimeEvents;

    impl CudaEventApi for CudaRuntimeEvents {
        fn query(&self, event: usize) -> Result<CudaEventQuery> {
            match unsafe { cudaEventQuery(event as *mut c_void) } {
                CUDA_SUCCESS => Ok(CudaEventQuery::Ready),
                CUDA_ERROR_NOT_READY => Ok(CudaEventQuery::NotReady),
                status => {
                    check_cuda(status, "cudaEventQuery")?;
                    Ok(CudaEventQuery::Ready)
                }
            }
        }

        fn record(&self, event: usize, stream: usize) -> Result<()> {
            check_cuda(
                unsafe { cudaEventRecord(event as *mut c_void, stream as *mut c_void) },
                "cudaEventRecord",
            )
        }

        fn synchronize(&self, event: usize) -> Result<()> {
            check_cuda(
                unsafe { cudaEventSynchronize(event as *mut c_void) },
                "cudaEventSynchronize",
            )
        }

        fn destroy(&self, event: usize) -> Result<()> {
            check_cuda(
                unsafe { cudaEventDestroy(event as *mut c_void) },
                "cudaEventDestroy",
            )
        }

        fn synchronize_stream(&self, stream: usize) -> Result<()> {
            check_cuda(
                unsafe { cudaStreamSynchronize(stream as *mut c_void) },
                "cudaStreamSynchronize",
            )
        }
    }

    struct CudaDmaState {
        device: c_int,
        streams: [usize; 2],
        events: CudaEventRegistry,
        device_base: u64,
        byte_len: usize,
        owns_device: bool,
        closed: bool,
        error: Option<String>,
    }

    pub struct CudaDmaSink {
        state: Mutex<CudaDmaState>,
        next_id: AtomicU64,
    }

    impl CudaDmaSink {
        pub fn new(byte_len: usize) -> Result<Self> {
            let mut device = 0;
            check_cuda(unsafe { cudaGetDevice(&mut device) }, "cudaGetDevice")?;
            Self::new_on_device(device, byte_len)
        }

        pub fn new_on_device(device: c_int, byte_len: usize) -> Result<Self> {
            ensure!(device >= 0, "invalid CUDA device ordinal");
            ensure!(byte_len > 0, "DMA allocation cannot be empty");
            check_cuda(unsafe { cudaSetDevice(device) }, "cudaSetDevice")?;
            let mut device_ptr = ptr::null_mut();
            check_cuda(
                unsafe { cudaMalloc(&mut device_ptr, byte_len) },
                "cudaMalloc",
            )?;
            ensure!(!device_ptr.is_null(), "cudaMalloc returned a null pointer");
            Self::from_raw(device, device_ptr as u64, byte_len, true)
        }

        pub fn mirror_from(device: c_int, source: *const u8, byte_len: usize) -> Result<Self> {
            Self::mirror(device, source, byte_len, None)
        }

        pub fn mirror_keeper(device: c_int, source: *const u8, byte_len: usize) -> Result<Self> {
            ensure!((0..2).contains(&device), "invalid keeper mirror rank");
            Self::mirror(device, source, byte_len, Some(device ^ 1))
        }

        fn mirror(
            device: c_int,
            source: *const u8,
            byte_len: usize,
            peer: Option<c_int>,
        ) -> Result<Self> {
            ensure!(!source.is_null(), "DMA mirror source cannot be null");
            let sink = Self::new_on_device(device, byte_len)?;
            let destination = sink.device_ptr().cast();
            let copied = match peer {
                Some(origin) => check_cuda(
                    unsafe { cudaMemcpyPeer(destination, device, source.cast(), origin, byte_len) },
                    "cudaMemcpyPeer keeper mirror",
                )
                .and_then(|()| {
                    check_cuda(
                        unsafe { cudaStreamSynchronize(ptr::null_mut()) },
                        "waiting for keeper mirror",
                    )
                }),
                None => check_cuda(
                    unsafe {
                        cudaMemcpy(destination, source.cast(), byte_len, CUDA_MEMCPY_DEFAULT)
                    },
                    "cudaMemcpy device mirror",
                ),
            };
            if let Err(error) = copied {
                return match sink.close() {
                    Ok(()) => Err(error),
                    Err(cleanup) => {
                        Err(error.context(format!("DMA mirror cleanup also failed: {cleanup:#}")))
                    }
                };
            }
            Ok(sink)
        }

        pub fn from_device_base_on(
            device: c_int,
            device_ptr: *mut u8,
            byte_len: usize,
        ) -> Result<Self> {
            ensure!(device >= 0, "invalid CUDA device ordinal");
            ensure!(!device_ptr.is_null(), "DMA device base cannot be null");
            ensure!(byte_len > 0, "DMA allocation cannot be empty");
            Self::from_raw(device, device_ptr as u64, byte_len, false)
        }

        fn from_raw(
            device: c_int,
            device_base: u64,
            byte_len: usize,
            owns_device: bool,
        ) -> Result<Self> {
            let sink = Self {
                state: Mutex::new(CudaDmaState {
                    device,
                    streams: [0; 2],
                    events: CudaEventRegistry::new(),
                    device_base,
                    byte_len,
                    owns_device,
                    closed: false,
                    error: None,
                }),
                next_id: AtomicU64::new(1),
            };
            if let Err(error) = sink.initialize_streams() {
                return Err(match sink.close() {
                    Ok(()) => error,
                    Err(cleanup) => error.context(format!(
                        "DMA stream initialization cleanup also failed: {cleanup:#}"
                    )),
                });
            }
            Ok(sink)
        }

        fn activate_state(state: &CudaDmaState) -> Result<()> {
            ensure!(state.device >= 0, "invalid CUDA device ordinal");
            check_cuda(unsafe { cudaSetDevice(state.device) }, "cudaSetDevice")
        }

        pub fn activate(&self) -> Result<()> {
            let state = lock(&self.state)?;
            ensure!(!state.closed, "DMA sink is closed");
            Self::activate_state(&state)
        }

        fn initialize_streams(&self) -> Result<()> {
            let mut state = lock(&self.state)?;
            ensure!(!state.closed, "DMA sink is closed");
            Self::activate_state(&state)?;
            for index in 0..state.streams.len() {
                if state.streams[index] == 0 {
                    let mut stream = ptr::null_mut();
                    check_cuda(
                        unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) },
                        "cudaStreamCreateWithFlags",
                    )?;
                    ensure!(!stream.is_null(), "CUDA returned a null stream");
                    state.streams[index] = stream as usize;
                }
            }
            Ok(())
        }

        pub fn device_ptr(&self) -> *mut u8 {
            lock_recover(&self.state).device_base as *mut u8
        }

        pub fn byte_len(&self) -> usize {
            lock_recover(&self.state).byte_len
        }

        pub fn take_error(&self) -> Result<()> {
            take_recorded_error(&mut lock(&self.state)?.error)
        }

        fn validate_event(state: &CudaDmaState, event: &DmaEvent) -> Result<PendingCudaEvent> {
            ensure!(!state.closed, "DMA sink is closed");
            ensure!(event.id != 0, "invalid zero DMA event id");
            ensure!(event.stream < state.streams.len(), "invalid DMA stream");
            checked_device_range(event.device_offset, event.byte_len, state.byte_len)?;
            let pending = state.events.get(event.id)?;
            ensure!(
                pending.stream == event.stream
                    && pending.device_offset == event.device_offset
                    && pending.byte_len == event.byte_len
                    && pending.arena.arena_ptr() == event.arena().arena_ptr(),
                "DMA event metadata mismatch"
            );
            Ok(pending)
        }

        fn copy(&self, request: DmaRequest<'_>) -> Result<DmaEvent> {
            let mut state = lock(&self.state)?;
            ensure!(!state.closed, "DMA sink is closed");
            ensure!(!state.events.is_quarantined(), "DMA sink is quarantined");
            Self::activate_state(&state)?;
            ensure!(request.stream < state.streams.len(), "invalid DMA stream");
            ensure!(!request.source.is_empty(), "DMA source cannot be empty");
            let start =
                checked_device_range(request.device_offset, request.source.len(), state.byte_len)?;
            let stream = state.streams[request.stream];
            ensure!(stream != 0, "DMA stream is unavailable");
            let destination = state
                .device_base
                .checked_add(start as u64)
                .context("DMA destination overflow")? as *mut c_void;
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            ensure!(id != 0, "DMA event id space exhausted");
            let mut event = ptr::null_mut();
            check_cuda(
                unsafe { cudaEventCreateWithFlags(&mut event, CUDA_EVENT_DISABLE_TIMING) },
                "cudaEventCreateWithFlags",
            )?;
            ensure!(!event.is_null(), "CUDA returned a null event");
            state.events.insert(
                id,
                PendingCudaEvent::new(
                    event as usize,
                    request.stream,
                    request.device_offset,
                    request.source.len(),
                    request.arena.clone(),
                ),
            )?;
            if let Err(error) = check_cuda(
                unsafe {
                    cudaMemcpyAsync(
                        destination,
                        request.source.as_ptr().cast(),
                        request.source.len(),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream as *mut c_void,
                    )
                },
                "cudaMemcpyAsync",
            ) {
                return match state.events.abort(&CudaRuntimeEvents, id, stream) {
                    Ok(()) => Err(error),
                    Err(cleanup) => {
                        Err(error.context(format!("DMA copy cleanup also failed: {cleanup:#}")))
                    }
                };
            }
            Ok(DmaEvent::new(
                id,
                request.stream,
                request.device_offset,
                request.source.len(),
                request.group,
                &request.arena,
            ))
        }

        fn record(&self, event: &DmaEvent) -> Result<()> {
            let mut state = lock(&self.state)?;
            let pending = Self::validate_event(&state, event)?;
            if let Err(error) = Self::activate_state(&state) {
                state.events.mark_quarantined();
                return Err(error);
            }
            let stream = state.streams[pending.stream];
            state.events.record(&CudaRuntimeEvents, event.id, stream)
        }

        fn sync(&self, event: &DmaEvent) -> Result<()> {
            let mut state = lock(&self.state)?;
            let pending = Self::validate_event(&state, event)?;
            if let Err(error) = Self::activate_state(&state) {
                state.events.mark_quarantined();
                return Err(error);
            }
            let stream = state.streams[pending.stream];
            state
                .events
                .synchronize(&CudaRuntimeEvents, event.id, stream, false)
        }

        fn defer(&self, event: &DmaEvent) -> Result<()> {
            let mut state = lock(&self.state)?;
            if event.id == 0 {
                ensure!(!state.closed, "DMA sink is closed");
                ensure!(event.stream < state.streams.len(), "invalid DMA stream");
                checked_device_range(event.device_offset, event.byte_len, state.byte_len)?;
                return Ok(());
            }
            let pending = Self::validate_event(&state, event)?;
            if let Err(error) = Self::activate_state(&state) {
                state.events.mark_quarantined();
                return Err(error);
            }
            let stream = state.streams[pending.stream];
            state
                .events
                .synchronize(&CudaRuntimeEvents, event.id, stream, true)
        }

        fn close_inner(&self) -> Result<()> {
            let mut state = lock(&self.state)?;
            if let Err(error) = Self::activate_state(&state) {
                state.closed = true;
                state.events.mark_quarantined();
                return Err(error);
            }
            state.closed = true;
            let mut failures = Vec::new();
            for id in state.events.ids() {
                let pending = match state.events.get(id) {
                    Ok(pending) => pending,
                    Err(error) => {
                        failures.push(format!("{error:#}"));
                        break;
                    }
                };
                let stream = state.streams[pending.stream];
                let result = if pending.recorded {
                    state
                        .events
                        .synchronize(&CudaRuntimeEvents, id, stream, true)
                } else {
                    state.events.abort(&CudaRuntimeEvents, id, stream)
                };
                if let Err(error) = result {
                    failures.push(format!("{error:#}"));
                }
                if state.events.is_quarantined() {
                    break;
                }
            }
            let mut can_release = !state.events.is_quarantined() && state.events.is_empty();
            if can_release {
                for index in 0..state.streams.len() {
                    let stream = state.streams[index];
                    if stream == 0 {
                        continue;
                    }
                    match check_cuda(
                        unsafe { cudaStreamDestroy(stream as *mut c_void) },
                        "cudaStreamDestroy",
                    ) {
                        Ok(()) => state.streams[index] = 0,
                        Err(error) => {
                            failures.push(format!("{error:#}"));
                            can_release = false;
                            break;
                        }
                    }
                }
            }
            if can_release && state.streams.iter().all(|stream| *stream == 0) {
                if state.owns_device && state.device_base != 0 {
                    match check_cuda(
                        unsafe { cudaFree(state.device_base as *mut c_void) },
                        "cudaFree",
                    ) {
                        Ok(()) => {
                            state.device_base = 0;
                            state.owns_device = false;
                        }
                        Err(error) => failures.push(format!("{error:#}")),
                    }
                } else if !state.owns_device {
                    state.device_base = 0;
                }
            }
            combine_failures(failures)
        }

        pub fn close(&self) -> Result<()> {
            let result = self.close_inner();
            if let Err(error) = &result {
                record_error(&mut lock_recover(&self.state).error, error);
            }
            result
        }
    }

    impl DmaSink for CudaDmaSink {
        fn copy_async(&self, request: DmaRequest<'_>) -> Result<DmaEvent> {
            self.copy(request)
        }

        fn record_event(&self, event: &DmaEvent) -> Result<()> {
            self.record(event)
        }

        fn sync_event(&self, event: &DmaEvent) -> Result<()> {
            self.sync(event)
        }

        fn defer_event(&self, event: &DmaEvent) -> Result<()> {
            self.defer(event)
        }

        fn activate(&self) -> Result<()> {
            CudaDmaSink::activate(self)
        }

        fn device_ptr(&self) -> *mut u8 {
            CudaDmaSink::device_ptr(self)
        }

        fn byte_len(&self) -> usize {
            CudaDmaSink::byte_len(self)
        }
    }

    impl DirectMappedSink for CudaDmaSink {
        fn pin_readonly(&self, data: &[u8]) -> bool {
            if data.is_empty() {
                return false;
            }
            unsafe {
                cudaHostRegister(
                    data.as_ptr().cast_mut().cast(),
                    data.len(),
                    CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_READ_ONLY,
                ) == CUDA_SUCCESS
            }
        }

        fn unpin_readonly(&self, data: &[u8]) {
            if !data.is_empty() {
                unsafe {
                    let _ = cudaHostUnregister(data.as_ptr().cast_mut().cast());
                }
            }
        }

        fn copy_mapped_chunks(
            &self,
            manifest: &NcbinManifest,
            group: TensorGroup,
            data: &[u8],
        ) -> Result<(u64, f64)> {
            let chunks = plan_group_chunks(manifest, group, DIRECT_MAPPED_CHUNK_BYTES)?;
            if chunks.is_empty() {
                return Ok((0, 0.0));
            }
            let started = std::time::Instant::now();
            let state = lock(&self.state)?;
            ensure!(!state.closed, "DMA sink is closed");
            Self::activate_state(&state)?;
            let mut total = 0u64;
            for (index, chunk) in chunks.iter().enumerate() {
                let file_start =
                    usize::try_from(chunk.file_offset).context("mapped chunk offset overflow")?;
                let file_end = file_start
                    .checked_add(chunk.byte_len)
                    .context("mapped chunk range overflow")?;
                ensure!(file_end <= data.len(), "mapped chunk exceeds file length");
                let device_offset = chunk
                    .file_offset
                    .checked_sub(manifest.payload_offset)
                    .context("mapped chunk precedes payload")?;
                let start = checked_device_range(device_offset, chunk.byte_len, state.byte_len)?;
                let destination = state
                    .device_base
                    .checked_add(start as u64)
                    .context("DMA destination overflow")?
                    as *mut c_void;
                let stream = state.streams[index % state.streams.len()];
                check_cuda(
                    unsafe {
                        cudaMemcpyAsync(
                            destination,
                            data.as_ptr().add(file_start).cast(),
                            chunk.byte_len,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream as *mut c_void,
                        )
                    },
                    "cudaMemcpyAsync direct mapped",
                )?;
                total = total.saturating_add(chunk.byte_len as u64);
            }
            for stream in state.streams {
                if stream != 0 {
                    check_cuda(
                        unsafe { cudaStreamSynchronize(stream as *mut c_void) },
                        "cudaStreamSynchronize direct mapped",
                    )?;
                }
            }
            Ok((total, started.elapsed().as_secs_f64() * 1_000.0))
        }
    }

    impl Drop for CudaDmaSink {
        fn drop(&mut self) {
            let _ = self.close();
        }
    }

    struct CudaVmmState {
        manifest: NcbinManifest,
        device: c_int,
        context: usize,
        device_ptr: u64,
        byte_len: usize,
        mapped_len: usize,
        handle: u64,
        reserved: bool,
        mapped: bool,
        closed: bool,
        error: Option<String>,
    }

    pub struct CudaVmmAllocation {
        state: Mutex<CudaVmmState>,
    }

    impl CudaVmmAllocation {
        pub fn new(manifest: NcbinManifest, device: c_int) -> Result<Self> {
            Self::create(manifest, device, None)
        }

        pub fn import(manifest: NcbinManifest, device: c_int, fd: RawFd) -> Result<Self> {
            ensure!(fd >= 0, "invalid VMM import file descriptor");
            Self::create(manifest, device, Some(fd))
        }

        fn create(
            manifest: NcbinManifest,
            device: c_int,
            imported_fd: Option<RawFd>,
        ) -> Result<Self> {
            ensure!(device >= 0, "invalid CUDA device ordinal");
            ensure!(manifest.payload_byte_len > 0, "VMM payload cannot be empty");
            ensure!(
                manifest.total_payload_bytes <= manifest.payload_byte_len,
                "VMM payload accounting exceeds the padded payload"
            );
            let byte_len = usize::try_from(manifest.payload_byte_len)
                .context("VMM payload length does not fit in usize")?;
            let allocation = Self {
                state: Mutex::new(CudaVmmState {
                    manifest,
                    device: -1,
                    context: 0,
                    device_ptr: 0,
                    byte_len,
                    mapped_len: 0,
                    handle: 0,
                    reserved: false,
                    mapped: false,
                    closed: false,
                    error: None,
                }),
            };
            if let Err(error) = allocation.initialize(device, imported_fd) {
                return Err(match allocation.close() {
                    Ok(()) => error,
                    Err(cleanup) => error.context(format!(
                        "VMM initialization cleanup also failed: {cleanup:#}"
                    )),
                });
            }
            Ok(allocation)
        }

        fn allocation_prop(device: c_int) -> CuMemAllocationProp {
            CuMemAllocationProp {
                alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: device,
                },
                win32_handle_metadata: ptr::null_mut(),
                alloc_flags: CuMemAllocationPropAllocFlags {
                    compression_type: 0,
                    gpu_direct_rdma_capable: 0,
                    usage: 0,
                    reserved: [0; 4],
                },
            }
        }

        fn initialize(&self, ordinal: c_int, imported_fd: Option<RawFd>) -> Result<()> {
            let mut state = lock(&self.state)?;
            ensure!(!state.closed, "VMM allocation is closed");
            check_driver(unsafe { cuInit(0) }, "cuInit")?;
            let mut device = -1;
            check_driver(unsafe { cuDeviceGet(&mut device, ordinal) }, "cuDeviceGet")?;
            state.device = device;
            let mut context = ptr::null_mut();
            check_driver(
                unsafe { cuDevicePrimaryCtxRetain(&mut context, device) },
                "cuDevicePrimaryCtxRetain",
            )?;
            state.context = context as usize;
            ensure!(!context.is_null(), "CUDA returned a null context");
            Self::set_context(&state)?;
            let prop = Self::allocation_prop(device);
            let mut granularity = 0usize;
            check_driver(
                unsafe {
                    cuMemGetAllocationGranularity(
                        &mut granularity,
                        &prop,
                        CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                    )
                },
                "cuMemGetAllocationGranularity",
            )?;
            state.mapped_len = aligned_len(state.byte_len, granularity)?;
            let mut handle = 0u64;
            match imported_fd {
                Some(fd) => check_driver(
                    unsafe {
                        cuMemImportFromShareableHandle(
                            &mut handle,
                            fd as *mut c_void,
                            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                        )
                    },
                    "cuMemImportFromShareableHandle",
                )?,
                None => check_driver(
                    unsafe { cuMemCreate(&mut handle, state.mapped_len, &prop, 0) },
                    "cuMemCreate",
                )?,
            }
            state.handle = handle;
            ensure!(handle != 0, "CUDA returned an invalid VMM handle");
            let mut device_ptr = 0u64;
            check_driver(
                unsafe {
                    cuMemAddressReserve(&mut device_ptr, state.mapped_len, granularity, 0, 0)
                },
                "cuMemAddressReserve",
            )?;
            state.device_ptr = device_ptr;
            state.reserved = true;
            ensure!(device_ptr != 0, "CUDA returned a null VMM address");
            check_driver(
                unsafe { cuMemMap(device_ptr, state.mapped_len, 0, handle, 0) },
                "cuMemMap",
            )?;
            state.mapped = true;
            let access = CuMemAccessDesc {
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: device,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            check_driver(
                unsafe { cuMemSetAccess(device_ptr, state.mapped_len, &access, 1) },
                "cuMemSetAccess",
            )
        }

        fn set_context(state: &CudaVmmState) -> Result<()> {
            ensure!(state.context != 0, "VMM context is unavailable");
            check_driver(
                unsafe { cuCtxSetCurrent(state.context as *mut c_void) },
                "cuCtxSetCurrent",
            )
        }

        pub fn write(&self, offset: u64, bytes: &[u8]) -> Result<()> {
            let state = lock(&self.state)?;
            ensure!(!state.closed, "VMM allocation is closed");
            let start = checked_device_range(offset, bytes.len(), state.byte_len)?;
            Self::set_context(&state)?;
            if bytes.is_empty() {
                return Ok(());
            }
            let destination = state
                .device_ptr
                .checked_add(start as u64)
                .context("VMM write address overflow")?;
            check_driver(
                unsafe { cuMemcpyHtoD(destination, bytes.as_ptr().cast(), bytes.len()) },
                "cuMemcpyHtoD",
            )
        }

        pub fn device_ptr(&self) -> *mut u8 {
            lock_recover(&self.state).device_ptr as *mut u8
        }

        pub fn byte_len(&self) -> usize {
            lock_recover(&self.state).byte_len
        }

        pub fn take_error(&self) -> Result<()> {
            let mut state = lock(&self.state)?;
            take_recorded_error(&mut state.error)
        }

        fn verify(&self, manifest: &WeightKeeperManifest) -> Result<()> {
            let state = lock(&self.state)?;
            ensure!(!state.closed, "VMM allocation is closed");
            let expected = WeightKeeperManifest::from(&state.manifest);
            ensure!(manifest == &expected, "weight keeper manifest mismatch");
            Self::set_context(&state)?;
            let mut hasher = Sha256::new();
            let mut chunk = vec![0u8; VMM_VERIFY_CHUNK_BYTES.min(state.byte_len)];
            let mut offset = 0usize;
            while offset < state.byte_len {
                let byte_len = chunk.len().min(state.byte_len - offset);
                let source = state
                    .device_ptr
                    .checked_add(offset as u64)
                    .context("VMM verification address overflow")?;
                check_driver(
                    unsafe { cuMemcpyDtoH(chunk.as_mut_ptr().cast(), source, byte_len) },
                    "cuMemcpyDtoH",
                )?;
                hasher.update(&chunk[..byte_len]);
                offset += byte_len;
            }
            let actual = format!("{:x}", hasher.finalize());
            ensure!(
                actual == state.manifest.payload_sha256,
                "weight payload SHA-256 mismatch"
            );
            Ok(())
        }

        fn export(&self) -> Result<AllocationHandle> {
            #[cfg(target_os = "linux")]
            {
                let state = lock(&self.state)?;
                ensure!(!state.closed, "VMM allocation is closed");
                ensure!(state.handle != 0, "VMM handle is unavailable");
                Self::set_context(&state)?;
                let mut fd: RawFd = -1;
                check_driver(
                    unsafe {
                        cuMemExportToShareableHandle(
                            (&mut fd as *mut RawFd).cast::<c_void>(),
                            state.handle,
                            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                            0,
                        )
                    },
                    "cuMemExportToShareableHandle",
                )?;
                ensure!(fd >= 0, "CUDA returned an invalid export file descriptor");
                Ok(AllocationHandle::Fd(unsafe { OwnedFd::from_raw_fd(fd) }))
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = self;
                bail!("POSIX FD VMM export is unsupported on this platform")
            }
        }

        fn close_inner(&self) -> Result<()> {
            let mut state = lock(&self.state)?;
            state.closed = true;
            let mut prev_context = ptr::null_mut();
            let had_prev = unsafe { cuCtxGetCurrent(&mut prev_context) } == CUDA_SUCCESS;
            if state.context != 0 {
                Self::set_context(&state)?;
            }
            if state.mapped && state.device_ptr != 0 {
                check_driver(
                    unsafe { cuMemUnmap(state.device_ptr, state.mapped_len) },
                    "cuMemUnmap",
                )?;
                state.mapped = false;
            }
            if state.handle != 0 {
                check_driver(unsafe { cuMemRelease(state.handle) }, "cuMemRelease")?;
                state.handle = 0;
            }
            if state.reserved && state.device_ptr != 0 {
                check_driver(
                    unsafe { cuMemAddressFree(state.device_ptr, state.mapped_len) },
                    "cuMemAddressFree",
                )?;
                state.reserved = false;
                state.device_ptr = 0;
            }
            if state.context != 0 {
                let restore = if had_prev && prev_context != state.context as *mut c_void {
                    prev_context
                } else {
                    ptr::null_mut()
                };
                check_driver(unsafe { cuCtxSetCurrent(restore) }, "cuCtxSetCurrent")?;
                check_driver(
                    unsafe { cuDevicePrimaryCtxRelease(state.device) },
                    "cuDevicePrimaryCtxRelease",
                )?;
                state.context = 0;
            }
            Ok(())
        }

        pub fn close(&self) -> Result<()> {
            let result = self.close_inner();
            if let Err(error) = &result {
                record_error(&mut lock_recover(&self.state).error, error);
            }
            result
        }
    }

    impl KeeperAllocation for CudaVmmAllocation {
        fn verify_payload(&self, manifest: &WeightKeeperManifest) -> Result<()> {
            self.verify(manifest)
        }

        fn export_handle(&self) -> Result<AllocationHandle> {
            self.export()
        }
    }

    impl Drop for CudaVmmAllocation {
        fn drop(&mut self) {
            let _ = self.close();
        }
    }

    impl ActivatedAllocation for CudaVmmAllocation {
        fn verify_payload(&self, manifest: &WeightKeeperManifest) -> Result<()> {
            self.verify(manifest)
        }

        fn device_ptr(&self) -> *mut u8 {
            CudaVmmAllocation::device_ptr(self)
        }

        fn byte_len(&self) -> usize {
            CudaVmmAllocation::byte_len(self)
        }
    }

    pub struct CudaKeeperActivation;

    impl KeeperActivation for CudaKeeperActivation {
        fn import_allocation(
            &self,
            manifest: &NcbinManifest,
            device: i32,
            fd: i32,
        ) -> Result<Arc<dyn ActivatedAllocation>> {
            Ok(Arc::new(CudaVmmAllocation::import(
                manifest.clone(),
                device,
                fd,
            )?))
        }

        fn replacement_sink(
            &self,
            device: i32,
            allocation: &Arc<dyn ActivatedAllocation>,
        ) -> Result<Arc<dyn DmaSink>> {
            Ok(Arc::new(CudaDmaSink::from_device_base_on(
                device,
                allocation.device_ptr(),
                allocation.byte_len(),
            )?))
        }
    }

    #[cfg(feature = "gds")]
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuFileError {
        err: c_int,
        cu_err: c_int,
    }

    #[cfg(feature = "gds")]
    #[repr(C)]
    #[derive(Clone, Copy)]
    union CuFileDescrValue {
        fd: c_int,
        handle: *mut c_void,
    }

    #[cfg(feature = "gds")]
    #[repr(C)]
    struct CuFileDescr {
        r#type: c_int,
        value: CuFileDescrValue,
        fs_ops: *const c_void,
    }

    #[cfg(feature = "gds")]
    #[link(name = "cufile")]
    unsafe extern "C" {
        fn cuFileDriverOpen() -> CuFileError;
        #[link_name = "cuFileDriverClose_v2"]
        fn cuFileDriverClose() -> CuFileError;
        fn cuFileHandleRegister(
            handle: *mut *mut c_void,
            descriptor: *mut CuFileDescr,
        ) -> CuFileError;
        fn cuFileHandleDeregister(handle: *mut c_void);
        fn cuFileBufRegister(base: *const c_void, byte_len: usize, flags: c_int) -> CuFileError;
        fn cuFileBufDeregister(base: *const c_void) -> CuFileError;
        fn cuFileRead(
            handle: *mut c_void,
            base: *mut c_void,
            byte_len: usize,
            file_offset: i64,
            buffer_offset: i64,
        ) -> isize;
    }

    #[cfg(feature = "gds")]
    fn check_cufile(status: CuFileError, operation: &str) -> Result<()> {
        if status.err == 0 {
            Ok(())
        } else {
            bail!(
                "{operation} failed with cuFile status {} and CUDA driver status {}",
                status.err,
                status.cu_err
            )
        }
    }

    #[cfg(feature = "gds")]
    fn file_descriptor(file: &File) -> Result<RawFd> {
        #[cfg(unix)]
        {
            Ok(file.as_raw_fd())
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            bail!("cuFile opaque FD registration is unsupported on this platform")
        }
    }

    #[cfg(all(feature = "gds", unix))]
    fn read_at(file: &File, offset: u64, buffer: &mut [u8]) -> Result<usize> {
        file.read_at(buffer, offset).context("POSIX staged read")
    }

    #[cfg(all(feature = "gds", not(unix)))]
    fn read_at(file: &File, offset: u64, buffer: &mut [u8]) -> Result<usize> {
        let mut cloned = file.try_clone().context("clone staged read file")?;
        cloned
            .seek(SeekFrom::Start(offset))
            .context("seek staged read file")?;
        cloned.read(buffer).context("POSIX staged read")
    }

    #[cfg(feature = "gds")]
    fn sparse_file(file: &File) -> Result<bool> {
        #[cfg(unix)]
        {
            let metadata = file.metadata().context("read GDS file metadata")?;
            Ok(metadata.blocks().saturating_mul(512) < metadata.len())
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            Ok(false)
        }
    }

    #[cfg(feature = "gds")]
    struct RegisteredFile {
        handle: usize,
        #[cfg(unix)]
        _fd: OwnedFd,
    }

    #[cfg(feature = "gds")]
    struct RegisteredBuffer {
        base: usize,
        len: usize,
    }

    #[cfg(feature = "gds")]
    struct StagingSlot {
        device: c_int,
        ptr: usize,
        len: usize,
        stream: usize,
    }

    #[cfg(feature = "gds")]
    struct CuFileGdsState {
        driver_open: bool,
        files: std::collections::HashMap<(u64, u64), RegisteredFile>,
        buffers: Vec<RegisteredBuffer>,
        staging_pool: Vec<StagingSlot>,
        closed: bool,
        stats: GdsStats,
        error: Option<String>,
    }

    #[cfg(feature = "gds")]
    fn file_identity(file: &File) -> (u64, u64) {
        #[cfg(unix)]
        {
            file.metadata()
                .map(|meta| (meta.dev(), meta.ino()))
                .unwrap_or((0, 0))
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            (0, 0)
        }
    }

    #[cfg(feature = "gds")]
    fn open_direct_clone(file: &File, path_hint: Option<&std::path::Path>) -> Option<File> {
        #[cfg(all(target_os = "linux", unix))]
        {
            let _ = file;
            let path = path_hint?;
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(path)
                .ok()
        }
        #[cfg(not(all(target_os = "linux", unix)))]
        {
            let _ = (file, path_hint);
            None
        }
    }

    #[cfg(feature = "gds")]
    fn file_path_from_fd(file: &File) -> Option<std::path::PathBuf> {
        #[cfg(target_os = "linux")]
        {
            std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = file;
            None
        }
    }

    #[cfg(feature = "gds")]
    fn query_cuda_alloc_range(device_ptr: *mut u8, fallback_len: usize) -> (usize, usize) {
        let mut base = 0u64;
        let mut size = 0usize;
        let status = unsafe { cuMemGetAddressRange_v2(&mut base, &mut size, device_ptr as u64) };
        if status == CUDA_SUCCESS && base != 0 && size >= fallback_len {
            (base as usize, size)
        } else {
            (device_ptr as usize, fallback_len)
        }
    }

    #[cfg(feature = "gds")]
    pub struct CuFileGdsReader {
        state: Mutex<CuFileGdsState>,
    }

    #[cfg(feature = "gds")]
    impl CuFileGdsReader {
        pub fn new() -> Result<Self> {
            check_cufile(unsafe { cuFileDriverOpen() }, "cuFileDriverOpen")?;
            Ok(Self {
                state: Mutex::new(CuFileGdsState {
                    driver_open: true,
                    files: std::collections::HashMap::new(),
                    buffers: Vec::new(),
                    staging_pool: Vec::new(),
                    closed: false,
                    stats: GdsStats::default(),
                    error: None,
                }),
            })
        }

        pub fn stats(&self) -> GdsStats {
            lock_recover(&self.state).stats
        }

        pub fn take_error(&self) -> Result<()> {
            let mut state = lock(&self.state)?;
            take_recorded_error(&mut state.error)
        }

        fn ensure_file_registered(state: &mut CuFileGdsState, file: &File) -> Result<usize> {
            ensure!(state.driver_open && !state.closed, "GDS reader is closed");
            let id = file_identity(file);
            ensure!(id != (0, 0), "cannot determine GDS file identity");
            if let Some(existing) = state.files.get(&id) {
                return Ok(existing.handle);
            }
            let path_hint = file_path_from_fd(file);
            let direct_file = open_direct_clone(file, path_hint.as_deref())
                .context("O_DIRECT open failed for GDS file handle")?;
            let raw_fd = file_descriptor(&direct_file)?;
            #[cfg(unix)]
            let owned_fd = {
                let dup_fd = unsafe { libc::dup(raw_fd) };
                ensure!(dup_fd >= 0, "dup failed for GDS O_DIRECT file descriptor");
                unsafe { OwnedFd::from_raw_fd(dup_fd) }
            };
            #[cfg(unix)]
            let reg_fd = owned_fd.as_raw_fd();
            #[cfg(not(unix))]
            let reg_fd = raw_fd;
            let mut descriptor = CuFileDescr {
                r#type: CU_FILE_HANDLE_TYPE_OPAQUE_FD,
                value: CuFileDescrValue { fd: reg_fd },
                fs_ops: ptr::null(),
            };
            let mut handle = ptr::null_mut();
            check_cufile(
                unsafe { cuFileHandleRegister(&mut handle, &mut descriptor) },
                "cuFileHandleRegister",
            )?;
            ensure!(!handle.is_null(), "cuFile returned a null handle");
            let handle_usize = handle as usize;
            if let Some(previous) = state.files.insert(
                id,
                RegisteredFile {
                    handle: handle_usize,
                    #[cfg(unix)]
                    _fd: owned_fd,
                },
            ) {
                unsafe {
                    cuFileHandleDeregister(previous.handle as *mut c_void);
                }
            }
            Ok(handle_usize)
        }

        fn ensure_buffer_registered(
            state: &mut CuFileGdsState,
            device_ptr: *mut u8,
            byte_len: usize,
        ) -> Result<usize> {
            ensure!(state.driver_open && !state.closed, "GDS reader is closed");
            let start = device_ptr as usize;
            let end = start.checked_add(byte_len).context("GDS buffer overflow")?;
            for entry in &state.buffers {
                if start >= entry.base && end <= entry.base.saturating_add(entry.len) {
                    return Ok(entry.base);
                }
            }
            let (base, len) = query_cuda_alloc_range(device_ptr, byte_len);
            check_cufile(
                unsafe { cuFileBufRegister(base as *const c_void, len, 0) },
                "cuFileBufRegister",
            )?;
            state.buffers.push(RegisteredBuffer { base, len });
            Ok(base)
        }

        fn acquire_staging(&self, device: c_int) -> Result<StagingSlot> {
            let mut state = lock(&self.state)?;
            ensure!(state.driver_open && !state.closed, "GDS reader is closed");
            if let Some(idx) = state.staging_pool.iter().position(|s| s.device == device) {
                return Ok(state.staging_pool.swap_remove(idx));
            }
            drop(state);
            check_cuda(unsafe { cudaSetDevice(device) }, "cudaSetDevice")?;
            let mut ptr = ptr::null_mut();
            check_cuda(
                unsafe { cudaHostAlloc(&mut ptr, GDS_STAGING_BYTES, CUDA_HOST_ALLOC_PORTABLE) },
                "cudaHostAlloc",
            )?;
            ensure!(!ptr.is_null(), "cudaHostAlloc returned a null pointer");
            let mut stream = ptr::null_mut();
            if let Err(error) = check_cuda(
                unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) },
                "cudaStreamCreateWithFlags",
            ) {
                unsafe {
                    cudaFreeHost(ptr);
                }
                return Err(error);
            }
            Ok(StagingSlot {
                device,
                ptr: ptr as usize,
                len: GDS_STAGING_BYTES,
                stream: stream as usize,
            })
        }

        fn release_staging(&self, slot: StagingSlot) {
            if let Ok(mut state) = self.state.lock()
                && !state.closed
            {
                state.staging_pool.push(slot);
                return;
            }
            unsafe {
                let _ = cudaSetDevice(slot.device);
                if slot.stream != 0 {
                    cudaStreamDestroy(slot.stream as *mut c_void);
                }
                if slot.ptr != 0 {
                    cudaFreeHost(slot.ptr as *mut c_void);
                }
            }
        }

        fn read_chunk_staged(
            &self,
            device: c_int,
            file: &File,
            direct_file: Option<&File>,
            offset: u64,
            device_ptr: *mut u8,
            byte_len: usize,
        ) -> Result<usize> {
            let slot = self.acquire_staging(device)?;
            let result = (|| -> Result<usize> {
                check_cuda(unsafe { cudaSetDevice(device) }, "cudaSetDevice")?;
                let mut total = 0usize;
                while total < byte_len {
                    let chunk_len = slot.len.min(byte_len - total);
                    let file_offset = offset
                        .checked_add(total as u64)
                        .context("staged file offset overflow")?;
                    let buffer =
                        unsafe { std::slice::from_raw_parts_mut(slot.ptr as *mut u8, chunk_len) };
                    let use_direct = direct_file.is_some()
                        && file_offset.is_multiple_of(DIRECT_IO_ALIGNMENT)
                        && (chunk_len as u64).is_multiple_of(DIRECT_IO_ALIGNMENT);
                    let count = if use_direct {
                        match read_at(direct_file.expect("direct checked"), file_offset, buffer) {
                            Ok(n) => n,
                            Err(_) => read_at(file, file_offset, buffer)?,
                        }
                    } else {
                        read_at(file, file_offset, buffer)?
                    };
                    if count == 0 {
                        break;
                    }
                    check_cuda(
                        unsafe {
                            cudaMemcpyAsync(
                                device_ptr.add(total).cast(),
                                slot.ptr as *const c_void,
                                count,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                slot.stream as *mut c_void,
                            )
                        },
                        "cudaMemcpyAsync staged",
                    )?;
                    check_cuda(
                        unsafe { cudaStreamSynchronize(slot.stream as *mut c_void) },
                        "cudaStreamSynchronize staged",
                    )?;
                    total += count;
                    if count < chunk_len {
                        break;
                    }
                }
                Ok(total)
            })();
            self.release_staging(slot);
            result
        }

        fn read_direct_parallel(
            &self,
            device: c_int,
            handle: usize,
            reg_base: usize,
            file: &File,
            offset: u64,
            device_ptr: *mut u8,
            byte_len: usize,
        ) -> Result<(usize, usize)> {
            let chunk_count = byte_len.div_ceil(GDS_CHUNK_BYTES);
            let workers = GDS_THREADS.min(chunk_count).max(1);
            let next_chunk = AtomicU64::new(0);
            let direct_total = AtomicU64::new(0);
            let fallback_total = AtomicU64::new(0);
            let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
            let path_hint = file_path_from_fd(file);
            let base_dev_offset = (device_ptr as usize)
                .checked_sub(reg_base)
                .context("GDS device pointer precedes registered base")?;
            let dev_base_usize = device_ptr as usize;
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next_chunk = &next_chunk;
                    let direct_total = &direct_total;
                    let fallback_total = &fallback_total;
                    let first_err = &first_err;
                    let path_hint = path_hint.as_deref();
                    scope.spawn(move || {
                        if let Err(error) =
                            check_cuda(unsafe { cudaSetDevice(device) }, "cudaSetDevice worker")
                        {
                            let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.is_none() {
                                *slot = Some(error);
                            }
                            return;
                        }
                        let direct_file = open_direct_clone(file, path_hint);
                        loop {
                            if first_err
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .is_some()
                            {
                                break;
                            }
                            let idx = next_chunk.fetch_add(1, Ordering::Relaxed) as usize;
                            if idx >= chunk_count {
                                break;
                            }
                            let rel = idx * GDS_CHUNK_BYTES;
                            let chunk_len = GDS_CHUNK_BYTES.min(byte_len - rel);
                            let file_offset = offset + rel as u64;
                            let dev_offset = base_dev_offset + rel;
                            let count = unsafe {
                                cuFileRead(
                                    handle as *mut c_void,
                                    reg_base as *mut c_void,
                                    chunk_len,
                                    file_offset as i64,
                                    dev_offset as i64,
                                )
                            };
                            if count == chunk_len as isize {
                                direct_total.fetch_add(chunk_len as u64, Ordering::Relaxed);
                                continue;
                            }
                            let chunk_dev_ptr = (dev_base_usize + rel) as *mut u8;
                            match self.read_chunk_staged(
                                device,
                                file,
                                direct_file.as_ref(),
                                file_offset,
                                chunk_dev_ptr,
                                chunk_len,
                            ) {
                                Ok(n) => {
                                    fallback_total.fetch_add(n as u64, Ordering::Relaxed);
                                }
                                Err(error) => {
                                    let mut slot =
                                        first_err.lock().unwrap_or_else(|e| e.into_inner());
                                    if slot.is_none() {
                                        *slot = Some(error);
                                    }
                                    break;
                                }
                            }
                        }
                    });
                }
            });
            if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(err);
            }
            Ok((
                direct_total.load(Ordering::Relaxed) as usize,
                fallback_total.load(Ordering::Relaxed) as usize,
            ))
        }

        fn read(
            &self,
            file: &File,
            offset: u64,
            device_ptr: *mut u8,
            byte_len: usize,
        ) -> Result<GdsReadCompletion> {
            ensure!(!device_ptr.is_null(), "GDS device pointer cannot be null");
            ensure!(byte_len > 0, "GDS read cannot be empty");
            let mut device = 0;
            check_cuda(unsafe { cudaGetDevice(&mut device) }, "cudaGetDevice")?;
            let byte_len_u64 = u64::try_from(byte_len).context("GDS length overflow")?;
            let end = offset
                .checked_add(byte_len_u64)
                .context("GDS file range overflow")?;
            let sparse = sparse_file(file)?;
            let aligned = direct_aligned(offset, device_ptr as usize, byte_len);
            let reg_result = {
                let mut state = lock(&self.state)?;
                ensure!(state.driver_open && !state.closed, "GDS reader is closed");
                state.stats.record_attempt(aligned, sparse);
                if aligned && !sparse && end <= i64::MAX as u64 {
                    match Self::ensure_file_registered(&mut state, file) {
                        Ok(handle) => {
                            Self::ensure_buffer_registered(&mut state, device_ptr, byte_len)
                                .map(|base| Some((handle, base)))
                        }
                        Err(err) => Err(err),
                    }
                } else {
                    Ok(None)
                }
            };
            match reg_result {
                Ok(Some((handle, reg_base))) => {
                    let (direct_bytes, fallback_bytes) = self.read_direct_parallel(
                        device, handle, reg_base, file, offset, device_ptr, byte_len,
                    )?;
                    let total = direct_bytes.saturating_add(fallback_bytes);
                    let kind = if fallback_bytes == 0 && direct_bytes == byte_len {
                        GdsReadKind::Direct
                    } else {
                        GdsReadKind::Staged
                    };
                    let completion = GdsReadCompletion::new(total, kind);
                    let mut state = lock(&self.state)?;
                    state
                        .stats
                        .record_completion(byte_len, &completion, fallback_bytes > 0);
                    Ok(completion)
                }
                Ok(None) | Err(_) => {
                    let path_hint = file_path_from_fd(file);
                    let direct_file = open_direct_clone(file, path_hint.as_deref());
                    let count = self.read_chunk_staged(
                        device,
                        file,
                        direct_file.as_ref(),
                        offset,
                        device_ptr,
                        byte_len,
                    )?;
                    let completion = GdsReadCompletion::new(count, GdsReadKind::Staged);
                    let mut state = lock(&self.state)?;
                    state.stats.record_completion(byte_len, &completion, true);
                    Ok(completion)
                }
            }
        }

        fn close_inner(&self) -> Result<()> {
            let mut state = lock(&self.state)?;
            state.closed = true;
            let mut failures = Vec::new();
            for buffer in state.buffers.drain(..) {
                if let Err(error) = check_cufile(
                    unsafe { cuFileBufDeregister(buffer.base as *const c_void) },
                    "cuFileBufDeregister",
                ) {
                    failures.push(format!("{error:#}"));
                }
            }
            for (_, entry) in state.files.drain() {
                unsafe {
                    cuFileHandleDeregister(entry.handle as *mut c_void);
                }
            }
            for slot in state.staging_pool.drain(..) {
                let _ = unsafe { cudaSetDevice(slot.device) };
                if slot.stream != 0
                    && let Err(error) = check_cuda(
                        unsafe { cudaStreamDestroy(slot.stream as *mut c_void) },
                        "cudaStreamDestroy",
                    )
                {
                    failures.push(format!("{error:#}"));
                }
                if slot.ptr != 0
                    && let Err(error) = check_cuda(
                        unsafe { cudaFreeHost(slot.ptr as *mut c_void) },
                        "cudaFreeHost",
                    )
                {
                    failures.push(format!("{error:#}"));
                }
            }
            if state.driver_open {
                match check_cufile(unsafe { cuFileDriverClose() }, "cuFileDriverClose_v2") {
                    Ok(()) => state.driver_open = false,
                    Err(error) => failures.push(format!("{error:#}")),
                }
            }
            combine_failures(failures)
        }

        pub fn close(&self) -> Result<()> {
            let result = self.close_inner();
            if let Err(error) = &result {
                record_error(&mut lock_recover(&self.state).error, error);
            }
            result
        }
    }

    #[cfg(feature = "gds")]
    impl GdsCuFile for CuFileGdsReader {
        fn read_to_device(
            &self,
            file: &File,
            offset: u64,
            device_ptr: *mut u8,
            byte_len: usize,
        ) -> Result<GdsReadCompletion> {
            self.read(file, offset, device_ptr, byte_len)
        }

        fn stats(&self) -> GdsStats {
            CuFileGdsReader::stats(self)
        }
    }

    #[cfg(feature = "gds")]
    impl Drop for CuFileGdsReader {
        fn drop(&mut self) {
            let _ = self.close();
        }
    }
}

#[cfg(feature = "gds")]
pub use cuda_runtime_glue::CuFileGdsReader;
#[cfg(feature = "cuda")]
pub use cuda_runtime_glue::{
    CudaDmaSink, CudaHostRegistrar, CudaKeeperActivation, CudaVmmAllocation,
};
