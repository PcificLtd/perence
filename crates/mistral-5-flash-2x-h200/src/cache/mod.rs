use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

use crate::contracts::{CacheTier, RunIdentity};
use crate::model_config::{DraftKvPrecision, MTP_DEPTH, ParallelMode};
use crate::mxfp4::KvDtype;

pub mod blind_ram;
pub mod gdp_pool;
pub mod kv_pool;
pub mod l2_arena;
pub mod radix;
pub mod ssd_tier;
pub mod tier_manager;
pub mod vision_cache;

pub use crate::contracts::{GdpSlotHandle, KvPageHandle, PageId};
pub use blind_ram::{BlindRamCache, BlindRamConfig, BlindRamMetadata, OpenPlan, SealPlan};
pub use gdp_pool::{
    GdpAccounting, GdpCheckpointId, GdpGeometry, GdpPool, GdpProjection, GdpRole, GdpSlotSnapshot,
    checkpoint_positions,
};
pub use kv_pool::{
    BF16_DRAFT_ATTENTION_ROW_BYTES, BF16_MAIN_ATTENTION_ROW_BYTES, BoundaryCopyPlan,
    FP8_DRAFT_ATTENTION_ROW_BYTES, FP8_INDEXER_ROW_BYTES, FP8_MAIN_ATTENTION_ROW_BYTES,
    KvAccounting, KvGeometry, KvPageSnapshot, KvPool, PageAccess, RowKind, ScrubReport,
    combine_dcp_partials,
};
pub use l2_arena::{
    DEFAULT_PERSISTING_CAP_BYTES, L2AccessProperty, L2ArenaPlanner, L2DeviceLimits, L2PinClass,
    L2PinRequest, L2Plan, L2Window,
};
pub use radix::{
    ANONYMOUS_SCOPE, CacheGeometry, CacheScope, CheckpointId, CheckpointReason, LookupPolicy,
    PrefixIdentity, RADIX_PAGE_TOKENS, RadixInsert, RadixMatch, RadixNodeSnapshot, RadixTree,
};
pub use ssd_tier::{ReadPlan, SpillPlan, SsdConfig, SsdMetadata, SsdTier, crc32c_hw};
pub use tier_manager::{
    PagerConfig, PrivacyDecision, ScrubPlan, TempMeterSnapshot, TierHitRatios, TierManager,
};
pub use vision_cache::{
    VisionBuffer, VisionBufferKind, VisionCache, VisionClaim, VisionConfig, VisionDeviceBuffers,
    VisionKey, VisionLookup, VisionScrubItem,
};

const DEFAULT_TOMBSTONE_TTL: Duration = Duration::from_secs(600);
const MAX_TOMBSTONES_PER_TENANT: usize = 4_096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LeaseTier {
    #[default]
    Unbound,
    Standard,
    ZdrBlindRam,
    TrueZdr,
}

impl From<CacheTier> for LeaseTier {
    fn from(tier: CacheTier) -> Self {
        match tier {
            CacheTier::Standard => Self::Standard,
            CacheTier::ZdrBlindRam => Self::ZdrBlindRam,
            CacheTier::TrueZdr => Self::TrueZdr,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RunLease {
    pub scope: CacheScope,
    pub run_sequence: u64,
    pub tier: LeaseTier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunAdmission {
    Live(RunLease),
    Deleted { generation: u64 },
}

pub(crate) struct VersionKey(zeroize::Zeroizing<[u8; 32]>);

impl Default for VersionKey {
    fn default() -> Self {
        let mut key = zeroize::Zeroizing::new([0u8; 32]);
        getrandom::getrandom(&mut *key)
            .expect("operating system randomness required to protect run versions");
        Self(key)
    }
}

impl VersionKey {
    pub(crate) fn stamp(&self, text: &str) -> [u8; 32] {
        hkdf::Hkdf::<sha2::Sha256>::extract(Some(&*self.0), text.as_bytes())
            .0
            .into()
    }

    fn run(&self, scope: &CacheScope) -> RunKey {
        RunKey {
            tenant: self.stamp(&scope.tenant),
            run_id: self.stamp(&scope.run_id),
            conversation_id: scope
                .conversation_id
                .as_deref()
                .map(|name| self.stamp(name)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RunKey {
    tenant: [u8; 32],
    run_id: [u8; 32],
    conversation_id: Option<[u8; 32]>,
}

impl Drop for RunKey {
    fn drop(&mut self) {
        self.tenant.zeroize();
        self.run_id.zeroize();
        self.conversation_id.zeroize();
    }
}

#[derive(Clone, Copy, Debug)]
struct Tombstone {
    generation: u64,
    run_sequence: u64,
    expires_at: Instant,
}

#[derive(Default)]
struct RunFenceInner {
    live: HashMap<RunKey, RunLease>,
    tombstones: HashMap<RunKey, Tombstone>,
    tenant_watermarks: HashMap<[u8; 32], u64>,
}

#[derive(Clone, Default)]
pub struct RunFence {
    versions: Arc<VersionKey>,
    inner: Arc<Mutex<RunFenceInner>>,
}

impl RunFence {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> Result<MutexGuard<'_, RunFenceInner>> {
        self.inner
            .lock()
            .map_err(|_| anyhow!("run fence lock poisoned"))
    }

    pub fn admit(&self, identity: &RunIdentity, run_sequence: u64) -> Result<RunAdmission> {
        self.admit_inner(identity, run_sequence, None)
    }

    pub fn admit_with_tier(
        &self,
        identity: &RunIdentity,
        run_sequence: u64,
        tier: CacheTier,
    ) -> Result<RunAdmission> {
        self.admit_inner(identity, run_sequence, Some(LeaseTier::from(tier)))
    }

    fn admit_inner(
        &self,
        identity: &RunIdentity,
        run_sequence: u64,
        requested_tier: Option<LeaseTier>,
    ) -> Result<RunAdmission> {
        let scope = CacheScope::from_identity(identity)?;
        let key = self.versions.run(&scope);
        let mut inner = self.lock()?;
        let now = Instant::now();
        gc_tombstones_locked(&mut inner, now);
        if let Some(&watermark) = inner.tenant_watermarks.get(&key.tenant)
            && identity.deletion_generation_ticket < watermark
        {
            return Ok(RunAdmission::Deleted {
                generation: watermark,
            });
        }
        if let Some(tombstone) = inner.tombstones.get(&key)
            && (identity.deletion_generation_ticket < tombstone.generation
                || run_sequence <= tombstone.run_sequence)
        {
            return Ok(RunAdmission::Deleted {
                generation: tombstone.generation,
            });
        }
        let generation = inner
            .tombstones
            .get(&key)
            .map_or(scope.deletion_generation, |tombstone| {
                scope.deletion_generation.max(tombstone.generation)
            })
            .max(
                inner
                    .tenant_watermarks
                    .get(&key.tenant)
                    .copied()
                    .unwrap_or(0),
            );
        if let Some(existing) = inner.live.get(&key) {
            if existing.run_sequence > run_sequence
                || existing.scope.deletion_generation > generation
            {
                return Ok(RunAdmission::Deleted {
                    generation: existing.scope.deletion_generation,
                });
            }
            if existing.run_sequence == run_sequence
                && existing.scope.deletion_generation == generation
            {
                let tier = requested_tier.unwrap_or(existing.tier);
                ensure!(
                    existing.tier == LeaseTier::Unbound
                        || requested_tier.is_none()
                        || existing.tier == tier,
                    "run lease tier mismatch"
                );
                let lease = RunLease {
                    tier,
                    ..existing.clone()
                };
                inner.live.insert(key, lease.clone());
                return Ok(RunAdmission::Live(lease));
            }
        }
        let mut scope = scope;
        scope.deletion_generation = generation;
        let lease = RunLease {
            scope,
            run_sequence,
            tier: requested_tier.unwrap_or_default(),
        };
        inner.live.insert(key, lease.clone());
        Ok(RunAdmission::Live(lease))
    }

    pub fn delete(&self, identity: &RunIdentity, run_sequence: u64) -> Result<RunAdmission> {
        let scope = CacheScope::from_identity(identity)?;
        let key = self.versions.run(&scope);
        let mut inner = self.lock()?;
        let current = inner
            .live
            .get(&key)
            .ok_or_else(|| anyhow!("run is not live"))?
            .clone();
        ensure!(
            current.run_sequence == run_sequence
                && current.scope.deletion_generation == identity.deletion_generation_ticket,
            "stale run deletion ticket"
        );
        Self::delete_locked(&mut inner, key, current)
    }

    pub fn delete_if_matches_identity(
        &self,
        identity: &RunIdentity,
        expected_seq: u64,
    ) -> Result<RunAdmission> {
        let scope = CacheScope::from_identity(identity)?;
        let key = self.versions.run(&scope);
        let mut inner = self.lock()?;
        let current = inner
            .live
            .get(&key)
            .ok_or_else(|| anyhow!("run is not live"))?
            .clone();
        ensure!(
            current.run_sequence == expected_seq
                && current.scope.deletion_generation == identity.deletion_generation_ticket,
            "stale run deletion ticket"
        );
        Self::delete_locked(&mut inner, key, current)
    }

    pub fn tombstone_scope(&self, scope: &CacheScope) -> Result<u64> {
        let key = self.versions.run(scope);
        let mut inner = self.lock()?;
        if let Some(current) = inner.live.get(&key).cloned() {
            return match Self::delete_locked(&mut inner, key, current)? {
                RunAdmission::Deleted { generation } => Ok(generation),
                RunAdmission::Live(_) => bail!("tombstone returned a live lease"),
            };
        }
        let now = Instant::now();
        let tombstone_generation = inner
            .tombstones
            .get(&key)
            .map_or(0, |tombstone| tombstone.generation);
        let prev_seq = inner
            .tombstones
            .get(&key)
            .map_or(0, |tombstone| tombstone.run_sequence);
        let generation = scope
            .deletion_generation
            .saturating_add(1)
            .max(tombstone_generation.saturating_add(1))
            .max(1);
        insert_tombstone_locked(
            &mut inner,
            key,
            Tombstone {
                generation,
                run_sequence: prev_seq,
                expires_at: now.checked_add(DEFAULT_TOMBSTONE_TTL).unwrap_or(now),
            },
            now,
        );
        Ok(generation)
    }

    pub(crate) fn check_admission(&self, identity: &RunIdentity, run_sequence: u64) -> Result<()> {
        let scope = CacheScope::from_identity(identity)?;
        let key = self.versions.run(&scope);
        let mut inner = self.lock()?;
        gc_tombstones_locked(&mut inner, Instant::now());
        if let Some(&watermark) = inner.tenant_watermarks.get(&key.tenant)
            && identity.deletion_generation_ticket < watermark
        {
            bail!("run is deleted");
        }
        if let Some(tombstone) = inner.tombstones.get(&key)
            && (identity.deletion_generation_ticket < tombstone.generation
                || run_sequence <= tombstone.run_sequence)
        {
            bail!("run is deleted");
        }
        if let Some(existing) = inner.live.get(&key)
            && (existing.run_sequence > run_sequence
                || existing.scope.deletion_generation > scope.deletion_generation)
        {
            bail!("run is deleted");
        }
        Ok(())
    }

    fn retire_for_strict(&self, scope: &CacheScope, run_sequence: u64) -> Result<()> {
        let key = self.versions.run(scope);
        let mut inner = self.lock()?;
        if let Some(current) = inner.live.get(&key) {
            ensure!(
                current.scope == *scope && current.run_sequence == run_sequence,
                "stale run identity during private completion"
            );
            inner.live.remove(&key);
        }
        Ok(())
    }

    fn tombstone_if_blind(&self, scope: &CacheScope) -> Result<bool> {
        let key = self.versions.run(scope);
        let mut inner = self.lock()?;
        let Some(current) = inner.live.get(&key).cloned() else {
            return Ok(false);
        };
        if !matches!(current.tier, LeaseTier::Unbound | LeaseTier::ZdrBlindRam) {
            return Ok(false);
        }
        Self::delete_locked(&mut inner, key, current)?;
        Ok(true)
    }

    pub fn gc_tombstones(&self) -> usize {
        let Ok(mut inner) = self.lock() else {
            return 0;
        };
        gc_tombstones_locked(&mut inner, Instant::now())
    }

    fn delete_locked(
        inner: &mut RunFenceInner,
        key: RunKey,
        current: RunLease,
    ) -> Result<RunAdmission> {
        let now = Instant::now();
        let tombstone_generation = inner
            .tombstones
            .get(&key)
            .map_or(0, |tombstone| tombstone.generation);
        let generation = current
            .scope
            .deletion_generation
            .saturating_add(1)
            .max(tombstone_generation.saturating_add(1))
            .max(1);
        inner.live.remove(&key);
        insert_tombstone_locked(
            inner,
            key,
            Tombstone {
                generation,
                run_sequence: current.run_sequence,
                expires_at: now.checked_add(DEFAULT_TOMBSTONE_TTL).unwrap_or(now),
            },
            now,
        );
        Ok(RunAdmission::Deleted { generation })
    }

    fn validate_inner(&self, inner: &RunFenceInner, lease: &RunLease) -> Result<()> {
        let key = self.versions.run(&lease.scope);
        let Some(current) = inner.live.get(&key) else {
            let generation = inner
                .tombstones
                .get(&key)
                .map_or(lease.scope.deletion_generation, |tombstone| {
                    tombstone.generation
                });
            bail!("run deleted at generation {generation}");
        };
        if current.run_sequence != lease.run_sequence
            || current.scope.deletion_generation != lease.scope.deletion_generation
            || current.tier != lease.tier
        {
            bail!(
                "stale run identity: expected sequence {} generation {} tier {:?}, got sequence {} generation {} tier {:?}",
                current.run_sequence,
                current.scope.deletion_generation,
                current.tier,
                lease.run_sequence,
                lease.scope.deletion_generation,
                lease.tier
            );
        }
        Ok(())
    }

    pub fn validate(&self, lease: &RunLease) -> Result<RunLease> {
        let inner = self.lock()?;
        self.validate_inner(&inner, lease)?;
        Ok(lease.clone())
    }

    pub(crate) fn with_live_lease<R>(
        &self,
        lease: &RunLease,
        operation: impl FnOnce() -> R,
    ) -> Result<R> {
        let inner = self.lock()?;
        self.validate_inner(&inner, lease)?;
        Ok(operation())
    }
}

fn gc_tombstones_locked(inner: &mut RunFenceInner, now: Instant) -> usize {
    let before = inner.tombstones.len();
    inner
        .tombstones
        .retain(|_, tombstone| now < tombstone.expires_at);
    before.saturating_sub(inner.tombstones.len())
}

fn insert_tombstone_locked(
    inner: &mut RunFenceInner,
    key: RunKey,
    tombstone: Tombstone,
    now: Instant,
) {
    let tenant = key.tenant;
    inner.tombstones.insert(key, tombstone);
    gc_tombstones_locked(inner, now);
    loop {
        let tenant_count = inner
            .tombstones
            .keys()
            .filter(|candidate| candidate.tenant == tenant)
            .count();
        if tenant_count <= MAX_TOMBSTONES_PER_TENANT {
            break;
        }
        let oldest = inner
            .tombstones
            .iter()
            .filter(|(candidate, _)| candidate.tenant == tenant)
            .min_by_key(|(_, entry)| entry.expires_at)
            .map(|(candidate, entry)| (candidate.clone(), entry.generation));
        let Some((oldest_key, oldest_generation)) = oldest else {
            break;
        };
        inner.tombstones.remove(&oldest_key);
        let watermark = inner.tenant_watermarks.entry(tenant).or_insert(0);
        *watermark = (*watermark).max(oldest_generation);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Temperature {
    Hot,
    Warm,
    Cold,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WaitState {
    #[default]
    Decoding,
    WaitingOnTool,
    WaitingOnUser,
}

#[derive(Clone, Debug)]
pub struct UnifiedCacheConfig {
    pub ssd_root: PathBuf,
    pub l2_limits: L2DeviceLimits,
    pub radix_max_nodes: usize,
    pub radix_max_checkpoints: usize,
    pub radix_max_checkpoint_bytes: usize,
    pub max_logical_pages: usize,
    pub max_virtual_slots: u32,
    pub max_hbm_slots: u32,
    pub gdp_max_checkpoints: usize,
    pub gdp_max_checkpoint_bytes: usize,
    pub parallel_mode: ParallelMode,
    pub kv_dtype: KvDtype,
    pub draft_kv_precision: DraftKvPrecision,
    pub mtp_depth: u8,
    pub kv_geometry: KvGeometry,
    pub gdp_geometry: GdpGeometry,
    pub blind_ram: BlindRamConfig,
    pub ssd: SsdConfig,
    pub pager: PagerConfig,
    pub vision: VisionConfig,
}

impl UnifiedCacheConfig {
    pub fn new(ssd_root: PathBuf, l2_limits: L2DeviceLimits) -> Self {
        Self {
            ssd_root,
            l2_limits,
            radix_max_nodes: 32_768,
            radix_max_checkpoints: 65_536,
            radix_max_checkpoint_bytes: 134_217_728,
            max_logical_pages: 32_768,
            max_virtual_slots: 256,
            max_hbm_slots: 128,
            gdp_max_checkpoints: 4_096,
            gdp_max_checkpoint_bytes: 17_179_869_184,
            parallel_mode: ParallelMode::Tp2,
            kv_dtype: KvDtype::Fp8E4M3,
            draft_kv_precision: DraftKvPrecision::Fp8,
            mtp_depth: MTP_DEPTH,
            kv_geometry: KvGeometry::default(),
            gdp_geometry: GdpGeometry::default(),
            blind_ram: BlindRamConfig::default(),
            ssd: SsdConfig::default(),
            pager: PagerConfig::default(),
            vision: VisionConfig {
                max_entries: 256,
                max_bytes: 256 * 1024 * 1024,
            },
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CacheMetrics {
    pub hits: u64,
    pub misses: u64,
    pub cached_tokens: u64,
    pub hit_ratio: f64,
    pub hot_entries: usize,
    pub warm_entries: usize,
    pub cold_entries: usize,
    pub hot_bytes: u64,
    pub warm_bytes: u64,
    pub cold_bytes: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub scrubs: u64,
    pub evictions: u64,
    pub delete_fences: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheAccounting {
    pub per_rank_physical_bytes: [u64; 2],
    pub aggregate_physical_bytes: u64,
    pub deduplicated_logical_bytes: u64,
    pub hidden_state_bytes: u64,
    pub checkpoint_bytes: u64,
    pub kv_checkpoint_bytes: u64,
    pub rollback_bytes: u64,
    pub vision_bytes: u64,
    pub radix_bytes: u64,
    pub blind_ram_bytes: u64,
    pub pager_host_bytes: u64,
    pub ssd_bytes: u64,
    pub reserve_bytes: u64,
}

impl CacheAccounting {
    pub fn geometry_owned_bytes(&self) -> u64 {
        self.aggregate_physical_bytes
            .saturating_sub(self.pager_host_bytes)
            .saturating_sub(self.ssd_bytes)
            .saturating_sub(self.blind_ram_bytes)
    }
}

#[derive(Clone, Debug)]
pub enum PrefixLookup {
    Hit {
        lease: RunLease,
        matched: RadixMatch,
    },
    Miss {
        lease: RunLease,
    },
    Bypass {
        decision: PrivacyDecision,
        scrub_plan: ScrubPlan,
    },
}

pub struct UnifiedCache {
    pub radix: RadixTree,
    pub kv_pool: KvPool,
    pub gdp_pool: GdpPool,
    pub blind_ram: BlindRamCache,
    pub ssd_tier: SsdTier,
    pub tier_manager: TierManager,
    pub l2_arena: L2ArenaPlanner,
    pub vision_cache: VisionCache,
    fence: RunFence,
    metrics: CacheMetrics,
}

impl UnifiedCache {
    pub fn new(config: UnifiedCacheConfig) -> Result<Self> {
        let fence = RunFence::new();
        let mut ssd_key = zeroize::Zeroizing::new([0u8; 32]);
        getrandom::getrandom(&mut *ssd_key)
            .map_err(|_| anyhow!("operating system randomness unavailable"))?;
        let ssd_tier =
            SsdTier::with_encryption_key(&config.ssd_root, config.ssd, fence.clone(), *ssd_key)?;
        let blind_ram = BlindRamCache::try_new(config.blind_ram, fence.clone())?;
        Ok(Self {
            radix: RadixTree::with_limits(
                config.radix_max_nodes,
                config.radix_max_checkpoints,
                config.radix_max_checkpoint_bytes,
            ),
            kv_pool: KvPool::with_config(
                config.max_logical_pages,
                config.parallel_mode,
                config.kv_dtype,
                config.draft_kv_precision,
                config.kv_geometry,
            )?,
            gdp_pool: GdpPool::with_limits(
                config.max_virtual_slots,
                config.max_hbm_slots,
                config.mtp_depth,
                config.gdp_geometry,
                config.gdp_max_checkpoints,
                config.gdp_max_checkpoint_bytes,
            )?,
            blind_ram,
            tier_manager: TierManager::new(config.pager, ssd_tier.clone(), fence.clone()),
            ssd_tier,
            l2_arena: L2ArenaPlanner::new(config.l2_limits)?,
            vision_cache: VisionCache::with_fence(config.vision, fence.clone()),
            fence,
            metrics: CacheMetrics::default(),
        })
    }

    pub fn fence(&self) -> RunFence {
        self.fence.clone()
    }

    pub fn lookup_prefix(
        &mut self,
        identity: &RunIdentity,
        run_sequence: u64,
        tier: CacheTier,
        prefix: &PrefixIdentity,
        tokens: &[u32],
        policy: LookupPolicy,
    ) -> Result<PrefixLookup> {
        let decision = self.tier_manager.authorize(identity, run_sequence, tier)?;
        match decision.clone() {
            PrivacyDecision::Standard(lease) => {
                ensure!(
                    prefix.scope == lease.scope,
                    "prefix scope or deletion generation mismatch"
                );
                let matched = self.radix.lookup(prefix, tokens, policy)?;
                if matched.matched_tokens > 0 && matched.checkpoint.is_some() {
                    Ok(PrefixLookup::Hit { lease, matched })
                } else {
                    self.radix.release(&matched);
                    Ok(PrefixLookup::Miss { lease })
                }
            }
            PrivacyDecision::BlindRam(_) => Ok(PrefixLookup::Bypass {
                decision,
                scrub_plan: ScrubPlan::none(),
            }),
            PrivacyDecision::TrueZdr => Ok(PrefixLookup::Bypass {
                decision,
                scrub_plan: ScrubPlan::full(),
            }),
        }
    }

    pub fn record_hit(&mut self, matched_tokens: usize) {
        self.metrics.hits = self.metrics.hits.saturating_add(1);
        self.metrics.cached_tokens = self
            .metrics
            .cached_tokens
            .saturating_add(matched_tokens as u64);
        self.update_hit_ratio();
    }

    pub fn record_miss(&mut self) {
        self.metrics.misses = self.metrics.misses.saturating_add(1);
        self.update_hit_ratio();
    }

    pub fn complete_turn(
        &mut self,
        identity: &RunIdentity,
        run_sequence: u64,
        tier: CacheTier,
    ) -> Result<ScrubPlan> {
        self.tier_manager.authorize(identity, run_sequence, tier)?;
        if tier == CacheTier::TrueZdr {
            let scope = CacheScope::from_identity(identity)?;
            self.fence.retire_for_strict(&scope, run_sequence)?;
        }
        let plan = TierManager::completion_scrub_plan(tier);
        if plan != ScrubPlan::none() {
            self.metrics.scrubs = self.metrics.scrubs.saturating_add(1);
        }
        Ok(plan)
    }

    pub fn delete_run(
        &mut self,
        identity: &RunIdentity,
        run_sequence: u64,
    ) -> Result<RunAdmission> {
        self.delete_run_if_matches(identity, run_sequence)
    }

    pub fn fence_delete_if_matches(
        &mut self,
        identity: &RunIdentity,
        expected_sequence: u64,
    ) -> Result<RunAdmission> {
        let admission = self
            .fence
            .delete_if_matches_identity(identity, expected_sequence)?;
        self.metrics.delete_fences = self.metrics.delete_fences.saturating_add(1);
        Ok(admission)
    }

    pub fn purge_deleted_run(&mut self, scope: &CacheScope) -> Result<()> {
        self.purge_deleted_scope(scope)
    }

    pub fn delete_run_if_matches(
        &mut self,
        identity: &RunIdentity,
        expected_sequence: u64,
    ) -> Result<RunAdmission> {
        let scope = CacheScope::from_identity(identity)?;
        let admission = self.fence_delete_if_matches(identity, expected_sequence)?;
        self.purge_deleted_run(&scope)?;
        Ok(admission)
    }

    fn purge_deleted_scope(&mut self, scope: &CacheScope) -> Result<()> {
        let mut failures = Vec::new();
        let mut blind_evictions = 0;
        let mut kv_scrub = ScrubReport::default();
        let mut vision_count = 0;
        if let Err(error) = self.tier_manager.purge_run(scope) {
            failures.push(format!("pager purge failed: {error:#}"));
        }
        match self.blind_ram.purge_run(scope) {
            Ok(removed) => blind_evictions = removed,
            Err(error) => failures.push(format!("blind purge failed: {error:#}")),
        }
        match self.kv_pool.purge_scope(scope) {
            Ok(report) => kv_scrub = report,
            Err(error) => failures.push(format!("KV purge failed: {error:#}")),
        }
        let gdp_scrub = self.gdp_pool.purge_scope(scope);
        match self.vision_cache.scrub_run(scope) {
            Ok(items) => {
                vision_count = items.len();
                for mut item in items {
                    item.bytes.zeroize();
                }
            }
            Err(error) => failures.push(format!("vision purge failed: {error:#}")),
        }
        let radix_evictions = self.radix.delete_scope(scope);
        self.fence.gc_tombstones();
        self.metrics.scrubs = self.metrics.scrubs.saturating_add(1);
        self.metrics.evictions = self.metrics.evictions.saturating_add(
            (blind_evictions + radix_evictions + kv_scrub.pages + gdp_scrub.pages) as u64,
        );
        self.metrics.scrubs = self.metrics.scrubs.saturating_add(vision_count as u64);
        if !failures.is_empty() {
            bail!(failures.join("; "));
        }
        Ok(())
    }

    pub fn metrics(&self) -> CacheMetrics {
        let mut metrics = self.metrics.clone();
        let snapshot = self.tier_manager.snapshot();
        metrics.hot_entries = snapshot.hot_count;
        metrics.warm_entries = snapshot.warm_count;
        metrics.cold_entries = snapshot.cold_count;
        metrics.hot_bytes = snapshot.hot_bytes;
        metrics.warm_bytes = snapshot.warm_bytes;
        metrics.cold_bytes = snapshot.cold_bytes;
        metrics.promotions = snapshot.swap_ins;
        metrics.demotions = snapshot.swap_outs;
        metrics
    }

    pub fn temp_meter(&self) -> TempMeterSnapshot {
        self.tier_manager.snapshot()
    }

    pub fn accounting(&self) -> CacheAccounting {
        let kv = self.kv_pool.accounting();
        let gdp = self.gdp_pool.accounting();
        let pager = self.tier_manager.snapshot();
        let vision_bytes = self.vision_cache.byte_len() as u64;
        let ssd_bytes = self.ssd_tier.metadata().bytes as u64;
        let radix_bytes = self.radix.archive_bytes() as u64;
        let blind_ram_bytes = self.blind_ram.metadata().bytes as u64;
        let sum = |values: &[u64]| {
            values
                .iter()
                .fold(0u64, |total, value| total.saturating_add(*value))
        };
        CacheAccounting {
            per_rank_physical_bytes: [
                kv.per_rank_physical_bytes[0].saturating_add(gdp.per_rank_physical_bytes[0]),
                kv.per_rank_physical_bytes[1].saturating_add(gdp.per_rank_physical_bytes[1]),
            ],
            aggregate_physical_bytes: sum(&[
                kv.aggregate_physical_bytes,
                gdp.aggregate_physical_bytes,
                radix_bytes,
                vision_bytes,
                pager.host_bytes,
                ssd_bytes,
                blind_ram_bytes,
            ]),
            deduplicated_logical_bytes: sum(&[
                kv.deduplicated_logical_bytes,
                gdp.deduplicated_logical_bytes,
                radix_bytes,
                vision_bytes,
                pager.logical_bytes,
            ]),
            hidden_state_bytes: gdp.hidden_state_bytes,
            checkpoint_bytes: gdp
                .checkpoint_bytes
                .saturating_add(kv.checkpoint_bytes)
                .saturating_add(self.radix.checkpoint_bytes() as u64),
            kv_checkpoint_bytes: kv.checkpoint_bytes,
            rollback_bytes: gdp.rollback_bytes,
            vision_bytes,
            radix_bytes,
            blind_ram_bytes,
            pager_host_bytes: pager.host_bytes,
            ssd_bytes,
            reserve_bytes: kv.reserve_bytes.saturating_add(gdp.reserve_bytes),
        }
    }

    pub fn disconnect_run(&mut self, scope: &CacheScope) -> Result<usize> {
        let tombstoned_blind = self.fence.tombstone_if_blind(scope)?;
        let destroyed = self.blind_ram.destroy_run_keys(scope)?;
        if destroyed > 0 && !tombstoned_blind {
            let _ = self.fence.tombstone_scope(scope)?;
        }
        self.fence.gc_tombstones();
        Ok(destroyed)
    }

    fn update_hit_ratio(&mut self) {
        let lookups = self.metrics.hits + self.metrics.misses;
        self.metrics.hit_ratio = if lookups == 0 {
            0.0
        } else {
            self.metrics.hits as f64 / lookups as f64
        };
    }
}
