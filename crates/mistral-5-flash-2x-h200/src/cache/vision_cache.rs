use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Result, anyhow, bail};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

use super::radix::{CacheScope, LookupPolicy};
use super::{RunAdmission, RunFence, RunLease};
use crate::contracts::{CacheTier, RunIdentity};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionConfig {
    pub max_entries: usize,
    pub max_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct VisionKey {
    tenant: String,
    content_digest: [u8; 32],
    preprocessing_digest: [u8; 32],
    weights_digest: [u8; 32],
    layout_digest: [u8; 32],
}

impl VisionKey {
    pub fn new(
        identity: &RunIdentity,
        content_digest: [u8; 32],
        preprocessing_digest: [u8; 32],
        weights_digest: [u8; 32],
        layout: impl AsRef<[u8]>,
    ) -> Result<Self> {
        let tenant = std::mem::take(&mut CacheScope::from_identity(identity)?.tenant);
        let layout_digest = Sha256::digest(layout.as_ref()).into();
        Ok(Self {
            tenant,
            content_digest,
            preprocessing_digest,
            weights_digest,
            layout_digest,
        })
    }
}

impl PartialEq for VisionKey {
    fn eq(&self, other: &Self) -> bool {
        self.tenant == other.tenant
            && bool::from(self.content_digest.ct_eq(&other.content_digest))
            && bool::from(self.preprocessing_digest.ct_eq(&other.preprocessing_digest))
            && bool::from(self.weights_digest.ct_eq(&other.weights_digest))
            && bool::from(self.layout_digest.ct_eq(&other.layout_digest))
    }
}

impl Eq for VisionKey {}

impl Hash for VisionKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.tenant.hash(state);
        self.content_digest.hash(state);
        self.preprocessing_digest.hash(state);
        self.weights_digest.hash(state);
        self.layout_digest.hash(state);
    }
}

pub struct VisionBuffer {
    pub stream_id: u32,
    pub sequence: u64,
    pub bytes: Zeroizing<Vec<u8>>,
}

impl VisionBuffer {
    pub fn new(stream_id: u32, sequence: u64, bytes: Vec<u8>) -> Self {
        Self {
            stream_id,
            sequence,
            bytes: Zeroizing::new(bytes),
        }
    }

    fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

#[derive(Default)]
pub struct VisionDeviceBuffers {
    pub vit_scratch: Vec<VisionBuffer>,
    pub slabs: Vec<VisionBuffer>,
    pub request_images: Vec<VisionBuffer>,
}

impl VisionDeviceBuffers {
    fn byte_len(&self) -> usize {
        self.vit_scratch
            .iter()
            .chain(&self.slabs)
            .chain(&self.request_images)
            .fold(0usize, |total, buffer| {
                total.saturating_add(buffer.byte_len())
            })
    }

    fn into_scrub_items(self) -> Vec<VisionScrubItem> {
        let capacity = self.vit_scratch.len() + self.slabs.len() + self.request_images.len();
        let mut items = Vec::with_capacity(capacity);
        items.extend(
            self.vit_scratch
                .into_iter()
                .map(|buffer| VisionScrubItem::new(VisionBufferKind::VitScratch, buffer)),
        );
        items.extend(
            self.slabs
                .into_iter()
                .map(|buffer| VisionScrubItem::new(VisionBufferKind::Slab, buffer)),
        );
        items.extend(
            self.request_images
                .into_iter()
                .map(|buffer| VisionScrubItem::new(VisionBufferKind::RequestImage, buffer)),
        );
        items.sort_by_key(|item| (item.stream_id, item.sequence, item.kind));
        items
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum VisionBufferKind {
    VitScratch,
    Slab,
    RequestImage,
}

pub struct VisionScrubItem {
    pub stream_id: u32,
    pub sequence: u64,
    pub kind: VisionBufferKind,
    pub bytes: Zeroizing<Vec<u8>>,
}

impl VisionScrubItem {
    fn new(kind: VisionBufferKind, buffer: VisionBuffer) -> Self {
        Self {
            stream_id: buffer.stream_id,
            sequence: buffer.sequence,
            kind,
            bytes: buffer.bytes,
        }
    }
}

struct ClaimOwner {
    scope: CacheScope,
    sequence: u64,
    buffers: VisionDeviceBuffers,
}

struct VisionEntry {
    payload: Zeroizing<Vec<u8>>,
    claims: HashMap<u64, ClaimOwner>,
    last_used: u64,
    persistent: bool,
    owner_scope: CacheScope,
}

#[derive(Default)]
struct VisionInner {
    entries: HashMap<VisionKey, VisionEntry>,
    bytes: usize,
    next_claim: u64,
    clock: u64,
}

#[derive(Clone)]
pub struct VisionCache {
    config: VisionConfig,
    fence: RunFence,
    inner: Arc<Mutex<VisionInner>>,
}

pub struct VisionLookup {
    pub payload: Zeroizing<Vec<u8>>,
    pub claim: Option<VisionClaim>,
}

pub struct VisionClaim {
    cache: VisionCache,
    key: VisionKey,
    id: u64,
    active: bool,
}

impl VisionClaim {
    fn new(cache: VisionCache, key: VisionKey, id: u64) -> Self {
        Self {
            cache,
            key,
            id,
            active: true,
        }
    }

    pub fn release(mut self) -> Result<Vec<VisionScrubItem>> {
        let result = self.cache.release_claim(&self.key, self.id);
        if result.is_ok() {
            self.active = false;
        }
        result
    }
}

impl Drop for VisionClaim {
    fn drop(&mut self) {
        if self.active {
            let _ = self.cache.release_claim(&self.key, self.id);
        }
    }
}

impl VisionCache {
    pub fn with_fence(config: VisionConfig, fence: RunFence) -> Self {
        Self {
            config,
            fence,
            inner: Arc::new(Mutex::new(VisionInner::default())),
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, VisionInner>> {
        self.inner
            .lock()
            .map_err(|_| anyhow!("vision cache lock poisoned"))
    }

    fn admitted_lease(
        &self,
        identity: &RunIdentity,
        sequence: u64,
        tier: CacheTier,
    ) -> Result<Option<RunLease>> {
        if tier != CacheTier::Standard || identity.no_store {
            return Ok(None);
        }
        match self.fence.admit(identity, sequence)? {
            RunAdmission::Live(lease) => Ok(Some(lease)),
            RunAdmission::Deleted { .. } => Ok(None),
        }
    }

    pub fn lookup(
        &self,
        identity: &RunIdentity,
        sequence: u64,
        tier: CacheTier,
        key: &VisionKey,
    ) -> Result<Option<Zeroizing<Vec<u8>>>> {
        Ok(self
            .lookup_with_policy(identity, sequence, tier, key, LookupPolicy::default())?
            .map(|lookup| lookup.payload))
    }

    pub fn lookup_with_policy(
        &self,
        identity: &RunIdentity,
        sequence: u64,
        tier: CacheTier,
        key: &VisionKey,
        policy: LookupPolicy,
    ) -> Result<Option<VisionLookup>> {
        let Some(lease) = self.admitted_lease(identity, sequence, tier)? else {
            return Ok(None);
        };
        if key.tenant != lease.scope.tenant {
            return Ok(None);
        }
        self.fence.with_live_lease(&lease, || {
            let mut inner = self.lock()?;
            if !inner.entries.contains_key(key) {
                return Ok(None);
            }
            let tick = next_clock(&mut inner);
            let payload = {
                let entry = inner.entries.get_mut(key).expect("vision entry exists");
                entry.last_used = tick;
                Zeroizing::new(entry.payload.as_slice().to_vec())
            };
            let acquire = policy.allow_prefix_pin && !policy.read_only && !policy.final_turn;
            if !acquire {
                return Ok(Some(VisionLookup {
                    payload,
                    claim: None,
                }));
            }
            let id = next_claim_id(&mut inner)?;
            inner
                .entries
                .get_mut(key)
                .expect("vision entry exists")
                .claims
                .insert(
                    id,
                    ClaimOwner {
                        scope: lease.scope.clone(),
                        sequence: lease.run_sequence,
                        buffers: VisionDeviceBuffers::default(),
                    },
                );
            Ok(Some(VisionLookup {
                payload,
                claim: Some(VisionClaim::new(self.clone(), key.clone(), id)),
            }))
        })?
    }

    pub fn insert_persistent(
        &self,
        identity: &RunIdentity,
        sequence: u64,
        tier: CacheTier,
        key: &VisionKey,
        payload: &[u8],
        buffers: VisionDeviceBuffers,
    ) -> Result<Option<VisionClaim>> {
        let persistent = tier == CacheTier::Standard && !identity.no_store;
        let Some(lease) = self.admitted_lease(identity, sequence, tier)? else {
            return Ok(None);
        };
        if key.tenant != lease.scope.tenant
            || self.config.max_entries == 0
            || self.config.max_bytes == 0
        {
            return Ok(None);
        }
        let id = self.fence.with_live_lease(&lease, || {
            let mut inner = self.lock()?;
            let is_existing = inner.entries.contains_key(key);
            let additional_bytes = if let Some(entry) = inner.entries.get(key) {
                if entry.payload.len() != payload.len()
                    || !bool::from(entry.payload.as_slice().ct_eq(payload))
                {
                    bail!("vision payload does not match the existing key");
                }
                buffers.byte_len()
            } else {
                payload.len().saturating_add(buffers.byte_len())
            };
            if additional_bytes > self.config.max_bytes {
                return Ok(None);
            }
            evict_unclaimed_locked(
                &mut inner,
                key,
                usize::from(!is_existing),
                additional_bytes,
                self.config.max_entries,
                self.config.max_bytes,
            );
            if !is_existing && inner.entries.len() >= self.config.max_entries {
                return Ok(None);
            }
            if inner.bytes.saturating_add(additional_bytes) > self.config.max_bytes {
                return Ok(None);
            }
            let tick = next_clock(&mut inner);
            let id = next_claim_id(&mut inner)?;
            let owner = ClaimOwner {
                scope: lease.scope.clone(),
                sequence: lease.run_sequence,
                buffers,
            };
            if let Some(entry) = inner.entries.get_mut(key) {
                entry.last_used = tick;
                entry.persistent |= persistent;
                entry.claims.insert(id, owner);
            } else {
                let mut claims = HashMap::new();
                let owner_scope = owner.scope.clone();
                claims.insert(id, owner);
                inner.entries.insert(
                    key.clone(),
                    VisionEntry {
                        payload: Zeroizing::new(payload.to_vec()),
                        claims,
                        last_used: tick,
                        persistent,
                        owner_scope,
                    },
                );
            }
            inner.bytes = inner.bytes.saturating_add(additional_bytes);
            Ok(Some(id))
        })??;
        Ok(id.map(|id| VisionClaim::new(self.clone(), key.clone(), id)))
    }

    pub fn release(
        &self,
        identity: &RunIdentity,
        sequence: u64,
        key: &VisionKey,
    ) -> Result<Vec<VisionScrubItem>> {
        let scope = CacheScope::from_identity(identity)?;
        if key.tenant != scope.tenant {
            return Ok(Vec::new());
        }
        let id = {
            let inner = self.lock()?;
            inner.entries.get(key).and_then(|entry| {
                entry
                    .claims
                    .iter()
                    .filter(|(_, claim)| claim.scope == scope && claim.sequence == sequence)
                    .map(|(id, _)| *id)
                    .min()
            })
        };
        let Some(id) = id else {
            return Ok(Vec::new());
        };
        self.release_claim(key, id)
    }

    fn release_claim(&self, key: &VisionKey, id: u64) -> Result<Vec<VisionScrubItem>> {
        let mut inner = self.lock()?;
        remove_claim_locked(&mut inner, key, id)
    }

    pub fn scrub_run(&self, scope: &CacheScope) -> Result<Vec<VisionScrubItem>> {
        let mut inner = self.lock()?;
        let mut claims = Vec::new();
        for (key, entry) in &inner.entries {
            for (id, claim) in &entry.claims {
                if claim.scope.same_run(scope) {
                    claims.push((key.clone(), *id));
                }
            }
        }
        claims.sort_by_key(|(_, id)| *id);
        let mut items = Vec::new();
        for (key, id) in claims {
            items.extend(remove_claim_locked(&mut inner, &key, id)?);
        }
        let stale: Vec<VisionKey> = inner
            .entries
            .iter()
            .filter(|(_, entry)| entry.claims.is_empty() && entry.owner_scope.same_run(scope))
            .map(|(key, _)| key.clone())
            .collect();
        for key in stale {
            if let Some(removed) = inner.entries.remove(&key) {
                inner.bytes = inner.bytes.saturating_sub(removed.payload.len());
            }
        }
        items.sort_by_key(|item| (item.stream_id, item.sequence, item.kind));
        Ok(items)
    }

    pub fn entry_count(&self) -> usize {
        self.inner
            .lock()
            .map(|inner| inner.entries.len())
            .unwrap_or_else(|poisoned| poisoned.into_inner().entries.len())
    }

    pub fn byte_len(&self) -> usize {
        self.inner
            .lock()
            .map(|inner| inner.bytes)
            .unwrap_or_else(|poisoned| poisoned.into_inner().bytes)
    }
}

fn next_claim_id(inner: &mut VisionInner) -> Result<u64> {
    inner.next_claim = inner
        .next_claim
        .checked_add(1)
        .ok_or_else(|| anyhow!("vision claim identity exhausted"))?;
    Ok(inner.next_claim)
}

fn next_clock(inner: &mut VisionInner) -> u64 {
    inner.clock = inner.clock.saturating_add(1);
    inner.clock
}

fn evict_unclaimed_locked(
    inner: &mut VisionInner,
    target: &VisionKey,
    extra_entries: usize,
    additional_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
) {
    while inner.entries.len().saturating_add(extra_entries) > max_entries
        || inner.bytes.saturating_add(additional_bytes) > max_bytes
    {
        let victim = inner
            .entries
            .iter()
            .filter(|(key, entry)| *key != target && entry.claims.is_empty())
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key.clone());
        let Some(victim) = victim else {
            break;
        };
        if let Some(removed) = inner.entries.remove(&victim) {
            inner.bytes = inner.bytes.saturating_sub(removed.payload.len());
        }
    }
}

fn remove_claim_locked(
    inner: &mut VisionInner,
    key: &VisionKey,
    id: u64,
) -> Result<Vec<VisionScrubItem>> {
    let Some(entry) = inner.entries.get_mut(key) else {
        return Ok(Vec::new());
    };
    let Some(claim) = entry.claims.remove(&id) else {
        return Ok(Vec::new());
    };
    let buffer_bytes = claim.buffers.byte_len();
    inner.bytes = inner.bytes.saturating_sub(buffer_bytes);
    let items = claim.buffers.into_scrub_items();
    if entry.claims.is_empty() {
        if !entry.persistent {
            let entry = inner
                .entries
                .remove(key)
                .ok_or_else(|| anyhow!("vision entry disappeared during release"))?;
            inner.bytes = inner.bytes.saturating_sub(entry.payload.len());
        }
    } else if entry.owner_scope.same_run(&claim.scope)
        && let Some(next_owner) = entry
            .claims
            .values()
            .next()
            .map(|remaining| remaining.scope.clone())
    {
        entry.owner_scope = next_owner;
    }
    Ok(items)
}
