//! Two-factor blind encrypted RAM cache for per-run state that must survive between turns
//! without the server being able to read it while the client is away.
//!
//! Every sealed object needs two independent secrets to decrypt:
//!
//! 1. the client-held `client_key` (sent per request in `x-perence-cache-key`), which this cache
//!    never stores, indexes, or logs; only a salted HKDF confirmation tag of it is kept, and
//! 2. a server-held random [`ObjectEraseSecret`] per sealed object, which lives only in RAM.
//!
//! Zeroizing the erase secrets (on [`EphemeralRunCache::delete_run`], expiry, or budget eviction)
//! makes any retained ciphertext permanently undecryptable even to a holder of the client key,
//! so deletion is a cryptographic erasure of 32 bytes per object rather than a memory scrub.
//!
//! Nothing here touches disk. Runs live at most [`MAX_RUN_TTL_SECS`] from creation, each object
//! at most its own sealing request's lifetime within that, and a deleted run leaves a
//! content-free tombstone until its original deadline so a late retry cannot recreate it.
//!
//! Runs are keyed by `(tenant_id, run_id)`, so independent tenants can use the same local run
//! name side by side; the tenant and client-key checks still apply within each run.
//!
//! Time is passed in as unix seconds so tests can move it.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Key, Nonce, Tag};
use hkdf::Hkdf;
use sha2::Sha256;
use subtle::ConstantTimeEq;
use thiserror::Error;
use zeroize::{Zeroize, Zeroizing};

use crate::run_fence::{RunDeletionFence, RunGeneration};

/// Version bound into every chunk's AAD.
pub const FORMAT_VERSION: u16 = 1;
/// Plaintext bytes per AES-256-GCM chunk (256 KiB).
pub const CHUNK_BYTES: usize = 256 * 1024;
/// Hard ceiling on a run's lifetime, counted from its creation.
pub const MAX_RUN_TTL_SECS: u64 = 300;
/// Full AES-GCM authentication tag per chunk.
pub const TAG_BYTES: usize = 16;
/// Upper bound on every identifier (tenant, run, tool, release, object id).
pub const MAX_FIELD_BYTES: usize = 1024;

const CLIENT_SUBKEY_LABEL: &[u8] = b"perence-kv-v1";
const OBJECT_KEY_LABEL: &[u8] = b"perence-object-v1";
const CONFIRM_LABEL: &[u8] = b"perence-confirm-v1";
/// Most threads one object's chunk encryption or decryption fans out to.
const PARALLEL_CRYPTO_THREADS: usize = 8;
/// Objects with fewer chunks (under 2 MiB) are processed inline: spawning threads would cost
/// more than the AES-GCM work it splits.
const PARALLEL_CRYPTO_MIN_CHUNKS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectKind {
    KvSsmCheckpoint,
    VisionEmbedding,
    TenantStaticPrefix,
}

impl ObjectKind {
    fn label(self) -> &'static [u8] {
        match self {
            Self::KvSsmCheckpoint => b"kv-ssm-checkpoint",
            Self::VisionEmbedding => b"vision-embedding",
            Self::TenantStaticPrefix => b"tenant-static-prefix",
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BlindCacheError {
    #[error("client cache key does not match this run")]
    WrongKey,
    #[error("tenant is not authorized for this run")]
    UnauthorizedTenant,
    #[error("run was deleted")]
    RunClosed,
    #[error("run has expired")]
    RunExpired,
    #[error("sealed object has expired")]
    ObjectExpired,
    #[error("sealed object failed authentication")]
    IntegrityFailure,
    #[error("request manifest, tool, release, or object kind does not match the sealed run")]
    ManifestMismatch,
    #[error("turn {requested} is older than the run's latest turn {latest}")]
    TurnRegression { requested: u64, latest: u64 },
    #[error("no such run or object")]
    NotFound,
    #[error("invalid blind cache input: {0}")]
    InvalidInput(String),
    #[error("sealed object needs {needed} bytes but the cache budget is {max_bytes} bytes")]
    OverBudget { needed: usize, max_bytes: usize },
    #[error("operating system randomness is unavailable")]
    RandomnessUnavailable,
    #[error("secret memory protection unavailable: {0}")]
    MemoryProtectionUnavailable(String),
}

/// What protection erase-secret pages get from the OS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryProtectionMode {
    /// No `madvise` / `mlock` calls.
    #[default]
    Off,
    /// Try `MADV_DONTDUMP` + `mlock`; carry on if the container forbids them.
    BestEffort,
    /// Refuse to seal unless both protections succeed.
    Strict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryProtectionStatus {
    pub excluded_from_core_dumps: bool,
    pub locked_in_ram: bool,
}

#[derive(Debug, Clone)]
pub struct EphemeralRunCacheConfig {
    /// Budget for sealed ciphertext plus tags across all runs.
    pub max_bytes: usize,
    pub memory_protection: MemoryProtectionMode,
}

/// Identity and model binding shared by every object in a run.
#[derive(Debug, Clone, Copy)]
pub struct RunBinding<'a> {
    pub tenant_id: &'a str,
    pub run_id: &'a str,
    pub tool: &'a str,
    pub release: &'a str,
    pub manifest_sha256: [u8; 32],
}

#[derive(Debug, Clone, Copy)]
pub struct SealRequest<'a> {
    pub binding: RunBinding<'a>,
    pub kind: ObjectKind,
    pub object_id: &'a str,
    /// Requested lifetime of the object, clamped to [`MAX_RUN_TTL_SECS`] and to the run's
    /// deadline (which a seal that creates the run sets from it); `0` stores nothing.
    pub ttl_secs: u64,
    pub turn: Option<u64>,
    pub now_unix: u64,
    /// The deletion fence and the ticket the sealing request was admitted with: a seal whose
    /// run was deleted after that admission is refused, even when no run existed to tombstone.
    pub deletion_fence: Option<(&'a RunDeletionFence, RunGeneration)>,
}

#[derive(Debug, Clone, Copy)]
pub struct OpenRequest<'a> {
    pub binding: RunBinding<'a>,
    pub kind: ObjectKind,
    pub object_id: &'a str,
    pub turn: Option<u64>,
    pub now_unix: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealOutcome {
    Sealed {
        generation: u64,
        chunk_count: u32,
        expires_at_unix: u64,
    },
    /// `ttl_secs == 0`: the client asked that nothing outlive the request.
    SkippedZeroTtl,
}

/// Server-held second factor of one sealed object.
///
/// When OS memory protection is requested, secrets live in dedicated page-aligned `mmap` slabs
/// rather than the general malloc heap so empty pages are cleanly `munlock`ed and `munmap`ped
/// without leaking locked pages across requests.
struct ObjectEraseSecret {
    storage: SecretStorage,
}

enum SecretStorage {
    Heap(Box<Zeroizing<[u8; 32]>>),
    #[cfg(unix)]
    Slab {
        page_id: usize,
        slot_idx: usize,
        ptr: *mut [u8; 32],
    },
}

// SAFETY: `Slab` uniquely owns its 32-byte slot inside a slab page that remains mapped until
// this `ObjectEraseSecret` returns the slot in `Drop`.
unsafe impl Send for SecretStorage {}
unsafe impl Sync for SecretStorage {}

impl Drop for ObjectEraseSecret {
    fn drop(&mut self) {
        self.erase();
        #[cfg(unix)]
        if let SecretStorage::Slab {
            page_id, slot_idx, ..
        } = self.storage
        {
            secret_slab()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .free(page_id, slot_idx);
        }
    }
}

impl fmt::Debug for ObjectEraseSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ObjectEraseSecret([REDACTED])")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ObjectHeader {
    format_version: u16,
    tenant_id: String,
    run_id: String,
    tool: String,
    release: String,
    manifest_sha256: [u8; 32],
    kind: ObjectKind,
    object_id: String,
    generation: u64,
    expires_at_unix: u64,
    total_len: u64,
    chunk_count: u32,
}

#[derive(Debug, Clone)]
struct SealedChunk {
    ciphertext: Vec<u8>,
    tag: [u8; TAG_BYTES],
}

#[derive(Debug, Clone)]
struct SealedObject {
    header: ObjectHeader,
    salt: [u8; 32],
    chunks: Vec<SealedChunk>,
}

#[derive(Debug)]
struct StoredObject {
    /// Shared so an open can take the ciphertext out from under the cache lock with a refcount
    /// bump instead of a copy.
    sealed: Arc<SealedObject>,
    erase_secret: ObjectEraseSecret,
}

/// AES-256-GCM key of one object generation, wiped on drop.
type ObjectKey = Zeroizing<[u8; 32]>;

/// A run's identity in the cache: `(tenant_id, run_id)`.
type RunKey = (String, String);

fn run_key(tenant_id: &str, run_id: &str) -> RunKey {
    (tenant_id.to_owned(), run_id.to_owned())
}

/// Everything a seal reserved under the lock, carried across the unlocked encryption phase.
struct SealPlan {
    run_key: RunKey,
    /// `created_seq` of the run at reservation time, so a run deleted and recreated while this
    /// seal was encrypting is not mistaken for the original.
    run_seq: u64,
    created_run: bool,
    object_id: String,
    turn: Option<u64>,
    header: ObjectHeader,
    salt: [u8; 32],
    erase_secret: ObjectEraseSecret,
    needed: usize,
}

#[derive(Debug)]
struct RunState {
    tenant_id: String,
    tool: String,
    release: String,
    manifest_sha256: [u8; 32],
    expires_at_unix: u64,
    created_seq: u64,
    confirm_salt: [u8; 32],
    confirm_tag: [u8; 32],
    latest_turn: Option<u64>,
    next_generation: u64,
    objects: HashMap<String, StoredObject>,
    bytes: usize,
}

/// RAM-only, two-factor encrypted per-run cache. Wrap in a `Mutex` to share across tasks; every
/// mutation takes `&mut self`, so `delete_run` is atomic with respect to seals and opens.
#[derive(Debug)]
pub struct EphemeralRunCache {
    config: EphemeralRunCacheConfig,
    runs: HashMap<RunKey, RunState>,
    /// `(tenant_id, run_id) -> original deadline`. Holds no key or content.
    tombstones: HashMap<RunKey, u64>,
    bytes_used: usize,
    seq: u64,
}

impl EphemeralRunCache {
    pub fn new(config: EphemeralRunCacheConfig) -> Self {
        Self {
            config,
            runs: HashMap::new(),
            tombstones: HashMap::new(),
            bytes_used: 0,
            seq: 0,
        }
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstones.len()
    }

    /// Encrypts `plaintext` under `client_key` and a fresh server erase secret, creating the run
    /// on first use. Re-sealing an `object_id` replaces it with a new generation.
    pub fn seal_object(
        &mut self,
        client_key: &[u8; 32],
        req: SealRequest<'_>,
        plaintext: &[u8],
    ) -> Result<SealOutcome, BlindCacheError> {
        let Some((plan, key)) = self.begin_seal(client_key, req, plaintext.len())? else {
            return Ok(SealOutcome::SkippedZeroTtl);
        };
        let chunks = encrypt_chunks(&key, &plan.header, plaintext, PARALLEL_CRYPTO_THREADS)?;
        drop(key);
        self.finish_seal(plan, chunks, req.deletion_fence)
    }

    /// Validates and authorizes the seal, creates the run if needed, reserves a generation, and
    /// derives the object key. Returns `None` for `ttl_secs == 0`.
    fn begin_seal(
        &mut self,
        client_key: &[u8; 32],
        req: SealRequest<'_>,
        total_len: usize,
    ) -> Result<Option<(SealPlan, ObjectKey)>, BlindCacheError> {
        validate_binding(&req.binding, req.object_id)?;
        let ttl_secs = req.ttl_secs.min(MAX_RUN_TTL_SECS);
        if ttl_secs == 0 {
            return Ok(None);
        }
        let b = req.binding;
        let now = req.now_unix;
        if !fence_admits(req.deletion_fence, b.tenant_id, b.run_id) {
            return Err(BlindCacheError::RunClosed);
        }
        let key = run_key(b.tenant_id, b.run_id);
        if let Some(&deadline) = self.tombstones.get(&key) {
            if now < deadline {
                return Err(BlindCacheError::RunClosed);
            }
            self.tombstones.remove(&key);
        }
        if self
            .runs
            .get(&key)
            .is_some_and(|r| now >= r.expires_at_unix)
        {
            self.remove_run(&key);
        }

        let new_run = match self.runs.get(&key) {
            Some(run) => {
                run.authorize(client_key, &b, req.turn)?;
                None
            }
            None => Some(RunState::create(client_key, &b, now, ttl_secs, self.seq)?),
        };

        let chunk_count = chunk_count_for(total_len);
        let chunk_count_u32 = u32::try_from(chunk_count)
            .map_err(|_| BlindCacheError::InvalidInput("object too large".into()))?;
        let needed = total_len + chunk_count * TAG_BYTES;
        if needed > self.config.max_bytes {
            return Err(BlindCacheError::OverBudget {
                needed,
                max_bytes: self.config.max_bytes,
            });
        }
        let erase_secret = ObjectEraseSecret::generate(self.config.memory_protection)?;
        let mut salt = [0u8; 32];
        fill_random(&mut salt)?;

        let created_run = new_run.is_some();
        if let Some(run) = new_run {
            self.seq += 1;
            self.runs.insert(key.clone(), run);
        }
        let run = self.runs.get_mut(&key).ok_or(BlindCacheError::NotFound)?;
        let generation = run.next_generation;
        run.next_generation += 1;
        let header = ObjectHeader {
            format_version: FORMAT_VERSION,
            tenant_id: b.tenant_id.to_owned(),
            run_id: b.run_id.to_owned(),
            tool: b.tool.to_owned(),
            release: b.release.to_owned(),
            manifest_sha256: b.manifest_sha256,
            kind: req.kind,
            object_id: req.object_id.to_owned(),
            generation,
            // A later, shorter-lived turn never inherits the run's longer deadline.
            expires_at_unix: run.expires_at_unix.min(now.saturating_add(ttl_secs)),
            total_len: total_len as u64,
            chunk_count: chunk_count_u32,
        };
        let object_key = object_key(client_key, &salt, erase_secret.expose(), &header);
        let plan = SealPlan {
            run_key: key,
            run_seq: run.created_seq,
            created_run,
            object_id: req.object_id.to_owned(),
            turn: req.turn,
            header,
            salt,
            erase_secret,
            needed,
        };
        Ok(Some((plan, object_key)))
    }

    /// Stores the encrypted chunks unless the run was deleted (here or through the fence),
    /// replaced, or advanced past this seal's turn meanwhile; a discarded plan's erase secret
    /// is zeroized on drop.
    fn finish_seal(
        &mut self,
        plan: SealPlan,
        chunks: Vec<SealedChunk>,
        deletion_fence: Option<(&RunDeletionFence, RunGeneration)>,
    ) -> Result<SealOutcome, BlindCacheError> {
        // `begin_seal` cleared any expired tombstone, so one present now means `delete_run`.
        if self.tombstones.contains_key(&plan.run_key) {
            return Err(BlindCacheError::RunClosed);
        }
        let (tenant_id, run_id) = &plan.run_key;
        if !fence_admits(deletion_fence, tenant_id, run_id) {
            self.drop_empty_created_run(&plan);
            return Err(BlindCacheError::RunClosed);
        }
        let run = self
            .runs
            .get_mut(&plan.run_key)
            .filter(|r| r.created_seq == plan.run_seq)
            .ok_or(BlindCacheError::NotFound)?;
        if let (Some(requested), Some(latest)) = (plan.turn, run.latest_turn)
            && requested < latest
        {
            return Err(BlindCacheError::TurnRegression { requested, latest });
        }
        let freed = run.remove_object(&plan.object_id).unwrap_or(0);
        self.bytes_used -= freed;
        let needed = plan.needed;
        while self.bytes_used + needed > self.config.max_bytes {
            let Some(oldest) = self
                .runs
                .iter()
                .filter(|(id, _)| **id != plan.run_key)
                .min_by_key(|(_, r)| r.created_seq)
                .map(|(id, _)| id.clone())
            else {
                self.drop_empty_created_run(&plan);
                return Err(BlindCacheError::OverBudget {
                    needed: self.bytes_used + needed,
                    max_bytes: self.config.max_bytes,
                });
            };
            self.remove_run(&oldest);
        }

        let run = self
            .runs
            .get_mut(&plan.run_key)
            .ok_or(BlindCacheError::NotFound)?;
        let generation = plan.header.generation;
        let chunk_count = plan.header.chunk_count;
        let expires_at_unix = plan.header.expires_at_unix;
        run.objects.insert(
            plan.object_id,
            StoredObject {
                sealed: Arc::new(SealedObject {
                    header: plan.header,
                    salt: plan.salt,
                    chunks,
                }),
                erase_secret: plan.erase_secret,
            },
        );
        run.bytes += needed;
        if let Some(turn) = plan.turn {
            run.latest_turn = Some(run.latest_turn.map_or(turn, |t| t.max(turn)));
        }
        self.bytes_used += needed;
        Ok(SealOutcome::Sealed {
            generation,
            chunk_count,
            expires_at_unix,
        })
    }

    /// Undoes the run a refused seal created, unless another seal has stored into it since.
    fn drop_empty_created_run(&mut self, plan: &SealPlan) {
        if plan.created_run
            && self
                .runs
                .get(&plan.run_key)
                .is_some_and(|r| r.objects.is_empty())
        {
            self.remove_run(&plan.run_key);
        }
    }

    /// Authenticates the run and the client key, then decrypts the object into a buffer that
    /// zeroizes itself on drop. Any chunk failing authentication wipes the partial buffer.
    pub fn open_object(
        &mut self,
        client_key: &[u8; 32],
        req: OpenRequest<'_>,
    ) -> Result<Zeroizing<Vec<u8>>, BlindCacheError> {
        let (sealed, key) = self.begin_open(client_key, req)?;
        let plaintext = decrypt_chunks(&key, &sealed, PARALLEL_CRYPTO_THREADS)?;
        drop(key);
        self.finish_open(req);
        Ok(plaintext)
    }

    /// Authorizes the open and returns a shared handle to the ciphertext plus its object key.
    fn begin_open(
        &mut self,
        client_key: &[u8; 32],
        req: OpenRequest<'_>,
    ) -> Result<(Arc<SealedObject>, ObjectKey), BlindCacheError> {
        validate_binding(&req.binding, req.object_id)?;
        let b = req.binding;
        let key = run_key(b.tenant_id, b.run_id);
        if self
            .tombstones
            .get(&key)
            .is_some_and(|&deadline| req.now_unix < deadline)
        {
            return Err(BlindCacheError::RunClosed);
        }
        let run = self.runs.get(&key).ok_or(BlindCacheError::NotFound)?;
        if run.tenant_id != b.tenant_id {
            return Err(BlindCacheError::UnauthorizedTenant);
        }
        if req.now_unix >= run.expires_at_unix {
            self.remove_run(&key);
            return Err(BlindCacheError::RunExpired);
        }
        run.authorize(client_key, &b, req.turn)?;
        let stored = run
            .objects
            .get(req.object_id)
            .ok_or(BlindCacheError::NotFound)?;
        if stored.sealed.header.kind != req.kind {
            return Err(BlindCacheError::ManifestMismatch);
        }
        if req.now_unix < stored.sealed.header.expires_at_unix {
            let object_key = object_key(
                client_key,
                &stored.sealed.salt,
                stored.erase_secret.expose(),
                &stored.sealed.header,
            );
            return Ok((Arc::clone(&stored.sealed), object_key));
        }
        let freed = self
            .runs
            .get_mut(&key)
            .and_then(|run| run.remove_object(req.object_id))
            .unwrap_or(0);
        self.bytes_used -= freed;
        Err(BlindCacheError::ObjectExpired)
    }

    fn finish_open(&mut self, req: OpenRequest<'_>) {
        let key = run_key(req.binding.tenant_id, req.binding.run_id);
        if let (Some(turn), Some(run)) = (req.turn, self.runs.get_mut(&key)) {
            run.latest_turn = Some(run.latest_turn.map_or(turn, |t| t.max(turn)));
        }
    }

    /// Closes the run: zeroizes every erase secret (making retained ciphertext undecryptable),
    /// drops the ciphertexts, and leaves a content-free tombstone until the run's original
    /// deadline. Returns `false` if the tenant has no such run.
    pub fn delete_run(&mut self, tenant_id: &str, run_id: &str) -> bool {
        let key = run_key(tenant_id, run_id);
        let Some(deadline) = self.runs.get(&key).map(|r| r.expires_at_unix) else {
            return false;
        };
        self.remove_run(&key);
        self.tombstones.insert(key, deadline);
        true
    }

    /// Closes the run after its declared final turn, as [`Self::delete_run`] does, but only for
    /// a caller that proves it holds the run's client key: a request whose key failed to open
    /// the run is no evidence that it owns it.
    pub fn close_run(
        &mut self,
        client_key: &[u8; 32],
        tenant_id: &str,
        run_id: &str,
    ) -> Result<(), BlindCacheError> {
        let run = self
            .runs
            .get(&run_key(tenant_id, run_id))
            .ok_or(BlindCacheError::NotFound)?;
        run.confirm_owner(client_key, tenant_id, run_id)?;
        self.delete_run(tenant_id, run_id);
        Ok(())
    }

    /// Erases and frees every run past its deadline and every object past its own deadline,
    /// and drops expired tombstones. Returns the number of runs evicted.
    pub fn evict_expired(&mut self, now_unix: u64) -> usize {
        self.tombstones
            .retain(|_, &mut deadline| now_unix < deadline);
        let expired: Vec<RunKey> = self
            .runs
            .iter()
            .filter(|(_, r)| now_unix >= r.expires_at_unix)
            .map(|(id, _)| id.clone())
            .collect();
        for id in &expired {
            self.remove_run(id);
        }
        for run in self.runs.values_mut() {
            let stale: Vec<String> = run
                .objects
                .iter()
                .filter(|(_, o)| now_unix >= o.sealed.header.expires_at_unix)
                .map(|(id, _)| id.clone())
                .collect();
            for object_id in stale {
                self.bytes_used -= run.remove_object(&object_id).unwrap_or(0);
            }
        }
        expired.len()
    }

    fn remove_run(&mut self, key: &RunKey) {
        if let Some(mut run) = self.runs.remove(key) {
            run.erase_all();
            self.bytes_used -= run.bytes;
        }
    }
}

impl RunState {
    fn create(
        client_key: &[u8; 32],
        b: &RunBinding<'_>,
        now_unix: u64,
        ttl_secs: u64,
        created_seq: u64,
    ) -> Result<Self, BlindCacheError> {
        let mut confirm_salt = [0u8; 32];
        fill_random(&mut confirm_salt)?;
        let confirm_tag = *confirm_tag(client_key, &confirm_salt, b.tenant_id, b.run_id);
        Ok(Self {
            tenant_id: b.tenant_id.to_owned(),
            tool: b.tool.to_owned(),
            release: b.release.to_owned(),
            manifest_sha256: b.manifest_sha256,
            expires_at_unix: now_unix.saturating_add(ttl_secs),
            created_seq,
            confirm_salt,
            confirm_tag,
            latest_turn: None,
            next_generation: 0,
            objects: HashMap::new(),
            bytes: 0,
        })
    }

    /// Tenant, then constant-time key confirmation, then model binding, then turn order.
    fn authorize(
        &self,
        client_key: &[u8; 32],
        b: &RunBinding<'_>,
        turn: Option<u64>,
    ) -> Result<(), BlindCacheError> {
        self.confirm_owner(client_key, b.tenant_id, b.run_id)?;
        if self.manifest_sha256 != b.manifest_sha256
            || self.tool != b.tool
            || self.release != b.release
        {
            return Err(BlindCacheError::ManifestMismatch);
        }
        if let (Some(requested), Some(latest)) = (turn, self.latest_turn)
            && requested < latest
        {
            return Err(BlindCacheError::TurnRegression { requested, latest });
        }
        Ok(())
    }

    /// Tenant, then constant-time confirmation of the client key.
    fn confirm_owner(
        &self,
        client_key: &[u8; 32],
        tenant_id: &str,
        run_id: &str,
    ) -> Result<(), BlindCacheError> {
        if self.tenant_id != tenant_id {
            return Err(BlindCacheError::UnauthorizedTenant);
        }
        let candidate = confirm_tag(client_key, &self.confirm_salt, tenant_id, run_id);
        if !bool::from(candidate.ct_eq(&self.confirm_tag)) {
            return Err(BlindCacheError::WrongKey);
        }
        Ok(())
    }

    /// Erases and drops one object; returns the bytes freed.
    fn remove_object(&mut self, object_id: &str) -> Option<usize> {
        let mut old = self.objects.remove(object_id)?;
        old.erase_secret.erase();
        let freed = old.sealed.byte_len();
        self.bytes -= freed;
        Some(freed)
    }

    fn erase_all(&mut self) {
        for stored in self.objects.values_mut() {
            stored.erase_secret.erase();
        }
        self.objects.clear();
    }
}

impl ObjectEraseSecret {
    fn generate(mode: MemoryProtectionMode) -> Result<Self, BlindCacheError> {
        match mode {
            MemoryProtectionMode::Off => {
                let mut secret = Box::new(Zeroizing::new([0u8; 32]));
                fill_random(&mut secret[..])?;
                Ok(Self {
                    storage: SecretStorage::Heap(secret),
                })
            }
            MemoryProtectionMode::BestEffort | MemoryProtectionMode::Strict => {
                let strict = mode == MemoryProtectionMode::Strict;
                #[cfg(unix)]
                {
                    #[cfg(not(target_os = "linux"))]
                    if strict {
                        return Err(BlindCacheError::MemoryProtectionUnavailable(
                            "MADV_DONTDUMP and mlock protection is only implemented on Linux"
                                .into(),
                        ));
                    }
                    let (page_id, slot_idx, ptr) = secret_slab().lock().unwrap().alloc(strict)?;
                    let out = Self {
                        storage: SecretStorage::Slab {
                            page_id,
                            slot_idx,
                            ptr,
                        },
                    };
                    // SAFETY: `out` uniquely owns the 32-byte slot at `ptr`.
                    let bytes = unsafe { &mut *ptr };
                    fill_random(&mut bytes[..])?;
                    Ok(out)
                }
                #[cfg(not(unix))]
                {
                    let mut secret = Box::new(Zeroizing::new([0u8; 32]));
                    fill_random(&mut secret[..])?;
                    protect_secret_region(&secret[..], strict)?;
                    Ok(Self {
                        storage: SecretStorage::Heap(secret),
                    })
                }
            }
        }
    }

    fn expose(&self) -> &[u8; 32] {
        match &self.storage {
            SecretStorage::Heap(secret) => secret,
            #[cfg(unix)]
            SecretStorage::Slab { ptr, .. } => {
                // SAFETY: slot remains mapped and exclusively owned for the lifetime of `self`.
                unsafe { &**ptr }
            }
        }
    }

    fn erase(&mut self) {
        match &mut self.storage {
            SecretStorage::Heap(secret) => secret.zeroize(),
            #[cfg(unix)]
            SecretStorage::Slab { ptr, .. } => {
                // SAFETY: slot remains mapped and exclusively owned for the lifetime of `self`.
                unsafe { (&mut **ptr).zeroize() };
            }
        }
    }
}

#[cfg(unix)]
struct ProtectedSlabPage {
    base: *mut u8,
    len: usize,
    locked_in_ram: bool,
    excluded_from_dump: bool,
    free_slots: Vec<usize>,
    live_count: usize,
}

// SAFETY: `ProtectedSlabPage` pointers are only handed out to unique `ObjectEraseSecret` owners
// and unmapped only when `live_count == 0`.
#[cfg(unix)]
unsafe impl Send for ProtectedSlabPage {}

#[cfg(unix)]
struct ProtectedSecretSlab {
    next_page_id: usize,
    pages: HashMap<usize, ProtectedSlabPage>,
}

#[cfg(unix)]
impl ProtectedSecretSlab {
    fn new() -> Self {
        Self {
            next_page_id: 1,
            pages: HashMap::new(),
        }
    }

    fn alloc(&mut self, strict: bool) -> Result<(usize, usize, *mut [u8; 32]), BlindCacheError> {
        for (&page_id, page) in &mut self.pages {
            if strict && !(page.locked_in_ram && page.excluded_from_dump) {
                continue;
            }
            if let Some(slot_idx) = page.free_slots.pop() {
                page.live_count += 1;
                // SAFETY: `slot_idx * 32 + 32 <= page.len` and `base` is page-aligned (>= 32).
                let ptr = unsafe { page.base.add(slot_idx * 32) as *mut [u8; 32] };
                return Ok((page_id, slot_idx, ptr));
            }
        }
        // Allocate a dedicated anonymous page isolated from the general allocator heap.
        // SAFETY: sysconf has no memory-safety preconditions.
        let page_size = match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
            p if p > 0 => p as usize,
            _ => 4096,
        };
        // SAFETY: anonymous private mmap with valid length and protection flags.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                page_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED || raw.is_null() {
            return Err(BlindCacheError::MemoryProtectionUnavailable(format!(
                "mmap(MAP_PRIVATE|MAP_ANONYMOUS) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let base = raw as *mut u8;
        #[cfg(target_os = "linux")]
        let (excluded, locked) = {
            // SAFETY: `[base, base + page_size)` is a freshly mapped anonymous page.
            let excluded =
                unsafe { libc::madvise(base as *mut libc::c_void, page_size, libc::MADV_DONTDUMP) }
                    == 0;
            let locked = unsafe { libc::mlock(base as *const libc::c_void, page_size) } == 0;
            (excluded, locked)
        };
        #[cfg(not(target_os = "linux"))]
        let (excluded, locked) = (false, false);

        if strict && !(excluded && locked) {
            // SAFETY: release the freshly mapped page before returning an error.
            unsafe {
                if locked {
                    let _ = libc::munlock(base as *const libc::c_void, page_size);
                }
                let _ = libc::munmap(base as *mut libc::c_void, page_size);
            }
            return Err(BlindCacheError::MemoryProtectionUnavailable(format!(
                "madvise(MADV_DONTDUMP) ok={excluded}, mlock ok={locked}: {}",
                std::io::Error::last_os_error()
            )));
        }
        let slots_per_page = (page_size / 32).max(1);
        let mut free_slots: Vec<usize> = (1..slots_per_page).rev().collect();
        free_slots.shrink_to_fit();
        let page_id = self.next_page_id;
        self.next_page_id += 1;
        self.pages.insert(
            page_id,
            ProtectedSlabPage {
                base,
                len: page_size,
                locked_in_ram: locked,
                excluded_from_dump: excluded,
                free_slots,
                live_count: 1,
            },
        );
        Ok((page_id, 0, base as *mut [u8; 32]))
    }

    fn free(&mut self, page_id: usize, slot_idx: usize) {
        let should_unmap = if let Some(page) = self.pages.get_mut(&page_id) {
            page.live_count = page.live_count.saturating_sub(1);
            if page.live_count == 0 {
                true
            } else {
                page.free_slots.push(slot_idx);
                false
            }
        } else {
            false
        };
        if should_unmap && let Some(page) = self.pages.remove(&page_id) {
            // SAFETY: `live_count == 0`, so no `ObjectEraseSecret` references this page anymore.
            unsafe {
                if page.locked_in_ram {
                    let _ = libc::munlock(page.base as *const libc::c_void, page.len);
                }
                let _ = libc::munmap(page.base as *mut libc::c_void, page.len);
            }
        }
    }

    #[cfg(test)]
    fn page_count(&self) -> usize {
        self.pages.len()
    }
}

#[cfg(unix)]
fn secret_slab() -> &'static Mutex<ProtectedSecretSlab> {
    static SLAB: OnceLock<Mutex<ProtectedSecretSlab>> = OnceLock::new();
    SLAB.get_or_init(|| Mutex::new(ProtectedSecretSlab::new()))
}

/// Number of dedicated protected slab pages currently mapped for [`ObjectEraseSecret`] slots.
#[cfg(all(test, unix))]
pub(crate) fn protected_secret_slab_page_count() -> usize {
    secret_slab().lock().unwrap().page_count()
}

impl SealedObject {
    fn byte_len(&self) -> usize {
        self.chunks
            .iter()
            .map(|c| c.ciphertext.len() + TAG_BYTES)
            .sum()
    }
}

impl ObjectHeader {
    /// Length-prefixed big-endian encoding of every field plus the chunk's position.
    fn aad(&self, chunk_idx: u32, chunk_len: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&self.format_version.to_be_bytes());
        for field in [&self.tenant_id, &self.run_id, &self.tool, &self.release] {
            push_field(&mut out, field.as_bytes());
        }
        out.extend_from_slice(&self.manifest_sha256);
        push_field(&mut out, self.kind.label());
        push_field(&mut out, self.object_id.as_bytes());
        out.extend_from_slice(&self.generation.to_be_bytes());
        out.extend_from_slice(&self.expires_at_unix.to_be_bytes());
        out.extend_from_slice(&self.total_len.to_be_bytes());
        out.extend_from_slice(&chunk_idx.to_be_bytes());
        out.extend_from_slice(&self.chunk_count.to_be_bytes());
        out.extend_from_slice(&chunk_len.to_be_bytes());
        out
    }
}

/// `true` without a fence; otherwise whether no deletion of the run followed the admission.
fn fence_admits(
    deletion_fence: Option<(&RunDeletionFence, RunGeneration)>,
    tenant_id: &str,
    run_id: &str,
) -> bool {
    deletion_fence.is_none_or(|(fence, generation)| fence.admits(tenant_id, run_id, generation))
}

fn validate_binding(b: &RunBinding<'_>, object_id: &str) -> Result<(), BlindCacheError> {
    let fields = [
        ("tenant_id", b.tenant_id),
        ("run_id", b.run_id),
        ("tool", b.tool),
        ("release", b.release),
        ("object_id", object_id),
    ];
    for (name, value) in fields {
        if value.is_empty() || value.len() > MAX_FIELD_BYTES {
            return Err(BlindCacheError::InvalidInput(format!(
                "{name} must be 1..={MAX_FIELD_BYTES} bytes"
            )));
        }
    }
    Ok(())
}

fn push_field(out: &mut Vec<u8>, field: &[u8]) {
    // Fields are capped at MAX_FIELD_BYTES, so the length always fits in a u32.
    out.extend_from_slice(&(field.len() as u32).to_be_bytes());
    out.extend_from_slice(field);
}

fn encode_info(fields: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for field in fields {
        push_field(&mut out, field);
    }
    out
}

fn hkdf32(ikm: &[u8], salt: &[u8], info: &[u8]) -> Zeroizing<[u8; 32]> {
    let mut okm = Zeroizing::new([0u8; 32]);
    Hkdf::<Sha256>::new(Some(salt), ikm)
        .expand(info, &mut okm[..])
        .expect("32 bytes is within HKDF-SHA256's 8160-byte output limit");
    okm
}

fn confirm_tag(
    client_key: &[u8; 32],
    confirm_salt: &[u8; 32],
    tenant_id: &str,
    run_id: &str,
) -> Zeroizing<[u8; 32]> {
    let info = encode_info(&[CONFIRM_LABEL, tenant_id.as_bytes(), run_id.as_bytes()]);
    hkdf32(client_key, confirm_salt, &info)
}

fn object_key(
    client_key: &[u8; 32],
    salt: &[u8; 32],
    erase_secret: &[u8; 32],
    h: &ObjectHeader,
) -> Zeroizing<[u8; 32]> {
    let subkey_info = encode_info(&[
        CLIENT_SUBKEY_LABEL,
        h.tenant_id.as_bytes(),
        h.run_id.as_bytes(),
        h.kind.label(),
    ]);
    let client_subkey = hkdf32(client_key, salt, &subkey_info);
    let object_info = encode_info(&[
        OBJECT_KEY_LABEL,
        h.object_id.as_bytes(),
        &h.generation.to_be_bytes(),
    ]);
    hkdf32(&client_subkey[..], erase_secret, &object_info)
}

fn chunk_count_for(total_len: usize) -> usize {
    total_len.div_ceil(CHUNK_BYTES).max(1)
}

fn chunk_range(idx: usize, total_len: usize) -> Range<usize> {
    let start = idx * CHUNK_BYTES;
    start..(start + CHUNK_BYTES).min(total_len)
}

/// `[0u8; 8] || chunk_idx (big-endian u32)`. Reuse across objects is safe because every
/// object generation gets a fresh random salt and erase secret, hence a unique key.
fn chunk_nonce(chunk_idx: u32) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[8..].copy_from_slice(&chunk_idx.to_be_bytes());
    nonce
}

/// Threads to split `chunk_count` chunks across: inline below [`PARALLEL_CRYPTO_MIN_CHUNKS`].
fn crypto_workers(chunk_count: usize, max_threads: usize) -> usize {
    if chunk_count < PARALLEL_CRYPTO_MIN_CHUNKS {
        1
    } else {
        max_threads.clamp(1, chunk_count)
    }
}

/// Starts one chunk encryption or decryption worker on the service's CPUs, so an object opened
/// on the pinned GPU worker still spreads across cores instead of sharing the worker's one.
fn spawn_crypto_worker<'scope, T: Send + 'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    work: impl FnOnce() -> T + Send + 'scope,
) -> std::thread::ScopedJoinHandle<'scope, T> {
    scope.spawn(|| {
        crate::thread_affinity::restore_service_cpus();
        work()
    })
}

/// Encrypts every chunk of `plaintext`. Each chunk has its own nonce and AAD, so splitting the
/// chunks across threads produces exactly the ciphertext and tags a single thread would. All
/// threads share one borrowed cipher, so no copy of the key schedule is made per thread.
fn encrypt_chunks(
    key: &[u8; 32],
    header: &ObjectHeader,
    plaintext: &[u8],
    max_threads: usize,
) -> Result<Vec<SealedChunk>, BlindCacheError> {
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let chunk_count = header.chunk_count as usize;
    let seal_one = |idx: usize| -> Result<SealedChunk, BlindCacheError> {
        let range = chunk_range(idx, plaintext.len());
        let chunk_len = range.len() as u32;
        let mut ciphertext = plaintext[range].to_vec();
        let tag = cipher
            .encrypt_in_place_detached(
                Nonce::from_slice(&chunk_nonce(idx as u32)),
                &header.aad(idx as u32, chunk_len),
                &mut ciphertext,
            )
            .map_err(|_| BlindCacheError::InvalidInput("AES-GCM chunk too large".into()))?;
        Ok(SealedChunk {
            ciphertext,
            tag: tag.into(),
        })
    };
    let workers = crypto_workers(chunk_count, max_threads);
    if workers == 1 {
        return (0..chunk_count).map(seal_one).collect();
    }
    let per_worker = chunk_count.div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..chunk_count)
            .step_by(per_worker)
            .map(|first| {
                let seal_one = &seal_one;
                spawn_crypto_worker(scope, move || {
                    (first..(first + per_worker).min(chunk_count))
                        .map(seal_one)
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect();
        let mut chunks = Vec::with_capacity(chunk_count);
        for handle in handles {
            chunks.extend(handle.join().expect("chunk encryption worker panicked")?);
        }
        Ok(chunks)
    })
}

/// Checks the object's shape before anything is allocated, so a forged `total_len` cannot
/// force a huge buffer. Returns the plaintext length.
fn check_structure(sealed: &SealedObject) -> Result<usize, BlindCacheError> {
    let h = &sealed.header;
    let total_len = usize::try_from(h.total_len).map_err(|_| BlindCacheError::IntegrityFailure)?;
    let chunk_count = chunk_count_for(total_len);
    if h.format_version != FORMAT_VERSION
        || sealed.chunks.len() != chunk_count
        || h.chunk_count as usize != chunk_count
        || sealed
            .chunks
            .iter()
            .map(|c| c.ciphertext.len())
            .sum::<usize>()
            != total_len
    {
        return Err(BlindCacheError::IntegrityFailure);
    }
    Ok(total_len)
}

/// Decrypts and authenticates every chunk, in parallel for large objects. Any chunk failing
/// authentication wipes the whole output buffer.
fn decrypt_chunks(
    key: &[u8; 32],
    sealed: &SealedObject,
    max_threads: usize,
) -> Result<Zeroizing<Vec<u8>>, BlindCacheError> {
    let total_len = check_structure(sealed)?;
    let h = &sealed.header;
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let open_one = |idx: usize, dst: &mut [u8]| -> bool {
        let chunk = &sealed.chunks[idx];
        chunk.ciphertext.len() == dst.len() && {
            let chunk_len = dst.len() as u32;
            dst.copy_from_slice(&chunk.ciphertext);
            cipher
                .decrypt_in_place_detached(
                    Nonce::from_slice(&chunk_nonce(idx as u32)),
                    &h.aad(idx as u32, chunk_len),
                    dst,
                    Tag::from_slice(&chunk.tag),
                )
                .is_ok()
        }
    };
    let mut out = Zeroizing::new(vec![0u8; total_len]);
    let mut dsts: Vec<&mut [u8]> = out.chunks_mut(CHUNK_BYTES).collect();
    if dsts.is_empty() {
        // An empty object is still one authenticated (empty) chunk.
        dsts.push(&mut []);
    }
    let workers = crypto_workers(dsts.len(), max_threads);
    let authentic = if workers == 1 {
        dsts.iter_mut()
            .enumerate()
            .all(|(idx, dst)| open_one(idx, dst))
    } else {
        let per_worker = dsts.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = dsts
                .chunks_mut(per_worker)
                .enumerate()
                .map(|(group, group_dsts)| {
                    let open_one = &open_one;
                    spawn_crypto_worker(scope, move || {
                        group_dsts
                            .iter_mut()
                            .enumerate()
                            .all(|(j, dst)| open_one(group * per_worker + j, dst))
                    })
                })
                .collect();
            // Workers not joined after a failure are still joined when the scope ends.
            handles
                .into_iter()
                .all(|handle| handle.join().expect("chunk decryption worker panicked"))
        })
    };
    if !authentic {
        out.zeroize();
        return Err(BlindCacheError::IntegrityFailure);
    }
    Ok(out)
}

#[cfg(test)]
fn open_sealed(
    sealed: &SealedObject,
    client_key: &[u8; 32],
    erase_secret: &[u8; 32],
) -> Result<Zeroizing<Vec<u8>>, BlindCacheError> {
    check_structure(sealed)?;
    let key = object_key(client_key, &sealed.salt, erase_secret, &sealed.header);
    decrypt_chunks(&key, sealed, PARALLEL_CRYPTO_THREADS)
}

fn fill_random(buf: &mut [u8]) -> Result<(), BlindCacheError> {
    getrandom::getrandom(buf).map_err(|_| BlindCacheError::RandomnessUnavailable)
}

#[cfg(test)]
type SealPhase2Hook = Arc<dyn Fn(&str) + Send + Sync>;

/// [`EphemeralRunCache`] shareable across threads by `&self`, holding its lock only for
/// bookkeeping. Each seal and open runs in three phases: authorize and reserve under the lock,
/// encrypt or decrypt every 256 KiB chunk with the lock released (in parallel for objects of
/// 2 MiB or more), then publish or record the result under the lock. A large seal therefore no
/// longer stalls opens of other runs for the length of its encryption, and a `delete_run` that
/// lands mid-encryption wins: the finished ciphertext is discarded and its erase secret wiped.
pub struct ConcurrentEphemeralRunCache {
    inner: Mutex<EphemeralRunCache>,
    #[cfg(test)]
    seal_phase2_hook: Mutex<Option<SealPhase2Hook>>,
}

impl fmt::Debug for ConcurrentEphemeralRunCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConcurrentEphemeralRunCache")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl ConcurrentEphemeralRunCache {
    pub fn new(config: EphemeralRunCacheConfig) -> Self {
        Self {
            inner: Mutex::new(EphemeralRunCache::new(config)),
            #[cfg(test)]
            seal_phase2_hook: Mutex::new(None),
        }
    }

    fn lock(&self) -> MutexGuard<'_, EphemeralRunCache> {
        self.inner
            .lock()
            .expect("ephemeral run cache mutex poisoned")
    }

    pub fn bytes_used(&self) -> usize {
        self.lock().bytes_used()
    }

    pub fn run_count(&self) -> usize {
        self.lock().run_count()
    }

    pub fn tombstone_count(&self) -> usize {
        self.lock().tombstone_count()
    }

    /// Same contract as [`EphemeralRunCache::seal_object`], with encryption done unlocked.
    pub fn seal_object(
        &self,
        client_key: &[u8; 32],
        req: SealRequest<'_>,
        plaintext: &[u8],
    ) -> Result<SealOutcome, BlindCacheError> {
        let Some((plan, key)) = self.lock().begin_seal(client_key, req, plaintext.len())? else {
            return Ok(SealOutcome::SkippedZeroTtl);
        };
        #[cfg(test)]
        self.run_seal_phase2_hook(&plan.run_key.1);
        let chunks = encrypt_chunks(&key, &plan.header, plaintext, PARALLEL_CRYPTO_THREADS)?;
        drop(key);
        self.lock().finish_seal(plan, chunks, req.deletion_fence)
    }

    /// Same contract as [`EphemeralRunCache::open_object`], with decryption done unlocked.
    pub fn open_object(
        &self,
        client_key: &[u8; 32],
        req: OpenRequest<'_>,
    ) -> Result<Zeroizing<Vec<u8>>, BlindCacheError> {
        let (sealed, key) = self.lock().begin_open(client_key, req)?;
        let plaintext = decrypt_chunks(&key, &sealed, PARALLEL_CRYPTO_THREADS)?;
        drop(key);
        self.lock().finish_open(req);
        Ok(plaintext)
    }

    /// See [`EphemeralRunCache::delete_run`]. A seal of this run still encrypting is discarded.
    pub fn delete_run(&self, tenant_id: &str, run_id: &str) -> bool {
        self.lock().delete_run(tenant_id, run_id)
    }

    /// See [`EphemeralRunCache::close_run`].
    pub fn close_run(
        &self,
        client_key: &[u8; 32],
        tenant_id: &str,
        run_id: &str,
    ) -> Result<(), BlindCacheError> {
        self.lock().close_run(client_key, tenant_id, run_id)
    }

    /// See [`EphemeralRunCache::evict_expired`].
    pub fn evict_expired(&self, now_unix: u64) -> usize {
        self.lock().evict_expired(now_unix)
    }

    /// Installs a callback run at the start of every seal's unlocked encryption phase.
    #[cfg(test)]
    fn set_seal_phase2_hook(&self, hook: Box<dyn Fn(&str) + Send + Sync>) {
        *self.seal_phase2_hook.lock().unwrap() = Some(Arc::from(hook));
    }

    #[cfg(test)]
    fn run_seal_phase2_hook(&self, run_id: &str) {
        let hook = self.seal_phase2_hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook(run_id);
        }
    }
}

/// Best-effort: excludes the pages holding `region` from core dumps (`MADV_DONTDUMP`) and
/// pins them in RAM (`mlock`) so a secret is never written to swap. Unprivileged containers
/// often refuse `mlock`; that is reported in the status, or as an error when `strict`.
///
/// The pages are never unlocked, because a heap page can hold several secrets and `mlock` does
/// not nest; the lock is released when the process exits.
#[cfg(target_os = "linux")]
pub fn protect_secret_region(
    region: &[u8],
    strict: bool,
) -> Result<MemoryProtectionStatus, BlindCacheError> {
    if region.is_empty() {
        return Ok(MemoryProtectionStatus {
            excluded_from_core_dumps: true,
            locked_in_ram: true,
        });
    }
    // SAFETY: sysconf has no memory-safety preconditions.
    let page = match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
        p if p > 0 => p as usize,
        _ => 4096,
    };
    let addr = region.as_ptr() as usize;
    let start = addr & !(page - 1);
    let len = (addr + region.len()).div_ceil(page) * page - start;
    // SAFETY: [start, start + len) covers only whole pages that contain `region`, which is a
    // live borrowed allocation, so the range is mapped. madvise(MADV_DONTDUMP) and mlock change
    // dump and paging attributes only and never touch page contents.
    let excluded_from_core_dumps =
        unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_DONTDUMP) } == 0;
    // SAFETY: as above.
    let locked_in_ram = unsafe { libc::mlock(start as *const libc::c_void, len) } == 0;
    let status = MemoryProtectionStatus {
        excluded_from_core_dumps,
        locked_in_ram,
    };
    if strict && !(excluded_from_core_dumps && locked_in_ram) {
        return Err(BlindCacheError::MemoryProtectionUnavailable(format!(
            "madvise(MADV_DONTDUMP) ok={excluded_from_core_dumps}, mlock ok={locked_in_ram}: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(status)
}

/// `MADV_DONTDUMP` is Linux-only; elsewhere nothing is protected, and `strict` refuses.
#[cfg(not(target_os = "linux"))]
pub fn protect_secret_region(
    _region: &[u8],
    strict: bool,
) -> Result<MemoryProtectionStatus, BlindCacheError> {
    if strict {
        return Err(BlindCacheError::MemoryProtectionUnavailable(
            "MADV_DONTDUMP and mlock protection is only implemented on Linux".into(),
        ));
    }
    Ok(MemoryProtectionStatus {
        excluded_from_core_dumps: false,
        locked_in_ram: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY_A: [u8; 32] = [0x11; 32];
    const KEY_B: [u8; 32] = [0x22; 32];
    const MANIFEST: [u8; 32] = [0xAB; 32];
    const T0: u64 = 1_800_000_000;

    /// On 64-bit Arm, the AES-256 cipher and the POLYVAL authenticator inside AES-GCM must be the
    /// run-time-detected ARMv8 instruction backends, not the software fallbacks that run about
    /// nine times slower on every checkpoint seal and open.
    /// A checkpoint opened on the pinned GPU worker must decrypt across the service's CPUs, not
    /// on the one core its workers would otherwise inherit.
    #[cfg(target_os = "linux")]
    #[test]
    fn crypto_workers_started_by_a_pinned_thread_use_the_service_cpus() {
        use crate::thread_affinity::{CpuSet, pin_current_thread_to_cpu};
        std::thread::spawn(|| {
            let service = CpuSet::of_current_thread().expect("Linux reports thread affinity");
            assert!(service.cpus().nth(1).is_some(), "needs a service allowed at least two CPUs");
            let cpu = service.cpus().next().unwrap();
            assert!(pin_current_thread_to_cpu(cpu));
            assert_eq!(CpuSet::of_current_thread(), CpuSet::single(cpu));
            let seen = std::thread::scope(|scope| {
                spawn_crypto_worker(scope, CpuSet::of_current_thread).join().unwrap()
            });
            // Service CPUs explicitly exclude the pinned GPU worker core so crypto workers
            // fan out across all remaining cores without preempting the GPU worker.
            assert_eq!(seen, Some(service.without(cpu)));
        })
        .join()
        .unwrap();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn area4_arm_release_uses_the_accelerated_cipher_build() {
        let cipher = std::any::type_name::<aes_gcm::aes::Aes256>();
        let auth = std::any::type_name::<polyval::Polyval>();
        assert!(cipher.contains("::autodetect::"), "selected {cipher}");
        assert!(auth.contains("::autodetect::"), "selected {auth}");
    }

    fn cache_with(max_bytes: usize, memory_protection: MemoryProtectionMode) -> EphemeralRunCache {
        EphemeralRunCache::new(EphemeralRunCacheConfig {
            max_bytes,
            memory_protection,
        })
    }

    fn cache() -> EphemeralRunCache {
        cache_with(64 << 20, MemoryProtectionMode::Off)
    }

    fn binding<'a>(tenant_id: &'a str, run_id: &'a str) -> RunBinding<'a> {
        RunBinding {
            tenant_id,
            run_id,
            tool: "code-review",
            release: "2026.12.1",
            manifest_sha256: MANIFEST,
        }
    }

    fn seal_req<'a>(b: RunBinding<'a>, object_id: &'a str, now_unix: u64) -> SealRequest<'a> {
        SealRequest {
            binding: b,
            kind: ObjectKind::KvSsmCheckpoint,
            object_id,
            ttl_secs: MAX_RUN_TTL_SECS,
            turn: None,
            now_unix,
            deletion_fence: None,
        }
    }

    fn open_req<'a>(b: RunBinding<'a>, object_id: &'a str, now_unix: u64) -> OpenRequest<'a> {
        OpenRequest {
            binding: b,
            kind: ObjectKind::KvSsmCheckpoint,
            object_id,
            turn: None,
            now_unix,
        }
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 9)) as u8)
            .collect()
    }

    fn seal(
        c: &mut EphemeralRunCache,
        key: &[u8; 32],
        (tenant, run): (&str, &str),
        object_id: &str,
        data: &[u8],
        now: u64,
    ) -> Result<SealOutcome, BlindCacheError> {
        c.seal_object(key, seal_req(binding(tenant, run), object_id, now), data)
    }

    fn open(
        c: &mut EphemeralRunCache,
        key: &[u8; 32],
        (tenant, run): (&str, &str),
        object_id: &str,
        now: u64,
    ) -> Result<Zeroizing<Vec<u8>>, BlindCacheError> {
        c.open_object(key, open_req(binding(tenant, run), object_id, now))
    }

    fn stored<'a>(
        c: &'a mut EphemeralRunCache,
        (tenant, run): (&str, &str),
        object_id: &str,
    ) -> &'a mut SealedObject {
        let sealed = &mut c
            .runs
            .get_mut(&run_key(tenant, run))
            .unwrap()
            .objects
            .get_mut(object_id)
            .unwrap()
            .sealed;
        Arc::make_mut(sealed)
    }

    // ---------------- 1. Round trips ----------------

    #[test]
    fn small_empty_and_multi_chunk_objects_round_trip_exactly() {
        let mut c = cache();
        let big = pattern(700 * 1024);
        for (id, data) in [("one", vec![7u8]), ("empty", Vec::new()), ("big", big)] {
            seal(&mut c, &KEY_A, ("acme", "run-1"), id, &data, T0).unwrap();
            let out = open(&mut c, &KEY_A, ("acme", "run-1"), id, T0 + 1).unwrap();
            assert_eq!(&out[..], &data[..], "object {id}");
        }
        let sealed = stored(&mut c, ("acme", "run-1"), "big");
        assert_eq!(sealed.chunks.len(), 3);
        assert_eq!(sealed.header.chunk_count, 3);
        assert_eq!(sealed.chunks[0].ciphertext.len(), CHUNK_BYTES);
        assert_eq!(
            sealed.chunks[2].ciphertext.len(),
            700 * 1024 - 2 * CHUNK_BYTES
        );
        // Ciphertext is not the plaintext.
        assert_ne!(&sealed.chunks[0].ciphertext[..], &pattern(CHUNK_BYTES)[..]);
        // An empty object still carries one authenticated chunk.
        assert_eq!(stored(&mut c, ("acme", "run-1"), "empty").chunks.len(), 1);
    }

    #[test]
    fn resealing_an_object_bumps_generation_and_uses_fresh_salt() {
        let mut c = cache();
        let first = seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"turn-1", T0).unwrap();
        let salt1 = stored(&mut c, ("acme", "r"), "ckpt").salt;
        let second = seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"turn-2", T0 + 1).unwrap();
        let salt2 = stored(&mut c, ("acme", "r"), "ckpt").salt;
        let generation = |o: SealOutcome| match o {
            SealOutcome::Sealed { generation, .. } => generation,
            SealOutcome::SkippedZeroTtl => panic!("not sealed"),
        };
        assert!(generation(second) > generation(first));
        assert_ne!(salt1, salt2);
        assert_eq!(
            &open(&mut c, &KEY_A, ("acme", "r"), "ckpt", T0 + 2).unwrap()[..],
            b"turn-2"
        );
        assert_eq!(c.bytes_used(), 6 + TAG_BYTES);
    }

    // ---------------- 2. Wrong key ----------------

    #[test]
    fn wrong_client_key_cannot_open_or_write_into_a_run() {
        let mut c = cache();
        seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"secret", T0).unwrap();
        assert_eq!(
            open(&mut c, &KEY_B, ("acme", "r"), "ckpt", T0 + 1).unwrap_err(),
            BlindCacheError::WrongKey
        );
        assert_eq!(
            seal(&mut c, &KEY_B, ("acme", "r"), "other", b"x", T0 + 1).unwrap_err(),
            BlindCacheError::WrongKey
        );
        // The confirmation tag is not the key itself.
        assert_ne!(c.runs[&run_key("acme", "r")].confirm_tag, KEY_A);
    }

    // ---------------- 3. Cross-tenant ----------------

    #[test]
    fn other_tenant_with_same_run_id_and_key_is_refused() {
        let mut c = cache();
        // (a) Independent tenants use the same local run name side by side, even with one key.
        seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"acme data", T0).unwrap();
        seal(
            &mut c,
            &KEY_A,
            ("globex", "r"),
            "ckpt",
            b"globex data",
            T0 + 1,
        )
        .unwrap();
        seal(
            &mut c,
            &KEY_B,
            ("initech", "r"),
            "ckpt",
            b"initech data",
            T0 + 1,
        )
        .unwrap();
        assert_eq!(c.run_count(), 3);
        for (tenant, key, data) in [
            ("acme", &KEY_A, &b"acme data"[..]),
            ("globex", &KEY_A, &b"globex data"[..]),
            ("initech", &KEY_B, &b"initech data"[..]),
        ] {
            assert_eq!(
                &open(&mut c, key, (tenant, "r"), "ckpt", T0 + 2).unwrap()[..],
                data
            );
        }

        // (b) Tenant B never reaches tenant A's object, even with the same run id and key.
        seal(
            &mut c,
            &KEY_A,
            ("acme", "r"),
            "acme-only",
            b"secret",
            T0 + 2,
        )
        .unwrap();
        assert_eq!(
            open(&mut c, &KEY_A, ("globex", "r"), "acme-only", T0 + 3).unwrap_err(),
            BlindCacheError::NotFound
        );
        let mut forged = stored(&mut c, ("acme", "r"), "acme-only").clone();
        forged.header.tenant_id = "globex".into();
        let secret = *c.runs[&run_key("acme", "r")].objects["acme-only"]
            .erase_secret
            .expose();
        assert_eq!(
            open_sealed(&forged, &KEY_A, &secret).unwrap_err(),
            BlindCacheError::IntegrityFailure
        );
        // Each binding's key is verified independently of the other tenant's run.
        assert_eq!(
            open(&mut c, &KEY_B, ("globex", "r"), "ckpt", T0 + 3).unwrap_err(),
            BlindCacheError::WrongKey
        );
        assert_eq!(
            open(&mut c, &KEY_A, ("initech", "r"), "ckpt", T0 + 3).unwrap_err(),
            BlindCacheError::WrongKey
        );

        // Deleting one tenant's run leaves the others untouched.
        assert!(c.delete_run("globex", "r"));
        assert_eq!(
            open(&mut c, &KEY_A, ("globex", "r"), "ckpt", T0 + 4).unwrap_err(),
            BlindCacheError::RunClosed
        );
        assert_eq!(
            &open(&mut c, &KEY_A, ("acme", "r"), "ckpt", T0 + 4).unwrap()[..],
            b"acme data"
        );
        assert_eq!(
            &open(&mut c, &KEY_B, ("initech", "r"), "ckpt", T0 + 4).unwrap()[..],
            b"initech data"
        );
    }

    #[test]
    fn closing_a_final_turn_requires_the_runs_client_key() {
        let mut c = cache();
        seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"state", T0).unwrap();
        assert_eq!(
            c.close_run(&KEY_B, "acme", "r").unwrap_err(),
            BlindCacheError::WrongKey
        );
        assert_eq!(
            c.close_run(&KEY_A, "globex", "r").unwrap_err(),
            BlindCacheError::NotFound
        );
        assert_eq!(
            &open(&mut c, &KEY_A, ("acme", "r"), "ckpt", T0 + 1).unwrap()[..],
            b"state"
        );
        c.close_run(&KEY_A, "acme", "r").unwrap();
        assert_eq!(c.run_count(), 0);
        assert_eq!(
            seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"late", T0 + 2).unwrap_err(),
            BlindCacheError::RunClosed
        );
    }

    #[test]
    fn a_first_seal_admitted_before_its_run_was_deleted_is_refused() {
        use crate::run_fence::{RunAdmission, RunDeletionFence};
        let fence = RunDeletionFence::default();
        let now = std::time::Instant::now();
        let RunAdmission::Live(admitted) = fence.admit("acme", "r", now) else {
            panic!("fresh run is live");
        };
        let mut c = cache();
        // The run holds nothing yet; deleting it still advances its generation.
        fence.delete("acme", "r", now);
        assert!(!c.delete_run("acme", "r"));
        let req = SealRequest {
            deletion_fence: Some((&fence, admitted)),
            ..seal_req(binding("acme", "r"), "ckpt", T0)
        };
        assert_eq!(
            c.seal_object(&KEY_A, req, b"resurrected").unwrap_err(),
            BlindCacheError::RunClosed
        );
        assert_eq!(c.run_count(), 0);
        // Another tenant's run of the same name is not fenced.
        let other = SealRequest {
            deletion_fence: Some((&fence, admitted)),
            ..seal_req(binding("globex", "r"), "ckpt", T0)
        };
        assert!(c.seal_object(&KEY_A, other, b"ok").is_ok());
    }

    #[test]
    fn an_object_expires_on_its_own_deadline_inside_a_live_run() {
        let mut c = cache();
        seal(&mut c, &KEY_A, ("acme", "r"), "long", b"l", T0).unwrap();
        let short = |id, ttl_secs, now_unix| SealRequest {
            ttl_secs,
            ..seal_req(binding("acme", "r"), id, now_unix)
        };
        c.seal_object(&KEY_A, short("short", 5, T0 + 1), b"s")
            .unwrap();
        assert!(open(&mut c, &KEY_A, ("acme", "r"), "short", T0 + 5).is_ok());
        // The sweep erases the expired object while its run lives on.
        assert_eq!(c.evict_expired(T0 + 6), 0);
        assert_eq!(c.bytes_used(), 1 + TAG_BYTES);
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "r"), "short", T0 + 6).unwrap_err(),
            BlindCacheError::NotFound
        );
        // An open past the object's deadline refuses it even before a sweep.
        c.seal_object(&KEY_A, short("short", 2, T0 + 6), b"t")
            .unwrap();
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "r"), "short", T0 + 8).unwrap_err(),
            BlindCacheError::ObjectExpired
        );
        assert_eq!(c.bytes_used(), 1 + TAG_BYTES);
        assert!(open(&mut c, &KEY_A, ("acme", "r"), "long", T0 + 8).is_ok());
    }

    #[test]
    fn subkeys_are_bound_to_tenant_run_and_kind() {
        // Splicing acme's ciphertext under globex's header must not authenticate.
        let mut c = cache();
        seal(&mut c, &KEY_A, ("acme", "r1"), "ckpt", b"acme data", T0).unwrap();
        seal(&mut c, &KEY_A, ("globex", "r2"), "ckpt", b"globex dat", T0).unwrap();
        let acme_chunks = stored(&mut c, ("acme", "r1"), "ckpt").chunks.clone();
        stored(&mut c, ("globex", "r2"), "ckpt").chunks = acme_chunks;
        assert_eq!(
            open(&mut c, &KEY_A, ("globex", "r2"), "ckpt", T0 + 1).unwrap_err(),
            BlindCacheError::IntegrityFailure
        );
    }

    // ---------------- 4. Tampering ----------------

    #[test]
    fn any_tampering_is_an_integrity_failure_with_no_plaintext() {
        let data = pattern(600 * 1024 + 5);
        type Tamper = fn(&mut SealedObject);
        let cases: [(&str, Tamper); 11] = [
            ("ciphertext byte", |s| s.chunks[1].ciphertext[17] ^= 0x01),
            ("gcm tag byte", |s| s.chunks[2].tag[0] ^= 0x80),
            ("aad tool", |s| s.header.tool = "shell".into()),
            ("aad release", |s| s.header.release = "2027.01.0".into()),
            ("aad expiry extended", |s| s.header.expires_at_unix += 3600),
            ("aad generation", |s| s.header.generation += 1),
            ("swapped chunk order", |s| s.chunks.swap(0, 1)),
            ("truncated chunk", |s| {
                s.chunks[2].ciphertext.pop();
            }),
            ("dropped last chunk", |s| {
                s.chunks.pop();
            }),
            ("dropped last chunk and rewrote counts", |s| {
                s.chunks.pop();
                s.header.chunk_count = 2;
                s.header.total_len = 2 * CHUNK_BYTES as u64;
            }),
            ("salt", |s| s.salt[3] ^= 0xFF),
        ];
        for (name, tamper) in cases {
            let mut c = cache();
            seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", &data, T0).unwrap();
            tamper(stored(&mut c, ("acme", "r"), "ckpt"));
            assert_eq!(
                open(&mut c, &KEY_A, ("acme", "r"), "ckpt", T0 + 1).unwrap_err(),
                BlindCacheError::IntegrityFailure,
                "case {name}"
            );
        }
    }

    // ---------------- 5. Manifest / binding ----------------

    #[test]
    fn model_upgrade_or_other_binding_is_a_manifest_mismatch() {
        let mut c = cache();
        seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"state", T0).unwrap();
        let upgraded = RunBinding {
            manifest_sha256: [0xCD; 32],
            ..binding("acme", "r")
        };
        let other_tool = RunBinding {
            tool: "shell",
            ..binding("acme", "r")
        };
        let other_release = RunBinding {
            release: "2027.01.0",
            ..binding("acme", "r")
        };
        for b in [upgraded, other_tool, other_release] {
            assert_eq!(
                c.open_object(&KEY_A, open_req(b, "ckpt", T0 + 1))
                    .unwrap_err(),
                BlindCacheError::ManifestMismatch
            );
            assert_eq!(
                c.seal_object(&KEY_A, seal_req(b, "x", T0 + 1), b"x")
                    .unwrap_err(),
                BlindCacheError::ManifestMismatch
            );
        }
        let wrong_kind = OpenRequest {
            kind: ObjectKind::VisionEmbedding,
            ..open_req(binding("acme", "r"), "ckpt", T0 + 1)
        };
        assert_eq!(
            c.open_object(&KEY_A, wrong_kind).unwrap_err(),
            BlindCacheError::ManifestMismatch
        );
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "r"), "missing", T0 + 1).unwrap_err(),
            BlindCacheError::NotFound
        );
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "nope"), "ckpt", T0 + 1).unwrap_err(),
            BlindCacheError::NotFound
        );
    }

    // ---------------- 6. Expiry ----------------

    #[test]
    fn ttl_is_clamped_to_five_minutes_and_expired_runs_are_refused() {
        let mut c = cache();
        let req = SealRequest {
            ttl_secs: 24 * 3600,
            ..seal_req(binding("acme", "long"), "ckpt", T0)
        };
        assert_eq!(
            c.seal_object(&KEY_A, req, b"state").unwrap(),
            SealOutcome::Sealed {
                generation: 0,
                chunk_count: 1,
                expires_at_unix: T0 + MAX_RUN_TTL_SECS
            }
        );
        // A later seal does not extend the absolute lifetime.
        seal(&mut c, &KEY_A, ("acme", "long"), "more", b"m", T0 + 200).unwrap();
        assert!(open(&mut c, &KEY_A, ("acme", "long"), "ckpt", T0 + 299).is_ok());
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "long"), "more", T0 + 300).unwrap_err(),
            BlindCacheError::RunExpired
        );

        let short = SealRequest {
            ttl_secs: 10,
            ..seal_req(binding("acme", "short"), "ckpt", T0)
        };
        c.seal_object(&KEY_A, short, b"s").unwrap();
        assert!(open(&mut c, &KEY_A, ("acme", "short"), "ckpt", T0 + 9).is_ok());
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "short"), "ckpt", T0 + 10).unwrap_err(),
            BlindCacheError::RunExpired
        );

        let zdr = SealRequest {
            ttl_secs: 0,
            ..seal_req(binding("acme", "zdr"), "ckpt", T0)
        };
        assert_eq!(
            c.seal_object(&KEY_A, zdr, b"z").unwrap(),
            SealOutcome::SkippedZeroTtl
        );
        assert!(!c.runs.contains_key(&run_key("acme", "zdr")));
    }

    #[test]
    fn evict_expired_frees_runs_and_expired_tombstones() {
        let mut c = cache();
        seal(&mut c, &KEY_A, ("acme", "a"), "ckpt", b"aaaa", T0).unwrap();
        seal(&mut c, &KEY_A, ("acme", "b"), "ckpt", b"bbbb", T0 + 100).unwrap();
        seal(&mut c, &KEY_A, ("acme", "c"), "ckpt", b"cccc", T0).unwrap();
        assert!(c.delete_run("acme", "c"));
        assert_eq!(c.evict_expired(T0 + MAX_RUN_TTL_SECS), 1);
        assert_eq!(c.run_count(), 1);
        assert_eq!(c.tombstone_count(), 0);
        assert_eq!(c.bytes_used(), 4 + TAG_BYTES);
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "a"), "ckpt", T0 + MAX_RUN_TTL_SECS).unwrap_err(),
            BlindCacheError::NotFound
        );
    }

    #[test]
    fn a3_resealed_object_observes_its_own_shorter_lifetime() {
        let mut c = cache();
        let req = seal_req(binding("fixture", "r"), "obj", T0);
        c.seal_object(&KEY_A, req, &[]).unwrap();
        let req = SealRequest {
            ttl_secs: 1,
            now_unix: T0 + 1,
            ..req
        };
        let outcome = c.seal_object(&KEY_A, req, &[]).unwrap();
        let SealOutcome::Sealed {
            expires_at_unix, ..
        } = outcome
        else {
            panic!("not sealed: {outcome:?}")
        };
        assert_eq!(expires_at_unix, T0 + 2);
    }

    // ---------------- 7. Cryptographic erasure ----------------

    #[test]
    fn delete_run_erases_secrets_and_tombstones_the_run_until_its_deadline() {
        let mut c = cache();
        let data = pattern(300 * 1024);
        seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", &data, T0).unwrap();
        assert_eq!(
            &open(&mut c, &KEY_A, ("acme", "r"), "ckpt", T0 + 1).unwrap()[..],
            &data[..]
        );
        let retained = stored(&mut c, ("acme", "r"), "ckpt").clone();
        let retained_salt = retained.salt;

        assert!(c.delete_run("acme", "r"));
        assert!(!c.delete_run("acme", "r"));
        assert_eq!(c.bytes_used(), 0);
        assert_eq!(c.run_count(), 0);

        // (a) The run is closed, not merely missing.
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "r"), "ckpt", T0 + 2).unwrap_err(),
            BlindCacheError::RunClosed
        );
        // (b) A late retry cannot recreate it before the original deadline.
        assert_eq!(
            seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", &data, T0 + 299).unwrap_err(),
            BlindCacheError::RunClosed
        );
        assert_eq!(c.evict_expired(T0 + MAX_RUN_TTL_SECS), 0);
        assert_eq!(c.tombstone_count(), 0);
        assert!(
            seal(
                &mut c,
                &KEY_A,
                ("acme", "r"),
                "ckpt",
                &data,
                T0 + MAX_RUN_TTL_SECS
            )
            .is_ok()
        );

        // (c) Client key + zeroed erase secret cannot decrypt the retained ciphertext.
        assert_eq!(retained.salt, retained_salt);
        assert_eq!(
            open_sealed(&retained, &KEY_A, &[0u8; 32]).unwrap_err(),
            BlindCacheError::IntegrityFailure
        );
    }

    // ---------------- Turns ----------------

    #[test]
    fn stale_turns_are_rejected() {
        let mut c = cache();
        let at_turn = |turn| SealRequest {
            turn: Some(turn),
            ..seal_req(binding("acme", "r"), "ckpt", T0)
        };
        c.seal_object(&KEY_A, at_turn(2), b"t2").unwrap();
        // Several objects may be sealed within one turn.
        c.seal_object(
            &KEY_A,
            SealRequest {
                object_id: "img",
                ..at_turn(2)
            },
            b"i",
        )
        .unwrap();
        assert_eq!(
            c.seal_object(&KEY_A, at_turn(1), b"t1").unwrap_err(),
            BlindCacheError::TurnRegression {
                requested: 1,
                latest: 2
            }
        );
        let open_at = |turn| OpenRequest {
            turn: Some(turn),
            ..open_req(binding("acme", "r"), "ckpt", T0 + 1)
        };
        assert_eq!(
            c.open_object(&KEY_A, open_at(1)).unwrap_err(),
            BlindCacheError::TurnRegression {
                requested: 1,
                latest: 2
            }
        );
        assert!(c.open_object(&KEY_A, open_at(3)).is_ok());
        assert_eq!(
            c.open_object(&KEY_A, open_at(2)).unwrap_err(),
            BlindCacheError::TurnRegression {
                requested: 2,
                latest: 3
            }
        );
    }

    // ---------------- Budget ----------------

    #[test]
    fn budget_evicts_oldest_runs_first() {
        let per_object = 1000 + TAG_BYTES;
        let mut c = cache_with(2 * per_object, MemoryProtectionMode::Off);
        seal(&mut c, &KEY_A, ("acme", "r1"), "o", &[1; 1000], T0).unwrap();
        seal(&mut c, &KEY_A, ("acme", "r2"), "o", &[2; 1000], T0 + 1).unwrap();
        seal(&mut c, &KEY_A, ("acme", "r3"), "o", &[3; 1000], T0 + 2).unwrap();
        assert_eq!(c.bytes_used(), 2 * per_object);
        assert_eq!(
            open(&mut c, &KEY_A, ("acme", "r1"), "o", T0 + 3).unwrap_err(),
            BlindCacheError::NotFound
        );
        assert!(open(&mut c, &KEY_A, ("acme", "r2"), "o", T0 + 3).is_ok());
        assert!(open(&mut c, &KEY_A, ("acme", "r3"), "o", T0 + 3).is_ok());
        assert_eq!(
            seal(&mut c, &KEY_A, ("acme", "r4"), "o", &[4; 3000], T0 + 3).unwrap_err(),
            BlindCacheError::OverBudget {
                needed: 3000 + TAG_BYTES,
                max_bytes: 2 * per_object
            }
        );
        assert!(!c.runs.contains_key(&run_key("acme", "r4")));
    }

    // ---------------- Memory protection ----------------

    #[test]
    fn best_effort_memory_protection_never_panics() {
        let secret = Box::new([9u8; 32]);
        assert!(protect_secret_region(&secret[..], false).is_ok());
        let mut c = cache_with(1 << 20, MemoryProtectionMode::BestEffort);
        seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"x", T0).unwrap();
        assert_eq!(
            &open(&mut c, &KEY_A, ("acme", "r"), "ckpt", T0).unwrap()[..],
            b"x"
        );
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn strict_memory_protection_refuses_to_seal_where_unsupported() {
        assert!(matches!(
            protect_secret_region(&[0u8; 32], true),
            Err(BlindCacheError::MemoryProtectionUnavailable(_))
        ));
        let mut c = cache_with(1 << 20, MemoryProtectionMode::Strict);
        assert!(matches!(
            seal(&mut c, &KEY_A, ("acme", "r"), "ckpt", b"x", T0),
            Err(BlindCacheError::MemoryProtectionUnavailable(_))
        ));
        assert_eq!(c.run_count(), 0);
    }

    #[test]
    fn erase_secret_debug_is_redacted() {
        let s = ObjectEraseSecret {
            storage: SecretStorage::Heap(Box::new(Zeroizing::new([0x5A; 32]))),
        };
        assert_eq!(format!("{s:?}"), "ObjectEraseSecret([REDACTED])");
    }

    // ---------------- Concurrent (lock-free crypto) cache ----------------

    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    fn concurrent() -> ConcurrentEphemeralRunCache {
        ConcurrentEphemeralRunCache::new(EphemeralRunCacheConfig {
            max_bytes: 64 << 20,
            memory_protection: MemoryProtectionMode::Off,
        })
    }

    /// Makes the next Phase-2 seal of `run_id` wait at `entered`, then at `release`.
    fn pause_seal_of(
        c: &ConcurrentEphemeralRunCache,
        run_id: &'static str,
    ) -> (Arc<Barrier>, Arc<Barrier>) {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let (e, r) = (Arc::clone(&entered), Arc::clone(&release));
        c.set_seal_phase2_hook(Box::new(move |run: &str| {
            if run == run_id {
                e.wait();
                r.wait();
            }
        }));
        (entered, release)
    }

    #[test]
    fn concurrent_open_completes_while_seal_is_blocked_mid_encryption() {
        let c = Arc::new(concurrent());
        let data_b = pattern(300 * 1024);
        c.seal_object(
            &KEY_A,
            seal_req(binding("acme", "run-b"), "ckpt", T0),
            &data_b,
        )
        .unwrap();
        let (entered, release) = pause_seal_of(&c, "run-a");

        let data_a = pattern(3 * 1024 * 1024);
        let sealer = {
            let c = Arc::clone(&c);
            let data_a = data_a.clone();
            std::thread::spawn(move || {
                c.seal_object(
                    &KEY_A,
                    seal_req(binding("acme", "run-a"), "ckpt", T0),
                    &data_a,
                )
            })
        };
        entered.wait();

        // Run A is now parked inside Phase 2. Opening Run B must not wait for it.
        let (tx, rx) = mpsc::channel();
        let opener = {
            let c = Arc::clone(&c);
            std::thread::spawn(move || {
                let out = c.open_object(&KEY_A, open_req(binding("acme", "run-b"), "ckpt", T0 + 1));
                tx.send(out).unwrap();
            })
        };
        let opened = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("open_object blocked behind an in-flight seal");
        assert_eq!(&opened.unwrap()[..], &data_b[..]);
        opener.join().unwrap();

        release.wait();
        assert!(matches!(
            sealer.join().unwrap().unwrap(),
            SealOutcome::Sealed {
                chunk_count: 12,
                ..
            }
        ));
        assert_eq!(
            &c.open_object(&KEY_A, open_req(binding("acme", "run-a"), "ckpt", T0 + 2))
                .unwrap()[..],
            &data_a[..]
        );
    }

    #[test]
    fn concurrent_delete_during_in_flight_seal_discards_ciphertext_and_tombstones() {
        let c = Arc::new(concurrent());
        let (entered, release) = pause_seal_of(&c, "run-a");
        let data_a = pattern(2 * 1024 * 1024 + 7);
        let sealer = {
            let c = Arc::clone(&c);
            std::thread::spawn(move || {
                c.seal_object(
                    &KEY_A,
                    seal_req(binding("acme", "run-a"), "ckpt", T0),
                    &data_a,
                )
            })
        };
        entered.wait();
        assert!(c.delete_run("acme", "run-a"));
        release.wait();

        assert_eq!(
            sealer.join().unwrap().unwrap_err(),
            BlindCacheError::RunClosed
        );
        assert_eq!(c.bytes_used(), 0);
        assert_eq!(c.run_count(), 0);
        assert_eq!(c.tombstone_count(), 1);
        assert_eq!(
            c.open_object(&KEY_A, open_req(binding("acme", "run-a"), "ckpt", T0 + 1))
                .unwrap_err(),
            BlindCacheError::RunClosed
        );
    }

    #[test]
    fn two_tenants_seal_and_open_the_same_run_name_simultaneously() {
        let c = Arc::new(concurrent());
        let (entered, release) = pause_seal_of(&c, "shared-name");
        let data_a = pattern(2 * 1024 * 1024 + 3);
        let sealer = {
            let c = Arc::clone(&c);
            let data_a = data_a.clone();
            std::thread::spawn(move || {
                c.seal_object(
                    &KEY_A,
                    seal_req(binding("acme", "shared-name"), "ckpt", T0),
                    &data_a,
                )
            })
        };
        entered.wait();
        // While acme's seal is mid-encryption, globex creates and reads its own run of the
        // same name; the pause hook only gates the first seal to arrive.
        *c.seal_phase2_hook.lock().unwrap() = None;
        c.seal_object(
            &KEY_B,
            seal_req(binding("globex", "shared-name"), "ckpt", T0),
            b"globex",
        )
        .unwrap();
        assert_eq!(
            &c.open_object(
                &KEY_B,
                open_req(binding("globex", "shared-name"), "ckpt", T0 + 1)
            )
            .unwrap()[..],
            b"globex"
        );
        release.wait();
        assert!(matches!(
            sealer.join().unwrap().unwrap(),
            SealOutcome::Sealed { .. }
        ));
        assert_eq!(c.run_count(), 2);
        assert_eq!(
            &c.open_object(
                &KEY_A,
                open_req(binding("acme", "shared-name"), "ckpt", T0 + 2)
            )
            .unwrap()[..],
            &data_a[..]
        );
        assert_eq!(
            c.open_object(
                &KEY_A,
                open_req(binding("globex", "shared-name"), "ckpt", T0 + 2)
            )
            .unwrap_err(),
            BlindCacheError::WrongKey
        );
    }

    #[test]
    fn parallel_chunk_encryption_matches_sequential_roundtrip_on_4mib_payload() {
        let data = pattern(4 * 1024 * 1024);
        let header = ObjectHeader {
            format_version: FORMAT_VERSION,
            tenant_id: "acme".into(),
            run_id: "r".into(),
            tool: "code-review".into(),
            release: "2026.12.1".into(),
            manifest_sha256: MANIFEST,
            kind: ObjectKind::KvSsmCheckpoint,
            object_id: "ckpt".into(),
            generation: 0,
            expires_at_unix: T0 + MAX_RUN_TTL_SECS,
            total_len: data.len() as u64,
            chunk_count: 16,
        };
        let key = Zeroizing::new([0x42u8; 32]);
        let sequential = encrypt_chunks(&key, &header, &data, 1).unwrap();
        let parallel = encrypt_chunks(&key, &header, &data, PARALLEL_CRYPTO_THREADS).unwrap();
        assert_eq!(sequential.len(), 16);
        for (s, p) in sequential.iter().zip(&parallel) {
            assert_eq!(s.ciphertext, p.ciphertext);
            assert_eq!(s.tag, p.tag);
        }

        let c = concurrent();
        let outcome = c
            .seal_object(&KEY_A, seal_req(binding("acme", "r"), "ckpt", T0), &data)
            .unwrap();
        assert!(matches!(
            outcome,
            SealOutcome::Sealed {
                chunk_count: 16,
                ..
            }
        ));
        assert_eq!(
            &c.open_object(&KEY_A, open_req(binding("acme", "r"), "ckpt", T0 + 1))
                .unwrap()[..],
            &data[..]
        );

        stored(&mut c.inner.lock().unwrap(), ("acme", "r"), "ckpt").chunks[11].ciphertext[4096] ^=
            0x01;
        assert_eq!(
            c.open_object(&KEY_A, open_req(binding("acme", "r"), "ckpt", T0 + 2))
                .unwrap_err(),
            BlindCacheError::IntegrityFailure
        );
    }

    #[cfg(unix)]
    #[test]
    fn object_erase_secret_slab_reuses_slots_and_unmaps_pages_without_mlock_leak() {
        let mut c = EphemeralRunCache::new(EphemeralRunCacheConfig {
            max_bytes: 16 * 1024 * 1024,
            memory_protection: MemoryProtectionMode::BestEffort,
        });
        let data = pattern(1024);
        // Seal 200 distinct objects so multiple slots share the dedicated protected slab page(s).
        for i in 0..200u32 {
            let obj = format!("obj-{i}");
            c.seal_object(&KEY_A, seal_req(binding("acme", "r"), &obj, T0), &data)
                .unwrap();
        }
        let peak_pages = protected_secret_slab_page_count();
        assert!(
            (1..=4).contains(&peak_pages),
            "200 32-byte secrets should pack densely into dedicated slab pages, got {peak_pages}"
        );
        // Deleting the run erases and frees every secret, allowing empty slab pages to munlock+munmap.
        c.delete_run("acme", "r");
        drop(c);
        // If no other parallel test holds BestEffort secrets, page count returns to 0;
        // verify our own fresh isolated secrets allocate and release cleanly.
        let before = protected_secret_slab_page_count();
        let secrets: Vec<_> = (0..16)
            .map(|_| ObjectEraseSecret::generate(MemoryProtectionMode::BestEffort).unwrap())
            .collect();
        assert!(protected_secret_slab_page_count() >= before.max(1));
        drop(secrets);
        assert!(protected_secret_slab_page_count() <= before);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_protected_secret_slab_returns_vmlck_to_baseline() {
        fn read_vmlck_kb() -> Option<usize> {
            let status = std::fs::read_to_string("/proc/self/status").ok()?;
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmLck:") {
                    return rest.split_whitespace().next()?.parse().ok();
                }
            }
            None
        }

        // Serialize against parallel ephemeral_blind_cache tests so process-wide VmLck reflects
        // only this test's isolated ProtectedSecretSlab allocations and munlock+munmap frees.
        let _global_guard = secret_slab().lock().unwrap_or_else(|e| e.into_inner());
        let baseline_kb = read_vmlck_kb().unwrap_or(0);
        let mut slab = ProtectedSecretSlab::new();
        let mut handles = Vec::with_capacity(256);
        for _ in 0..256 {
            let (page_id, slot_idx, _) = slab.alloc(false).unwrap();
            handles.push((page_id, slot_idx));
        }
        let peak_kb = read_vmlck_kb().unwrap_or(0);
        let peak_pages = slab.page_count();
        for (page_id, slot_idx) in handles {
            slab.free(page_id, slot_idx);
        }
        let after_kb = read_vmlck_kb().unwrap_or(0);
        assert_eq!(slab.page_count(), 0);
        eprintln!(
            "[BENCH_P2_19_MLOCK] 256 ObjectEraseSecrets: baseline_VmLck={} KiB, peak_VmLck={} KiB ({} slab pages), after_drop_VmLck={} KiB",
            baseline_kb, peak_kb, peak_pages, after_kb
        );
        // 256 secrets pack into <= 4 slab pages instead of 256 leaked OS pages (1,024+ KiB).
        assert!(
            peak_kb <= baseline_kb + 64,
            "256 slabbed secrets should lock <= 64 KiB, got peak={peak_kb} vs baseline={baseline_kb}"
        );
        assert!(
            after_kb <= baseline_kb,
            "dropping secrets must munlock+munmap slab pages (after={after_kb} KiB > baseline={baseline_kb} KiB)"
        );
    }
}
