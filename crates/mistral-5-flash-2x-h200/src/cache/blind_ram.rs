use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use aes_gcm::aead::{AeadInPlace, generic_array::GenericArray};
use aes_gcm::{Aes256Gcm, KeyInit};
#[cfg(target_os = "linux")]
use anyhow::Context;
use anyhow::{Result, anyhow, bail, ensure};
use hkdf::Hkdf;
use sha2::Sha256;
use zeroize::{Zeroize, Zeroizing};

use super::{CacheScope, LeaseTier, RunAdmission, RunFence, RunLease};
use crate::contracts::RunIdentity;

const KEY_BYTES: usize = 32;
const NONCE_BYTES: usize = 12;
const TAG_BYTES: usize = 16;
const MAX_POOLED_KEYS: usize = 16;

type SealSession = (u64, Arc<Zeroizing<Vec<u8>>>, [u8; NONCE_BYTES]);

#[cfg(target_os = "linux")]
struct ProtectedKey {
    address: usize,
    mapping_bytes: usize,
}

#[cfg(target_os = "linux")]
impl ProtectedKey {
    fn zeroed() -> Result<Self> {
        let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        ensure!(page_bytes > 0, "invalid operating system page size");
        let mapping_bytes = page_bytes as usize;
        ensure!(
            mapping_bytes >= KEY_BYTES,
            "operating system page is too small"
        );
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapping_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error()).context("map blind RAM key");
        }
        if unsafe { libc::mlock(pointer, mapping_bytes) } != 0 {
            let error = std::io::Error::last_os_error();
            unsafe {
                libc::munmap(pointer, mapping_bytes);
            }
            return Err(error).context("lock blind RAM key");
        }
        if unsafe { libc::madvise(pointer, mapping_bytes, libc::MADV_DONTDUMP) } != 0 {
            let error = std::io::Error::last_os_error();
            unsafe {
                libc::munlock(pointer, mapping_bytes);
                libc::munmap(pointer, mapping_bytes);
            }
            return Err(error).context("exclude blind RAM key from dumps");
        }
        Ok(Self {
            address: pointer as usize,
            mapping_bytes,
        })
    }

    fn random() -> Result<Self> {
        let mut key = Self::zeroed()?;
        getrandom::getrandom(key.as_mut_slice())
            .map_err(|_| anyhow!("operating system randomness unavailable"))?;
        Ok(key)
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.address as *const u8, KEY_BYTES) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.address as *mut u8, KEY_BYTES) }
    }
}

#[cfg(target_os = "linux")]
impl Drop for ProtectedKey {
    fn drop(&mut self) {
        unsafe { std::slice::from_raw_parts_mut(self.address as *mut u8, KEY_BYTES) }.zeroize();
        unsafe {
            libc::munlock(self.address as *mut libc::c_void, self.mapping_bytes);
            libc::munmap(self.address as *mut libc::c_void, self.mapping_bytes);
        }
    }
}

#[cfg(not(target_os = "linux"))]
struct ProtectedKey {
    bytes: Zeroizing<[u8; KEY_BYTES]>,
}

#[cfg(not(target_os = "linux"))]
impl ProtectedKey {
    fn zeroed() -> Result<Self> {
        Ok(Self {
            bytes: Zeroizing::new([0; KEY_BYTES]),
        })
    }

    fn random() -> Result<Self> {
        let mut key = Self::zeroed()?;
        getrandom::getrandom(key.as_mut_slice())
            .map_err(|_| anyhow!("operating system randomness unavailable"))?;
        Ok(key)
    }

    fn as_slice(&self) -> &[u8] {
        &self.bytes[..]
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes[..]
    }
}

#[cfg(target_os = "linux")]
struct ProtectedBytes {
    address: usize,
    len: usize,
    mapping_bytes: usize,
}

#[cfg(target_os = "linux")]
impl ProtectedBytes {
    fn empty() -> Self {
        Self {
            address: 0,
            len: 0,
            mapping_bytes: 0,
        }
    }

    fn from_slice(data: &[u8]) -> Result<Self> {
        if data.is_empty() {
            return Ok(Self::empty());
        }
        let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        ensure!(page_bytes > 0, "invalid operating system page size");
        let page_bytes = page_bytes as usize;
        let mapping_bytes = data
            .len()
            .checked_add(page_bytes - 1)
            .ok_or_else(|| anyhow!("blind RAM buffer size overflow"))?
            / page_bytes
            * page_bytes;
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapping_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error()).context("map blind RAM buffer");
        }
        if unsafe { libc::madvise(pointer, mapping_bytes, libc::MADV_DONTDUMP) } != 0 {
            let error = std::io::Error::last_os_error();
            unsafe {
                libc::munmap(pointer, mapping_bytes);
            }
            return Err(error).context("exclude blind RAM buffer from dumps");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), pointer as *mut u8, data.len());
        }
        Ok(Self {
            address: pointer as usize,
            len: data.len(),
            mapping_bytes,
        })
    }

    fn len(&self) -> usize {
        self.len
    }

    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.address as *const u8, self.len) }
        }
    }
}

#[cfg(target_os = "linux")]
impl PartialEq for ProtectedBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

#[cfg(target_os = "linux")]
impl Eq for ProtectedBytes {}

#[cfg(target_os = "linux")]
impl Drop for ProtectedBytes {
    fn drop(&mut self) {
        if self.mapping_bytes > 0 {
            unsafe { std::slice::from_raw_parts_mut(self.address as *mut u8, self.len) }.zeroize();
            unsafe {
                libc::munmap(self.address as *mut libc::c_void, self.mapping_bytes);
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[derive(PartialEq, Eq)]
struct ProtectedBytes {
    bytes: Zeroizing<Vec<u8>>,
}

#[cfg(not(target_os = "linux"))]
impl ProtectedBytes {
    fn from_slice(data: &[u8]) -> Result<Self> {
        Ok(Self {
            bytes: Zeroizing::new(data.to_vec()),
        })
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn as_slice(&self) -> &[u8] {
        self.bytes.as_slice()
    }
}

struct ProtectedKeyPool {
    keys: Mutex<Vec<ProtectedKey>>,
}

impl ProtectedKeyPool {
    fn new() -> Self {
        Self {
            keys: Mutex::new(Vec::with_capacity(MAX_POOLED_KEYS)),
        }
    }

    fn acquire<'a>(&'a self) -> Result<PooledKey<'a>> {
        let existing = self
            .keys
            .lock()
            .map_err(|_| anyhow!("blind RAM key pool poisoned"))?
            .pop();
        let mut key = match existing {
            Some(key) => key,
            None => ProtectedKey::zeroed()?,
        };
        key.as_mut_slice().zeroize();
        Ok(PooledKey {
            pool: self,
            key: Some(key),
        })
    }
}

struct PooledKey<'a> {
    pool: &'a ProtectedKeyPool,
    key: Option<ProtectedKey>,
}

impl PooledKey<'_> {
    fn as_slice(&self) -> &[u8] {
        self.key.as_ref().expect("pooled key present").as_slice()
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        self.key
            .as_mut()
            .expect("pooled key present")
            .as_mut_slice()
    }
}

impl Drop for PooledKey<'_> {
    fn drop(&mut self) {
        if let Some(mut key) = self.key.take() {
            key.as_mut_slice().zeroize();
            if let Ok(mut pool) = self.pool.keys.lock()
                && pool.len() < MAX_POOLED_KEYS
            {
                pool.push(key);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BlindRamConfig {
    pub max_bytes: usize,
    pub max_entries: usize,
    pub max_ttl: Duration,
    pub default_ttl: Duration,
}

impl Default for BlindRamConfig {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024,
            max_entries: 1024,
            max_ttl: Duration::from_secs(300),
            default_ttl: Duration::from_secs(60),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlindRamMetadata {
    pub objects: usize,
    pub bytes: usize,
    pub run_slot_counters: usize,
    pub session_keys: usize,
}

#[derive(Clone)]
pub struct BlindRamCache {
    inner: Arc<Inner>,
}

pub struct SealPlan {
    inner: Arc<Inner>,
    lease: RunLease,
    object: String,
    ciphertext: Zeroizing<Vec<u8>>,
    nonce: [u8; NONCE_BYTES],
    ttl: Duration,
    generation: u64,
    session_id: u64,
}

impl Drop for SealPlan {
    fn drop(&mut self) {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        release_pending_locked(&mut state, &self.lease, &self.object, self.session_id);
    }
}

pub struct OpenPlan {
    inner: Arc<Inner>,
    lease: RunLease,
    object: String,
    ciphertext: Arc<ProtectedBytes>,
    nonce: [u8; NONCE_BYTES],
    generation: u64,
    version: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RunKey {
    tenant: String,
    run_id: String,
    conversation_id: Option<String>,
}

impl Drop for RunKey {
    fn drop(&mut self) {
        self.tenant.zeroize();
        self.run_id.zeroize();
        self.conversation_id.zeroize();
    }
}

impl From<&CacheScope> for RunKey {
    fn from(scope: &CacheScope) -> Self {
        Self {
            tenant: scope.tenant.clone(),
            run_id: scope.run_id.clone(),
            conversation_id: scope.conversation_id.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ObjectKey {
    lease: RunLease,
    object: String,
}

impl ObjectKey {
    fn new(lease: &RunLease, object: &str) -> Self {
        Self {
            lease: lease.clone(),
            object: object.into(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct SessionKey {
    id: u64,
    wrapped: Arc<Zeroizing<Vec<u8>>>,
    nonce: [u8; NONCE_BYTES],
    pending: usize,
}

#[derive(Clone, PartialEq, Eq)]
struct Entry {
    ciphertext: Arc<ProtectedBytes>,
    nonce: [u8; NONCE_BYTES],
    generation: u64,
    version: u64,
    ttl: Duration,
    expires_at: Instant,
    last_used: u64,
}

#[derive(Clone, Default)]
struct State {
    objects: HashMap<ObjectKey, Entry>,
    session_keys: HashMap<RunLease, SessionKey>,
    pending_object_keys: HashMap<ObjectKey, usize>,
    generation_floors: HashMap<ObjectKey, u64>,
    run_slot_counters: HashMap<RunKey, usize>,
    bytes: usize,
    clock: u64,
    next_version: u64,
    next_session_id: u64,
    epoch: u64,
    delta_recording: usize,
    deltas: Vec<BlindDelta>,
}

#[derive(Clone, Copy)]
struct BlindCounters {
    bytes: usize,
    clock: u64,
    next_version: u64,
    next_session_id: u64,
    epoch: u64,
}

#[derive(Clone)]
enum BlindDelta {
    Object(ObjectKey, Option<Entry>),
    Session(RunLease, Option<SessionKey>),
    Pending(ObjectKey, Option<usize>),
    Floor(ObjectKey, Option<u64>),
    Counter(RunKey, Option<usize>),
}

impl State {
    fn counters(&self) -> BlindCounters {
        BlindCounters {
            bytes: self.bytes,
            clock: self.clock,
            next_version: self.next_version,
            next_session_id: self.next_session_id,
            epoch: self.epoch,
        }
    }

    fn restore_counters(&mut self, counters: BlindCounters) {
        self.bytes = counters.bytes;
        self.clock = counters.clock;
        self.next_version = counters.next_version;
        self.next_session_id = counters.next_session_id;
        self.epoch = counters.epoch;
    }

    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
    }

    fn begin_delta(&mut self) -> (usize, BlindCounters) {
        self.delta_recording = self.delta_recording.saturating_add(1);
        (self.deltas.len(), self.counters())
    }

    fn commit_delta(&mut self) {
        self.delta_recording = self.delta_recording.saturating_sub(1);
        if self.delta_recording == 0 {
            self.deltas.clear();
        }
    }

    fn rollback_delta(&mut self, cursor: usize, counters: BlindCounters) {
        for delta in self.deltas.drain(cursor..).rev() {
            match delta {
                BlindDelta::Object(key, Some(entry)) => {
                    self.objects.insert(key, entry);
                }
                BlindDelta::Object(key, None) => {
                    self.objects.remove(&key);
                }
                BlindDelta::Session(lease, Some(session)) => {
                    self.session_keys.insert(lease, session);
                }
                BlindDelta::Session(lease, None) => {
                    self.session_keys.remove(&lease);
                }
                BlindDelta::Pending(key, Some(count)) => {
                    self.pending_object_keys.insert(key, count);
                }
                BlindDelta::Pending(key, None) => {
                    self.pending_object_keys.remove(&key);
                }
                BlindDelta::Floor(key, Some(floor)) => {
                    self.generation_floors.insert(key, floor);
                }
                BlindDelta::Floor(key, None) => {
                    self.generation_floors.remove(&key);
                }
                BlindDelta::Counter(key, Some(count)) => {
                    self.run_slot_counters.insert(key, count);
                }
                BlindDelta::Counter(key, None) => {
                    self.run_slot_counters.remove(&key);
                }
            }
        }
        self.restore_counters(counters);
        self.delta_recording = self.delta_recording.saturating_sub(1);
        if self.delta_recording == 0 {
            self.deltas.clear();
        }
    }

    fn record_object(&mut self, key: &ObjectKey) {
        if self.delta_recording > 0 {
            let prev = self.objects.get(key).cloned();
            self.deltas.push(BlindDelta::Object(key.clone(), prev));
        }
    }

    fn record_session(&mut self, lease: &RunLease) {
        if self.delta_recording > 0 {
            let prev = self.session_keys.get(lease).cloned();
            self.deltas.push(BlindDelta::Session(lease.clone(), prev));
        }
    }

    fn record_pending(&mut self, key: &ObjectKey) {
        if self.delta_recording > 0 {
            let prev = self.pending_object_keys.get(key).copied();
            self.deltas.push(BlindDelta::Pending(key.clone(), prev));
        }
    }

    fn record_floor(&mut self, key: &ObjectKey) {
        if self.delta_recording > 0 {
            let prev = self.generation_floors.get(key).copied();
            self.deltas.push(BlindDelta::Floor(key.clone(), prev));
        }
    }

    fn record_counter(&mut self, key: &RunKey) {
        if self.delta_recording > 0 {
            let prev = self.run_slot_counters.get(key).copied();
            self.deltas.push(BlindDelta::Counter(key.clone(), prev));
        }
    }
}

struct Inner {
    config: BlindRamConfig,
    wrapping_key: ProtectedKey,
    key_pool: ProtectedKeyPool,
    fence: RunFence,
    state: Mutex<State>,
}

pub(crate) struct BlindBaseline {
    cache: BlindRamCache,
    cursor: usize,
    counters: BlindCounters,
    armed: bool,
}

impl Drop for BlindBaseline {
    fn drop(&mut self) {
        if self.armed
            && let Ok(mut state) = self.cache.lock()
        {
            state.commit_delta();
        }
    }
}

pub(crate) struct BlindTransaction {
    cache: BlindRamCache,
    cursor: usize,
    counters: BlindCounters,
    expected_epoch: u64,
    armed: bool,
}

impl BlindTransaction {
    pub(crate) fn validate(&self) -> Result<()> {
        let state = self.cache.lock()?;
        ensure!(
            state.epoch == self.expected_epoch,
            "blind RAM state changed during checkpoint"
        );
        Ok(())
    }

    pub(crate) fn commit(mut self) {
        if !self.armed {
            return;
        }
        if let Ok(mut state) = self.cache.lock() {
            state.commit_delta();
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
            let mut state = self.cache.lock()?;
            ensure!(
                state.epoch == self.expected_epoch,
                "blind RAM state changed during checkpoint"
            );
            state.rollback_delta(self.cursor, self.counters);
            rolled_back = true;
            Ok(())
        })();
        self.armed = false;
        if result.is_err()
            && !rolled_back
            && let Ok(mut state) = self.cache.lock()
        {
            state.commit_delta();
        }
        result
    }
}

impl Drop for BlindTransaction {
    fn drop(&mut self) {
        let _ = self.rollback_inner();
    }
}

impl BlindRamCache {
    pub fn new(config: BlindRamConfig, fence: RunFence) -> Self {
        Self::try_new(config, fence).expect("invalid blind RAM cache configuration")
    }

    pub fn try_new(config: BlindRamConfig, fence: RunFence) -> Result<Self> {
        validate_config(&config)?;
        Ok(Self {
            inner: Arc::new(Inner {
                config,
                wrapping_key: ProtectedKey::random()?,
                key_pool: ProtectedKeyPool::new(),
                fence,
                state: Mutex::new(State::default()),
            }),
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.inner
            .state
            .lock()
            .map_err(|_| anyhow!("blind RAM cache lock poisoned"))
    }

    pub(crate) fn checkpoint_baseline(&self) -> Result<BlindBaseline> {
        let mut state = self.lock()?;
        let (cursor, counters) = state.begin_delta();
        Ok(BlindBaseline {
            cache: self.clone(),
            cursor,
            counters,
            armed: true,
        })
    }

    pub(crate) fn finish_checkpoint_transaction(
        &self,
        mut baseline: BlindBaseline,
    ) -> Result<BlindTransaction> {
        let expected_epoch = self.lock()?.epoch;
        baseline.armed = false;
        Ok(BlindTransaction {
            cache: self.clone(),
            cursor: baseline.cursor,
            counters: baseline.counters,
            expected_epoch,
            armed: true,
        })
    }

    fn wrapping_cipher(&self) -> Result<Aes256Gcm> {
        Aes256Gcm::new_from_slice(self.inner.wrapping_key.as_slice())
            .map_err(|_| anyhow!("invalid blind RAM wrapping key"))
    }

    fn cipher(
        &self,
        wrapped: &[u8],
        wrapping_nonce: &[u8; NONCE_BYTES],
        lease: &RunLease,
        object: &str,
        generation: u64,
    ) -> Result<Aes256Gcm> {
        let wrapping = self.wrapping_cipher()?;
        ensure!(
            wrapped.len() == KEY_BYTES + TAG_BYTES,
            "invalid blind RAM session key length"
        );
        let mut data_key = self.inner.key_pool.acquire()?;
        data_key
            .as_mut_slice()
            .copy_from_slice(&wrapped[..KEY_BYTES]);
        wrapping
            .decrypt_in_place_detached(
                GenericArray::from_slice(wrapping_nonce),
                &run_context(b"session-key", lease),
                data_key.as_mut_slice(),
                GenericArray::from_slice(&wrapped[KEY_BYTES..]),
            )
            .map_err(|_| anyhow!("blind RAM session key unwrapping failed"))?;
        let hkdf = Hkdf::<Sha256>::new(Some(b"perence/blind-ram/object/v2"), data_key.as_slice());
        let mut object_key = self.inner.key_pool.acquire()?;
        hkdf.expand(
            &associated_data(lease, object, generation),
            object_key.as_mut_slice(),
        )
        .map_err(|_| anyhow!("blind RAM key derivation failed"))?;
        Aes256Gcm::new_from_slice(object_key.as_slice())
            .map_err(|_| anyhow!("invalid blind RAM object key"))
    }

    fn create_session_key(&self, lease: &RunLease, id: u64) -> Result<SessionKey> {
        let mut data_key = self.inner.key_pool.acquire()?;
        getrandom::getrandom(data_key.as_mut_slice())
            .map_err(|_| anyhow!("operating system randomness unavailable"))?;
        let wrapping = self.wrapping_cipher()?;
        let mut nonce = [0; NONCE_BYTES];
        getrandom::getrandom(&mut nonce)
            .map_err(|_| anyhow!("operating system randomness unavailable"))?;
        let mut wrapped = Zeroizing::new(data_key.as_slice().to_vec());
        wrapping
            .encrypt_in_place(
                GenericArray::from_slice(&nonce),
                &run_context(b"session-key", lease),
                &mut *wrapped,
            )
            .map_err(|_| anyhow!("blind RAM session key wrapping failed"))?;
        Ok(SessionKey {
            id,
            wrapped: Arc::new(wrapped),
            nonce,
            pending: 0,
        })
    }

    fn session_for_seal(&self, lease: &RunLease, object: &str) -> Result<SealSession> {
        let obj_key = ObjectKey::new(lease, object);
        let candidate_id = {
            let mut state = self.lock()?;
            if state.session_keys.contains_key(lease) {
                let next_session_pending = state.session_keys[lease]
                    .pending
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("blind RAM pending seal count exhausted"))?;
                let next_obj_pending = state
                    .pending_object_keys
                    .get(&obj_key)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("blind RAM pending seal count exhausted"))?;
                state.record_session(lease);
                state.record_pending(&obj_key);
                let session = state
                    .session_keys
                    .get_mut(lease)
                    .expect("locked session key missing");
                session.pending = next_session_pending;
                let out = (session.id, Arc::clone(&session.wrapped), session.nonce);
                state.pending_object_keys.insert(obj_key, next_obj_pending);
                state.bump_epoch();
                return Ok(out);
            }
            let id = state
                .next_session_id
                .checked_add(1)
                .ok_or_else(|| anyhow!("blind RAM session key identity exhausted"))?;
            state.next_session_id = id;
            state.bump_epoch();
            id
        };
        let created = self.create_session_key(lease, candidate_id)?;
        self.inner
            .fence
            .with_live_lease(lease, || -> Result<SealSession> {
                let mut state = self.lock()?;
                if let Some(existing) = state.session_keys.get(lease) {
                    let next_session_pending = existing
                        .pending
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("blind RAM pending seal count exhausted"))?;
                    let next_obj_pending = state
                        .pending_object_keys
                        .get(&obj_key)
                        .copied()
                        .unwrap_or(0)
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("blind RAM pending seal count exhausted"))?;
                    state.record_session(lease);
                    state.record_pending(&obj_key);
                    let session = state
                        .session_keys
                        .get_mut(lease)
                        .expect("locked session key missing");
                    session.pending = next_session_pending;
                    let out = (session.id, Arc::clone(&session.wrapped), session.nonce);
                    state.pending_object_keys.insert(obj_key, next_obj_pending);
                    state.bump_epoch();
                    return Ok(out);
                }
                let next_session_pending = created
                    .pending
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("blind RAM pending seal count exhausted"))?;
                let next_obj_pending = state
                    .pending_object_keys
                    .get(&obj_key)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("blind RAM pending seal count exhausted"))?;
                state.record_session(lease);
                state.record_pending(&obj_key);
                let mut session = created;
                session.pending = next_session_pending;
                let out = (session.id, Arc::clone(&session.wrapped), session.nonce);
                state.session_keys.insert(lease.clone(), session);
                state.pending_object_keys.insert(obj_key, next_obj_pending);
                state.bump_epoch();
                Ok(out)
            })?
    }

    pub fn begin_seal(
        &self,
        lease: &RunLease,
        object: &str,
        plaintext: &[u8],
        ttl: Duration,
        generation: u64,
    ) -> Result<Option<SealPlan>> {
        ensure_blind_tier(lease)?;
        self.inner.fence.validate(lease)?;
        if self.inner.config.max_ttl.is_zero() || self.inner.config.max_entries == 0 {
            return Ok(None);
        }
        let requested_ttl = if ttl.is_zero() {
            self.inner.config.default_ttl
        } else {
            ttl
        };
        let ttl = requested_ttl.min(self.inner.config.max_ttl);
        let (session_id, wrapped, wrapping_nonce) = self.session_for_seal(lease, object)?;
        let mut plan = SealPlan {
            inner: self.inner.clone(),
            lease: lease.clone(),
            object: object.into(),
            ciphertext: Zeroizing::new(Vec::new()),
            nonce: [0; NONCE_BYTES],
            ttl,
            generation,
            session_id,
        };
        getrandom::getrandom(&mut plan.nonce)
            .map_err(|_| anyhow!("operating system randomness unavailable"))?;
        let cipher = self.cipher(
            wrapped.as_slice(),
            &wrapping_nonce,
            lease,
            object,
            generation,
        )?;
        let aad = associated_data(lease, object, generation);
        let capacity = plaintext
            .len()
            .checked_add(TAG_BYTES)
            .ok_or_else(|| anyhow!("blind RAM plaintext is too large"))?;
        let mut sealed = Zeroizing::new(Vec::with_capacity(capacity));
        sealed.extend_from_slice(plaintext);
        cipher
            .encrypt_in_place(GenericArray::from_slice(&plan.nonce), &aad, &mut *sealed)
            .map_err(|_| anyhow!("blind RAM encryption failed"))?;
        plan.ciphertext = sealed;
        self.inner.fence.validate(lease)?;
        Ok(Some(plan))
    }

    pub fn finish_seal(&self, mut plan: SealPlan) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.inner, &plan.inner),
            "seal plan belongs to a different blind RAM cache"
        );
        ensure_blind_tier(&plan.lease)?;
        let lease = plan.lease.clone();
        self.inner
            .fence
            .with_live_lease(&lease, || self.finish_seal_locked(&mut plan))?
    }

    fn finish_seal_locked(&self, plan: &mut SealPlan) -> Result<()> {
        let protected = ProtectedBytes::from_slice(plan.ciphertext.as_slice())?;
        plan.ciphertext.zeroize();
        let incoming_bytes = protected.len();
        ensure!(
            incoming_bytes <= self.inner.config.max_bytes,
            "blind RAM object exceeds byte budget"
        );
        let mut state = self.lock()?;
        let key = ObjectKey::new(&plan.lease, &plan.object);
        let floor = state
            .generation_floors
            .get(&key)
            .copied()
            .or_else(|| state.objects.get(&key).map(|entry| entry.generation));
        if let Some(floor) = floor {
            ensure!(plan.generation > floor, "stale blind RAM object generation");
        }
        let session = state
            .session_keys
            .get(&plan.lease)
            .ok_or_else(|| anyhow!("blind RAM session key destroyed"))?;
        ensure!(session.id == plan.session_id, "stale blind RAM session key");
        let version = state
            .next_version
            .checked_add(1)
            .ok_or_else(|| anyhow!("blind RAM object version exhausted"))?;
        let last_used = state
            .clock
            .checked_add(1)
            .ok_or_else(|| anyhow!("blind RAM clock exhausted"))?;
        let expires_at = Instant::now()
            .checked_add(plan.ttl)
            .ok_or_else(|| anyhow!("blind RAM expiry is too large"))?;
        self.evict_locked(&mut state, &key, incoming_bytes)?;
        if state.objects.contains_key(&key) {
            remove_object_locked(&mut state, &key, true, true);
        }
        let run_key = RunKey::from(&plan.lease.scope);
        let next_bytes = state
            .bytes
            .checked_add(incoming_bytes)
            .ok_or_else(|| anyhow!("blind RAM byte budget overflow"))?;
        let next_count = state
            .run_slot_counters
            .get(&run_key)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| anyhow!("blind RAM slot counter overflow"))?;
        state.record_floor(&key);
        state.record_object(&key);
        state.record_counter(&run_key);
        state.generation_floors.insert(key.clone(), plan.generation);
        state.objects.insert(
            key,
            Entry {
                ciphertext: Arc::new(protected),
                nonce: plan.nonce,
                generation: plan.generation,
                version,
                ttl: plan.ttl,
                expires_at,
                last_used,
            },
        );
        state.run_slot_counters.insert(run_key, next_count);
        state.bytes = next_bytes;
        state.clock = last_used;
        state.next_version = version;
        state.bump_epoch();
        Ok(())
    }

    fn evict_locked(
        &self,
        state: &mut State,
        target: &ObjectKey,
        incoming_bytes: usize,
    ) -> Result<()> {
        let replacing = state.objects.contains_key(target);
        let old_bytes = state
            .objects
            .get(target)
            .map_or(0, |entry| entry.ciphertext.len());
        let mut bytes = state
            .bytes
            .checked_sub(old_bytes)
            .and_then(|base| base.checked_add(incoming_bytes))
            .ok_or_else(|| anyhow!("blind RAM byte budget overflow"))?;
        let mut entries = state
            .objects
            .len()
            .checked_sub(usize::from(replacing))
            .and_then(|base| base.checked_add(1))
            .ok_or_else(|| anyhow!("blind RAM entry count overflow"))?;
        while bytes > self.inner.config.max_bytes || entries > self.inner.config.max_entries {
            let candidate = state
                .objects
                .iter()
                .filter(|(key, _)| *key != target)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| ObjectKey::clone(key));
            let Some(candidate) = candidate else {
                bail!("blind RAM object exceeds cache capacity");
            };
            bytes = bytes
                .checked_sub(state.objects[&candidate].ciphertext.len())
                .ok_or_else(|| anyhow!("blind RAM byte accounting underflow"))?;
            entries = entries
                .checked_sub(1)
                .ok_or_else(|| anyhow!("blind RAM entry accounting underflow"))?;
            let preserve_session = candidate.lease == target.lease;
            let keep_floor = preserve_session || state.pending_object_keys.contains_key(&candidate);
            remove_object_locked(state, &candidate, preserve_session, keep_floor);
        }
        Ok(())
    }

    pub fn begin_open(&self, lease: &RunLease, object: &str) -> Result<OpenPlan> {
        ensure_blind_tier(lease)?;
        self.inner.fence.validate(lease)?;
        let mut state = self.lock()?;
        let key = ObjectKey::new(lease, object);
        let entry = state
            .objects
            .get(&key)
            .ok_or_else(|| anyhow!("blind RAM object not found"))?;
        ensure!(
            Instant::now() < entry.expires_at,
            "blind RAM object expired"
        );
        let plan = OpenPlan {
            inner: self.inner.clone(),
            lease: lease.clone(),
            object: object.into(),
            ciphertext: Arc::clone(&entry.ciphertext),
            nonce: entry.nonce,
            generation: entry.generation,
            version: entry.version,
        };
        let last_used = state
            .clock
            .checked_add(1)
            .ok_or_else(|| anyhow!("blind RAM clock exhausted"))?;
        state.clock = last_used;
        state.record_object(&key);
        state
            .objects
            .get_mut(&key)
            .expect("locked object missing")
            .last_used = last_used;
        state.bump_epoch();
        drop(state);
        self.inner.fence.validate(lease)?;
        Ok(plan)
    }

    pub fn finish_open(&self, plan: OpenPlan) -> Result<Zeroizing<Vec<u8>>> {
        ensure!(
            Arc::ptr_eq(&self.inner, &plan.inner),
            "open plan belongs to a different blind RAM cache"
        );
        ensure_blind_tier(&plan.lease)?;
        let lease = plan.lease.clone();
        self.inner.fence.validate(&lease)?;
        let key = ObjectKey::new(&plan.lease, &plan.object);
        let (ttl, wrapped, wrapping_nonce) = {
            let state = self.lock()?;
            let entry = state
                .objects
                .get(&key)
                .ok_or_else(|| anyhow!("blind RAM object not found"))?;
            ensure!(
                entry.version == plan.version && entry.generation == plan.generation,
                "stale blind RAM object version"
            );
            ensure!(
                Instant::now() < entry.expires_at,
                "blind RAM object expired"
            );
            let session = state
                .session_keys
                .get(&plan.lease)
                .ok_or_else(|| anyhow!("blind RAM session key destroyed"))?;
            (entry.ttl, Arc::clone(&session.wrapped), session.nonce)
        };
        let cipher = self.cipher(
            wrapped.as_slice(),
            &wrapping_nonce,
            &plan.lease,
            &plan.object,
            plan.generation,
        )?;
        let aad = associated_data(&plan.lease, &plan.object, plan.generation);
        let mut plaintext = Zeroizing::new(plan.ciphertext.as_slice().to_vec());
        cipher
            .decrypt_in_place(GenericArray::from_slice(&plan.nonce), &aad, &mut *plaintext)
            .map_err(|_| anyhow!("blind RAM decryption failed"))?;
        self.inner
            .fence
            .with_live_lease(&lease, || -> Result<()> {
                let mut state = self.lock()?;
                let last_used = state
                    .clock
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("blind RAM clock exhausted"))?;
                let expires_at = Instant::now()
                    .checked_add(ttl)
                    .ok_or_else(|| anyhow!("blind RAM expiry is too large"))?;
                {
                    let entry = state
                        .objects
                        .get(&key)
                        .ok_or_else(|| anyhow!("blind RAM object not found"))?;
                    ensure!(
                        entry.version == plan.version && entry.generation == plan.generation,
                        "stale blind RAM object version"
                    );
                    ensure!(
                        Instant::now() < entry.expires_at,
                        "blind RAM object expired"
                    );
                }
                state.record_object(&key);
                let entry = state
                    .objects
                    .get_mut(&key)
                    .ok_or_else(|| anyhow!("blind RAM object not found"))?;
                entry.expires_at = expires_at;
                entry.last_used = last_used;
                state.clock = last_used;
                state.bump_epoch();
                Ok(())
            })??;
        Ok(plaintext)
    }

    pub fn delete_run(&self, identity: &RunIdentity, run_sequence: u64) -> Result<RunAdmission> {
        let scope = CacheScope::from_identity(identity)?;
        let admission = self.inner.fence.delete(identity, run_sequence)?;
        let generation = match &admission {
            RunAdmission::Deleted { generation } => *generation,
            RunAdmission::Live(_) => bail!("run deletion returned a live lease"),
        };
        let mut state = self.lock()?;
        let predicate = |key: &ObjectKey| {
            key.lease.scope.same_run(&scope)
                && (key.lease.scope.deletion_generation < generation
                    || (key.lease.scope.deletion_generation == generation
                        && key.lease.run_sequence <= run_sequence))
        };
        purge_selected_locked(&mut state, predicate);
        let floor_keys: Vec<ObjectKey> = state
            .generation_floors
            .keys()
            .filter(|key| predicate(key))
            .cloned()
            .collect();
        for key in floor_keys {
            state.record_floor(&key);
            state.generation_floors.remove(&key);
        }
        destroy_sessions_locked(&mut state, |lease| {
            lease.scope.same_run(&scope)
                && (lease.scope.deletion_generation < generation
                    || (lease.scope.deletion_generation == generation
                        && lease.run_sequence <= run_sequence))
        });
        state.bump_epoch();
        Ok(admission)
    }

    pub fn purge_run(&self, scope: &CacheScope) -> Result<usize> {
        let mut state = self.lock()?;
        let removed = purge_selected_locked(&mut state, |key| key.lease.scope.same_run(scope));
        let floor_keys: Vec<ObjectKey> = state
            .generation_floors
            .keys()
            .filter(|key| key.lease.scope.same_run(scope))
            .cloned()
            .collect();
        for key in floor_keys {
            state.record_floor(&key);
            state.generation_floors.remove(&key);
        }
        destroy_sessions_locked(&mut state, |lease| lease.scope.same_run(scope));
        state.bump_epoch();
        Ok(removed)
    }

    pub fn destroy_run_keys(&self, scope: &CacheScope) -> Result<usize> {
        let mut state = self.lock()?;
        let sessions = state
            .session_keys
            .keys()
            .filter(|lease| lease.scope.same_run(scope))
            .cloned()
            .collect::<Vec<_>>();
        let destroyed = sessions.len();
        purge_selected_locked(&mut state, |key| key.lease.scope.same_run(scope));
        let floor_keys: Vec<ObjectKey> = state
            .generation_floors
            .keys()
            .filter(|key| key.lease.scope.same_run(scope))
            .cloned()
            .collect();
        for key in floor_keys {
            state.record_floor(&key);
            state.generation_floors.remove(&key);
        }
        for lease in sessions {
            state.record_session(&lease);
            state.session_keys.remove(&lease);
        }
        state.bump_epoch();
        Ok(destroyed)
    }

    pub fn purge_expired(&self) -> Result<usize> {
        let mut state = self.lock()?;
        let now = Instant::now();
        let keys: Vec<ObjectKey> = state
            .objects
            .iter()
            .filter(|(_, entry)| now >= entry.expires_at)
            .map(|(key, _)| key.clone())
            .collect();
        for key in &keys {
            let keep_floor = state.pending_object_keys.contains_key(key);
            remove_object_locked(&mut state, key, false, keep_floor);
        }
        if !keys.is_empty() {
            state.bump_epoch();
        }
        Ok(keys.len())
    }

    pub fn cleanup_expired(&self) -> Result<usize> {
        self.purge_expired()
    }

    pub fn metadata(&self) -> BlindRamMetadata {
        let state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        BlindRamMetadata {
            objects: state.objects.len(),
            bytes: state.bytes,
            run_slot_counters: state.run_slot_counters.len(),
            session_keys: state.session_keys.len(),
        }
    }

    pub fn generation_floor(&self, lease: &RunLease, object: &str) -> Option<u64> {
        ensure_blind_tier(lease).ok()?;
        self.inner
            .fence
            .with_live_lease(lease, || {
                let state = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                let key = ObjectKey::new(lease, object);
                state
                    .generation_floors
                    .get(&key)
                    .copied()
                    .or_else(|| state.objects.get(&key).map(|entry| entry.generation))
            })
            .ok()?
    }

    pub fn contains(&self, lease: &RunLease, object: &str) -> Result<bool> {
        ensure_blind_tier(lease)?;
        self.inner.fence.with_live_lease(lease, || {
            let state = self.lock()?;
            Ok(state
                .objects
                .get(&ObjectKey::new(lease, object))
                .is_some_and(|entry| Instant::now() < entry.expires_at))
        })?
    }
}

fn validate_config(config: &BlindRamConfig) -> Result<()> {
    ensure!(config.max_bytes > 0, "blind RAM max_bytes must be nonzero");
    let enabled = config.max_entries > 0 && !config.max_ttl.is_zero();
    ensure!(
        !enabled || !config.default_ttl.is_zero(),
        "blind RAM default TTL must be nonzero when enabled"
    );
    Ok(())
}

fn ensure_blind_tier(lease: &RunLease) -> Result<()> {
    ensure!(
        matches!(lease.tier, LeaseTier::Unbound | LeaseTier::ZdrBlindRam),
        "lease tier is forbidden for blind RAM"
    );
    Ok(())
}

fn purge_selected_locked(state: &mut State, selected: impl Fn(&ObjectKey) -> bool) -> usize {
    let keys: Vec<ObjectKey> = state
        .objects
        .keys()
        .filter(|key| selected(key))
        .cloned()
        .collect();
    for key in &keys {
        remove_locked(state, key);
    }
    keys.len()
}

fn destroy_sessions_locked(state: &mut State, selected: impl Fn(&RunLease) -> bool) -> usize {
    let sessions = state
        .session_keys
        .keys()
        .filter(|lease| selected(lease))
        .cloned()
        .collect::<Vec<_>>();
    let destroyed = sessions.len();
    for lease in sessions {
        state.record_session(&lease);
        state.session_keys.remove(&lease);
    }
    destroyed
}

fn remove_locked(state: &mut State, key: &ObjectKey) {
    remove_object_locked(state, key, false, false);
}

fn remove_object_locked(
    state: &mut State,
    key: &ObjectKey,
    preserve_session: bool,
    keep_floor: bool,
) {
    state.record_object(key);
    let entry = state.objects.remove(key).expect("locked object missing");
    state.bytes = state.bytes.saturating_sub(entry.ciphertext.len());
    if !keep_floor {
        state.record_floor(key);
        state.generation_floors.remove(key);
    }
    let run_key = RunKey::from(&key.lease.scope);
    state.record_counter(&run_key);
    let empty = {
        let count = state
            .run_slot_counters
            .get_mut(&run_key)
            .expect("locked run counter missing");
        *count = count.saturating_sub(1);
        *count == 0
    };
    if empty {
        state.run_slot_counters.remove(&run_key);
    }
    let lease_has_objects = state
        .objects
        .keys()
        .any(|candidate| candidate.lease == key.lease);
    if !preserve_session && !lease_has_objects {
        state.record_session(&key.lease);
        state.session_keys.remove(&key.lease);
    }
    state.bump_epoch();
}

fn release_pending_locked(state: &mut State, lease: &RunLease, object: &str, session_id: u64) {
    let obj_key = ObjectKey::new(lease, object);
    let remaining_for_obj = if state.pending_object_keys.contains_key(&obj_key) {
        state.record_pending(&obj_key);
        let count = state
            .pending_object_keys
            .get_mut(&obj_key)
            .expect("pending object key exists");
        *count = count.saturating_sub(1);
        let value = *count;
        if value == 0 {
            state.pending_object_keys.remove(&obj_key);
        }
        value
    } else {
        0
    };
    let matches_session = matches!(
        state.session_keys.get(lease),
        Some(session) if session.id == session_id
    );
    let remove_session = if matches_session {
        state.record_session(lease);
        if let Some(session) = state.session_keys.get_mut(lease) {
            session.pending = session.pending.saturating_sub(1);
            session.pending == 0
        } else {
            false
        }
    } else {
        false
    };
    let lease_has_objects = state
        .objects
        .keys()
        .any(|candidate| candidate.lease == *lease);
    if remove_session && !lease_has_objects {
        state.record_session(lease);
        state.session_keys.remove(lease);
    }
    if remaining_for_obj == 0 && !state.objects.contains_key(&obj_key) {
        state.record_floor(&obj_key);
        state.generation_floors.remove(&obj_key);
    }
    state.bump_epoch();
}

fn push_field(encoded: &mut Vec<u8>, field: &[u8]) {
    encoded.extend_from_slice(&field.len().to_be_bytes());
    encoded.extend_from_slice(field);
}

fn run_context(domain: &[u8], lease: &RunLease) -> Vec<u8> {
    let mut encoded = Vec::new();
    push_field(&mut encoded, domain);
    push_field(&mut encoded, lease.scope.tenant.as_bytes());
    push_field(&mut encoded, lease.scope.run_id.as_bytes());
    if let Some(conversation_id) = &lease.scope.conversation_id {
        encoded.push(1);
        push_field(&mut encoded, conversation_id.as_bytes());
    } else {
        encoded.push(0);
    }
    encoded.extend_from_slice(&lease.scope.deletion_generation.to_be_bytes());
    encoded.extend_from_slice(&lease.run_sequence.to_be_bytes());
    encoded.extend_from_slice(&(lease.tier as u8).to_be_bytes());
    encoded
}

fn associated_data(lease: &RunLease, object: &str, generation: u64) -> Vec<u8> {
    let mut encoded = run_context(b"object", lease);
    push_field(&mut encoded, object.as_bytes());
    encoded.extend_from_slice(&generation.to_be_bytes());
    encoded
}
