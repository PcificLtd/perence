use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use aes_gcm::aead::{AeadInPlace, generic_array::GenericArray};
use aes_gcm::{Aes256Gcm, KeyInit};
use anyhow::{Context, Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::{CacheScope, LeaseTier, RunAdmission, RunFence, RunLease};
use crate::contracts::RunIdentity;

const PLAIN_MAGIC: [u8; 8] = *b"Q4STAT01";
const VAULT_MAGIC: [u8; 8] = *b"Q4VAULT1";
const FLAG_PLAIN: u32 = 0;
const FLAG_ENCRYPTED: u32 = 1;
const NONCE_BYTES: usize = 12;
const KEY_BYTES: usize = 32;
const TAG_BYTES: usize = 16;
const FRAME_HEADER_LEN: usize = 8 + 4 + 8 + 4 + NONCE_BYTES;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

const fn build_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82f6_3b78;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = build_crc32c_table();

fn crc32c_software_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        let index = ((crc ^ u32::from(byte)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[index];
    }
    crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42_update(crc_in: u32, data: &[u8]) -> u32 {
    let mut crc = u64::from(crc_in);
    let mut offset = 0usize;
    while offset + 8 <= data.len() {
        let chunk = u64::from_le_bytes(data[offset..offset + 8].try_into().expect("8 bytes"));
        crc = std::arch::x86_64::_mm_crc32_u64(crc, chunk);
        offset += 8;
    }
    let mut crc32 = crc as u32;
    while offset < data.len() {
        crc32 = std::arch::x86_64::_mm_crc32_u8(crc32, data[offset]);
        offset += 1;
    }
    crc32
}

fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse4.2") {
            return unsafe { crc32c_sse42_update(crc, data) };
        }
    }
    crc32c_software_update(crc, data)
}

pub fn crc32c_hw(data: &[u8]) -> u32 {
    !crc32c_update(!0u32, data)
}

fn frame_crc32c(header_prefix: &[u8], nonce: &[u8; NONCE_BYTES], body: &[u8]) -> u32 {
    let mut crc = !0u32;
    crc = crc32c_update(crc, header_prefix);
    crc = crc32c_update(crc, nonce);
    crc = crc32c_update(crc, body);
    !crc
}

fn framed_byte_len(payload_len: usize, encrypted: bool) -> Option<usize> {
    let tag = if encrypted { TAG_BYTES } else { 0 };
    FRAME_HEADER_LEN
        .checked_add(payload_len)
        .and_then(|total| total.checked_add(tag))
}

#[derive(Clone, Copy, Debug)]
pub struct SsdConfig {
    pub max_bytes: usize,
    pub max_entries: usize,
    pub max_ttl: Duration,
    pub default_ttl: Duration,
}

impl Default for SsdConfig {
    fn default() -> Self {
        Self {
            max_bytes: 64 * 1024 * 1024 * 1024,
            max_entries: 4_096,
            max_ttl: Duration::from_secs(24 * 60 * 60),
            default_ttl: Duration::from_secs(60 * 60),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SsdMetadata {
    pub objects: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ObjectKey {
    lease: RunLease,
    name: String,
}

impl ObjectKey {
    fn new(lease: &RunLease, name: &str) -> Result<Self> {
        ensure!(!name.is_empty(), "snapshot name is empty");
        let path = Path::new(name);
        ensure!(!path.is_absolute(), "snapshot name must be relative");
        ensure!(
            !name.contains(".."),
            "snapshot name contains parent traversal"
        );
        ensure!(
            path.components()
                .all(|component| matches!(component, Component::Normal(_))),
            "snapshot name contains a non-normal path component"
        );
        Ok(Self {
            lease: lease.clone(),
            name: name.into(),
        })
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Entry {
    version: u64,
    #[cfg(unix)]
    file_id: (u64, u64),
    path: PathBuf,
    bytes: usize,
    expires_at: Instant,
    last_used: u64,
}

#[derive(Clone)]
struct IndexDelta {
    key: ObjectKey,
    prev_entry: Option<Entry>,
    prev_bytes: usize,
    prev_clock: u64,
    overwritten_path: Option<PathBuf>,
}

#[derive(Default)]
struct Index {
    entries: HashMap<ObjectKey, Entry>,
    active_temps: HashSet<PathBuf>,
    bytes: usize,
    pending_bytes: usize,
    pending_slots: usize,
    clock: u64,
    epoch: u64,
    delta_log: Vec<IndexDelta>,
}

impl Index {
    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
    }

    fn set_entry(&mut self, key: ObjectKey, entry: Entry, new_bytes: usize, record_delta: bool) {
        let prev = self.entries.insert(key.clone(), entry);
        if record_delta {
            let overwritten_path = prev.as_ref().map(|entry| entry.path.clone());
            self.delta_log.push(IndexDelta {
                key,
                prev_entry: prev,
                prev_bytes: self.bytes,
                prev_clock: self.clock,
                overwritten_path,
            });
        }
        self.bytes = new_bytes;
        self.bump_epoch();
    }

    fn remove_entry(
        &mut self,
        key: &ObjectKey,
        new_bytes: usize,
        record_delta: bool,
    ) -> Option<Entry> {
        let prev = self.entries.remove(key)?;
        if record_delta {
            self.delta_log.push(IndexDelta {
                key: key.clone(),
                overwritten_path: Some(prev.path.clone()),
                prev_entry: Some(prev.clone()),
                prev_bytes: self.bytes,
                prev_clock: self.clock,
            });
        }
        self.bytes = new_bytes;
        self.bump_epoch();
        Some(prev)
    }
}

type VersionJournal = Arc<Mutex<HashSet<PathBuf>>>;

struct Inner {
    root: PathBuf,
    config: SsdConfig,
    fence: RunFence,
    encryption_key: Option<Zeroizing<[u8; KEY_BYTES]>>,
    index: Mutex<Index>,
    io: Mutex<()>,
    next_version: AtomicU64,
    retained_versions: AtomicUsize,
    version_journal: Mutex<Option<VersionJournal>>,
}

pub(crate) struct SsdSnapshot {
    inner: Arc<Inner>,
    epoch: u64,
    delta_cursor: usize,
    journal: VersionJournal,
    journal_start: HashSet<PathBuf>,
    outermost: bool,
    armed: bool,
}

impl Drop for SsdSnapshot {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let _io = self.inner.io().ok();
        let previous = self.inner.retained_versions.fetch_sub(1, Ordering::AcqRel);
        if previous == 1 {
            cleanup_unreferenced_snapshot_paths(&self.inner, &self.journal);
        }
    }
}

fn cleanup_unreferenced_snapshot_paths(inner: &Inner, journal: &VersionJournal) {
    let mut candidates = HashSet::new();
    let live_paths = if let Ok(mut index) = inner.index() {
        for delta in index.delta_log.drain(..) {
            if let Some(path) = delta.overwritten_path {
                candidates.insert(path);
            }
            if let Some(prev) = delta.prev_entry {
                candidates.insert(prev.path);
            }
        }
        index
            .entries
            .values()
            .map(|entry| entry.path.clone())
            .collect::<HashSet<_>>()
    } else {
        HashSet::new()
    };
    if let Some(active_journal) = inner
        .version_journal
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take()
    {
        candidates.extend(
            active_journal
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
                .cloned(),
        );
    }
    candidates.extend(
        journal
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .cloned(),
    );
    for path in candidates.iter().filter(|path| !live_paths.contains(*path)) {
        let _ = remove_artifact(path);
    }
}

impl Inner {
    fn index(&self) -> Result<MutexGuard<'_, Index>> {
        self.index
            .lock()
            .map_err(|_| anyhow!("SSD index lock poisoned"))
    }

    fn io(&self) -> Result<MutexGuard<'_, ()>> {
        self.io.lock().map_err(|_| anyhow!("SSD I/O lock poisoned"))
    }

    fn record_version(&self, path: &Path) {
        if self.retained_versions.load(Ordering::Acquire) == 0 {
            return;
        }
        let journal = self
            .version_journal
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(journal) = journal {
            journal
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(path.to_path_buf());
        }
    }
}

#[derive(Clone)]
pub struct SsdTier {
    inner: Arc<Inner>,
}

pub struct SpillPlan {
    inner: Arc<Inner>,
    key: ObjectKey,
    payload: Zeroizing<Vec<u8>>,
    ttl: Duration,
    base_version: u64,
    reserved_bytes: usize,
    reserved_slot: bool,
}

impl SpillPlan {
    fn release_reservation(&mut self, index: &mut Index) {
        index.pending_bytes = index.pending_bytes.saturating_sub(self.reserved_bytes);
        if self.reserved_slot {
            index.pending_slots = index.pending_slots.saturating_sub(1);
        }
        self.reserved_bytes = 0;
        self.reserved_slot = false;
    }
}

impl Drop for SpillPlan {
    fn drop(&mut self) {
        let inner = self.inner.clone();
        let mut index = inner
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.release_reservation(&mut index);
    }
}

pub struct ReadPlan {
    key: ObjectKey,
    version: u64,
    expires_at: Instant,
}

struct TempGuard {
    inner: Arc<Inner>,
    path: PathBuf,
    armed: bool,
}

impl TempGuard {
    fn create(inner: &Arc<Inner>) -> Result<(File, Self)> {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = inner
            .root
            .join(format!(".ssd.tmp-{}-{sequence}", std::process::id()));
        let file = temp_open_options()
            .open(&path)
            .with_context(|| format!("create SSD temp {}", path.display()))?;
        let mut guard = Self {
            inner: inner.clone(),
            path,
            armed: true,
        };
        if let Err(error) = set_temp_permissions(&file) {
            drop(file);
            return Err(combine_cleanup_error(error, &mut guard));
        }
        match inner.index() {
            Ok(mut index) => {
                index.active_temps.insert(guard.path.clone());
                Ok((file, guard))
            }
            Err(error) => {
                drop(file);
                Err(combine_cleanup_error(error, &mut guard))
            }
        }
    }

    fn write(inner: &Arc<Inner>, payload: &[u8]) -> Result<(Self, File)> {
        let (mut file, mut guard) = Self::create(inner)?;
        let result = (|| -> Result<()> {
            file.write_all(payload)
                .with_context(|| format!("write SSD temp {}", guard.path.display()))?;
            Ok(())
        })();
        if let Err(error) = result {
            drop(file);
            return Err(combine_cleanup_error(error, &mut guard));
        }
        Ok((guard, file))
    }

    fn committed(&mut self, index: &mut Index) {
        self.armed = false;
        index.active_temps.remove(&self.path);
    }

    fn cleanup(&mut self) -> Result<()> {
        if !self.armed {
            return Ok(());
        }
        match fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("cleanup SSD temp {}", self.path.display()));
            }
        }
        let mut index = self
            .inner
            .index()
            .with_context(|| format!("cleanup SSD temp {}", self.path.display()))?;
        index.active_temps.remove(&self.path);
        self.armed = false;
        Ok(())
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
            self.armed = false;
            self.inner
                .index
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .active_temps
                .remove(&self.path);
        }
    }
}

fn combine_cleanup_error(error: anyhow::Error, temp: &mut TempGuard) -> anyhow::Error {
    match temp.cleanup() {
        Ok(()) => error,
        Err(cleanup) => cleanup.context(format!("SSD spill failed: {error:#}")),
    }
}

impl SsdTier {
    pub fn new(root: impl AsRef<Path>, config: SsdConfig, fence: RunFence) -> Result<Self> {
        Self::new_inner(root, config, fence, None)
    }

    pub fn with_encryption_key(
        root: impl AsRef<Path>,
        config: SsdConfig,
        fence: RunFence,
        key: [u8; KEY_BYTES],
    ) -> Result<Self> {
        Self::new_inner(root, config, fence, Some(Zeroizing::new(key)))
    }

    fn new_inner(
        root: impl AsRef<Path>,
        config: SsdConfig,
        fence: RunFence,
        encryption_key: Option<Zeroizing<[u8; KEY_BYTES]>>,
    ) -> Result<Self> {
        validate_config(&config)?;
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root).with_context(|| format!("create SSD root {}", root.display()))?;
        set_root_permissions(&root)?;
        reconcile_startup(&root)?;
        Ok(Self {
            inner: Arc::new(Inner {
                root,
                config,
                fence,
                encryption_key,
                index: Mutex::new(Index::default()),
                io: Mutex::new(()),
                next_version: AtomicU64::new(0),
                retained_versions: AtomicUsize::new(0),
                version_journal: Mutex::new(None),
            }),
        })
    }

    pub fn max_bytes(&self) -> usize {
        self.inner.config.max_bytes
    }

    pub(crate) fn snapshot(&self) -> Result<SsdSnapshot> {
        let _io = self.inner.io()?;
        let outermost = self.inner.retained_versions.load(Ordering::Acquire) == 0;
        let journal = if outermost {
            Arc::new(Mutex::new(HashSet::new()))
        } else {
            self.inner
                .version_journal
                .lock()
                .map_err(|_| anyhow!("SSD version journal lock poisoned"))?
                .clone()
                .ok_or_else(|| anyhow!("SSD version journal is missing"))?
        };
        if outermost {
            *self
                .inner
                .version_journal
                .lock()
                .map_err(|_| anyhow!("SSD version journal lock poisoned"))? = Some(journal.clone());
        }
        let journal_start = journal
            .lock()
            .map_err(|_| anyhow!("SSD version journal lock poisoned"))?
            .clone();
        let (epoch, delta_cursor) = match self.inner.index() {
            Ok(index) => (index.epoch, index.delta_log.len()),
            Err(error) => {
                if outermost {
                    self.inner
                        .version_journal
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .take();
                }
                return Err(error);
            }
        };
        self.inner.retained_versions.fetch_add(1, Ordering::AcqRel);
        Ok(SsdSnapshot {
            inner: self.inner.clone(),
            epoch,
            delta_cursor,
            journal,
            journal_start,
            outermost,
            armed: true,
        })
    }

    pub(crate) fn validate_snapshot(&self, expected: &SsdSnapshot) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.inner, &expected.inner),
            "SSD snapshot belongs to a different tier"
        );
        let _io = self.inner.io()?;
        let index = self.inner.index()?;
        ensure!(
            index.epoch == expected.epoch,
            "SSD state changed during checkpoint"
        );
        Ok(())
    }

    pub(crate) fn rollback_snapshot(
        &self,
        mut baseline: SsdSnapshot,
        mut expected: SsdSnapshot,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.inner, &baseline.inner),
            "SSD baseline belongs to a different tier"
        );
        ensure!(
            Arc::ptr_eq(&self.inner, &expected.inner),
            "SSD expectation belongs to a different tier"
        );
        ensure!(
            Arc::ptr_eq(&baseline.journal, &expected.journal),
            "SSD snapshots belong to different version journals"
        );
        let _io = self.inner.io()?;
        let mut index = self.inner.index()?;
        if index.epoch != expected.epoch {
            drop(index);
            let prev_expected = self.inner.retained_versions.fetch_sub(1, Ordering::AcqRel);
            expected.armed = false;
            let prev_baseline = self.inner.retained_versions.fetch_sub(1, Ordering::AcqRel);
            baseline.armed = false;
            if prev_expected == 1 || prev_baseline == 1 {
                cleanup_unreferenced_snapshot_paths(&self.inner, &baseline.journal);
            }
            bail!("SSD state changed during checkpoint");
        }
        let mut removal = HashSet::new();
        let drained: Vec<_> = index.delta_log.drain(baseline.delta_cursor..).collect();
        for delta in drained.into_iter().rev() {
            if let Some(current) = index.entries.get(&delta.key) {
                removal.insert(current.path.clone());
            }
            if let Some(prev) = delta.prev_entry {
                removal.remove(&prev.path);
                index.entries.insert(delta.key, prev);
            } else {
                index.entries.remove(&delta.key);
            }
            index.bytes = delta.prev_bytes;
            index.clock = delta.prev_clock;
        }
        index.epoch = baseline.epoch;
        let journal = baseline
            .journal
            .lock()
            .map_err(|_| anyhow!("SSD version journal lock poisoned"))?;
        for path in journal.difference(&baseline.journal_start) {
            let still_live = index.entries.values().any(|entry| &entry.path == path);
            if !still_live {
                removal.insert(path.clone());
            }
        }
        drop(journal);
        let previous_expected = self.inner.retained_versions.fetch_sub(1, Ordering::AcqRel);
        expected.armed = false;
        let previous_baseline = self.inner.retained_versions.fetch_sub(1, Ordering::AcqRel);
        baseline.armed = false;
        if previous_expected == 1 || previous_baseline == 1 {
            index.delta_log.clear();
            self.inner
                .version_journal
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
        }
        drop(index);
        let mut failures = Vec::new();
        for path in removal {
            if let Err(error) = remove_artifact(&path) {
                failures.push(format!("{error:#}"));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            bail!("SSD rollback cleanup failed: {}", failures.join("; "))
        }
    }

    pub(crate) fn commit_snapshot(&self, mut baseline: SsdSnapshot) {
        if !baseline.outermost || self.inner.retained_versions.load(Ordering::Acquire) != 1 {
            return;
        }
        let Ok(_io) = self.inner.io() else {
            return;
        };
        let Ok(mut index) = self.inner.index() else {
            return;
        };
        let mut candidates = HashSet::new();
        for delta in index.delta_log.drain(baseline.delta_cursor..) {
            if let Some(path) = delta.overwritten_path {
                candidates.insert(path);
            }
        }
        candidates.extend(
            baseline
                .journal
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
                .cloned(),
        );
        let live_paths: HashSet<PathBuf> = index
            .entries
            .values()
            .map(|entry| entry.path.clone())
            .collect();
        for path in candidates.iter().filter(|path| !live_paths.contains(*path)) {
            let _ = remove_artifact(path);
        }
        index.delta_log.clear();
        drop(index);
        self.inner.retained_versions.fetch_sub(1, Ordering::AcqRel);
        baseline.armed = false;
        self.inner
            .version_journal
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
    }

    pub fn begin_spill(
        &self,
        lease: &RunLease,
        name: &str,
        payload: &[u8],
        ttl: Duration,
    ) -> Result<Option<SpillPlan>> {
        ensure_ssd_tier(lease)?;
        self.inner.fence.validate(lease)?;
        let key = ObjectKey::new(lease, name)?;
        if self.inner.config.max_bytes == 0
            || self.inner.config.max_entries == 0
            || self.inner.config.max_ttl.is_zero()
        {
            return Ok(None);
        }
        let Some(bytes) = framed_byte_len(payload.len(), self.inner.encryption_key.is_some())
        else {
            return Ok(None);
        };
        if bytes > self.inner.config.max_bytes {
            return Ok(None);
        }
        let payload = Zeroizing::new(payload.to_vec());
        let mut index = self.inner.index()?;
        let preserve = self.inner.retained_versions.load(Ordering::Acquire) > 0;
        let now = Instant::now();
        evict_for_capacity(&mut index, &self.inner.config, &key, bytes, preserve, now)?;
        let previous_bytes = index.entries.get(&key).map_or(0, |entry| entry.bytes);
        let reserved_bytes = bytes.saturating_sub(previous_bytes);
        let reserved_slot = !index.entries.contains_key(&key);
        let Some(projected_bytes) = index
            .bytes
            .checked_add(index.pending_bytes)
            .and_then(|total| total.checked_add(reserved_bytes))
        else {
            return Ok(None);
        };
        let Some(projected_slots) = index
            .entries
            .len()
            .checked_add(index.pending_slots)
            .and_then(|total| total.checked_add(usize::from(reserved_slot)))
        else {
            return Ok(None);
        };
        if projected_bytes > self.inner.config.max_bytes
            || projected_slots > self.inner.config.max_entries
        {
            return Ok(None);
        }
        let base_version = index.entries.get(&key).map_or(0, |entry| entry.version);
        index.pending_bytes = index.pending_bytes.saturating_add(reserved_bytes);
        index.pending_slots = index
            .pending_slots
            .saturating_add(usize::from(reserved_slot));
        let ttl = if ttl.is_zero() {
            self.inner.config.default_ttl
        } else {
            ttl
        }
        .min(self.inner.config.max_ttl);
        Ok(Some(SpillPlan {
            inner: self.inner.clone(),
            key,
            payload,
            ttl,
            base_version,
            reserved_bytes,
            reserved_slot,
        }))
    }

    pub fn finish_spill(&self, mut plan: SpillPlan) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.inner, &plan.inner),
            "spill plan belongs to a different SSD tier"
        );
        ensure_ssd_tier(&plan.key.lease)?;
        self.inner.fence.validate(&plan.key.lease)?;
        let version = self.inner.next_version.fetch_add(1, Ordering::Relaxed) + 1;
        let framed = encode_frame(
            self.inner.encryption_key.as_deref(),
            &plan.key,
            version,
            plan.payload.as_slice(),
        )?;
        let (mut temp, original) = {
            let _io = self.inner.io()?;
            self.inner.fence.validate(&plan.key.lease)?;
            TempGuard::write(&self.inner, framed.as_slice())?
        };
        let result = (|| -> Result<()> {
            self.inner.fence.validate(&plan.key.lease)?;
            let _io = self.inner.io()?;
            let lease = plan.key.lease.clone();
            self.inner
                .fence
                .with_live_lease(&lease, || -> Result<()> {
                    ensure_ssd_tier(&plan.key.lease)?;
                    let metadata = fs::symlink_metadata(&temp.path)
                        .with_context(|| format!("inspect SSD temp {}", temp.path.display()))?;
                    ensure!(
                        metadata.file_type().is_file(),
                        "SSD temp is not a regular file"
                    );
                    let original = original.metadata()?;
                    ensure!(
                        original.len() == framed.len() as u64,
                        "SSD temp size changed"
                    );
                    #[cfg(unix)]
                    let file_id = {
                        let id = (original.dev(), original.ino());
                        ensure!(
                            id == (metadata.dev(), metadata.ino()) && original.nlink() == 1,
                            "SSD temp replaced"
                        );
                        id
                    };
                    let mut index = self.inner.index()?;
                    let previous = index.entries.get(&plan.key).cloned();
                    ensure!(
                        previous.as_ref().map_or(0, |entry| entry.version) == plan.base_version,
                        "stale SSD spill version"
                    );
                    let previous_bytes = previous.as_ref().map_or(0, |entry| entry.bytes);
                    let bytes = framed.len();
                    let total_bytes = index
                        .bytes
                        .checked_sub(previous_bytes)
                        .and_then(|total| total.checked_add(bytes))
                        .ok_or_else(|| anyhow!("SSD byte accounting overflow"))?;
                    ensure!(
                        total_bytes <= self.inner.config.max_bytes,
                        "SSD byte budget exceeded"
                    );
                    if previous.is_none() {
                        ensure!(
                            index.entries.len() < self.inner.config.max_entries,
                            "SSD entry budget exceeded"
                        );
                    }
                    let expires_at = Instant::now()
                        .checked_add(plan.ttl)
                        .ok_or_else(|| anyhow!("SSD expiry overflow"))?;
                    let final_path = if previous.is_some() {
                        versioned_hashed_path(&self.inner.root, &plan.key, version)
                    } else {
                        hashed_path(&self.inner.root, &plan.key)
                    };
                    fs::rename(&temp.path, &final_path)
                        .with_context(|| format!("commit SSD object {}", final_path.display()))?;
                    self.inner.record_version(&final_path);
                    temp.committed(&mut index);
                    let record_delta = self.inner.retained_versions.load(Ordering::Acquire) > 0;
                    index.clock = index.clock.saturating_add(1);
                    let last_used = index.clock;
                    index.set_entry(
                        plan.key.clone(),
                        Entry {
                            version,
                            #[cfg(unix)]
                            file_id,
                            path: final_path.clone(),
                            bytes,
                            expires_at,
                            last_used,
                        },
                        total_bytes,
                        record_delta,
                    );
                    plan.release_reservation(&mut index);
                    if !record_delta
                        && let Some(previous) = previous
                        && previous.path != final_path
                    {
                        let _ = remove_artifact(&previous.path);
                    }
                    Ok(())
                })??;
            Ok(())
        })();
        if let Err(error) = result {
            return Err(combine_cleanup_error(error, &mut temp));
        }
        Ok(())
    }

    pub fn begin_read(&self, lease: &RunLease, name: &str) -> Result<ReadPlan> {
        ensure_ssd_tier(lease)?;
        self.inner.fence.validate(lease)?;
        let key = ObjectKey::new(lease, name)?;
        let mut index = self.inner.index()?;
        let (version, expires_at) = {
            let entry = live_entry(&index, &key)?;
            (entry.version, entry.expires_at)
        };
        index.clock = index.clock.saturating_add(1);
        let tick = index.clock;
        if let Some(entry) = index.entries.get_mut(&key) {
            entry.last_used = tick;
        }
        Ok(ReadPlan {
            key,
            version,
            expires_at,
        })
    }

    pub fn begin_read_if_live(&self, lease: &RunLease, name: &str) -> Result<Option<ReadPlan>> {
        ensure_ssd_tier(lease)?;
        self.inner.fence.validate(lease)?;
        let key = ObjectKey::new(lease, name)?;
        let _io = self.inner.io()?;
        self.inner.fence.validate(lease)?;
        let mut index = self.inner.index()?;
        let Some(entry) = index.entries.get(&key).cloned() else {
            return Ok(None);
        };
        if Instant::now() >= entry.expires_at {
            unlink_entry(
                &mut index,
                &key,
                self.inner.retained_versions.load(Ordering::Acquire) > 0,
            )?;
            return Ok(None);
        }
        index.clock = index.clock.saturating_add(1);
        let tick = index.clock;
        if let Some(current) = index.entries.get_mut(&key) {
            current.last_used = tick;
        }
        Ok(Some(ReadPlan {
            key,
            version: entry.version,
            expires_at: entry.expires_at,
        }))
    }

    pub fn finish_read(&self, plan: ReadPlan) -> Result<Zeroizing<Vec<u8>>> {
        ensure_ssd_tier(&plan.key.lease)?;
        let _io = self.inner.io()?;
        self.inner.fence.validate(&plan.key.lease)?;
        let path = {
            let index = self.inner.index()?;
            read_entry(&index, &plan)?.path.clone()
        };
        let raw = Zeroizing::new(
            fs::read(&path).with_context(|| format!("read SSD object {}", path.display()))?,
        );
        let payload = decode_frame(
            self.inner.encryption_key.as_deref(),
            &plan.key,
            plan.version,
            raw.as_slice(),
        )?;
        let lease = plan.key.lease.clone();
        self.inner
            .fence
            .with_live_lease(&lease, || -> Result<()> {
                let index = self.inner.index()?;
                read_entry(&index, &plan)?;
                Ok(())
            })??;
        Ok(payload)
    }

    pub fn finish_read_if_live(&self, plan: ReadPlan) -> Result<Option<Zeroizing<Vec<u8>>>> {
        ensure_ssd_tier(&plan.key.lease)?;
        let _io = self.inner.io()?;
        self.inner.fence.validate(&plan.key.lease)?;
        let path = {
            let mut index = self.inner.index()?;
            let Some(entry) = index.entries.get(&plan.key).cloned() else {
                return Ok(None);
            };
            if Instant::now() >= entry.expires_at {
                unlink_entry(
                    &mut index,
                    &plan.key,
                    self.inner.retained_versions.load(Ordering::Acquire) > 0,
                )?;
                return Ok(None);
            }
            ensure!(entry.version == plan.version, "stale SSD read version");
            ensure!(entry.expires_at == plan.expires_at, "stale SSD read expiry");
            entry.path
        };
        let raw = match fs::read(&path) {
            Ok(payload) => Zeroizing::new(payload),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let mut index = self.inner.index()?;
                unlink_entry(
                    &mut index,
                    &plan.key,
                    self.inner.retained_versions.load(Ordering::Acquire) > 0,
                )?;
                return Ok(None);
            }
            Err(error) => {
                return Err(error).with_context(|| format!("read SSD object {}", path.display()));
            }
        };
        let payload = decode_frame(
            self.inner.encryption_key.as_deref(),
            &plan.key,
            plan.version,
            raw.as_slice(),
        )?;
        let lease = plan.key.lease.clone();
        let retain = self
            .inner
            .fence
            .with_live_lease(&lease, || -> Result<bool> {
                let mut index = self.inner.index()?;
                let Some(entry) = index.entries.get(&plan.key).cloned() else {
                    return Ok(false);
                };
                if Instant::now() >= entry.expires_at {
                    unlink_entry(
                        &mut index,
                        &plan.key,
                        self.inner.retained_versions.load(Ordering::Acquire) > 0,
                    )?;
                    return Ok(false);
                }
                ensure!(entry.version == plan.version, "stale SSD read version");
                ensure!(entry.expires_at == plan.expires_at, "stale SSD read expiry");
                Ok(true)
            })??;
        if retain { Ok(Some(payload)) } else { Ok(None) }
    }

    pub fn contains(&self, lease: &RunLease, name: &str) -> bool {
        if ensure_ssd_tier(lease).is_err() {
            return false;
        }
        let Ok(key) = ObjectKey::new(lease, name) else {
            return false;
        };
        if self.inner.fence.validate(lease).is_err() {
            return false;
        }
        let Ok(index) = self.inner.index() else {
            return false;
        };
        index
            .entries
            .get(&key)
            .is_some_and(|entry| Instant::now() < entry.expires_at)
    }

    pub fn remove(&self, lease: &RunLease, name: &str) -> Result<bool> {
        ensure_ssd_tier(lease)?;
        let key = ObjectKey::new(lease, name)?;
        let _io = self.inner.io()?;
        self.inner
            .fence
            .with_live_lease(lease, || -> Result<bool> {
                let mut index = self.inner.index()?;
                unlink_entry(
                    &mut index,
                    &key,
                    self.inner.retained_versions.load(Ordering::Acquire) > 0,
                )
            })?
    }

    pub(crate) fn remove_evicted(&self, lease: &RunLease, name: &str) -> Result<bool> {
        let key = ObjectKey::new(lease, name)?;
        let _io = self.inner.io()?;
        let mut index = self.inner.index()?;
        unlink_entry(
            &mut index,
            &key,
            self.inner.retained_versions.load(Ordering::Acquire) > 0,
        )
    }

    pub fn purge_run(&self, scope: &CacheScope) -> Result<usize> {
        let _io = self.inner.io()?;
        self.purge_selected_io_locked(|key| key.lease.scope.same_run(scope))
    }

    pub fn delete_run(&self, identity: &RunIdentity, run_sequence: u64) -> Result<RunAdmission> {
        let scope = CacheScope::from_identity(identity)?;
        let admission = self.inner.fence.delete(identity, run_sequence)?;
        let generation = match &admission {
            RunAdmission::Deleted { generation } => *generation,
            RunAdmission::Live(_) => bail!("run deletion returned a live lease"),
        };
        let _io = self.inner.io()?;
        self.purge_selected_io_locked(|key| {
            key.lease.scope.same_run(&scope)
                && (key.lease.scope.deletion_generation < generation
                    || (key.lease.scope.deletion_generation == generation
                        && key.lease.run_sequence <= run_sequence))
        })?;
        Ok(admission)
    }

    pub fn cleanup_expired(&self) -> Result<usize> {
        let _io = self.inner.io()?;
        let mut index = self.inner.index()?;
        let now = Instant::now();
        let keys = index
            .entries
            .iter()
            .filter(|(_, entry)| entry.expires_at <= now)
            .map(|(key, _)| key.clone())
            .collect::<Vec<_>>();
        let mut removed = 0;
        let mut failures = Vec::new();
        let preserve = self.inner.retained_versions.load(Ordering::Acquire) > 0;
        for key in keys {
            match unlink_entry(&mut index, &key, preserve) {
                Ok(deleted) => removed += usize::from(deleted),
                Err(error) => failures.push(format!("{error:#}")),
            }
        }
        if let Err(error) = cleanup_stale_temps_locked(&self.inner.root, &index) {
            failures.push(format!("{error:#}"));
        }
        if !failures.is_empty() {
            bail!(failures.join("; "));
        }
        Ok(removed)
    }

    pub fn metadata(&self) -> SsdMetadata {
        let index = self
            .inner
            .index
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        SsdMetadata {
            objects: index.entries.len(),
            bytes: index.bytes,
        }
    }

    fn purge_selected_io_locked(&self, selected: impl Fn(&ObjectKey) -> bool) -> Result<usize> {
        let mut index = self.inner.index()?;
        let keys = index
            .entries
            .keys()
            .filter(|key| selected(key))
            .cloned()
            .collect::<Vec<_>>();
        let mut removed = 0;
        let mut failures = Vec::new();
        ensure!(
            self.inner.retained_versions.load(Ordering::Acquire) == 0
                || (keys.is_empty() && !index.delta_log.iter().any(|delta| selected(&delta.key))),
            "cannot erase a run while its SSD state is held for rollback"
        );
        for key in keys {
            match erase_object(&index.entries[&key])
                .and_then(|()| unlink_entry(&mut index, &key, false))
            {
                Ok(deleted) => removed += usize::from(deleted),
                Err(error) => failures.push(format!("{error:#}")),
            }
        }
        if !failures.is_empty() {
            bail!(failures.join("; "));
        }
        Ok(removed)
    }
}

fn erase_object(entry: &Entry) -> Result<()> {
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let mut file = options
        .open(&entry.path)
        .context("open SSD object for erasure")?;
    let check_file = |metadata: fs::Metadata| -> Result<()> {
        ensure!(
            metadata.is_file() && metadata.len() == entry.bytes as u64,
            "SSD object type or size changed"
        );
        #[cfg(unix)]
        ensure!(
            (metadata.dev(), metadata.ino()) == entry.file_id && metadata.nlink() == 1,
            "SSD object replaced or linked"
        );
        Ok(())
    };
    check_file(file.metadata()?)?;
    let mut block = Zeroizing::new(vec![0u8; entry.bytes.min(1 << 20)]);
    let mut remaining = entry.bytes;
    while remaining != 0 {
        let n = remaining.min(block.len());
        file.write_all(&block[..n])?;
        remaining -= n;
    }
    file.sync_data()?;
    file.rewind()?;
    remaining = entry.bytes;
    while remaining != 0 {
        let n = remaining.min(block.len());
        file.read_exact(&mut block[..n])?;
        ensure!(
            block[..n].iter().all(|&b| b == 0),
            "SSD erasure verification failed"
        );
        remaining -= n;
    }
    check_file(fs::symlink_metadata(&entry.path)?)
}

fn cleanup_stale_temps_locked(root: &Path, index: &Index) -> Result<usize> {
    let mut removed = 0;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if !is_temp_artifact(&path) || index.active_temps.contains(&path) {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => {
                removed += 1;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error).with_context(|| format!("remove SSD temp {}", path.display()));
            }
        }
    }
    Ok(removed)
}

fn evict_for_capacity(
    index: &mut Index,
    config: &SsdConfig,
    target: &ObjectKey,
    incoming_bytes: usize,
    preserve_artifact: bool,
    now: Instant,
) -> Result<()> {
    let previous_bytes = index.entries.get(target).map_or(0, |entry| entry.bytes);
    let reserved_bytes = incoming_bytes.saturating_sub(previous_bytes);
    let reserved_slot = usize::from(!index.entries.contains_key(target));
    let pending_bytes = index.pending_bytes.checked_add(reserved_bytes);
    let pending_slots = index.pending_slots.checked_add(reserved_slot);
    if pending_bytes.is_none_or(|total| total > config.max_bytes)
        || pending_slots.is_none_or(|total| total > config.max_entries)
    {
        return Ok(());
    }
    let expired: Vec<ObjectKey> = index
        .entries
        .iter()
        .filter(|(key, entry)| *key != target && entry.expires_at <= now)
        .map(|(key, _)| key.clone())
        .collect();
    for key in expired {
        unlink_entry(index, &key, preserve_artifact)?;
    }
    loop {
        let previous_bytes = index.entries.get(target).map_or(0, |entry| entry.bytes);
        let reserved_bytes = incoming_bytes.saturating_sub(previous_bytes);
        let reserved_slot = usize::from(!index.entries.contains_key(target));
        let projected_bytes = index
            .bytes
            .saturating_add(index.pending_bytes)
            .saturating_add(reserved_bytes);
        let projected_slots = index
            .entries
            .len()
            .saturating_add(index.pending_slots)
            .saturating_add(reserved_slot);
        if projected_bytes <= config.max_bytes && projected_slots <= config.max_entries {
            break;
        }
        let victim = index
            .entries
            .iter()
            .filter(|(key, _)| *key != target)
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key.clone());
        let Some(victim) = victim else {
            break;
        };
        unlink_entry(index, &victim, preserve_artifact)?;
    }
    Ok(())
}

fn frame_aad(key: &ObjectKey, version: u64) -> Vec<u8> {
    let mut aad = Vec::new();
    for part in [
        key.lease.scope.tenant.as_bytes(),
        key.lease.scope.run_id.as_bytes(),
        key.name.as_bytes(),
    ] {
        aad.extend_from_slice(&(part.len() as u64).to_le_bytes());
        aad.extend_from_slice(part);
    }
    if let Some(conversation_id) = &key.lease.scope.conversation_id {
        aad.push(1);
        aad.extend_from_slice(&(conversation_id.len() as u64).to_le_bytes());
        aad.extend_from_slice(conversation_id.as_bytes());
    } else {
        aad.push(0);
    }
    aad.push(key.lease.tier as u8);
    aad.extend_from_slice(&key.lease.scope.deletion_generation.to_le_bytes());
    aad.extend_from_slice(&key.lease.run_sequence.to_le_bytes());
    aad.extend_from_slice(&version.to_le_bytes());
    aad
}

fn encode_frame(
    encryption_key: Option<&[u8; KEY_BYTES]>,
    key: &ObjectKey,
    version: u64,
    payload: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    let (magic, flags, nonce, body) = if let Some(raw_key) = encryption_key {
        let cipher = Aes256Gcm::new_from_slice(raw_key)
            .map_err(|_| anyhow!("invalid SSD encryption key"))?;
        let mut nonce = [0u8; NONCE_BYTES];
        getrandom::getrandom(&mut nonce)
            .map_err(|_| anyhow!("operating system randomness unavailable"))?;
        let mut sealed = Zeroizing::new(Vec::with_capacity(payload.len().saturating_add(16)));
        sealed.extend_from_slice(payload);
        cipher
            .encrypt_in_place(
                GenericArray::from_slice(&nonce),
                &frame_aad(key, version),
                &mut *sealed,
            )
            .map_err(|_| anyhow!("SSD frame encryption failed"))?;
        (VAULT_MAGIC, FLAG_ENCRYPTED, nonce, sealed)
    } else {
        (
            PLAIN_MAGIC,
            FLAG_PLAIN,
            [0u8; NONCE_BYTES],
            Zeroizing::new(payload.to_vec()),
        )
    };
    let mut header_prefix = Vec::with_capacity(20);
    header_prefix.extend_from_slice(&magic);
    header_prefix.extend_from_slice(&flags.to_le_bytes());
    header_prefix.extend_from_slice(&(body.len() as u64).to_le_bytes());
    let checksum = frame_crc32c(&header_prefix, &nonce, body.as_slice());
    let mut framed = Zeroizing::new(Vec::with_capacity(
        FRAME_HEADER_LEN.saturating_add(body.len()),
    ));
    framed.extend_from_slice(&header_prefix);
    framed.extend_from_slice(&checksum.to_le_bytes());
    framed.extend_from_slice(&nonce);
    framed.extend_from_slice(body.as_slice());
    Ok(framed)
}

fn decode_frame(
    encryption_key: Option<&[u8; KEY_BYTES]>,
    key: &ObjectKey,
    version: u64,
    raw: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    ensure!(raw.len() >= FRAME_HEADER_LEN, "SSD frame header truncated");
    let magic: [u8; 8] = raw[0..8].try_into().expect("8 bytes");
    let flags = u32::from_le_bytes(raw[8..12].try_into().expect("4 bytes"));
    let body_len = u64::from_le_bytes(raw[12..20].try_into().expect("8 bytes"));
    let expected_crc = u32::from_le_bytes(raw[20..24].try_into().expect("4 bytes"));
    let nonce: [u8; NONCE_BYTES] = raw[24..36].try_into().expect("12 bytes");
    let body = &raw[FRAME_HEADER_LEN..];
    ensure!(
        body.len() as u64 == body_len,
        "SSD frame payload length mismatch"
    );
    ensure!(
        frame_crc32c(&raw[0..20], &nonce, body) == expected_crc,
        "SSD frame CRC32C checksum mismatch"
    );
    match encryption_key {
        Some(raw_key) => {
            ensure!(
                magic == VAULT_MAGIC && flags == FLAG_ENCRYPTED,
                "SSD frame must be encrypted"
            );
            let cipher = Aes256Gcm::new_from_slice(raw_key)
                .map_err(|_| anyhow!("invalid SSD encryption key"))?;
            let mut plaintext = Zeroizing::new(body.to_vec());
            cipher
                .decrypt_in_place(
                    GenericArray::from_slice(&nonce),
                    &frame_aad(key, version),
                    &mut *plaintext,
                )
                .map_err(|_| anyhow!("SSD frame decryption failed"))?;
            Ok(plaintext)
        }
        None => {
            ensure!(
                magic == PLAIN_MAGIC && flags == FLAG_PLAIN,
                "SSD frame magic or flags mismatch"
            );
            Ok(Zeroizing::new(body.to_vec()))
        }
    }
}

fn validate_config(config: &SsdConfig) -> Result<()> {
    ensure!(config.max_bytes > 0, "SSD max_bytes must be nonzero");
    let enabled = config.max_entries > 0 && !config.max_ttl.is_zero();
    ensure!(
        !enabled || !config.default_ttl.is_zero(),
        "SSD default TTL must be nonzero when enabled"
    );
    Ok(())
}

fn ensure_ssd_tier(lease: &RunLease) -> Result<()> {
    ensure!(
        matches!(lease.tier, LeaseTier::Unbound | LeaseTier::Standard),
        "lease tier is forbidden for SSD"
    );
    Ok(())
}

#[cfg(unix)]
fn set_root_permissions(root: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(root, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("set SSD root permissions {}", root.display()))
}

#[cfg(not(unix))]
fn set_root_permissions(_root: &Path) -> Result<()> {
    Ok(())
}

#[cfg(unix)]
fn set_temp_permissions(file: &File) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .context("set SSD temp permissions")
}

#[cfg(not(unix))]
fn set_temp_permissions(_file: &File) -> Result<()> {
    Ok(())
}

fn temp_open_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        options.mode(0o600);
    }
    options
}

fn is_temp_artifact(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.to_string_lossy().contains(".tmp-"))
}

fn is_final_artifact(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.to_string_lossy() == "ssd")
}

fn reconcile_startup(root: &Path) -> Result<()> {
    for entry in fs::read_dir(root).with_context(|| format!("scan SSD root {}", root.display()))? {
        let entry = entry.with_context(|| format!("scan SSD root {}", root.display()))?;
        let path = entry.path();
        if !is_final_artifact(&path) && !is_temp_artifact(&path) {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("reconcile SSD artifact {}", path.display()));
            }
        }
    }
    Ok(())
}

fn hashed_path(root: &Path, key: &ObjectKey) -> PathBuf {
    let generation = key.lease.scope.deletion_generation.to_le_bytes();
    let sequence = key.lease.run_sequence.to_le_bytes();
    let conversation = key.lease.scope.conversation_id.as_deref().unwrap_or("");
    let parts = [
        key.lease.scope.tenant.as_bytes(),
        key.lease.scope.run_id.as_bytes(),
        conversation.as_bytes(),
        &generation,
        &sequence,
        key.name.as_bytes(),
    ];
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    root.join(format!("{:x}.ssd", hasher.finalize()))
}

fn versioned_hashed_path(root: &Path, key: &ObjectKey, version: u64) -> PathBuf {
    let base = hashed_path(root, key);
    let stem = base
        .file_stem()
        .map(|stem| stem.to_string_lossy())
        .unwrap_or_default();
    root.join(format!("{stem}-{version}.ssd"))
}

fn live_entry<'a>(index: &'a Index, key: &ObjectKey) -> Result<&'a Entry> {
    let entry = index
        .entries
        .get(key)
        .ok_or_else(|| anyhow!("SSD object not found"))?;
    ensure!(Instant::now() < entry.expires_at, "SSD object expired");
    Ok(entry)
}

fn read_entry<'a>(index: &'a Index, plan: &ReadPlan) -> Result<&'a Entry> {
    let entry = live_entry(index, &plan.key)?;
    ensure!(entry.version == plan.version, "stale SSD read version");
    ensure!(entry.expires_at == plan.expires_at, "stale SSD read expiry");
    Ok(entry)
}

fn remove_artifact(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("unlink SSD object {}", path.display())),
    }
}

fn unlink_entry(index: &mut Index, key: &ObjectKey, preserve_artifact: bool) -> Result<bool> {
    let Some(entry) = index.entries.get(key).cloned() else {
        return Ok(false);
    };
    let total_bytes = index
        .bytes
        .checked_sub(entry.bytes)
        .ok_or_else(|| anyhow!("SSD byte accounting underflow"))?;
    if !preserve_artifact {
        remove_artifact(&entry.path)?;
    }
    index.remove_entry(key, total_bytes, preserve_artifact);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::CacheTier;

    #[test]
    fn rollback_removes_intermediate_versioned_artifacts() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let fence = RunFence::new();
        let identity = RunIdentity {
            tenant: "tenant".into(),
            run_id: Some("run".into()),
            conversation_id: None,
            deletion_generation_ticket: 0,
            expected_run_sequence: None,
            no_store: false,
        };
        let RunAdmission::Live(lease) = fence.admit_with_tier(&identity, 1, CacheTier::Standard)?
        else {
            panic!("expected live lease")
        };
        let ssd = SsdTier::new(
            temp.path(),
            SsdConfig {
                max_bytes: 4096,
                max_entries: 8,
                max_ttl: Duration::from_secs(60),
                default_ttl: Duration::from_secs(30),
            },
            fence,
        )?;
        let plan = ssd
            .begin_spill(&lease, "object", b"old", Duration::ZERO)?
            .unwrap();
        ssd.finish_spill(plan)?;
        let baseline = ssd.snapshot()?;
        assert!(ssd.purge_run(&lease.scope).is_err());
        for payload in [b"first".as_slice(), b"second"] {
            let plan = ssd
                .begin_spill(&lease, "object", payload, Duration::ZERO)?
                .unwrap();
            ssd.finish_spill(plan)?;
        }
        let expected = ssd.snapshot()?;
        ssd.rollback_snapshot(baseline, expected)?;
        let read = ssd.begin_read(&lease, "object")?;
        assert_eq!(ssd.finish_read(read)?.as_slice(), b"old");
        let artifacts = std::fs::read_dir(temp.path())?.count();
        assert_eq!(artifacts, 1);
        let baseline = ssd.snapshot()?;
        for payload in [b"first".as_slice(), b"second"] {
            let plan = ssd
                .begin_spill(&lease, "object", payload, Duration::ZERO)?
                .unwrap();
            ssd.finish_spill(plan)?;
        }
        let expected = ssd.snapshot()?;
        ssd.validate_snapshot(&expected)?;
        drop(expected);
        ssd.commit_snapshot(baseline);
        let read = ssd.begin_read(&lease, "object")?;
        assert_eq!(ssd.finish_read(read)?.as_slice(), b"second");
        let artifacts = std::fs::read_dir(temp.path())?.count();
        assert_eq!(artifacts, 1);
        Ok(())
    }
}
