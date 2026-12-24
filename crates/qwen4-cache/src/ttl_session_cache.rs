use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use zeroize::Zeroize;

use crate::run_fence::{RunDeletionFence, RunGeneration};

pub const DEFAULT_EPHEMERAL_TTL: Duration = Duration::from_secs(300);
pub const DEFAULT_MAX_TTL: Duration = Duration::from_secs(24 * 3600);
pub const DEFAULT_SSD_BUDGET_BYTES: usize = 16 * 1024 * 1024 * 1024;
pub const CHECKPOINT_CHUNK_TOKENS: usize = 1024;
pub const TENANT_STATIC_PREFIX_RUN_ID: &str = "__tenant_prefix__";

const CHECKPOINT_FILE_EXT: &str = ".q4ckpt";
const CHECKPOINT_TMP_EXT: &str = ".q4ckpt.tmp";
const CHECKPOINT_INDEX_FILE: &str = "q4ckpt_index.q4idx";
const CHECKPOINT_INDEX_TMP_EXT: &str = ".q4idx.tmp";
const CHECKPOINT_INDEX_MAGIC: [u8; 8] = *b"Q4IDX001";
const CHECKPOINT_INDEX_HEADER_BYTES: usize = 8 + 8 + 8 + 4;
const CHECKPOINT_FILE_MAGIC: [u8; 8] = *b"Q4CKPT02";
const CHECKPOINT_FILE_HEADER_BYTES: usize = 8 + 8 + 8 + 4 + 32;

static CHECKPOINT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn crc32c(data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            return unsafe { crc32c_aarch64(data) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return unsafe { crc32c_x86_64(data) };
        }
    }
    crc32c_software(data)
}

const fn make_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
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

const CRC32C_TABLE: [u32; 256] = make_crc32c_table();

fn crc32c_software(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64(data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};
    let mut crc = !0u32;
    let (chunks, mut rem) = data.as_chunks::<8>();
    for &chunk in chunks {
        crc = __crc32cd(crc, u64::from_le_bytes(chunk));
    }
    if rem.len() >= 4 {
        let word = u32::from_le_bytes(rem[..4].try_into().unwrap());
        crc = __crc32cw(crc, word);
        rem = &rem[4..];
    }
    if rem.len() >= 2 {
        let half = u16::from_le_bytes(rem[..2].try_into().unwrap());
        crc = __crc32ch(crc, half);
        rem = &rem[2..];
    }
    for &b in rem {
        crc = __crc32cb(crc, b);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_x86_64(data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    let mut crc = !0u64;
    let (chunks, rem) = data.as_chunks::<8>();
    for &chunk in chunks {
        crc = _mm_crc32_u64(crc, u64::from_le_bytes(chunk));
    }
    let mut crc32 = crc as u32;
    for &b in rem {
        crc32 = _mm_crc32_u8(crc32, b);
    }
    !crc32
}

#[derive(Debug, Error)]
pub enum SessionCacheError {
    #[error("session cache I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid session cache input: {0}")]
    InvalidInput(String),
    #[error("corrupted checkpoint file {path}: {reason}")]
    CorruptedCheckpoint { path: PathBuf, reason: String },
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        while !data.is_empty() {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        let pad_len = if self.block_len < 56 {
            56 - self.block_len
        } else {
            120 - self.block_len
        };
        let mut padding = [0u8; 72];
        padding[0] = 0x80;
        padding[pad_len..pad_len + 8].copy_from_slice(&bit_len.to_be_bytes());
        self.update(&padding[..pad_len + 8]);
        let mut out = [0u8; 32];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *chunk = word.to_be_bytes();
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key256(pub [u8; 32]);

impl Key256 {
    pub fn to_hex(&self) -> String {
        self.0.iter().map(|b| format!("{b:02x}")).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheRetentionPolicy {
    ZeroDataRetention,
    EphemeralTtl(Duration),
}

impl CacheRetentionPolicy {
    pub fn from_client(zero_data_retention: bool, requested_ttl: Option<Duration>) -> Self {
        if zero_data_retention {
            Self::ZeroDataRetention
        } else {
            Self::EphemeralTtl(requested_ttl.unwrap_or(DEFAULT_EPHEMERAL_TTL))
        }
    }

    pub fn clamped_ttl(self, max_ttl: Duration) -> Option<Duration> {
        match self {
            Self::ZeroDataRetention => None,
            Self::EphemeralTtl(ttl) if ttl.is_zero() => None,
            Self::EphemeralTtl(ttl) => Some(ttl.min(max_ttl)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    HostRam,
    Ssd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutOutcome {
    SkippedZeroDataRetention,
    Stored(Tier),
    Dropped,
    SkippedDeletedRun,
}

#[derive(Debug, Clone, Copy)]
pub struct PrefixKeyInput<'a> {
    pub tenant_salt: &'a [u8],
    pub weights_fingerprint: u64,
    pub token_ids: &'a [i32],
    pub image_hashes: &'a [(usize, [u8; 32])],
    pub mrope_positions: &'a [[i32; 3]],
}

impl PrefixKeyInput<'_> {
    pub fn validate(&self) -> Result<(), SessionCacheError> {
        let n = self.token_ids.len();
        if !self.mrope_positions.is_empty() && self.mrope_positions.len() != n {
            return Err(SessionCacheError::InvalidInput(format!(
                "mrope_positions has {} entries for {n} tokens",
                self.mrope_positions.len()
            )));
        }
        let mut prev: Option<usize> = None;
        for &(pos, _) in self.image_hashes {
            if pos >= n || prev.is_some_and(|p| pos <= p) {
                return Err(SessionCacheError::InvalidInput(format!(
                    "image position {pos} is out of range or not strictly increasing"
                )));
            }
            prev = Some(pos);
        }
        Ok(())
    }

    pub fn key(&self) -> Result<Key256, SessionCacheError> {
        let keys = self.keys_at(&[self.token_ids.len()])?;
        keys[0].ok_or_else(|| SessionCacheError::InvalidInput("unreachable depth".into()))
    }

    fn token_record(&self, pos: usize, image: bool) -> [u8; 17] {
        let implied = i32::try_from(pos).unwrap_or(i32::MAX);
        let [t, h, w] = self.mrope_positions.get(pos).copied().unwrap_or([implied; 3]);
        let mut record = [0; 17];
        for (dst, value) in record.as_chunks_mut::<4>().0.iter_mut().zip([self.token_ids[pos], t, h, w]) {
            *dst = value.to_le_bytes();
        }
        record[16] = u8::from(image);
        record
    }

    pub fn keys_at(&self, depths: &[usize]) -> Result<Vec<Option<Key256>>, SessionCacheError> {
        use sha2::Digest;

        self.validate()?;
        let mut order: Vec<usize> = (0..depths.len()).collect();
        order.sort_by_key(|&i| depths[i]);
        let mut out = vec![None; depths.len()];

        let mut h = sha2::Sha256::new();
        h.update(b"perence.q4.prefix.v1\0");
        h.update((self.tenant_salt.len() as u64).to_le_bytes());
        h.update(self.tenant_salt);
        h.update(self.weights_fingerprint.to_le_bytes());

        let mut images = self.image_hashes.iter().peekable();
        let mut pos = 0usize;
        for i in order {
            let depth = depths[i];
            if depth > self.token_ids.len() {
                break;
            }
            while pos < depth {
                let image = images.next_if(|(p, _)| *p == pos);
                h.update(self.token_record(pos, image.is_some()));
                if let Some((_, hash)) = image {
                    h.update(hash);
                }
                pos += 1;
            }
            let mut fin = h.clone();
            fin.update((depth as u64).to_le_bytes());
            out[i] = Some(Key256(fin.finalize().into()));
        }
        Ok(out)
    }
}

pub fn plan_checkpoint_depths(turn_boundaries: &[usize], seq_len: usize) -> Vec<usize> {
    let mut depths: Vec<usize> = turn_boundaries
        .iter()
        .copied()
        .filter(|&d| d > 0 && d <= seq_len)
        .chain((1..=seq_len / CHECKPOINT_CHUNK_TOKENS).map(|c| c * CHECKPOINT_CHUNK_TOKENS))
        .collect();
    depths.sort_unstable();
    depths.dedup();
    depths
}

fn is_expired(expires_at: SystemTime, now: SystemTime) -> bool {
    now >= expires_at
}

fn unix_millis(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct CheckpointStoreConfig {
    pub ram_budget_bytes: usize,
    pub ssd_dir: Option<PathBuf>,
    pub max_ttl: Duration,
}

pub struct CheckpointPut<'a> {
    pub tenant_id: &'a str,
    pub run_id: &'a str,
    pub prefix: &'a PrefixKeyInput<'a>,
    pub depth: usize,
    pub payload: &'a [u8],
    pub deletion_fence: Option<(&'a RunDeletionFence, RunGeneration)>,
}

#[derive(Debug, Clone)]
pub struct CheckpointHit {
    pub depth: usize,
    pub prefix_key: Key256,
    pub tier: Tier,
    pub payload: Arc<[u8]>,
}

#[derive(Debug, Clone)]
pub struct PendingSsdSpill {
    pub id: Key256,
    pub version: u64,
    pub dir: PathBuf,
    pub expires_at: SystemTime,
    pub prefix_key: Key256,
    pub payload: Arc<[u8]>,
}

#[derive(Debug, Clone)]
pub struct CompletedSsdSpill {
    pub id: Key256,
    pub version: u64,
    pub path: PathBuf,
    pub len: usize,
}

#[derive(Debug, Clone)]
pub struct PendingSsdRead {
    pub id: Key256,
    pub path: PathBuf,
    pub expected_len: usize,
    pub depth: usize,
    pub prefix_key: Key256,
    pub now: SystemTime,
}

#[derive(Debug, Clone)]
pub enum LookupStep {
    Hit(CheckpointHit),
    NeedSsdRead(PendingSsdRead),
}

#[derive(Debug)]
enum Residence {
    Ram(Arc<[u8]>),
    Ssd { path: PathBuf, len: usize },
}

#[derive(Debug)]
struct CheckpointEntry {
    tenant_id: String,
    run_id: String,
    depth: usize,
    prefix_key: Key256,
    expires_at: SystemTime,
    last_access: u64,
    version: u64,
    residence: Residence,
}

#[derive(Debug)]
struct PendingUnlink {
    tenant_id: String,
    run_id: String,
    path: PathBuf,
    len: usize,
}

#[derive(Debug)]
pub struct ConversationCheckpointStore {
    config: CheckpointStoreConfig,
    persist_across_restart: bool,
    ssd_budget_bytes: usize,
    entries: HashMap<Key256, CheckpointEntry>,
    pending_unlinks: HashMap<Key256, PendingUnlink>,
    ram_bytes: usize,
    ssd_bytes: usize,
    tick: u64,
}

impl ConversationCheckpointStore {
    pub fn new(config: CheckpointStoreConfig) -> Result<Self, SessionCacheError> {
        Self::open_with_persistence(config, false)
    }

    pub fn open_with_persistence(
        config: CheckpointStoreConfig,
        persist_across_restart: bool,
    ) -> Result<Self, SessionCacheError> {
        if let Some(dir) = &config.ssd_dir {
            create_private_dir(dir)?;
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let name = entry.file_name();
                let name = name.to_string_lossy();
                let remove_ckpt = !persist_across_restart && name.ends_with(CHECKPOINT_FILE_EXT);
                let remove_idx = !persist_across_restart && name == CHECKPOINT_INDEX_FILE;
                if remove_ckpt
                    || remove_idx
                    || name.ends_with(CHECKPOINT_TMP_EXT)
                    || name.ends_with(CHECKPOINT_INDEX_TMP_EXT)
                {
                    fs::remove_file(entry.path())?;
                }
            }
        }
        let mut store = Self {
            config,
            persist_across_restart,
            ssd_budget_bytes: DEFAULT_SSD_BUDGET_BYTES,
            entries: HashMap::new(),
            pending_unlinks: HashMap::new(),
            ram_bytes: 0,
            ssd_bytes: 0,
            tick: 0,
        };
        if persist_across_restart
            && let Some(dir) = store.config.ssd_dir.clone()
        {
            store.load_index(&dir, SystemTime::now())?;
        }
        Ok(store)
    }

    pub fn with_ssd_budget_bytes(mut self, ssd_budget_bytes: usize) -> Self {
        self.ssd_budget_bytes = ssd_budget_bytes;
        self
    }

    pub fn set_ssd_budget_bytes(&mut self, ssd_budget_bytes: usize) {
        self.ssd_budget_bytes = ssd_budget_bytes;
    }

    pub fn ssd_budget_bytes(&self) -> usize {
        self.ssd_budget_bytes
    }

    pub fn ram_bytes(&self) -> usize {
        self.ram_bytes
    }

    pub fn ssd_bytes(&self) -> usize {
        self.ssd_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn put_checkpoint(
        &mut self,
        policy: CacheRetentionPolicy,
        put: CheckpointPut<'_>,
        now: SystemTime,
    ) -> Result<PutOutcome, SessionCacheError> {
        let Some(ttl) = policy.clamped_ttl(self.config.max_ttl) else {
            return Ok(PutOutcome::SkippedZeroDataRetention);
        };
        if put.tenant_id.is_empty() || put.run_id.is_empty() {
            return Err(SessionCacheError::InvalidInput(
                "tenant_id and run_id must not be empty".into(),
            ));
        }
        if put.depth == 0 {
            return Err(SessionCacheError::InvalidInput(
                "checkpoint depth must be at least 1 token".into(),
            ));
        }
        let prefix_key = put.prefix.keys_at(&[put.depth])?[0].ok_or_else(|| {
            SessionCacheError::InvalidInput(format!(
                "checkpoint depth {} exceeds prompt length {}",
                put.depth,
                put.prefix.token_ids.len()
            ))
        })?;
        if put
            .deletion_fence
            .is_some_and(|(fence, generation)| !fence.admits(put.tenant_id, put.run_id, generation))
        {
            return Ok(PutOutcome::SkippedDeletedRun);
        }
        let id = entry_id(put.tenant_id, put.run_id, &prefix_key);
        self.remove_entry(&id)?;

        let expires_at = now + ttl;
        let version = self.next_tick();
        let residence = if put.payload.len() <= self.config.ram_budget_bytes {
            self.ram_bytes += put.payload.len();
            Residence::Ram(Arc::from(put.payload))
        } else if let Some(dir) = &self.config.ssd_dir {
            if put.payload.len() > self.ssd_budget_bytes {
                return Ok(PutOutcome::Dropped);
            }
            let path =
                write_checkpoint_file(dir, &id, version, &prefix_key, expires_at, put.payload)?;
            self.ssd_bytes += put.payload.len();
            Residence::Ssd {
                path,
                len: put.payload.len(),
            }
        } else {
            return Ok(PutOutcome::Dropped);
        };
        let tier = match residence {
            Residence::Ram(_) => Tier::HostRam,
            Residence::Ssd { .. } => Tier::Ssd,
        };
        let last_access = self.next_tick();
        self.entries.insert(
            id,
            CheckpointEntry {
                tenant_id: put.tenant_id.to_owned(),
                run_id: put.run_id.to_owned(),
                depth: put.depth,
                prefix_key,
                expires_at,
                last_access,
                version,
                residence,
            },
        );
        let ssd_before = self.ssd_bytes;
        self.spill_ram_overflow()?;
        self.evict_ssd_overflow()?;
        if self.persist_across_restart && (self.ssd_bytes != ssd_before || matches!(tier, Tier::Ssd))
        {
            self.save_index()?;
        }
        Ok(PutOutcome::Stored(tier))
    }
}

#[derive(Debug, Clone)]
pub struct PreencodedCheckpoint {
    pub prefix_key: Key256,
    pub payload: Arc<[u8]>,
}

#[derive(Debug)]
pub struct PreencodedCheckpointPut<'a> {
    pub tenant_id: &'a str,
    pub run_id: &'a str,
    pub depth: usize,
    pub pre: PreencodedCheckpoint,
    pub deletion_fence: Option<(&'a RunDeletionFence, RunGeneration)>,
}

impl ConversationCheckpointStore {
    pub fn prepare_checkpoint_off_lock(
        prefix: &PrefixKeyInput<'_>,
        depth: usize,
        payload: Vec<u8>,
    ) -> Result<PreencodedCheckpoint, SessionCacheError> {
        if depth == 0 {
            return Err(SessionCacheError::InvalidInput(
                "checkpoint depth must be at least 1 token".into(),
            ));
        }
        let prefix_key = prefix.keys_at(&[depth])?[0].ok_or_else(|| {
            SessionCacheError::InvalidInput(format!(
                "checkpoint depth {} exceeds prompt length {}",
                depth,
                prefix.token_ids.len()
            ))
        })?;
        Ok(PreencodedCheckpoint {
            prefix_key,
            payload: Arc::from(payload),
        })
    }

    pub fn put_preencoded_checkpoint_no_io(
        &mut self,
        policy: CacheRetentionPolicy,
        put: PreencodedCheckpointPut<'_>,
        now: SystemTime,
    ) -> Result<(PutOutcome, Vec<PendingSsdSpill>), SessionCacheError> {
        let Some(ttl) = policy.clamped_ttl(self.config.max_ttl) else {
            return Ok((PutOutcome::SkippedZeroDataRetention, Vec::new()));
        };
        if put.tenant_id.is_empty() || put.run_id.is_empty() {
            return Err(SessionCacheError::InvalidInput(
                "tenant_id and run_id must not be empty".into(),
            ));
        }
        if put.depth == 0 {
            return Err(SessionCacheError::InvalidInput(
                "checkpoint depth must be at least 1 token".into(),
            ));
        }
        if put
            .deletion_fence
            .is_some_and(|(fence, generation)| !fence.admits(put.tenant_id, put.run_id, generation))
        {
            return Ok((PutOutcome::SkippedDeletedRun, Vec::new()));
        }
        let prefix_key = put.pre.prefix_key;
        let id = entry_id(put.tenant_id, put.run_id, &prefix_key);
        self.remove_entry(&id)?;

        let expires_at = now + ttl;
        let payload_arc = put.pre.payload;
        let mut spills = Vec::new();
        let tier = if payload_arc.len() <= self.config.ram_budget_bytes {
            self.ram_bytes += payload_arc.len();
            let last_access = self.next_tick();
            let version = self.next_tick();
            self.entries.insert(
                id,
                CheckpointEntry {
                    tenant_id: put.tenant_id.to_owned(),
                    run_id: put.run_id.to_owned(),
                    depth: put.depth,
                    prefix_key,
                    expires_at,
                    last_access,
                    version,
                    residence: Residence::Ram(payload_arc),
                },
            );
            let mut ram_over = self.ram_bytes.saturating_sub(self.config.ram_budget_bytes);
            if ram_over > 0 {
                if let Some(dir) = self.config.ssd_dir.clone() {
                    let mut ram_candidates: Vec<(u64, Key256, usize)> = self
                        .entries
                        .iter()
                        .filter_map(|(&eid, e)| match &e.residence {
                            Residence::Ram(b) if eid != id => Some((e.last_access, eid, b.len())),
                            _ => None,
                        })
                        .collect();
                    ram_candidates.sort_unstable_by_key(|&(access, _, _)| access);
                    for (_, eid, len) in ram_candidates {
                        if ram_over == 0 {
                            break;
                        }
                        if len > self.ssd_budget_bytes {
                            let _ = self.remove_entry(&eid);
                            ram_over = ram_over.saturating_sub(len);
                            continue;
                        }
                        if let Some(entry) = self.entries.get(&eid)
                            && let Residence::Ram(bytes) = &entry.residence
                        {
                            spills.push(PendingSsdSpill {
                                id: eid,
                                version: entry.version,
                                dir: dir.clone(),
                                expires_at: entry.expires_at,
                                prefix_key: entry.prefix_key,
                                payload: Arc::clone(bytes),
                            });
                            ram_over = ram_over.saturating_sub(len);
                        }
                    }
                } else {
                    self.spill_ram_overflow()?;
                }
            }
            Tier::HostRam
        } else if let Some(dir) = self.config.ssd_dir.clone() {
            if payload_arc.len() > self.ssd_budget_bytes {
                return Ok((PutOutcome::Dropped, Vec::new()));
            }
            let last_access = self.next_tick();
            let version = self.next_tick();
            self.ram_bytes += payload_arc.len();
            self.entries.insert(
                id,
                CheckpointEntry {
                    tenant_id: put.tenant_id.to_owned(),
                    run_id: put.run_id.to_owned(),
                    depth: put.depth,
                    prefix_key,
                    expires_at,
                    last_access,
                    version,
                    residence: Residence::Ram(Arc::clone(&payload_arc)),
                },
            );
            spills.push(PendingSsdSpill {
                id,
                version,
                dir,
                expires_at,
                prefix_key,
                payload: payload_arc,
            });
            Tier::Ssd
        } else {
            return Ok((PutOutcome::Dropped, Vec::new()));
        };
        Ok((PutOutcome::Stored(tier), spills))
    }

    pub fn put_checkpoint_no_io(
        &mut self,
        policy: CacheRetentionPolicy,
        put: CheckpointPut<'_>,
        now: SystemTime,
    ) -> Result<(PutOutcome, Vec<PendingSsdSpill>), SessionCacheError> {
        if policy.clamped_ttl(self.config.max_ttl).is_none() {
            return Ok((PutOutcome::SkippedZeroDataRetention, Vec::new()));
        }
        if put.tenant_id.is_empty() || put.run_id.is_empty() {
            return Err(SessionCacheError::InvalidInput(
                "tenant_id and run_id must not be empty".into(),
            ));
        }
        let pre = Self::prepare_checkpoint_off_lock(put.prefix, put.depth, put.payload.to_vec())?;
        self.put_preencoded_checkpoint_no_io(
            policy,
            PreencodedCheckpointPut {
                tenant_id: put.tenant_id,
                run_id: put.run_id,
                depth: put.depth,
                pre,
                deletion_fence: put.deletion_fence,
            },
            now,
        )
    }

    pub fn execute_ssd_spill(spill: &PendingSsdSpill) -> Result<CompletedSsdSpill, SessionCacheError> {
        let path = write_checkpoint_file(
            &spill.dir,
            &spill.id,
            spill.version,
            &spill.prefix_key,
            spill.expires_at,
            &spill.payload,
        )?;
        Ok(CompletedSsdSpill {
            id: spill.id,
            version: spill.version,
            path,
            len: spill.payload.len(),
        })
    }

    pub fn commit_ssd_spill(
        &mut self,
        completed: CompletedSsdSpill,
    ) -> Result<bool, SessionCacheError> {
        let ssd_before = self.ssd_bytes;
        let committed = if let Some(entry) = self.entries.get_mut(&completed.id) {
            match &entry.residence {
                Residence::Ram(bytes)
                    if entry.version == completed.version && bytes.len() == completed.len =>
                {
                    entry.residence = Residence::Ssd {
                        path: completed.path,
                        len: completed.len,
                    };
                    self.ram_bytes = self.ram_bytes.saturating_sub(completed.len);
                    self.ssd_bytes += completed.len;
                    true
                }
                _ => {
                    let _ = fs::remove_file(&completed.path);
                    false
                }
            }
        } else {
            let _ = fs::remove_file(&completed.path);
            false
        };
        self.evict_ssd_overflow()?;
        if self.persist_across_restart && (committed || self.ssd_bytes != ssd_before) {
            self.save_index()?;
        }
        Ok(committed)
    }

    pub fn abort_ssd_spill(&mut self, spill: &PendingSsdSpill) -> Result<(), SessionCacheError> {
        if self.ram_bytes > self.config.ram_budget_bytes
            && self
                .entries
                .get(&spill.id)
                .is_some_and(|e| e.version == spill.version && matches!(e.residence, Residence::Ram(_)))
        {
            self.remove_entry(&spill.id)?;
        }
        Ok(())
    }

    pub fn lookup_best_no_io(
        &mut self,
        tenant_id: &str,
        run_id: &str,
        prefix: &PrefixKeyInput<'_>,
        now: SystemTime,
    ) -> Result<Option<LookupStep>, SessionCacheError> {
        let Some(id) = self.deepest_match(tenant_id, &request_runs(run_id), prefix, now)? else {
            return Ok(None);
        };
        let tick = self.next_tick();
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or_else(|| SessionCacheError::InvalidInput("checkpoint entry vanished".into()))?;
        entry.last_access = tick;
        match &entry.residence {
            Residence::Ram(bytes) => Ok(Some(LookupStep::Hit(CheckpointHit {
                depth: entry.depth,
                prefix_key: entry.prefix_key,
                tier: Tier::HostRam,
                payload: Arc::clone(bytes),
            }))),
            Residence::Ssd { path, len } => Ok(Some(LookupStep::NeedSsdRead(PendingSsdRead {
                id,
                path: path.clone(),
                expected_len: *len,
                depth: entry.depth,
                prefix_key: entry.prefix_key,
                now,
            }))),
        }
    }

    pub fn execute_ssd_read(pending: &PendingSsdRead) -> Result<CheckpointHit, SessionCacheError> {
        let payload = read_checkpoint_file(
            &pending.path,
            &pending.id,
            &pending.prefix_key,
            pending.expected_len,
            pending.now,
        )?;
        Ok(CheckpointHit {
            depth: pending.depth,
            prefix_key: pending.prefix_key,
            tier: Tier::Ssd,
            payload,
        })
    }

    pub fn execute_ssd_read_into(
        pending: &PendingSsdRead,
        buffer: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<bool, SessionCacheError> {
        let dst = buffer.get_mut(..pending.expected_len).ok_or_else(|| {
            SessionCacheError::InvalidInput("checkpoint destination too small".into())
        })?;
        let result = (|| {
            if cancelled() {
                return Ok(false);
            }
            let mut file = File::open(&pending.path)?;
            let file_len = file.metadata()?.len();
            read_checkpoint_into(
                &mut file, file_len, &pending.path, (&pending.id, &pending.prefix_key),
                (pending.expected_len, pending.now), |_| &mut *dst, cancelled,
            )
        })();
        if !matches!(result, Ok(true)) {
            dst.zeroize();
        }
        result
    }

    pub fn lookup_deepest(
        &mut self,
        tenant_id: &str,
        run_id: &str,
        prefix: &PrefixKeyInput<'_>,
        now: SystemTime,
    ) -> Result<Option<CheckpointHit>, SessionCacheError> {
        match self.deepest_match(tenant_id, &[run_id], prefix, now)? {
            Some(id) => self.read_hit(&id, now).map(Some),
            None => Ok(None),
        }
    }

    fn deepest_match(
        &self,
        tenant_id: &str,
        runs: &[&str],
        prefix: &PrefixKeyInput<'_>,
        now: SystemTime,
    ) -> Result<Option<Key256>, SessionCacheError> {
        let mut candidates: Vec<(usize, usize, Key256)> = self
            .entries
            .iter()
            .filter(|(_, e)| {
                e.tenant_id == tenant_id
                    && e.depth <= prefix.token_ids.len()
                    && !is_expired(e.expires_at, now)
            })
            .filter_map(|(id, e)| {
                let rank = runs.iter().position(|r| *r == e.run_id)?;
                Some((e.depth, rank, *id))
            })
            .collect();
        if candidates.is_empty() {
            return Ok(None);
        }
        candidates.sort_unstable_by_key(|&(depth, rank, _)| (std::cmp::Reverse(depth), rank));
        let depths: Vec<usize> = candidates.iter().map(|&(depth, _, _)| depth).collect();
        let keys = prefix.keys_at(&depths)?;
        Ok(candidates
            .into_iter()
            .zip(keys)
            .find(|((_, _, id), key)| Some(self.entries[id].prefix_key) == *key)
            .map(|((_, _, id), _)| id))
    }

    fn read_hit(
        &mut self,
        id: &Key256,
        now: SystemTime,
    ) -> Result<CheckpointHit, SessionCacheError> {
        let tick = self.next_tick();
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| SessionCacheError::InvalidInput("checkpoint entry vanished".into()))?;
        let (payload, tier) = match &entry.residence {
            Residence::Ram(bytes) => (Arc::clone(bytes), Tier::HostRam),
            Residence::Ssd { path, len } => (
                read_checkpoint_file(
                    path,
                    id,
                    &entry.prefix_key,
                    *len,
                    now,
                )?,
                Tier::Ssd,
            ),
        };
        entry.last_access = tick;
        Ok(CheckpointHit {
            depth: entry.depth,
            prefix_key: entry.prefix_key,
            tier,
            payload,
        })
    }

    pub fn evict_expired(&mut self, now: SystemTime) -> Result<usize, SessionCacheError> {
        let mut ids: Vec<Key256> = self
            .entries
            .iter()
            .filter(|(_, e)| is_expired(e.expires_at, now))
            .map(|(id, _)| *id)
            .collect();
        ids.extend(self.pending_unlinks.keys().copied());
        self.remove_all(&ids)
    }

    pub fn evict_run(&mut self, tenant_id: &str, run_id: &str) -> Result<usize, SessionCacheError> {
        let mut ids: Vec<Key256> = self
            .entries
            .iter()
            .filter(|(_, e)| e.tenant_id == tenant_id && e.run_id == run_id)
            .map(|(id, _)| *id)
            .collect();
        for id in &ids {
            if let Some(CheckpointEntry {
                residence: Residence::Ram(bytes),
                ..
            }) = self.entries.get_mut(id)
                && let Some(unshared) = Arc::get_mut(bytes)
            {
                unshared.zeroize();
            }
        }
        ids.extend(
            self.pending_unlinks
                .iter()
                .filter(|(_, p)| p.tenant_id == tenant_id && p.run_id == run_id)
                .map(|(id, _)| *id),
        );
        self.remove_all(&ids)
    }

    pub fn deepest_depth_for_request(
        &self,
        tenant_id: &str,
        run_id: &str,
        prefix: &PrefixKeyInput<'_>,
        now: SystemTime,
    ) -> Result<Option<usize>, SessionCacheError> {
        Ok(self
            .deepest_match(tenant_id, &request_runs(run_id), prefix, now)?
            .map(|id| self.entries[&id].depth))
    }

    pub fn lookup_best_for_request(
        &mut self,
        tenant_id: &str,
        run_id: &str,
        prefix: &PrefixKeyInput<'_>,
        now: SystemTime,
    ) -> Result<Option<CheckpointHit>, SessionCacheError> {
        match self.deepest_match(tenant_id, &request_runs(run_id), prefix, now)? {
            Some(id) => self.read_hit(&id, now).map(Some),
            None => Ok(None),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn remove_all(&mut self, ids: &[Key256]) -> Result<usize, SessionCacheError> {
        let ssd_before = self.ssd_bytes;
        let mut first_err = None;
        for id in ids {
            if let Err(err) = self.remove_entry(id) {
                first_err.get_or_insert(err);
            }
        }
        if self.persist_across_restart && self.ssd_bytes != ssd_before
            && let Err(err) = self.save_index()
        {
            first_err.get_or_insert(err);
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(ids.len()),
        }
    }

    pub fn flush_index(&self) -> Result<(), SessionCacheError> {
        self.save_index()
    }

    fn flush_ram_to_ssd(&mut self, now: SystemTime) -> Result<usize, SessionCacheError> {
        if !self.persist_across_restart {
            return Ok(0);
        }
        let Some(dir) = self.config.ssd_dir.clone() else {
            return Ok(0);
        };
        let expired: Vec<Key256> = self
            .entries
            .iter()
            .filter(|(_, e)| is_expired(e.expires_at, now))
            .map(|(id, _)| *id)
            .collect();
        for id in expired {
            let _ = self.remove_entry(&id);
        }
        let mut ram_candidates: Vec<(u64, Key256, usize)> = self
            .entries
            .iter()
            .filter_map(|(&id, e)| match &e.residence {
                Residence::Ram(bytes) => Some((e.last_access, id, bytes.len())),
                Residence::Ssd { .. } => None,
            })
            .collect();
        ram_candidates.sort_unstable_by_key(|&(access, _, _)| std::cmp::Reverse(access));
        let mut flushed = 0usize;
        let mut first_err = None;
        for (ram_access, id, len) in ram_candidates {
            if len > self.ssd_budget_bytes {
                continue;
            }
            while self.ssd_bytes.saturating_add(len) > self.ssd_budget_bytes {
                let oldest_ssd = self
                    .entries
                    .iter()
                    .filter_map(|(&eid, e)| match e.residence {
                        Residence::Ssd { .. } => Some((e.last_access, eid)),
                        Residence::Ram(_) => None,
                    })
                    .min_by_key(|&(access, _)| access);
                match oldest_ssd {
                    Some((ssd_access, ssd_id)) if ssd_access < ram_access => {
                        if let Err(err) = self.remove_entry(&ssd_id) {
                            first_err.get_or_insert(err);
                            break;
                        }
                    }
                    _ => break,
                }
            }
            if self.ssd_bytes.saturating_add(len) > self.ssd_budget_bytes {
                continue;
            }
            let Some((version, prefix_key, expires_at, payload)) =
                self.entries.get(&id).and_then(|e| match &e.residence {
                    Residence::Ram(bytes) => {
                        Some((e.version, e.prefix_key, e.expires_at, Arc::clone(bytes)))
                    }
                    Residence::Ssd { .. } => None,
                })
            else {
                continue;
            };
            match write_checkpoint_file(&dir, &id, version, &prefix_key, expires_at, &payload) {
                Ok(path) => {
                    if let Some(entry) = self.entries.get_mut(&id) {
                        entry.residence = Residence::Ssd { path, len };
                        self.ram_bytes = self.ram_bytes.saturating_sub(len);
                        self.ssd_bytes += len;
                        flushed += 1;
                    } else {
                        let _ = fs::remove_file(path);
                    }
                }
                Err(err) => {
                    first_err.get_or_insert(err);
                }
            }
        }
        if let Err(err) = self.save_index() {
            first_err.get_or_insert(err);
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(flushed),
        }
    }

    fn save_index(&self) -> Result<(), SessionCacheError> {
        if !self.persist_across_restart {
            return Ok(());
        }
        let Some(dir) = &self.config.ssd_dir else {
            return Ok(());
        };
        let index_path = dir.join(CHECKPOINT_INDEX_FILE);
        let mut body = Vec::new();
        let mut count = 0u64;
        for (id, entry) in &self.entries {
            let Residence::Ssd { path, len } = &entry.residence else {
                continue;
            };
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let tenant = entry.tenant_id.as_bytes();
            let run = entry.run_id.as_bytes();
            let fname = file_name.as_bytes();
            let (Ok(tl), Ok(rl), Ok(fl)) = (
                u32::try_from(tenant.len()),
                u32::try_from(run.len()),
                u32::try_from(fname.len()),
            ) else {
                continue;
            };
            body.extend_from_slice(&id.0);
            body.extend_from_slice(&entry.prefix_key.0);
            body.extend_from_slice(&(entry.depth as u64).to_le_bytes());
            body.extend_from_slice(&unix_millis(entry.expires_at).to_le_bytes());
            body.extend_from_slice(&entry.last_access.to_le_bytes());
            body.extend_from_slice(&entry.version.to_le_bytes());
            body.extend_from_slice(&(*len as u64).to_le_bytes());
            body.extend_from_slice(&tl.to_le_bytes());
            body.extend_from_slice(tenant);
            body.extend_from_slice(&rl.to_le_bytes());
            body.extend_from_slice(run);
            body.extend_from_slice(&fl.to_le_bytes());
            body.extend_from_slice(fname);
            count += 1;
        }
        if count == 0 {
            match fs::remove_file(&index_path) {
                Err(err) if err.kind() != std::io::ErrorKind::NotFound => return Err(err.into()),
                _ => return Ok(()),
            }
        }
        let seq = CHECKPOINT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!("index.{}.{seq}{CHECKPOINT_INDEX_TMP_EXT}", std::process::id()));
        let crc = crc32c(&body);
        {
            let mut f = create_private_file(&tmp)?;
            f.write_all(&CHECKPOINT_INDEX_MAGIC)?;
            f.write_all(&count.to_le_bytes())?;
            f.write_all(&self.tick.to_le_bytes())?;
            f.write_all(&crc.to_le_bytes())?;
            f.write_all(&body)?;
        }
        fs::rename(&tmp, &index_path)?;
        Ok(())
    }

    fn load_index(&mut self, dir: &Path, now: SystemTime) -> Result<(), SessionCacheError> {
        let index_path = dir.join(CHECKPOINT_INDEX_FILE);
        let mut raw = Vec::new();
        match File::open(&index_path) {
            Ok(mut f) => {
                if f.read_to_end(&mut raw).is_err() {
                    let _ = fs::remove_file(&index_path);
                    return Ok(());
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err.into()),
        }
        if raw.len() < CHECKPOINT_INDEX_HEADER_BYTES
            || raw[0..8] != CHECKPOINT_INDEX_MAGIC
        {
            let _ = fs::remove_file(&index_path);
            return Ok(());
        }
        let count = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let max_tick = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(raw[24..28].try_into().unwrap());
        let body = &raw[CHECKPOINT_INDEX_HEADER_BYTES..];
        if crc32c(body) != stored_crc {
            let _ = fs::remove_file(&index_path);
            return Ok(());
        }
        let mut cur = 0usize;
        let mut dirty = false;
        let read_exact = |cur: &mut usize, n: usize| -> Option<&[u8]> {
            let end = cur.checked_add(n)?;
            let slice = body.get(*cur..end)?;
            *cur = end;
            Some(slice)
        };
        for _ in 0..count {
            let (Some(id_b), Some(pk_b), Some(meta_b)) = (
                read_exact(&mut cur, 32),
                read_exact(&mut cur, 32),
                read_exact(&mut cur, 40),
            ) else {
                dirty = true;
                break;
            };
            let id = Key256(id_b.try_into().unwrap());
            let prefix_key = Key256(pk_b.try_into().unwrap());
            let depth = u64::from_le_bytes(meta_b[0..8].try_into().unwrap()) as usize;
            let expires_ms = u64::from_le_bytes(meta_b[8..16].try_into().unwrap());
            let last_access = u64::from_le_bytes(meta_b[16..24].try_into().unwrap());
            let version = u64::from_le_bytes(meta_b[24..32].try_into().unwrap());
            let len = u64::from_le_bytes(meta_b[32..40].try_into().unwrap()) as usize;
            let read_str = |cur: &mut usize| -> Option<String> {
                let n = u32::from_le_bytes(read_exact(cur, 4)?.try_into().unwrap()) as usize;
                let s = std::str::from_utf8(read_exact(cur, n)?).ok()?;
                Some(s.to_owned())
            };
            let (Some(tenant_id), Some(run_id), Some(file_name)) =
                (read_str(&mut cur), read_str(&mut cur), read_str(&mut cur))
            else {
                dirty = true;
                break;
            };
            if tenant_id.is_empty()
                || run_id.is_empty()
                || depth == 0
                || entry_id(&tenant_id, &run_id, &prefix_key) != id
                || !file_name.ends_with(CHECKPOINT_FILE_EXT)
                || Path::new(&file_name).components().count() != 1
            {
                dirty = true;
                continue;
            }
            let path = dir.join(&file_name);
            let expires_at = UNIX_EPOCH + Duration::from_millis(expires_ms);
            if is_expired(expires_at, now) {
                let _ = fs::remove_file(&path);
                dirty = true;
                continue;
            }
            let expected_file_len = (CHECKPOINT_FILE_HEADER_BYTES as u64).saturating_add(len as u64);
            let file_ok = fs::metadata(&path)
                .is_ok_and(|m| m.is_file() && m.len() == expected_file_len);
            if !file_ok {
                dirty = true;
                continue;
            }
            self.tick = self.tick.max(last_access).max(version);
            if let Some(prev) = self.entries.insert(
                id,
                CheckpointEntry {
                    tenant_id,
                    run_id,
                    depth,
                    prefix_key,
                    expires_at,
                    last_access,
                    version,
                    residence: Residence::Ssd { path, len },
                },
            ) {
                match prev.residence {
                    Residence::Ram(b) => self.ram_bytes = self.ram_bytes.saturating_sub(b.len()),
                    Residence::Ssd { len: plen, .. } => {
                        self.ssd_bytes = self.ssd_bytes.saturating_sub(plen)
                    }
                }
            }
            self.ssd_bytes += len;
        }
        self.tick = self.tick.max(max_tick);
        let ssd_before = self.ssd_bytes;
        self.evict_ssd_overflow()?;
        if dirty || self.ssd_bytes != ssd_before {
            self.save_index()?;
        }
        Ok(())
    }

    fn remove_entry(&mut self, id: &Key256) -> Result<(), SessionCacheError> {
        if let Some(entry) = self.entries.remove(id) {
            match entry.residence {
                Residence::Ram(bytes) => self.ram_bytes -= bytes.len(),
                Residence::Ssd { path, len } => {
                    self.pending_unlinks.insert(
                        *id,
                        PendingUnlink {
                            tenant_id: entry.tenant_id,
                            run_id: entry.run_id,
                            path,
                            len,
                        },
                    );
                }
            }
        }
        let Some(pending) = self.pending_unlinks.get(id) else {
            return Ok(());
        };
        match fs::remove_file(&pending.path) {
            Err(err) if err.kind() != std::io::ErrorKind::NotFound => Err(err.into()),
            _ => {
                self.ssd_bytes -= pending.len;
                self.pending_unlinks.remove(id);
                Ok(())
            }
        }
    }

    fn spill_ram_overflow(&mut self) -> Result<(), SessionCacheError> {
        while self.ram_bytes > self.config.ram_budget_bytes {
            let Some(id) = self
                .entries
                .iter()
                .filter(|(_, e)| matches!(e.residence, Residence::Ram(_)))
                .min_by_key(|(_, e)| e.last_access)
                .map(|(id, _)| *id)
            else {
                break;
            };
            let Some(dir) = self.config.ssd_dir.clone() else {
                self.remove_entry(&id)?;
                continue;
            };
            let Some(entry) = self.entries.get_mut(&id) else {
                break;
            };
            let Residence::Ram(bytes) = &entry.residence else {
                break;
            };
            let len = bytes.len();
            if len > self.ssd_budget_bytes {
                self.remove_entry(&id)?;
                continue;
            }
            let prefix_key = entry.prefix_key;
            let version = entry.version;
            let path =
                write_checkpoint_file(&dir, &id, version, &prefix_key, entry.expires_at, bytes)?;
            entry.residence = Residence::Ssd { path, len };
            self.ram_bytes -= len;
            self.ssd_bytes += len;
        }
        Ok(())
    }

    fn evict_ssd_overflow(&mut self) -> Result<(), SessionCacheError> {
        while self.ssd_bytes > self.ssd_budget_bytes {
            let Some(id) = self
                .entries
                .iter()
                .filter(|(_, e)| matches!(e.residence, Residence::Ssd { .. }))
                .min_by_key(|(_, e)| e.last_access)
                .map(|(id, _)| *id)
            else {
                break;
            };
            self.remove_entry(&id)?;
        }
        Ok(())
    }
}

impl Drop for ConversationCheckpointStore {
    fn drop(&mut self) {
        if self.persist_across_restart {
            let pending: Vec<Key256> = self.pending_unlinks.keys().copied().collect();
            let _ = self.remove_all(&pending);
            let _ = self.flush_ram_to_ssd(SystemTime::now());
            return;
        }
        let ids: Vec<Key256> = self
            .entries
            .keys()
            .chain(self.pending_unlinks.keys())
            .copied()
            .collect();
        let _ = self.remove_all(&ids);
    }
}

fn request_runs(run_id: &str) -> Vec<&str> {
    if run_id == TENANT_STATIC_PREFIX_RUN_ID {
        vec![run_id]
    } else {
        vec![run_id, TENANT_STATIC_PREFIX_RUN_ID]
    }
}

fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)
}

fn create_private_file(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let file = options.open(path)?;
    #[cfg(unix)]
    file.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))?;
    Ok(file)
}

fn entry_id(tenant_id: &str, run_id: &str, prefix_key: &Key256) -> Key256 {
    let mut h = Sha256::new();
    h.update(b"perence.q4.ckpt.entry.v1\0");
    for part in [tenant_id.as_bytes(), run_id.as_bytes()] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.update(&prefix_key.0);
    Key256(h.finalize())
}

fn checkpoint_aad_tag(
    id: &Key256,
    prefix_key: &Key256,
    expires_ms: u64,
    payload_len: u64,
    payload_crc32c: u32,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"perence.q4.ckpt.aad.v2\0");
    h.update(&id.0);
    h.update(&prefix_key.0);
    h.update(&expires_ms.to_le_bytes());
    h.update(&payload_len.to_le_bytes());
    h.update(&payload_crc32c.to_le_bytes());
    h.finalize()
}

fn write_checkpoint_file(
    dir: &Path,
    id: &Key256,
    version: u64,
    prefix_key: &Key256,
    expires_at: SystemTime,
    payload: &[u8],
) -> Result<PathBuf, SessionCacheError> {
    let path = dir.join(format!("{}_{version:016x}{CHECKPOINT_FILE_EXT}", id.to_hex()));
    let seq = CHECKPOINT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        "{}.{}.{seq}{CHECKPOINT_TMP_EXT}",
        id.to_hex(),
        std::process::id()
    ));
    let expires_ms = unix_millis(expires_at);
    let payload_len = payload.len() as u64;
    let payload_crc = crc32c(payload);
    let aad_tag = checkpoint_aad_tag(id, prefix_key, expires_ms, payload_len, payload_crc);
    {
        let mut f = create_private_file(&tmp)?;
        f.write_all(&CHECKPOINT_FILE_MAGIC)?;
        f.write_all(&expires_ms.to_le_bytes())?;
        f.write_all(&payload_len.to_le_bytes())?;
        f.write_all(&payload_crc.to_le_bytes())?;
        f.write_all(&aad_tag)?;
        f.write_all(payload)?;
    }
    fs::rename(&tmp, &path)?;
    Ok(path)
}

fn read_checkpoint_file(
    path: &Path,
    id: &Key256,
    prefix_key: &Key256,
    expected_len: usize,
    now: SystemTime,
) -> Result<Arc<[u8]>, SessionCacheError> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    read_checkpoint(&mut file, file_len, path, id, prefix_key, expected_len, now)
}

fn read_checkpoint(
    file: &mut impl Read,
    file_len: u64,
    path: &Path,
    id: &Key256,
    prefix_key: &Key256,
    expected_len: usize,
    now: SystemTime,
) -> Result<Arc<[u8]>, SessionCacheError> {
    let mut owned: Option<Arc<[u8]>> = None;
    read_checkpoint_into(file, file_len, path, (id, prefix_key), (expected_len, now), |n| {
        Arc::get_mut(owned.insert(std::iter::repeat_n(0u8, n).collect())).expect("new checkpoint buffer")
    }, || false)?;
    Ok(owned.expect("read checkpoint payload"))
}

fn read_checkpoint_into<'a>(
    file: &mut impl Read,
    file_len: u64,
    path: &Path,
    (id, prefix_key): (&Key256, &Key256),
    (expected_len, now): (usize, SystemTime),
    destination: impl FnOnce(usize) -> &'a mut [u8],
    mut cancelled: impl FnMut() -> bool,
) -> Result<bool, SessionCacheError> {
    let corrupt = |reason: &str| SessionCacheError::CorruptedCheckpoint {
        path: path.to_path_buf(),
        reason: reason.to_owned(),
    };
    let total = expected_len.checked_add(CHECKPOINT_FILE_HEADER_BYTES);
    if total.is_none_or(|n| n > isize::MAX as usize || n as u64 != file_len) {
        return Err(corrupt("unexpected file length"));
    }
    let read_error = |err: std::io::Error| {
        if err.kind() == std::io::ErrorKind::UnexpectedEof {
            corrupt("unexpected file length")
        } else {
            SessionCacheError::Io(err)
        }
    };
    let mut header = [0u8; CHECKPOINT_FILE_HEADER_BYTES];
    file.read_exact(&mut header).map_err(read_error)?;
    if header[0..8] != CHECKPOINT_FILE_MAGIC {
        return Err(corrupt("bad magic"));
    }
    let u64_at = |at: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&header[at..at + 8]);
        u64::from_le_bytes(b)
    };
    let expires_ms = u64_at(8);
    let stored_len = u64_at(16);
    if stored_len != expected_len as u64 {
        return Err(corrupt("payload length mismatch"));
    }
    if unix_millis(now) >= expires_ms {
        return Err(corrupt("expired"));
    }
    const BLOCK_BYTES: usize = 4 * 1024 * 1024;
    let payload = destination(expected_len);
    for block in payload.chunks_mut(BLOCK_BYTES) {
        file.read_exact(block).map_err(read_error)?;
        if cancelled() {
            return Ok(false);
        }
    }
    match file.read_exact(&mut [0]) {
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {}
        Err(e) => return Err(e.into()),
        Ok(()) => return Err(corrupt("unexpected file length")),
    }
    let stored_crc = u32::from_le_bytes(header[24..28].try_into().unwrap());
    let actual_crc = if payload.len() >= BLOCK_BYTES {
        crate::state_snapshot::crc32c_parallel(payload)
    } else {
        crc32c(payload)
    };
    if stored_crc != actual_crc {
        return Err(corrupt("payload CRC32C mismatch"));
    }
    let expected_aad = checkpoint_aad_tag(id, prefix_key, expires_ms, stored_len, actual_crc);
    if header[28..60] != expected_aad {
        return Err(corrupt("authenticated prefix AAD tag mismatch"));
    }
    Ok(!cancelled())
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum VisionScope {
    Tenant(String),
    Shared,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VisionCacheKey {
    pub scope: VisionScope,
    pub preprocess_version: u32,
    pub raw_image_sha256: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionEmbedding {
    pub grid_thw: [u32; 3],
    pub num_tokens: usize,
    pub bf16_embeddings: Vec<u16>,
}

impl VisionEmbedding {
    fn bytes(&self) -> usize {
        self.bf16_embeddings.len() * 2
    }
}

#[derive(Debug)]
struct VisionClaim {
    run_id: Option<String>,
    expires_at: SystemTime,
}

#[derive(Debug)]
struct VisionEntry {
    embedding: Arc<VisionEmbedding>,
    claims: Vec<VisionClaim>,
    last_access: u64,
}

impl VisionEntry {
    fn is_live(&self, now: SystemTime) -> bool {
        self.claims.iter().any(|c| !is_expired(c.expires_at, now))
    }
}

#[derive(Debug)]
pub struct VisionCacheStore {
    budget_bytes: usize,
    max_ttl: Duration,
    entries: HashMap<VisionCacheKey, VisionEntry>,
    bytes_used: usize,
    tick: u64,
}

impl VisionCacheStore {
    pub fn new(budget_bytes: usize, max_ttl: Duration) -> Self {
        Self {
            budget_bytes,
            max_ttl,
            entries: HashMap::new(),
            bytes_used: 0,
            tick: 0,
        }
    }

    pub fn bytes_used(&self) -> usize {
        self.bytes_used
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn put(
        &mut self,
        key: VisionCacheKey,
        run_id: Option<&str>,
        policy: CacheRetentionPolicy,
        embedding: VisionEmbedding,
        now: SystemTime,
    ) -> Result<PutOutcome, SessionCacheError> {
        if embedding.num_tokens == 0
            || embedding.bf16_embeddings.is_empty()
            || !embedding
                .bf16_embeddings
                .len()
                .is_multiple_of(embedding.num_tokens)
        {
            return Err(SessionCacheError::InvalidInput(format!(
                "{} BF16 values do not split evenly into {} tokens",
                embedding.bf16_embeddings.len(),
                embedding.num_tokens
            )));
        }
        let Some(ttl) = policy.clamped_ttl(self.max_ttl) else {
            return Ok(PutOutcome::SkippedZeroDataRetention);
        };
        let expires_at = now + ttl;
        self.tick += 1;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_access = self.tick;
            entry.claims.retain(|c| !is_expired(c.expires_at, now));
            match entry.claims.iter_mut().find(|c| c.run_id.as_deref() == run_id) {
                Some(claim) => claim.expires_at = expires_at,
                None => entry.claims.push(VisionClaim {
                    run_id: run_id.map(str::to_string),
                    expires_at,
                }),
            }
            return Ok(PutOutcome::Stored(Tier::HostRam));
        }
        let bytes = embedding.bytes();
        if bytes > self.budget_bytes {
            return Ok(PutOutcome::Dropped);
        }
        while self.bytes_used + bytes > self.budget_bytes {
            let Some(lru) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_access)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.remove(&lru);
        }
        self.bytes_used += bytes;
        self.entries.insert(
            key,
            VisionEntry {
                embedding: Arc::new(embedding),
                claims: vec![VisionClaim {
                    run_id: run_id.map(str::to_string),
                    expires_at,
                }],
                last_access: self.tick,
            },
        );
        Ok(PutOutcome::Stored(Tier::HostRam))
    }

    pub fn lookup_by_hash(
        &mut self,
        key: &VisionCacheKey,
        now: SystemTime,
    ) -> Option<Arc<VisionEmbedding>> {
        self.tick += 1;
        let tick = self.tick;
        let entry = self.entries.get_mut(key)?;
        if !entry.is_live(now) {
            return None;
        }
        entry.last_access = tick;
        Some(Arc::clone(&entry.embedding))
    }

    pub fn evict_expired(&mut self, now: SystemTime) -> usize {
        self.drop_claims(|_, c| is_expired(c.expires_at, now))
    }

    pub fn evict_run(&mut self, tenant_id: &str, run_id: &str) -> usize {
        self.drop_claims(|key, c| {
            key.scope == VisionScope::Tenant(tenant_id.to_string())
                && c.run_id.as_deref() == Some(run_id)
        })
    }

    fn drop_claims(&mut self, mut dropped: impl FnMut(&VisionCacheKey, &VisionClaim) -> bool) -> usize {
        let mut orphaned = Vec::new();
        for (key, entry) in &mut self.entries {
            entry.claims.retain(|c| !dropped(key, c));
            if entry.claims.is_empty() {
                orphaned.push(key.clone());
            }
        }
        for key in &orphaned {
            self.remove(key);
        }
        orphaned.len()
    }

    fn remove(&mut self, key: &VisionCacheKey) {
        if let Some(e) = self.entries.remove(key) {
            self.bytes_used -= e.embedding.bytes();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "qwen4_ttl_cache_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn files(&self) -> Vec<String> {
            let mut names: Vec<String> = fs::read_dir(&self.0)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn t(secs: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1_800_000_000 + secs)
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn text<'a>(tenant_salt: &'a [u8], tokens: &'a [i32]) -> PrefixKeyInput<'a> {
        PrefixKeyInput {
            tenant_salt,
            weights_fingerprint: 42,
            token_ids: tokens,
            image_hashes: &[],
            mrope_positions: &[],
        }
    }

    fn ttl(secs: u64) -> CacheRetentionPolicy {
        CacheRetentionPolicy::EphemeralTtl(Duration::from_secs(secs))
    }

    fn store(ram_budget_bytes: usize, ssd_dir: Option<&TempDir>) -> ConversationCheckpointStore {
        ConversationCheckpointStore::new(CheckpointStoreConfig {
            ram_budget_bytes,
            ssd_dir: ssd_dir.map(|d| d.0.clone()),
            max_ttl: DEFAULT_MAX_TTL,
        })
        .unwrap()
    }

    fn put(
        s: &mut ConversationCheckpointStore,
        policy: CacheRetentionPolicy,
        (tenant, run): (&str, &str),
        prefix: &PrefixKeyInput<'_>,
        depth: usize,
        payload: &[u8],
        now: SystemTime,
    ) -> PutOutcome {
        s.put_checkpoint(
            policy,
            CheckpointPut {
                tenant_id: tenant,
                run_id: run,
                prefix,
                depth,
                payload,
                deletion_fence: None,
            },
            now,
        )
        .unwrap()
    }

    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(&sha256(&million_a)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn sha256_streaming_equals_one_shot_across_block_boundaries() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        for split in [0, 1, 55, 56, 63, 64, 65, 127, 999, 1000] {
            let mut h = Sha256::new();
            h.update(&data[..split]);
            h.update(&data[split..]);
            assert_eq!(h.finalize(), sha256(&data), "split={split}");
        }
    }

    #[test]
    fn retention_policy_from_client_and_clamping() {
        assert_eq!(
            CacheRetentionPolicy::from_client(true, Some(Duration::from_secs(3600))),
            CacheRetentionPolicy::ZeroDataRetention
        );
        assert_eq!(
            CacheRetentionPolicy::from_client(false, None),
            CacheRetentionPolicy::EphemeralTtl(DEFAULT_EPHEMERAL_TTL)
        );
        assert_eq!(DEFAULT_EPHEMERAL_TTL, Duration::from_secs(300));
        assert_eq!(DEFAULT_MAX_TTL, Duration::from_secs(24 * 3600));
        assert_eq!(
            ttl(3600).clamped_ttl(DEFAULT_MAX_TTL),
            Some(Duration::from_secs(3600))
        );
        assert_eq!(
            ttl(7 * 24 * 3600).clamped_ttl(DEFAULT_MAX_TTL),
            Some(DEFAULT_MAX_TTL)
        );
        assert_eq!(ttl(0).clamped_ttl(DEFAULT_MAX_TTL), None);
        assert_eq!(
            CacheRetentionPolicy::ZeroDataRetention.clamped_ttl(DEFAULT_MAX_TTL),
            None
        );
    }

    #[test]
    fn prefix_key_binds_salt_fingerprint_tokens_images_and_mrope() {
        let tokens = [1, 2, 3, 4];
        let base = text(b"tenant-a", &tokens);
        let k = base.key().unwrap();
        assert_eq!(k, text(b"tenant-a", &tokens).key().unwrap());
        assert_ne!(k, text(b"tenant-b", &tokens).key().unwrap());
        assert_ne!(k, text(b"tenant-a", &[1, 2, 3, 5]).key().unwrap());
        assert_ne!(k, text(b"tenant-a", &[1, 2, 3]).key().unwrap());

        let fp = PrefixKeyInput {
            weights_fingerprint: 43,
            ..base
        };
        assert_ne!(k, fp.key().unwrap());

        let img_a = [(1usize, [0xAA; 32])];
        let img_b = [(1usize, [0xBB; 32])];
        let img_moved = [(2usize, [0xAA; 32])];
        let with = |imgs: &'static [(usize, [u8; 32])]| PrefixKeyInput {
            image_hashes: imgs,
            ..base
        };
        let ka = with(Box::leak(Box::new(img_a))).key().unwrap();
        assert_ne!(k, ka);
        assert_ne!(ka, with(Box::leak(Box::new(img_b))).key().unwrap());
        assert_ne!(ka, with(Box::leak(Box::new(img_moved))).key().unwrap());

        let implied = [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]];
        let explicit = PrefixKeyInput {
            mrope_positions: &implied,
            ..base
        };
        assert_eq!(explicit.key().unwrap(), k);
        let mrope_a = [[0, 0, 0], [1, 1, 1], [1, 2, 2], [3, 3, 3]];
        let mrope_b = [[0, 0, 0], [1, 1, 1], [1, 2, 3], [3, 3, 3]];
        let ma = PrefixKeyInput {
            mrope_positions: &mrope_a,
            ..base
        };
        let mb = PrefixKeyInput {
            mrope_positions: &mrope_b,
            ..base
        };
        assert_ne!(ma.key().unwrap(), mb.key().unwrap());
        assert_ne!(ma.key().unwrap(), k);
    }

    #[test]
    fn prefix_keys_at_depth_equal_keys_of_truncated_inputs() {
        let tokens: Vec<i32> = (0..50).collect();
        let mrope: Vec<[i32; 3]> = (0..50).map(|i| [i, i + 1, i + 2]).collect();
        let imgs = [(10usize, [7u8; 32]), (40usize, [9u8; 32])];
        let full = PrefixKeyInput {
            tenant_salt: b"s",
            weights_fingerprint: 1,
            token_ids: &tokens,
            image_hashes: &imgs,
            mrope_positions: &mrope,
        };
        let keys = full.keys_at(&[50, 0, 41, 10, 11, 51]).unwrap();
        for (i, depth) in [50usize, 0, 41, 10, 11].into_iter().enumerate() {
            let n_imgs = imgs.iter().filter(|(p, _)| *p < depth).count();
            let truncated = PrefixKeyInput {
                token_ids: &tokens[..depth],
                image_hashes: &imgs[..n_imgs],
                mrope_positions: &mrope[..depth],
                ..full
            };
            assert_eq!(keys[i], Some(truncated.key().unwrap()), "depth={depth}");
        }
        assert_eq!(keys[5], None);
    }

    #[test]
    fn prefix_token_records_and_digests_match_the_legacy_byte_stream() {
        let tokens: Vec<_> = (0..263i32).map(|i| i.wrapping_mul(-72_003_119)).collect();
        let positions: Vec<_> = (0..263i32).map(|i| [i, 3 - i, i * 2]).collect();
        let images = [(0, [0x11; 32]), (62, [0x22; 32]), (63, [0x33; 32]), (262, [0x44; 32])];
        for mrope in [&positions[..], &[]] {
            for hashes in [&images[..], &[]] {
                let input = PrefixKeyInput {
                    tenant_salt: b"key\0isolation",
                    weights_fingerprint: 0x1234_5678_9abc_def0,
                    token_ids: &tokens,
                    image_hashes: hashes,
                    mrope_positions: mrope,
                };
                let depths = [263, 62, 0, 264, 1, 63, 64, 63, 256, 262];
                let keys = input.keys_at(&depths).unwrap();
                for (depth, key) in depths.into_iter().zip(keys) {
                    if depth > tokens.len() {
                        assert!(key.is_none());
                        continue;
                    }
                    let mut h = Sha256::new();
                    h.update(b"perence.q4.prefix.v1\0");
                    h.update(&(input.tenant_salt.len() as u64).to_le_bytes());
                    h.update(input.tenant_salt);
                    h.update(&input.weights_fingerprint.to_le_bytes());
                    for (i, token) in tokens[..depth].iter().enumerate() {
                        let image = hashes.iter().find(|(p, _)| *p == i);
                        let mut record = token.to_le_bytes().to_vec();
                        for p in mrope.get(i).copied().unwrap_or([i as i32; 3]) {
                            record.extend_from_slice(&p.to_le_bytes());
                        }
                        record.push(u8::from(image.is_some()));
                        assert_eq!(input.token_record(i, image.is_some()).as_slice(), record);
                        h.update(&record);
                        if let Some((_, hash)) = image {
                            h.update(hash);
                        }
                    }
                    h.update(&(depth as u64).to_le_bytes());
                    assert_eq!(key, Some(Key256(h.finalize())));
                }
            }
        }
    }

    #[test]
    fn prefix_key_rejects_malformed_inputs() {
        let tokens = [1, 2, 3];
        let bad_mrope = [[0, 0, 0]];
        assert!(
            PrefixKeyInput {
                mrope_positions: &bad_mrope,
                ..text(b"s", &tokens)
            }
            .key()
            .is_err()
        );
        let out_of_range = [(3usize, [0u8; 32])];
        assert!(
            PrefixKeyInput {
                image_hashes: &out_of_range,
                ..text(b"s", &tokens)
            }
            .key()
            .is_err()
        );
        let unsorted = [(2usize, [0u8; 32]), (1usize, [0u8; 32])];
        assert!(
            PrefixKeyInput {
                image_hashes: &unsorted,
                ..text(b"s", &tokens)
            }
            .key()
            .is_err()
        );
    }

    #[test]
    fn checkpoint_plan_unions_turn_boundaries_and_1024_chunks() {
        assert_eq!(CHECKPOINT_CHUNK_TOKENS, 1024);
        assert_eq!(
            plan_checkpoint_depths(&[300, 1024, 2500, 9000, 0], 3000),
            vec![300, 1024, 2048, 2500]
        );
        assert_eq!(plan_checkpoint_depths(&[], 1023), Vec::<usize>::new());
    }

    #[test]
    fn zero_data_retention_put_is_a_guaranteed_no_op() {
        let dir = TempDir::new("zdr");
        let mut s = store(1 << 20, Some(&dir));
        let tokens: Vec<i32> = (0..64).collect();
        let prefix = text(b"t", &tokens);
        let out = put(
            &mut s,
            CacheRetentionPolicy::ZeroDataRetention,
            ("tenant", "run"),
            &prefix,
            64,
            &[0xAB; 4096],
            t(0),
        );
        assert_eq!(out, PutOutcome::SkippedZeroDataRetention);
        assert_eq!(s.ram_bytes(), 0);
        assert_eq!(s.ssd_bytes(), 0);
        assert!(s.is_empty());
        assert!(dir.files().is_empty());
        assert!(
            s.lookup_deepest("tenant", "run", &prefix, t(0))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn multi_trip_run_restores_deepest_matching_checkpoint() {
        let mut s = store(1 << 20, None);
        let tokens: Vec<i32> = (0..3000).collect();
        let prefix = text(b"t", &tokens);
        for (trip, depth) in [(1u8, 1024usize), (2, 2048), (3, 2600)] {
            put(
                &mut s,
                ttl(3600),
                ("acme", "planner-7"),
                &prefix,
                depth,
                &[trip; 16],
                t(0),
            );
        }
        assert_eq!(s.len(), 3);

        let hit = s
            .lookup_deepest("acme", "planner-7", &prefix, t(10))
            .unwrap()
            .unwrap();
        assert_eq!(
            (hit.depth, hit.payload[0], hit.tier),
            (2600, 3, Tier::HostRam)
        );

        let mut edited = tokens.clone();
        edited[2100] = -1;
        let hit = s
            .lookup_deepest("acme", "planner-7", &text(b"t", &edited), t(10))
            .unwrap()
            .unwrap();
        assert_eq!((hit.depth, hit.payload[0]), (2048, 2));

        let hit = s
            .lookup_deepest("acme", "planner-7", &text(b"t", &tokens[..2047]), t(10))
            .unwrap()
            .unwrap();
        assert_eq!(hit.depth, 1024);
    }

    #[test]
    fn checkpoints_never_cross_tenants_runs_or_salts() {
        let mut s = store(1 << 20, None);
        let tokens: Vec<i32> = (0..100).collect();
        put(
            &mut s,
            ttl(60),
            ("acme", "run-1"),
            &text(b"acme-salt", &tokens),
            100,
            &[1],
            t(0),
        );
        assert!(
            s.lookup_deepest("globex", "run-1", &text(b"acme-salt", &tokens), t(1))
                .unwrap()
                .is_none()
        );
        assert!(
            s.lookup_deepest("acme", "run-2", &text(b"acme-salt", &tokens), t(1))
                .unwrap()
                .is_none()
        );
        assert!(
            s.lookup_deepest("acme", "run-1", &text(b"other-salt", &tokens), t(1))
                .unwrap()
                .is_none()
        );
        assert!(
            s.lookup_deepest("acme", "run-1", &text(b"acme-salt", &tokens), t(1))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn ttl_expiry_hides_entries_and_evict_expired_frees_them() {
        let mut s = store(1 << 20, None);
        let tokens: Vec<i32> = (0..10).collect();
        let prefix = text(b"t", &tokens);
        put(&mut s, ttl(300), ("a", "r"), &prefix, 5, &[1; 100], t(0));
        put(&mut s, ttl(3600), ("a", "r"), &prefix, 10, &[2; 50], t(0));
        put(
            &mut s,
            ttl(30 * 24 * 3600),
            ("a", "r2"),
            &prefix,
            10,
            &[3; 10],
            t(0),
        );
        assert_eq!(s.ram_bytes(), 160);

        let hit = s
            .lookup_deepest("a", "r", &prefix, t(299))
            .unwrap()
            .unwrap();
        assert_eq!(hit.depth, 10);
        assert!(
            s.lookup_deepest("a", "r", &prefix, t(3600))
                .unwrap()
                .is_none()
        );
        assert_eq!(s.evict_expired(t(3600)).unwrap(), 2);
        assert_eq!(s.ram_bytes(), 10);
        assert!(
            s.lookup_deepest("a", "r2", &prefix, t(24 * 3600 - 1))
                .unwrap()
                .is_some()
        );
        assert!(
            s.lookup_deepest("a", "r2", &prefix, t(24 * 3600))
                .unwrap()
                .is_none()
        );
        assert_eq!(s.evict_expired(t(24 * 3600)).unwrap(), 1);
        assert!(s.is_empty());
    }

    #[test]
    fn lru_spills_to_ssd_atomically_and_expiry_deletes_files() {
        let dir = TempDir::new("spill");
        let mut s = store(256, Some(&dir));
        let tokens: Vec<i32> = (0..30).collect();
        let prefix = text(b"t", &tokens);
        assert_eq!(
            put(&mut s, ttl(100), ("a", "r"), &prefix, 10, &[1; 200], t(0)),
            PutOutcome::Stored(Tier::HostRam)
        );
        assert_eq!(
            put(&mut s, ttl(1000), ("a", "r"), &prefix, 20, &[2; 200], t(1)),
            PutOutcome::Stored(Tier::HostRam)
        );
        assert_eq!(s.ram_bytes(), 200);
        assert_eq!(s.ssd_bytes(), 200);
        let files = dir.files();
        assert_eq!(files.len(), 1);
        assert!(files[0].ends_with(".q4ckpt"), "{files:?}");

        let shallow = text(b"t", &tokens[..15]);
        let hit = s.lookup_deepest("a", "r", &shallow, t(2)).unwrap().unwrap();
        assert_eq!((hit.depth, hit.tier), (10, Tier::Ssd));
        assert_eq!(&*hit.payload, &[1u8; 200][..]);

        let path = dir.0.join(&files[0]);
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert!(s.lookup_deepest("a", "r", &shallow, t(2)).is_err());

        assert_eq!(s.evict_expired(t(100)).unwrap(), 1);
        assert!(dir.files().is_empty());
        assert_eq!(s.ssd_bytes(), 0);
    }

    #[test]
    fn evict_expired_cleans_every_expired_ssd_checkpoint_even_if_one_file_vanished() {
        let dir = TempDir::new("evict_vanished");
        let mut s = store(256, Some(&dir));
        let tokens: Vec<i32> = (0..40).collect();
        let prefix = text(b"t", &tokens);
        put(&mut s, ttl(100), ("a", "r"), &prefix, 10, &[1; 200], t(0));
        put(&mut s, ttl(100), ("a", "r"), &prefix, 20, &[2; 200], t(1));
        put(&mut s, ttl(1000), ("a", "r"), &prefix, 30, &[3; 200], t(2));
        assert_eq!(s.ssd_bytes(), 400);
        let files = dir.files();
        assert_eq!(files.len(), 2, "{files:?}");
        fs::remove_file(dir.0.join(&files[0])).unwrap();

        assert_eq!(s.evict_expired(t(200)).unwrap(), 2);
        assert!(dir.files().is_empty(), "{:?}", dir.files());
        assert_eq!(s.ssd_bytes(), 0);
        assert_eq!(s.len(), 1);
        assert_eq!(s.ram_bytes(), 200);
    }

    #[test]
    fn without_ssd_tier_lru_overflow_is_dropped() {
        let mut s = store(256, None);
        let tokens: Vec<i32> = (0..30).collect();
        let prefix = text(b"t", &tokens);
        put(&mut s, ttl(100), ("a", "r"), &prefix, 10, &[1; 200], t(0));
        put(&mut s, ttl(100), ("a", "r"), &prefix, 20, &[2; 200], t(1));
        assert_eq!(s.len(), 1);
        assert_eq!(s.ram_bytes(), 200);
        assert_eq!(
            put(&mut s, ttl(100), ("a", "r"), &prefix, 30, &[3; 300], t(2)),
            PutOutcome::Dropped
        );
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn opening_store_purges_orphaned_ssd_files() {
        let dir = TempDir::new("orphans");
        fs::write(dir.0.join("deadbeef.q4ckpt"), b"stale").unwrap();
        fs::write(dir.0.join("deadbeef.q4ckpt.tmp"), b"partial").unwrap();
        fs::write(dir.0.join("keep.txt"), b"unrelated").unwrap();
        let _s = store(256, Some(&dir));
        assert_eq!(dir.files(), vec!["keep.txt".to_string()]);
    }

    fn emb(fill: u16) -> VisionEmbedding {
        VisionEmbedding {
            grid_thw: [1, 4, 4],
            num_tokens: 4,
            bf16_embeddings: vec![fill; 4 * 8],
        }
    }

    fn vkey(scope: VisionScope, version: u32, image: &[u8]) -> VisionCacheKey {
        VisionCacheKey {
            scope,
            preprocess_version: version,
            raw_image_sha256: sha256(image),
        }
    }

    #[test]
    fn vision_cache_hits_by_raw_hash_and_respects_scope_and_version() {
        let mut v = VisionCacheStore::new(1 << 20, DEFAULT_MAX_TTL);
        let acme = VisionScope::Tenant("acme".into());
        let k = vkey(acme.clone(), 1, b"jpeg-bytes");
        assert_eq!(
            v.put(k.clone(), None, ttl(3600), emb(7), t(0)).unwrap(),
            PutOutcome::Stored(Tier::HostRam)
        );
        assert_eq!(v.bytes_used(), 4 * 8 * 2);

        let hit = v.lookup_by_hash(&k, t(1)).unwrap();
        assert_eq!(hit.grid_thw, [1, 4, 4]);
        assert_eq!(hit.num_tokens, 4);
        assert_eq!(hit.bf16_embeddings[0], 7);

        assert!(
            v.lookup_by_hash(
                &vkey(VisionScope::Tenant("globex".into()), 1, b"jpeg-bytes"),
                t(1)
            )
            .is_none()
        );
        assert!(
            v.lookup_by_hash(&vkey(VisionScope::Shared, 1, b"jpeg-bytes"), t(1))
                .is_none()
        );
        assert!(
            v.lookup_by_hash(&vkey(acme.clone(), 2, b"jpeg-bytes"), t(1))
                .is_none()
        );
        assert!(
            v.lookup_by_hash(&vkey(acme, 1, b"jpeg-bytez"), t(1))
                .is_none()
        );
    }

    #[test]
    fn vision_cache_enforces_zdr_ttl_and_lru_budget() {
        let mut v = VisionCacheStore::new(64 * 2, DEFAULT_MAX_TTL);
        let k1 = vkey(VisionScope::Shared, 1, b"one");
        let k2 = vkey(VisionScope::Shared, 1, b"two");
        let k3 = vkey(VisionScope::Shared, 1, b"three");

        assert_eq!(
            v.put(
                k1.clone(),
                None,
                CacheRetentionPolicy::ZeroDataRetention,
                emb(1),
                t(0)
            )
            .unwrap(),
            PutOutcome::SkippedZeroDataRetention
        );
        assert_eq!(v.bytes_used(), 0);
        assert!(v.lookup_by_hash(&k1, t(0)).is_none());

        v.put(k1.clone(), None, ttl(10), emb(1), t(0)).unwrap();
        v.put(k2.clone(), None, ttl(100), emb(2), t(0)).unwrap();
        assert!(v.lookup_by_hash(&k1, t(1)).is_some());
        v.put(k3.clone(), None, ttl(100), emb(3), t(2)).unwrap();
        assert!(v.lookup_by_hash(&k2, t(3)).is_none());
        assert!(v.lookup_by_hash(&k3, t(3)).is_some());
        assert!(v.lookup_by_hash(&k1, t(10)).is_none());
        assert_eq!(v.evict_expired(t(10)), 1);
        assert_eq!(v.len(), 1);
    }

    #[test]
    fn vision_cache_run_claims_expire_and_delete_independently() {
        let mut v = VisionCacheStore::new(1 << 20, DEFAULT_MAX_TTL);
        let acme = VisionScope::Tenant("acme".into());
        let k = vkey(acme, 1, b"photo");
        v.put(k.clone(), Some("run-1"), ttl(100), emb(1), t(0)).unwrap();
        v.put(k.clone(), Some("run-2"), ttl(10), emb(1), t(0)).unwrap();
        assert_eq!(v.len(), 1, "one embedding, two owners");
        assert_eq!(v.evict_run("globex", "run-1"), 0, "another tenant's run");
        assert_eq!(v.evict_run("acme", "run-1"), 0, "run-2 still owns the embedding");
        assert!(v.lookup_by_hash(&k, t(1)).is_some());
        assert!(v.lookup_by_hash(&k, t(10)).is_none(), "run-2's deadline passed");
        assert_eq!(v.evict_expired(t(10)), 1);
        assert_eq!(v.bytes_used(), 0);
        v.put(k.clone(), Some("run-3"), ttl(100), emb(1), t(0)).unwrap();
        v.put(k.clone(), None, ttl(5), emb(1), t(0)).unwrap();
        assert_eq!(v.evict_run("acme", "run-3"), 0, "the runless claim keeps it until it expires");
        assert!(v.lookup_by_hash(&k, t(4)).is_some());
        assert!(v.lookup_by_hash(&k, t(5)).is_none());
        v.put(k.clone(), Some("run-4"), ttl(100), emb(1), t(6)).unwrap();
        assert_eq!(v.evict_run("acme", "run-4"), 1);
        assert!(v.is_empty());
        assert_eq!(v.bytes_used(), 0);
    }

    #[test]
    fn vision_cache_rejects_inconsistent_embeddings() {
        let mut v = VisionCacheStore::new(1 << 20, DEFAULT_MAX_TTL);
        let k = vkey(VisionScope::Shared, 1, b"x");
        let bad = VisionEmbedding {
            grid_thw: [1, 4, 4],
            num_tokens: 3,
            bf16_embeddings: vec![0; 32],
        };
        assert!(v.put(k.clone(), None, ttl(10), bad, t(0)).is_err());
        let empty = VisionEmbedding {
            grid_thw: [1, 4, 4],
            num_tokens: 0,
            bf16_embeddings: vec![],
        };
        assert!(v.put(k, None, ttl(10), empty, t(0)).is_err());
    }

    #[test]
    fn evict_run_removes_only_that_run_from_ram_and_ssd() {
        let dir = TempDir::new("evict_run");
        let mut s = store(256, Some(&dir));
        let tokens: Vec<i32> = (0..40).collect();
        let prefix = text(b"t", &tokens);
        put(&mut s, ttl(100), ("a", "r1"), &prefix, 10, &[1; 200], t(0));
        put(&mut s, ttl(100), ("a", "r1"), &prefix, 20, &[2; 50], t(1));
        put(&mut s, ttl(100), ("a", "r2"), &prefix, 30, &[3; 40], t(2));
        put(&mut s, ttl(100), ("b", "r1"), &prefix, 30, &[4; 40], t(3));
        assert_eq!(dir.files().len(), 1);

        assert_eq!(s.evict_run("a", "r1").unwrap(), 2);
        assert!(dir.files().is_empty());
        assert_eq!((s.len(), s.ram_bytes(), s.ssd_bytes()), (2, 80, 0));
        assert!(
            s.lookup_deepest("a", "r1", &prefix, t(4))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            s.lookup_deepest("a", "r2", &prefix, t(4))
                .unwrap()
                .unwrap()
                .payload[0],
            3
        );
        assert_eq!(
            s.lookup_deepest("b", "r1", &prefix, t(4))
                .unwrap()
                .unwrap()
                .payload[0],
            4
        );
        assert_eq!(s.evict_run("a", "r1").unwrap(), 0);
    }

    #[test]
    fn lookup_best_for_request_prefers_deeper_of_run_and_tenant_prefix() {
        let mut s = store(1 << 20, None);
        let tokens: Vec<i32> = (0..100).collect();
        let prefix = text(b"acme-salt", &tokens);
        let shared = ("acme", TENANT_STATIC_PREFIX_RUN_ID);
        put(&mut s, ttl(600), shared, &prefix, 50, &[9], t(0));
        put(&mut s, ttl(600), ("acme", "run-1"), &prefix, 20, &[1], t(0));

        let hit = s
            .lookup_best_for_request("acme", "run-1", &prefix, t(1))
            .unwrap()
            .unwrap();
        assert_eq!((hit.depth, hit.payload[0]), (50, 9));

        let hit = s
            .lookup_best_for_request("acme", "run-new", &prefix, t(1))
            .unwrap()
            .unwrap();
        assert_eq!(hit.depth, 50);

        let mut edited = tokens.clone();
        edited[30] = -1;
        let hit = s
            .lookup_best_for_request("acme", "run-1", &text(b"acme-salt", &edited), t(1))
            .unwrap()
            .unwrap();
        assert_eq!((hit.depth, hit.payload[0]), (20, 1));

        put(&mut s, ttl(600), ("acme", "run-1"), &prefix, 80, &[2], t(2));
        let hit = s
            .lookup_best_for_request("acme", "run-1", &prefix, t(3))
            .unwrap()
            .unwrap();
        assert_eq!((hit.depth, hit.payload[0]), (80, 2));
    }

    #[test]
    fn tenant_static_prefix_never_crosses_tenants() {
        let mut s = store(1 << 20, None);
        let tokens: Vec<i32> = (0..100).collect();
        let prefix = text(b"same-salt", &tokens);
        put(
            &mut s,
            ttl(600),
            ("acme", TENANT_STATIC_PREFIX_RUN_ID),
            &prefix,
            50,
            &[9],
            t(0),
        );
        assert!(
            s.lookup_best_for_request("globex", "run-1", &prefix, t(1))
                .unwrap()
                .is_none()
        );
        assert!(
            s.lookup_best_for_request("globex", TENANT_STATIC_PREFIX_RUN_ID, &prefix, t(1))
                .unwrap()
                .is_none()
        );
        assert!(
            s.lookup_best_for_request("acme", "run-1", &prefix, t(1))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn a3_failed_removal_preserves_a_retryable_index_entry() {
        let dir = TempDir::new("a3_retry");
        let mut cache = store(0, Some(&dir));
        let prefix = text(b"fixture", &[11]);
        put(
            &mut cache,
            ttl(30),
            ("fixture", "r"),
            &prefix,
            1,
            &[0],
            t(0),
        );
        let file = dir.0.join(&dir.files()[0]);
        let backup = file.with_extension("backup");
        fs::rename(&file, &backup).unwrap();
        fs::create_dir(&file).unwrap();
        assert!(cache.evict_run("fixture", "r").is_err());
        fs::remove_dir(&file).unwrap();
        fs::rename(backup, &file).unwrap();
        assert_eq!(cache.evict_run("fixture", "r").unwrap(), 1);
        assert!(!file.exists());
    }

    #[cfg(unix)]
    #[test]
    fn a3_new_spill_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        const CHILD: &str = "QWEN4_A3_SPILL_MODE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let dir = TempDir::new("a3_mode");
            let file = write_checkpoint_file(
                &dir.0,
                &Key256([0; 32]),
                0,
                &Key256([0; 32]),
                t(1),
                &[0],
            )
            .unwrap();
            assert_eq!(fs::metadata(file).unwrap().permissions().mode() & 0o077, 0);
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let child = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg("umask 022 && exec \"$0\" --exact ttl_session_cache::tests::a3_new_spill_is_owner_only --test-threads=1")
            .arg(exe)
            .env(CHILD, "1")
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && report.contains("1 passed"),
            "spill file is readable by group or others under umask 022:\n{report}"
        );
    }

    #[test]
    fn a3_deeper_resident_hit_does_not_read_an_unused_disk_candidate() {
        let dir = TempDir::new("a3_choose_first");
        let mut cache = store(1, Some(&dir));
        let prefix = text(b"fixture", &[4, 5, 6]);
        put(
            &mut cache,
            ttl(60),
            ("fixture", TENANT_STATIC_PREFIX_RUN_ID),
            &prefix,
            1,
            &[8, 8],
            t(0),
        );
        put(
            &mut cache,
            ttl(60),
            ("fixture", "r"),
            &prefix,
            2,
            &[9],
            t(0),
        );
        fs::remove_file(dir.0.join(&dir.files()[0])).unwrap();
        let hit = cache
            .lookup_best_for_request("fixture", "r", &prefix, t(1))
            .expect("deeper RAM hit must not depend on the shorter file")
            .unwrap();
        assert_eq!(hit.depth, 2);
    }

    #[test]
    fn a3_graceful_shutdown_removes_ephemeral_disk_files() {
        let dir = TempDir::new("a3_shutdown");
        {
            let mut cache = store(0, Some(&dir));
            let prefix = text(b"fixture", &[11]);
            put(&mut cache, ttl(1), ("fixture", "r"), &prefix, 1, &[0], t(0));
        }
        assert!(dir.files().is_empty());
    }

    #[test]
    fn a3_checkpoint_depth_query_reads_no_disk_file() {
        let dir = TempDir::new("a3_depth_meta");
        let mut cache = store(0, Some(&dir));
        let tokens = [4, 5, 6, 7];
        let prefix = text(b"fixture", &tokens);
        put(
            &mut cache,
            ttl(60),
            ("fixture", TENANT_STATIC_PREFIX_RUN_ID),
            &prefix,
            2,
            &[1],
            t(0),
        );
        put(
            &mut cache,
            ttl(60),
            ("fixture", "r"),
            &prefix,
            3,
            &[2],
            t(0),
        );
        for name in dir.files() {
            fs::remove_file(dir.0.join(name)).unwrap();
        }
        assert_eq!(
            cache
                .deepest_depth_for_request("fixture", "r", &prefix, t(1))
                .unwrap(),
            Some(3)
        );
        let mut edited = tokens;
        edited[2] = -1;
        assert_eq!(
            cache
                .deepest_depth_for_request("fixture", "r", &text(b"fixture", &edited), t(1))
                .unwrap(),
            Some(2)
        );
        assert_eq!(
            cache
                .deepest_depth_for_request("fixture", "r", &prefix, t(60))
                .unwrap(),
            None
        );
    }

    #[test]
    fn a3_failed_unlink_is_retried_by_the_expiry_sweep_and_hidden_from_lookups() {
        let dir = TempDir::new("a3_retry_sweep");
        let mut cache = store(0, Some(&dir));
        let prefix = text(b"fixture", &[11]);
        put(
            &mut cache,
            ttl(30),
            ("fixture", "r"),
            &prefix,
            1,
            &[0],
            t(0),
        );
        let file = dir.0.join(&dir.files()[0]);
        let backup = file.with_extension("backup");
        fs::rename(&file, &backup).unwrap();
        fs::create_dir(&file).unwrap();
        assert!(cache.evict_run("fixture", "r").is_err());
        assert!(
            cache
                .lookup_deepest("fixture", "r", &prefix, t(1))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            cache.ssd_bytes(),
            1,
            "bytes stay accounted until the file is gone"
        );
        fs::remove_dir(&file).unwrap();
        fs::rename(backup, &file).unwrap();
        assert_eq!(cache.evict_expired(t(1)).unwrap(), 1);
        assert!(!file.exists());
        assert_eq!(cache.ssd_bytes(), 0);
    }

    #[test]
    fn crc32c_matches_rfc3720_and_software_reference_across_lengths() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_software(b"123456789"), 0xE306_9283);
        let buf: Vec<u8> = (0..4099usize).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        for len in [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 31, 63, 64, 129, 1024, 4099] {
            assert_eq!(crc32c(&buf[..len]), crc32c_software(&buf[..len]), "len={len}");
        }
    }

    #[test]
    fn ssd_budget_cap_evicts_lru_spilled_files() {
        let dir = TempDir::new("ssd_budget_cap");
        let mut cache = store(32, Some(&dir)).with_ssd_budget_bytes(64);
        let p1 = text(b"t", &[1, 2, 3, 4]);
        let p2 = text(b"t", &[5, 6, 7, 8]);
        let p3 = text(b"t", &[9, 10, 11, 12]);
        let p4 = text(b"t", &[13, 14, 15, 16]);
        let payload = [0xABu8; 32];
        put(&mut cache, ttl(60), ("t", "r1"), &p1, 4, &payload, t(0));
        put(&mut cache, ttl(60), ("t", "r2"), &p2, 4, &payload, t(1));
        put(&mut cache, ttl(60), ("t", "r3"), &p3, 4, &payload, t(2));
        put(&mut cache, ttl(60), ("t", "r4"), &p4, 4, &payload, t(3));
        assert!(cache.ram_bytes() <= 32);
        assert!(cache.ssd_bytes() <= 64);
        assert_eq!(dir.files().len(), 2);
        assert!(cache.lookup_deepest("t", "r1", &p1, t(4)).unwrap().is_none());
        assert!(cache.lookup_deepest("t", "r4", &p4, t(4)).unwrap().is_some());
    }

    #[test]
    fn checkpoint_file_rejects_impossible_lengths_before_allocating() {
        let dir = TempDir::new("length");
        let id = Key256([17; 32]);
        let prefix = Key256([22; 32]);
        let path = write_checkpoint_file(&dir.0, &id, 1, &prefix, t(10), b"session").unwrap();
        for len in [6, 8, usize::MAX] {
            assert!(matches!(
                read_checkpoint_file(&path, &id, &prefix, len, t(1)),
                Err(SessionCacheError::CorruptedCheckpoint { .. })
            ));
        }
    }

    #[test]
    fn checkpoint_file_reads_into_the_returned_buffer_even_after_short_reads() {
        struct PartialReader {
            input: std::io::Cursor<Vec<u8>>,
            payload_ptr: Option<usize>,
        }
        impl Read for PartialReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.input.position() == CHECKPOINT_FILE_HEADER_BYTES as u64
                    && self.payload_ptr.is_none()
                {
                    self.payload_ptr = Some(buf.as_ptr() as usize);
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                let n = buf.len().min(5);
                self.input.read(&mut buf[..n])
            }
        }
        let dir = TempDir::new("partial");
        let id = Key256([21; 32]);
        let prefix = Key256([14; 32]);
        let bytes: Vec<u8> = (0..16391).map(|n| n as u8).collect();
        let path = write_checkpoint_file(&dir.0, &id, 4, &prefix, t(10), &bytes).unwrap();
        let raw = fs::read(&path).unwrap();
        let len = raw.len() as u64;
        let mut reader = PartialReader {
            input: std::io::Cursor::new(raw),
            payload_ptr: None,
        };
        let payload: Arc<[u8]> =
            read_checkpoint(&mut reader, len, &path, &id, &prefix, bytes.len(), t(1)).unwrap();
        assert_eq!(&*payload, bytes.as_slice());
        assert_eq!(reader.payload_ptr, Some(payload.as_ptr() as usize));
        assert_eq!(Arc::strong_count(&payload), 1);
    }

    #[test]
    fn checkpoint_file_rejects_truncation_growth_and_bad_header_or_body() {
        let dir = TempDir::new("partial_failure");
        let id = Key256([3; 32]);
        let prefix = Key256([75; 32]);
        let bytes = b"complete session";
        let path = write_checkpoint_file(&dir.0, &id, 1, &prefix, t(10), bytes).unwrap();
        let raw = fs::read(&path).unwrap();
        let read = |mut data: &[u8], now| {
            read_checkpoint(&mut data, raw.len() as u64, &path, &id, &prefix, bytes.len(), now)
        };
        for end in [0, CHECKPOINT_FILE_HEADER_BYTES - 1, raw.len() - 1] {
            assert!(matches!(read(&raw[..end], t(1)), Err(SessionCacheError::CorruptedCheckpoint { .. })));
        }
        let mut extra = raw.clone();
        extra.push(0);
        assert!(matches!(read(&extra, t(1)), Err(SessionCacheError::CorruptedCheckpoint { .. })));
        for i in [0, 8, 16, 24, 28, raw.len() - 1] {
            let mut altered = raw.clone();
            altered[i] ^= 1;
            assert!(matches!(read(&altered, t(1)), Err(SessionCacheError::CorruptedCheckpoint { .. })));
        }
        assert!(matches!(read(&raw, t(10)), Err(SessionCacheError::CorruptedCheckpoint { .. })));
        assert_eq!(&*read(&raw, t(1)).unwrap(), bytes);
    }

    #[test]
    fn large_checkpoint_validation_reuses_the_destination_and_seals_failed_reads() {
        let dir = TempDir::new("large-staged");
        let id = Key256([3; 32]);
        let prefix_key = Key256([9; 32]);
        let n = 4 * 1024 * 1024 + 37;
        let payload: Vec<u8> = (0..n).map(|i| (i * 37 + i / 19) as u8).collect();
        let path = write_checkpoint_file(&dir.0, &id, 1, &prefix_key, t(10), &payload).unwrap();
        let pending = PendingSsdRead {
            id, path, expected_len: n, depth: 31, prefix_key, now: t(1),
        };
        let mut storage = vec![0xee; n + 7];
        let addr = storage.as_ptr();
        for cancel_at in [1, 2, 3, 4, usize::MAX] {
            let mut checks = 0;
            let ready = ConversationCheckpointStore::execute_ssd_read_into(&pending, &mut storage, || {
                checks += 1;
                checks == cancel_at
            }).unwrap();
            assert_eq!(ready, cancel_at == usize::MAX);
            if ready {
                assert_eq!(storage.as_ptr(), addr);
                assert_eq!(&storage[..n], &payload);
            } else {
                assert!(storage[..n].iter().all(|&b| b == 0));
            }
            assert_eq!(&storage[n..], &[0xee; 7]);
        }
        let mut bad = fs::read(&pending.path).unwrap();
        *bad.last_mut().unwrap() ^= 1;
        fs::write(&pending.path, bad).unwrap();
        let read = |dst: &mut [u8]| ConversationCheckpointStore::execute_ssd_read_into(&pending, dst, || false);
        assert!(matches!(read(&mut storage), Err(SessionCacheError::CorruptedCheckpoint { reason, .. })
            if reason == "payload CRC32C mismatch"));
        assert!(storage[..n].iter().all(|&b| b == 0));
        fs::remove_file(&pending.path).unwrap();
        assert!(matches!(read(&mut storage), Err(SessionCacheError::Io(_))));
        assert_eq!(&storage[n..], &[0xee; 7]);
    }

    #[test]
    fn staged_checkpoint_preserves_guards_and_rejects_every_untrusted_input() {
        let dir = TempDir::new("staged");
        let id = Key256([3; 32]);
        let prefix_key = Key256([9; 32]);
        let payload = b"session payload with odd byte count!";
        let path = write_checkpoint_file(&dir.0, &id, 1, &prefix_key, t(10), payload).unwrap();
        let raw = fs::read(&path).unwrap();
        let mut pending = PendingSsdRead {
            id, path, expected_len: payload.len(), depth: 31, prefix_key, now: t(1),
        };
        let read = |pending: &PendingSsdRead, dst: &mut [u8]| {
            ConversationCheckpointStore::execute_ssd_read_into(pending, dst, || false)
        };
        let mut staging = vec![0xee; payload.len() + 9];
        let n = payload.len();
        assert!(read(&pending, &mut staging[..n - 1]).is_err());
        assert!(staging.iter().all(|&b| b == 0xee));
        read(&pending, &mut staging).unwrap();
        assert_eq!(&staging[..n], payload);
        assert_eq!(&staging[n..], &[0xee; 9]);
        pending.now = t(10);
        assert!(read(&pending, &mut staging).is_err());
        pending.now = t(1);
        pending.prefix_key = Key256([0; 32]);
        assert!(read(&pending, &mut staging).is_err());
        pending.prefix_key = prefix_key;
        for index in [0, 16, 24, 28, raw.len() - 1, raw.len()] {
            let mut data = raw.clone();
            if index == raw.len() {
                data.pop();
            } else {
                data[index] ^= 1;
            }
            fs::write(&pending.path, data).unwrap();
            staging[..n].fill(0xcd);
            assert!(read(&pending, &mut staging).is_err());
            assert!(staging[..n].iter().all(|&b| b == 0));
            assert_eq!(&staging[n..], &[0xee; 9]);
        }
    }

    #[test]
    fn unlocked_spill_and_read_roundtrip_and_aad_rejects_swapped_file() {
        let dir = TempDir::new("unlocked_spill_aad");
        let mut cache = store(32, Some(&dir)).with_ssd_budget_bytes(256);
        let p1 = text(b"t", &[10, 20, 30]);
        let p2 = text(b"t", &[40, 50, 60]);
        let (out1, spills1) = cache
            .put_checkpoint_no_io(
                ttl(60),
                CheckpointPut {
                    tenant_id: "t",
                    run_id: "r1",
                    prefix: &p1,
                    depth: 3,
                    payload: &[1u8; 32],
                    deletion_fence: None,
                },
                t(0),
            )
            .unwrap();
        assert_eq!(out1, PutOutcome::Stored(Tier::HostRam));
        assert!(spills1.is_empty());

        let (out2, spills2) = cache
            .put_checkpoint_no_io(
                ttl(60),
                CheckpointPut {
                    tenant_id: "t",
                    run_id: "r2",
                    prefix: &p2,
                    depth: 3,
                    payload: &[2u8; 32],
                    deletion_fence: None,
                },
                t(1),
            )
            .unwrap();
        assert_eq!(out2, PutOutcome::Stored(Tier::HostRam));
        assert_eq!(spills2.len(), 1);
        let done = ConversationCheckpointStore::execute_ssd_spill(&spills2[0]).unwrap();
        assert!(cache.commit_ssd_spill(done).unwrap());
        assert_eq!(cache.ram_bytes(), 32);
        assert_eq!(cache.ssd_bytes(), 32);

        let step = cache.lookup_best_no_io("t", "r1", &p1, t(2)).unwrap().unwrap();
        let pending = match step {
            LookupStep::NeedSsdRead(p) => p,
            LookupStep::Hit(_) => panic!("expected SSD read for r1"),
        };
        let hit = ConversationCheckpointStore::execute_ssd_read(&pending).unwrap();
        assert_eq!(&*hit.payload, &[1u8; 32]);

        let mut forged = pending;
        forged.prefix_key.0[0] ^= 0xFF;
        assert!(matches!(
            ConversationCheckpointStore::execute_ssd_read(&forged),
            Err(SessionCacheError::CorruptedCheckpoint { .. })
        ));
    }

    #[test]
    fn opus_p2_5_versioned_ssd_spill_rejects_stale_same_len_and_aborts_on_failure() {
        let dir = TempDir::new("versioned_spill_p2_5");
        let mut cache = store(32, Some(&dir)).with_ssd_budget_bytes(256);
        let p1 = text(b"t", &[1, 2, 3]);
        let p2 = text(b"t", &[4, 5, 6]);

        let (_, spills0) = cache
            .put_checkpoint_no_io(
                ttl(60),
                CheckpointPut {
                    tenant_id: "t",
                    run_id: "r1",
                    prefix: &p1,
                    depth: 3,
                    payload: &[0xAAu8; 32],
                    deletion_fence: None,
                },
                t(0),
            )
            .unwrap();
        assert!(spills0.is_empty());

        let (_, spills_v1) = cache
            .put_checkpoint_no_io(
                ttl(60),
                CheckpointPut {
                    tenant_id: "t",
                    run_id: "r2",
                    prefix: &p2,
                    depth: 3,
                    payload: &[0xBBu8; 32],
                    deletion_fence: None,
                },
                t(1),
            )
            .unwrap();
        assert_eq!(spills_v1.len(), 1);
        let done_v1 = ConversationCheckpointStore::execute_ssd_spill(&spills_v1[0]).unwrap();

        cache
            .put_checkpoint(
                ttl(60),
                CheckpointPut {
                    tenant_id: "t",
                    run_id: "r1",
                    prefix: &p1,
                    depth: 3,
                    payload: &[0xCCu8; 32],
                    deletion_fence: None,
                },
                t(2),
            )
            .unwrap();
        assert!(!cache.commit_ssd_spill(done_v1).unwrap());
        let hit = cache.lookup_best_for_request("t", "r1", &p1, t(3)).unwrap().unwrap();
        assert_eq!(&*hit.payload, &[0xCCu8; 32]);

        let p3 = text(b"t", &[7, 8, 9]);
        let (_, spills_fail) = cache
            .put_checkpoint_no_io(
                ttl(60),
                CheckpointPut {
                    tenant_id: "t",
                    run_id: "r3",
                    prefix: &p3,
                    depth: 3,
                    payload: &[0xDDu8; 32],
                    deletion_fence: None,
                },
                t(4),
            )
            .unwrap();
        assert_eq!(spills_fail.len(), 1);
        assert!(cache.ram_bytes() > 32);
        cache.abort_ssd_spill(&spills_fail[0]).unwrap();
        assert!(cache.ram_bytes() <= 32);
    }

    #[test]
    fn bench_crc32c_vs_sha256_and_ssd_spill_no_fsync_vs_fsync() {
        use std::io::Write;
        use std::time::Instant;

        let payload = vec![0x5Au8; 16 * 1024 * 1024];
        let t_sha = Instant::now();
        let mut h = Sha256::new();
        h.update(&payload);
        let sha_digest = h.finalize();
        let sha_ms = t_sha.elapsed().as_secs_f64() * 1e3;

        let t_crc = Instant::now();
        let crc_val = crc32c(&payload);
        let crc_ms = t_crc.elapsed().as_secs_f64() * 1e3;
        assert_ne!(sha_digest[0], 0xFF);
        assert_ne!(crc_val, 0);

        let dir = TempDir::new("p1_15_spill_bench");
        let spill_buf = vec![0xA5u8; 4 * 1024 * 1024];
        let p_nofsync = dir.0.join("spill_nofsync.q4ckpt");
        let p_fsync = dir.0.join("spill_fsync.q4ckpt");

        let t_nf = Instant::now();
        {
            let tmp = dir.0.join("spill_nofsync.tmp");
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&spill_buf).unwrap();
            drop(f);
            std::fs::rename(&tmp, &p_nofsync).unwrap();
        }
        let nofsync_ms = t_nf.elapsed().as_secs_f64() * 1e3;

        let t_fs = Instant::now();
        {
            let tmp = dir.0.join("spill_fsync.tmp");
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&spill_buf).unwrap();
            f.sync_data().unwrap();
            drop(f);
            std::fs::rename(&tmp, &p_fsync).unwrap();
        }
        let fsync_ms = t_fs.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[BENCH_P1_15] 16MiB checksum: SHA-256={:.3}ms ({:.2} GB/s) vs CRC32C={:.3}ms ({:.2} GB/s, {:.2}x) | 4MiB spill: fsync={:.3}ms vs no-fsync={:.3}ms ({:.2}x)",
            sha_ms,
            16.0 / (sha_ms * 1.024),
            crc_ms,
            16.0 / (crc_ms * 1.024),
            sha_ms / crc_ms.max(1e-6),
            fsync_ms,
            nofsync_ms,
            fsync_ms / nofsync_ms.max(1e-6),
        );
    }

    #[test]
    fn batch7_preencoded_checkpoint_inserts_without_rehash_or_copy() {
        let mut store = ConversationCheckpointStore::new(CheckpointStoreConfig {
            ram_budget_bytes: 16 * 1024 * 1024,
            ssd_dir: None,
            max_ttl: Duration::from_secs(3600),
        })
        .expect("store");
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(10_000);
        let tokens: Vec<i32> = (1..=512).collect();
        let prefix = PrefixKeyInput {
            tenant_salt: b"tenant-a",
            weights_fingerprint: 0xDEAD_BEEF,
            token_ids: &tokens,
            image_hashes: &[],
            mrope_positions: &[],
        };
        let payload = vec![0x42u8; 4096];
        let pre = ConversationCheckpointStore::prepare_checkpoint_off_lock(&prefix, 512, payload)
            .expect("off-lock prepare");
        let ptr_before = pre.payload.as_ptr();
        let (outcome, spills) = store
            .put_preencoded_checkpoint_no_io(
                CacheRetentionPolicy::from_client(false, None),
                PreencodedCheckpointPut {
                    tenant_id: "tenant-a",
                    run_id: "run-1",
                    depth: 512,
                    pre,
                    deletion_fence: None,
                },
                now,
            )
            .expect("preencoded insert");
        assert_eq!(outcome, PutOutcome::Stored(Tier::HostRam));
        assert!(spills.is_empty());
        let step = store
            .lookup_best_no_io("tenant-a", "run-1", &prefix, now)
            .expect("restore")
            .expect("hit");
        match step {
            LookupStep::Hit(h) => {
                assert_eq!(h.depth, 512);
                assert_eq!(h.payload.as_ptr(), ptr_before, "Arc<[u8]> must be stored zero-copy");
            }
            LookupStep::NeedSsdRead(_) => panic!("expected HostRam hit"),
        }
    }

    #[test]
    fn persistent_store_preserves_q4ckpt_across_boot_and_drop_but_cleans_tmp() {
        let dir = TempDir::new("persistent_q4ckpt");
        let ckpt = dir.0.join("session_keep.q4ckpt");
        let tmp = dir.0.join("session_partial.q4ckpt.tmp");
        fs::write(&ckpt, b"persisted").unwrap();
        fs::write(&tmp, b"partial").unwrap();

        let store = ConversationCheckpointStore::open_with_persistence(
            CheckpointStoreConfig {
                ram_budget_bytes: 0,
                ssd_dir: Some(dir.0.clone()),
                max_ttl: Duration::from_secs(600),
            },
            true,
        )
        .unwrap();
        assert_eq!(dir.files(), vec!["session_keep.q4ckpt".to_string()]);
        drop(store);
        assert_eq!(
            dir.files(),
            vec!["session_keep.q4ckpt".to_string()],
            "clean shutdown with persistence enabled must not wipe .q4ckpt files"
        );
    }

    #[test]
    fn persistent_store_reloads_index_across_restart_and_persists_evictions() {
        let dir = TempDir::new("persistent_reload");
        let tokens: Vec<i32> = (0..128).collect();
        let prefix = text(b"tenant-a", &tokens);
        let payload = vec![0x5Au8; 64];
        let now = SystemTime::now();

        let cfg = CheckpointStoreConfig {
            ram_budget_bytes: 0,
            ssd_dir: Some(dir.0.clone()),
            max_ttl: DEFAULT_MAX_TTL,
        };
        let mut s1 = ConversationCheckpointStore::open_with_persistence(cfg.clone(), true).unwrap();
        assert_eq!(
            s1.put_checkpoint(
                ttl(3600),
                CheckpointPut {
                    tenant_id: "tenant-a",
                    run_id: "run-1",
                    prefix: &prefix,
                    depth: 128,
                    payload: &payload,
                    deletion_fence: None,
                },
                now,
            )
            .unwrap(),
            PutOutcome::Stored(Tier::Ssd)
        );
        assert_eq!(s1.ssd_bytes(), payload.len());
        drop(s1);

        let mut s2 = ConversationCheckpointStore::open_with_persistence(cfg.clone(), true).unwrap();
        assert_eq!(s2.len(), 1);
        assert_eq!(s2.ssd_bytes(), payload.len());
        let hit = s2
            .lookup_deepest("tenant-a", "run-1", &prefix, now)
            .unwrap()
            .expect("checkpoint must survive restart");
        assert_eq!(hit.depth, 128);
        assert_eq!(hit.tier, Tier::Ssd);
        assert_eq!(hit.payload.as_ref(), payload.as_slice());

        assert_eq!(s2.evict_run("tenant-a", "run-1").unwrap(), 1);
        drop(s2);

        let s3 = ConversationCheckpointStore::open_with_persistence(cfg, true).unwrap();
        assert_eq!(s3.len(), 0);
        assert_eq!(s3.ssd_bytes(), 0);
    }

    #[test]
    fn persistent_store_skips_corrupt_index_and_expired_entries() {
        let dir = TempDir::new("persistent_corrupt_expired");
        let tokens: Vec<i32> = (0..64).collect();
        let prefix = text(b"tenant-a", &tokens);
        let cfg = CheckpointStoreConfig {
            ram_budget_bytes: 0,
            ssd_dir: Some(dir.0.clone()),
            max_ttl: DEFAULT_MAX_TTL,
        };
        let mut s = ConversationCheckpointStore::open_with_persistence(cfg.clone(), true).unwrap();
        let past = SystemTime::now() - Duration::from_secs(120);
        s.put_checkpoint(
            ttl(10),
            CheckpointPut {
                tenant_id: "tenant-a",
                run_id: "run-old",
                prefix: &prefix,
                depth: 64,
                payload: &[1u8; 32],
                deletion_fence: None,
            },
            past,
        )
        .unwrap();
        drop(s);

        let reloaded = ConversationCheckpointStore::open_with_persistence(cfg.clone(), true).unwrap();
        assert_eq!(reloaded.len(), 0);
        assert_eq!(reloaded.ssd_bytes(), 0);
        drop(reloaded);

        fs::write(dir.0.join("q4ckpt_index.q4idx"), b"BADINDEX12345678").unwrap();
        let recovered = ConversationCheckpointStore::open_with_persistence(cfg, true).unwrap();
        assert_eq!(recovered.len(), 0);
    }

    #[test]
    fn persistent_store_flushes_hot_ram_entries_to_ssd_on_drop_and_replays_after_restart() {
        let dir = TempDir::new("persistent_flush_ram");
        let tokens: Vec<i32> = (0..160).collect();
        let p0 = text(b"tenant-a", &tokens[..64]);
        let p1 = text(b"tenant-a", &tokens[..96]);
        let p2 = text(b"tenant-a", &tokens[..128]);
        let p_exp = text(b"tenant-a", &tokens[..160]);
        let now = SystemTime::now();
        let past = now - Duration::from_secs(120);
        let cfg = CheckpointStoreConfig {
            ram_budget_bytes: 1 << 20,
            ssd_dir: Some(dir.0.clone()),
            max_ttl: DEFAULT_MAX_TTL,
        };
        let mut s1 = ConversationCheckpointStore::open_with_persistence(cfg.clone(), true)
            .unwrap()
            .with_ssd_budget_bytes(160);
        let save_pre = |s: &mut ConversationCheckpointStore,
                        run_id: &str,
                        prefix: &PrefixKeyInput<'_>,
                        depth: usize,
                        fill: u8,
                        policy: CacheRetentionPolicy,
                        at: SystemTime| {
            let pre = ConversationCheckpointStore::prepare_checkpoint_off_lock(
                prefix,
                depth,
                vec![fill; 64],
            )
            .unwrap();
            let (out, spills) = s
                .put_preencoded_checkpoint_no_io(
                    policy,
                    PreencodedCheckpointPut {
                        tenant_id: "tenant-a",
                        run_id,
                        depth,
                        pre,
                        deletion_fence: None,
                    },
                    at,
                )
                .unwrap();
            assert_eq!(out, PutOutcome::Stored(Tier::HostRam));
            assert!(spills.is_empty());
        };
        save_pre(&mut s1, "run-expired", &p_exp, 160, 0xEE, ttl(10), past);
        save_pre(&mut s1, "run-old", &p0, 64, 0x11, ttl(3600), now);
        save_pre(&mut s1, "run-mid", &p1, 96, 0x22, ttl(3600), now);
        save_pre(&mut s1, "run-q4idx", &p2, 128, 0x33, ttl(3600), now);
        assert_eq!(s1.ram_bytes(), 256);
        assert_eq!(s1.ssd_bytes(), 0);
        drop(s1);

        let mut s2 = ConversationCheckpointStore::open_with_persistence(cfg, true)
            .unwrap()
            .with_ssd_budget_bytes(160);
        assert_eq!(s2.len(), 2);
        assert_eq!(s2.ssd_bytes(), 128);
        assert!(
            s2.lookup_best_no_io("tenant-a", "run-expired", &p_exp, now)
                .unwrap()
                .is_none()
        );
        assert!(
            s2.lookup_best_no_io("tenant-a", "run-old", &p0, now)
                .unwrap()
                .is_none()
        );
        let step_mid = s2
            .lookup_best_no_io("tenant-a", "run-mid", &p1, now)
            .unwrap()
            .expect("mid hot RAM checkpoint must survive restart");
        match step_mid {
            LookupStep::NeedSsdRead(pending) => {
                let hit = ConversationCheckpointStore::execute_ssd_read(&pending).unwrap();
                assert_eq!(hit.depth, 96);
                assert_eq!(hit.payload.as_ref(), &[0x22u8; 64]);
            }
            LookupStep::Hit(_) => panic!("expected SSD reload after restart"),
        }
        let step_new = s2
            .lookup_best_no_io("tenant-a", "run-q4idx", &p2, now)
            .unwrap()
            .expect("newest hot RAM checkpoint must survive restart");
        match step_new {
            LookupStep::NeedSsdRead(pending) => {
                let hit = ConversationCheckpointStore::execute_ssd_read(&pending).unwrap();
                assert_eq!(hit.depth, 128);
                assert_eq!(hit.tier, Tier::Ssd);
                assert_eq!(hit.payload.as_ref(), &[0x33u8; 64]);
            }
            LookupStep::Hit(_) => panic!("expected SSD reload after restart"),
        }
    }
}
