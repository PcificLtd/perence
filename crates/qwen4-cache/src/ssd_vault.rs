use crate::kv_pool::{KvPageId, KvPagePool};
use crate::radix::{HybridRadixTree, PageHash, RadixNodeId};
use crate::ssm_pool::{SsmSlotId, SsmSlotRole, SsmStatePool};
use crate::CacheError;
use qwen4_core::KvCacheDType;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use thiserror::Error;

/// Default NVMe SSD mount path for the L3 prefix vault on DGX Spark.
pub const DEFAULT_VAULT_DIR: &str = "/var/cache/qwen4-vault";

const VAULT_MAGIC: [u8; 8] = *b"Q4VAULT1";
const VAULT_FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 8 + 4 + 1 + 3 + 7 * 8; // 72 bytes
const TRAILER_BYTES: usize = 8; // 64-bit integrity checksum

#[derive(Debug, Error)]
pub enum VaultError {
    #[error("cache error: {0}")]
    Cache(#[from] CacheError),
    #[error("vault I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid vault configuration: {0}")]
    InvalidConfig(String),
    #[error("snapshot size ({snapshot_bytes} bytes) exceeds vault max_bytes budget ({max_bytes} bytes)")]
    SnapshotExceedsBudget {
        snapshot_bytes: u64,
        max_bytes: u64,
    },
    #[error("corrupted vault snapshot at {path}: {reason}")]
    CorruptedSnapshot { path: PathBuf, reason: String },
    #[error("KV backing buffer too small: required at least {required} bytes, got {actual}")]
    BufferTooSmall { required: usize, actual: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsdVaultConfig {
    pub vault_dir: PathBuf,
    pub max_bytes: u64,
}

impl SsdVaultConfig {
    pub fn new(vault_dir: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            vault_dir: vault_dir.into(),
            max_bytes,
        }
    }
}

/// Borrowed inputs required to persist a hybrid KV + SSM prefix snapshot to NVMe SSD.
pub struct PrefixSnapshotInput<'a> {
    pub page_hashes: &'a [PageHash],
    pub token_len: usize,
    pub kv_page_ids: &'a [KvPageId],
    pub kv_pool: &'a KvPagePool,
    pub kv_backing: &'a [u8],
    pub ssm_state_bytes: &'a [u8],
    pub conv_state_bytes: &'a [u8],
}

/// Metadata describing a persisted vault snapshot on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSnapshotMeta {
    pub terminal_hash: PageHash,
    pub path: PathBuf,
    pub num_pages: usize,
    pub token_len: usize,
    pub file_bytes: u64,
    pub checksum: u64,
    pub evicted_entries: usize,
}

/// Result of restoring a persisted hybrid prefix snapshot from NVMe SSD back into memory pools and RadixTree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredPrefix {
    pub terminal_hash: PageHash,
    pub matched_pages: usize,
    pub token_len: usize,
    pub kv_page_ids: Vec<KvPageId>,
    pub ssm_checkpoint_slot: SsmSlotId,
    pub leaf_node_id: RadixNodeId,
    pub file_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct VaultEntry {
    file_bytes: u64,
    last_access_tick: u64,
}

/// Streaming 64-bit integrity checksum (FNV-1a + SplitMix64 avalanche) over vault file bytes.
struct VaultChecksum {
    state: u64,
}

impl VaultChecksum {
    fn new() -> Self {
        Self {
            state: 0xcbf2_9ce4_8422_2325,
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(FNV_PRIME);
        }
    }

    fn finish(self) -> u64 {
        let mut h = self.state;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        h
    }
}

fn kv_dtype_to_u8(dtype: KvCacheDType) -> u8 {
    match dtype {
        KvCacheDType::BF16 => 0,
        KvCacheDType::FP8E4M3 => 1,
    }
}

fn u8_to_kv_dtype(code: u8) -> Option<KvCacheDType> {
    match code {
        0 => Some(KvCacheDType::BF16),
        1 => Some(KvCacheDType::FP8E4M3),
        _ => None,
    }
}

fn parse_snapshot_filename(name: &str) -> Option<PageHash> {
    let hex = name.strip_suffix(".q4v")?;
    if hex.len() != 16 {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

fn read_u64_le(buf: &[u8], cursor: &mut usize, path: &Path) -> Result<u64, VaultError> {
    let end = cursor
        .checked_add(8)
        .filter(|&e| e <= buf.len())
        .ok_or_else(|| VaultError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: "unexpected EOF while reading u64".into(),
        })?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&buf[*cursor..end]);
    *cursor = end;
    Ok(u64::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], cursor: &mut usize, path: &Path) -> Result<u32, VaultError> {
    let end = cursor
        .checked_add(4)
        .filter(|&e| e <= buf.len())
        .ok_or_else(|| VaultError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: "unexpected EOF while reading u32".into(),
        })?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(&buf[*cursor..end]);
    *cursor = end;
    Ok(u32::from_le_bytes(arr))
}

/// L3 NVMe SSD Prefix Vault (DeepSeek 3FS / HiCache style) with atomic writes, checksums, and LRU disk eviction.
#[derive(Debug)]
pub struct SsdPrefixVault {
    config: SsdVaultConfig,
    entries: HashMap<PageHash, VaultEntry>,
    lru_order: BTreeSet<(u64, PageHash)>,
    used_bytes: u64,
    tick: u64,
    temp_seq: u64,
}

impl SsdPrefixVault {
    /// Opens or creates an NVMe prefix vault directory and rebuilds its disk LRU index from existing snapshots.
    pub fn open(config: SsdVaultConfig) -> Result<Self, VaultError> {
        if config.max_bytes == 0 {
            return Err(VaultError::InvalidConfig(
                "max_bytes must be greater than 0".into(),
            ));
        }
        fs::create_dir_all(&config.vault_dir)?;

        let mut discovered: Vec<(u128, PageHash, u64)> = Vec::new();
        for dir_entry in fs::read_dir(&config.vault_dir)? {
            let dir_entry = dir_entry?;
            let path = dir_entry.path();
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            // Clean up any partial temp files left behind by a prior crash
            if file_name.starts_with('.') && file_name.ends_with(".tmp") {
                let _ = fs::remove_file(&path);
                continue;
            }
            let Some(hash) = parse_snapshot_filename(file_name) else {
                continue;
            };
            let meta = dir_entry.metadata()?;
            if !meta.is_file() {
                continue;
            }
            let mtime_nanos = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            discovered.push((mtime_nanos, hash, meta.len()));
        }

        discovered.sort_by_key(|&(mtime, hash, _)| (mtime, hash));

        let mut entries = HashMap::with_capacity(discovered.len());
        let mut lru_order = BTreeSet::new();
        let mut used_bytes = 0u64;
        let mut tick = 0u64;
        for (_, hash, len) in discovered {
            tick += 1;
            entries.insert(
                hash,
                VaultEntry {
                    file_bytes: len,
                    last_access_tick: tick,
                },
            );
            lru_order.insert((tick, hash));
            used_bytes = used_bytes.saturating_add(len);
        }

        let mut vault = Self {
            config,
            entries,
            lru_order,
            used_bytes,
            tick,
            temp_seq: 0,
        };
        // Enforce max_bytes if an existing directory is reopened with a tighter disk cap
        vault.evict_to_fit(0)?;
        Ok(vault)
    }

    pub fn vault_dir(&self) -> &Path {
        &self.config.vault_dir
    }

    pub fn max_bytes(&self) -> u64 {
        self.config.max_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn contains_terminal_hash(&self, terminal_hash: PageHash) -> bool {
        self.entries.contains_key(&terminal_hash)
    }

    pub fn snapshot_path(&self, terminal_hash: PageHash) -> PathBuf {
        self.config
            .vault_dir
            .join(format!("{terminal_hash:016x}.q4v"))
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn touch_entry(&mut self, terminal_hash: PageHash) {
        let new_tick = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&terminal_hash) {
            let old_tick = entry.last_access_tick;
            entry.last_access_tick = new_tick;
            self.lru_order.remove(&(old_tick, terminal_hash));
            self.lru_order.insert((new_tick, terminal_hash));
        }
    }

    fn evict_to_fit(&mut self, incoming_bytes: u64) -> Result<usize, VaultError> {
        let mut evicted = 0;
        while self.used_bytes.saturating_add(incoming_bytes) > self.config.max_bytes {
            let Some((_, oldest_hash)) = self.lru_order.pop_first() else {
                break;
            };
            if let Some(entry) = self.entries.remove(&oldest_hash) {
                let path = self.snapshot_path(oldest_hash);
                match fs::remove_file(&path) {
                    Ok(()) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => return Err(VaultError::Io(err)),
                }
                self.used_bytes = self.used_bytes.saturating_sub(entry.file_bytes);
                evicted += 1;
            }
        }
        Ok(evicted)
    }

    /// Atomically persists a prefix snapshot (temp file + sync + rename) with checksum and LRU disk eviction.
    pub fn store_prefix_snapshot(
        &mut self,
        input: &PrefixSnapshotInput<'_>,
    ) -> Result<StoredSnapshotMeta, VaultError> {
        if input.page_hashes.is_empty() {
            return Err(VaultError::InvalidConfig(
                "cannot persist an empty prefix snapshot".into(),
            ));
        }
        if input.page_hashes.len() != input.kv_page_ids.len() {
            return Err(VaultError::InvalidConfig(format!(
                "page_hashes len ({}) != kv_page_ids len ({})",
                input.page_hashes.len(),
                input.kv_page_ids.len()
            )));
        }

        let terminal_hash = *input
            .page_hashes
            .last()
            .ok_or_else(|| VaultError::InvalidConfig("empty page_hashes".into()))?;
        let full_layers = input.kv_pool.full_attention_layers();
        let bytes_per_page_layer = input.kv_pool.config().bytes_per_page_per_layer();
        let num_pages = input.page_hashes.len();
        let num_layers = full_layers.len();

        // Validate KV backing slices up front before touching disk or evicting existing entries
        for &layer in full_layers {
            for &page_id in input.kv_page_ids {
                let off = input.kv_pool.page_layer_byte_offset(layer, page_id)? as usize;
                let end = off.checked_add(bytes_per_page_layer).ok_or(
                    VaultError::BufferTooSmall {
                        required: usize::MAX,
                        actual: input.kv_backing.len(),
                    },
                )?;
                if end > input.kv_backing.len() {
                    return Err(VaultError::BufferTooSmall {
                        required: end,
                        actual: input.kv_backing.len(),
                    });
                }
            }
        }

        let kv_payload_bytes = num_layers
            .checked_mul(num_pages)
            .and_then(|v| v.checked_mul(bytes_per_page_layer))
            .ok_or_else(|| VaultError::InvalidConfig("KV payload size overflow".into()))?;
        let total_file_bytes = (HEADER_BYTES
            + num_pages * 8
            + num_layers * 8
            + kv_payload_bytes
            + input.ssm_state_bytes.len()
            + input.conv_state_bytes.len()
            + TRAILER_BYTES) as u64;

        if total_file_bytes > self.config.max_bytes {
            return Err(VaultError::SnapshotExceedsBudget {
                snapshot_bytes: total_file_bytes,
                max_bytes: self.config.max_bytes,
            });
        }

        // If overwriting an existing snapshot for the same terminal_hash, remove its old accounting first
        let prev_entry = self.entries.remove(&terminal_hash);
        if let Some(prev) = prev_entry {
            self.lru_order.remove(&(prev.last_access_tick, terminal_hash));
            self.used_bytes = self.used_bytes.saturating_sub(prev.file_bytes);
        }
        let evicted_entries = self.evict_to_fit(total_file_bytes)?;

        let final_path = self.snapshot_path(terminal_hash);
        self.temp_seq += 1;
        let tmp_path = self.config.vault_dir.join(format!(
            ".{terminal_hash:016x}.{}.{}.tmp",
            std::process::id(),
            self.temp_seq
        ));

        let restore_prev = |entries: &mut HashMap<PageHash, VaultEntry>,
                            lru_order: &mut BTreeSet<(u64, PageHash)>,
                            used_bytes: &mut u64| {
            if let Some(prev) = prev_entry {
                entries.insert(terminal_hash, prev);
                lru_order.insert((prev.last_access_tick, terminal_hash));
                *used_bytes = used_bytes.saturating_add(prev.file_bytes);
            }
        };

        let checksum = match self.write_snapshot_file(&tmp_path, input) {
            Ok(csum) => csum,
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                restore_prev(&mut self.entries, &mut self.lru_order, &mut self.used_bytes);
                return Err(err);
            }
        };
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            restore_prev(&mut self.entries, &mut self.lru_order, &mut self.used_bytes);
            return Err(VaultError::Io(err));
        }

        let now = self.next_tick();
        self.entries.insert(
            terminal_hash,
            VaultEntry {
                file_bytes: total_file_bytes,
                last_access_tick: now,
            },
        );
        self.lru_order.insert((now, terminal_hash));
        self.used_bytes = self.used_bytes.saturating_add(total_file_bytes);

        Ok(StoredSnapshotMeta {
            terminal_hash,
            path: final_path,
            num_pages,
            token_len: input.token_len,
            file_bytes: total_file_bytes,
            checksum,
            evicted_entries,
        })
    }

    fn write_snapshot_file(
        &self,
        tmp_path: &Path,
        input: &PrefixSnapshotInput<'_>,
    ) -> Result<u64, VaultError> {
        let file = File::create(tmp_path)?;
        let mut writer = BufWriter::new(file);
        let mut hasher = VaultChecksum::new();

        let mut write_hashed = |bytes: &[u8]| -> Result<(), VaultError> {
            writer.write_all(bytes)?;
            hasher.update(bytes);
            Ok(())
        };

        let full_layers = input.kv_pool.full_attention_layers();
        let bytes_per_page_layer = input.kv_pool.config().bytes_per_page_per_layer();

        // Fixed 72-byte header
        write_hashed(&VAULT_MAGIC)?;
        write_hashed(&VAULT_FORMAT_VERSION.to_le_bytes())?;
        write_hashed(&[kv_dtype_to_u8(input.kv_pool.kv_dtype()), 0, 0, 0])?;
        write_hashed(&(input.token_len as u64).to_le_bytes())?;
        write_hashed(&(input.kv_pool.page_size() as u64).to_le_bytes())?;
        write_hashed(&(input.page_hashes.len() as u64).to_le_bytes())?;
        write_hashed(&(full_layers.len() as u64).to_le_bytes())?;
        write_hashed(&(bytes_per_page_layer as u64).to_le_bytes())?;
        write_hashed(&(input.ssm_state_bytes.len() as u64).to_le_bytes())?;
        write_hashed(&(input.conv_state_bytes.len() as u64).to_le_bytes())?;

        // Variable metadata: page hashes + full-attention layer indices
        for &hash in input.page_hashes {
            write_hashed(&hash.to_le_bytes())?;
        }
        for &layer in full_layers {
            write_hashed(&(layer as u64).to_le_bytes())?;
        }

        // Layer-major BF16/FP8 KV page payloads
        for &layer in full_layers {
            for &page_id in input.kv_page_ids {
                let off = input.kv_pool.page_layer_byte_offset(layer, page_id)? as usize;
                let slice = &input.kv_backing[off..off + bytes_per_page_layer];
                write_hashed(slice)?;
            }
        }

        // BF16 SSM recurrent state + conv_state window
        write_hashed(input.ssm_state_bytes)?;
        write_hashed(input.conv_state_bytes)?;

        // Integrity checksum trailer
        let checksum = hasher.finish();
        writer.write_all(&checksum.to_le_bytes())?;
        writer.flush()?;
        let file = writer.into_inner().map_err(|e| VaultError::Io(e.into_error()))?;
        file.sync_all()?;
        Ok(checksum)
    }

    /// Finds the longest matching persisted prefix for `page_hashes`, validates its integrity checksum,
    /// allocates fresh KV pages + an SSM checkpoint slot, restores bit-exact KV + SSM/conv bytes,
    /// and re-registers the prefix in `radix_tree`.
    pub fn lookup_and_restore_prefix(
        &mut self,
        page_hashes: &[PageHash],
        kv_pool: &mut KvPagePool,
        kv_backing: &mut [u8],
        ssm_pool: &mut SsmStatePool,
        radix_tree: &mut HybridRadixTree,
    ) -> Result<Option<RestoredPrefix>, VaultError> {
        for candidate_len in (1..=page_hashes.len()).rev() {
            let terminal_hash = page_hashes[candidate_len - 1];
            if !self.entries.contains_key(&terminal_hash) {
                continue;
            }
            let path = self.snapshot_path(terminal_hash);
            let mut raw = Vec::new();
            File::open(&path)?.read_to_end(&mut raw)?;

            if raw.len() < HEADER_BYTES + TRAILER_BYTES {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: format!("file too short ({} bytes)", raw.len()),
                });
            }

            // 1. Validate 64-bit integrity checksum over entire body before trusting any header fields
            let body_len = raw.len() - TRAILER_BYTES;
            let mut trailer = [0u8; 8];
            trailer.copy_from_slice(&raw[body_len..]);
            let stored_checksum = u64::from_le_bytes(trailer);
            let mut hasher = VaultChecksum::new();
            hasher.update(&raw[..body_len]);
            let computed_checksum = hasher.finish();
            if stored_checksum != computed_checksum {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: format!(
                        "checksum mismatch: stored={stored_checksum:#018x}, computed={computed_checksum:#018x}"
                    ),
                });
            }

            // 2. Parse & validate fixed header against live pool geometry
            if raw[..8] != VAULT_MAGIC {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: "invalid vault magic header".into(),
                });
            }
            let mut cursor = 8usize;
            let version = read_u32_le(&raw[..body_len], &mut cursor, &path)?;
            if version != VAULT_FORMAT_VERSION {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: format!("unsupported vault version {version}"),
                });
            }
            let dtype_code = raw[cursor];
            cursor += 4; // dtype + 3 reserved bytes
            let stored_dtype =
                u8_to_kv_dtype(dtype_code).ok_or_else(|| VaultError::CorruptedSnapshot {
                    path: path.clone(),
                    reason: format!("unknown KV dtype code {dtype_code}"),
                })?;
            if stored_dtype != kv_pool.kv_dtype() {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: format!(
                        "KV dtype mismatch: snapshot={stored_dtype:?}, pool={:?}",
                        kv_pool.kv_dtype()
                    ),
                });
            }

            let token_len = read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize;
            let page_size = read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize;
            let num_pages = read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize;
            let num_layers = read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize;
            let bytes_per_page_layer = read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize;
            let ssm_len = read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize;
            let conv_len = read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize;

            if page_size != kv_pool.page_size()
                || num_pages != candidate_len
                || num_layers != kv_pool.full_attention_layers().len()
                || bytes_per_page_layer != kv_pool.config().bytes_per_page_per_layer()
                || ssm_len != ssm_pool.config().ssm_state_bytes
                || conv_len != ssm_pool.config().conv_state_bytes
            {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: "snapshot geometry does not match active KV/SSM pools".into(),
                });
            }

            // 3. Parse & verify stored page hashes and full-attention layer indices
            let mut stored_hashes = Vec::with_capacity(num_pages);
            for _ in 0..num_pages {
                stored_hashes.push(read_u64_le(&raw[..body_len], &mut cursor, &path)?);
            }
            if stored_hashes.as_slice() != &page_hashes[..candidate_len] {
                continue;
            }

            let mut stored_layers = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                stored_layers.push(read_u64_le(&raw[..body_len], &mut cursor, &path)? as usize);
            }
            if stored_layers.as_slice() != kv_pool.full_attention_layers() {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: "full-attention layer table mismatch".into(),
                });
            }

            let kv_payload_bytes = num_layers * num_pages * bytes_per_page_layer;
            let expected_end = cursor + kv_payload_bytes + ssm_len + conv_len;
            if expected_end != body_len {
                return Err(VaultError::CorruptedSnapshot {
                    path,
                    reason: format!(
                        "payload length mismatch: expected body {expected_end}, got {body_len}"
                    ),
                });
            }

            let kv_section = &raw[cursor..cursor + kv_payload_bytes];
            let ssm_section = &raw[cursor + kv_payload_bytes..cursor + kv_payload_bytes + ssm_len];
            let conv_section = &raw[cursor + kv_payload_bytes + ssm_len..expected_end];

            // 4. Allocate fresh KV pages + SSM checkpoint slot cleanly (with rollback on any failure)
            let kv_page_ids = kv_pool.allocate_pages(num_pages)?;
            let ssm_slot = match ssm_pool.allocate(SsmSlotRole::PrefixCheckpoint) {
                Ok(slot) => slot,
                Err(err) => {
                    let _ = kv_pool.release_many(&kv_page_ids);
                    return Err(VaultError::Cache(err));
                }
            };

            // Copy KV bytes layer-by-layer into `kv_backing`
            let mut src_cursor = 0usize;
            for &layer in &stored_layers {
                for &page_id in &kv_page_ids {
                    let dst_off = match kv_pool.page_layer_byte_offset(layer, page_id) {
                        Ok(off) => off as usize,
                        Err(err) => {
                            let _ = kv_pool.release_many(&kv_page_ids);
                            let _ = ssm_pool.release(ssm_slot);
                            return Err(VaultError::Cache(err));
                        }
                    };
                    let dst_end = dst_off + bytes_per_page_layer;
                    if dst_end > kv_backing.len() {
                        let _ = kv_pool.release_many(&kv_page_ids);
                        let _ = ssm_pool.release(ssm_slot);
                        return Err(VaultError::BufferTooSmall {
                            required: dst_end,
                            actual: kv_backing.len(),
                        });
                    }
                    kv_backing[dst_off..dst_end]
                        .copy_from_slice(&kv_section[src_cursor..src_cursor + bytes_per_page_layer]);
                    src_cursor += bytes_per_page_layer;
                }
            }

            // Restore BF16 SSM + conv state bytes into the allocated checkpoint slot
            if let Err(err) = ssm_pool.write_slot_bytes(ssm_slot, ssm_section, conv_section) {
                let _ = kv_pool.release_many(&kv_page_ids);
                let _ = ssm_pool.release(ssm_slot);
                return Err(VaultError::Cache(err));
            }

            // Re-register the restored prefix + checkpoint inside HybridRadixTree
            let leaf_node_id = match radix_tree.insert_prefix(
                &stored_hashes,
                &kv_page_ids,
                &[(num_pages, ssm_slot)],
                kv_pool,
                ssm_pool,
            ) {
                Ok(Some(leaf)) => leaf,
                Ok(None) => {
                    let _ = kv_pool.release_many(&kv_page_ids);
                    let _ = ssm_pool.release(ssm_slot);
                    return Err(VaultError::InvalidConfig(
                        "radix tree returned no leaf for non-empty restored prefix".into(),
                    ));
                }
                Err(err) => {
                    let _ = kv_pool.release_many(&kv_page_ids);
                    let _ = ssm_pool.release(ssm_slot);
                    return Err(VaultError::Cache(err));
                }
            };

            // Hand sole ownership (refcount = 1) of newly inserted pages & checkpoint slot to RadixTree.
            // Any prefix nodes that ALREADY existed in `radix_tree` kept their canonical pages/SSM slot,
            // so releasing our temporary allocation frees duplicates cleanly; read back the canonical
            // live handles from `radix_tree` so we never return freed/dangling IDs.
            kv_pool.release_many(&kv_page_ids)?;
            ssm_pool.release(ssm_slot)?;

            let canonical = radix_tree.match_prefix(&stored_hashes);
            let canonical_kv_pages = if canonical.matched_pages == num_pages {
                canonical.kv_page_ids
            } else {
                kv_page_ids
            };
            let canonical_ssm_slot = canonical.ssm_checkpoint.unwrap_or(ssm_slot);

            self.touch_entry(terminal_hash);

            return Ok(Some(RestoredPrefix {
                terminal_hash,
                matched_pages: num_pages,
                token_len,
                kv_page_ids: canonical_kv_pages,
                ssm_checkpoint_slot: canonical_ssm_slot,
                leaf_node_id,
                file_bytes: raw.len() as u64,
            }));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::KvPoolConfig;
    use crate::radix::compute_page_hashes;
    use crate::ssm_pool::SsmPoolConfig;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom};
    use std::sync::atomic::{AtomicU64, Ordering};

    const FULL_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempVaultDir(PathBuf);

    impl TempVaultDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "qwen4_ssd_vault_{label}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempVaultDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_compact_pools(
        max_pages: usize,
        max_ssm_slots: usize,
    ) -> (KvPagePool, Vec<u8>, SsmStatePool, HybridRadixTree) {
        let kv_cfg = KvPoolConfig {
            capacity_tokens: max_pages * 64,
            page_size: 64,
            num_kv_heads: 2,
            head_dim: 4, // 2(K+V) * 2 * 4 * 2(BF16) * 64 = 2048 B/page/layer
            kv_dtype: KvCacheDType::BF16,
            full_attention_layers: FULL_LAYERS.to_vec(),
        };
        let kv_pool = KvPagePool::new(kv_cfg.clone()).unwrap();
        let kv_backing = vec![0u8; kv_cfg.total_memory_bytes()];
        let ssm_pool = SsmStatePool::new(SsmPoolConfig {
            max_slots: max_ssm_slots,
            ssm_state_bytes: 512,
            conv_state_bytes: 128,
        })
        .unwrap();
        let tree = HybridRadixTree::new(64, 256).unwrap();
        (kv_pool, kv_backing, ssm_pool, tree)
    }

    fn fill_kv_pages(kv_pool: &KvPagePool, kv_backing: &mut [u8], pages: &[KvPageId], seed: u8) {
        let page_bytes = kv_pool.config().bytes_per_page_per_layer();
        for &layer in &FULL_LAYERS {
            for (idx, &page) in pages.iter().enumerate() {
                let off = kv_pool.page_layer_byte_offset(layer, page).unwrap() as usize;
                for (i, b) in kv_backing[off..off + page_bytes].iter_mut().enumerate() {
                    *b = seed
                        .wrapping_add((layer * 17) as u8)
                        .wrapping_add((idx * 31) as u8)
                        .wrapping_add((i % 251) as u8);
                }
            }
        }
    }

    #[test]
    fn persists_and_restores_bit_exact_prefix_across_cold_restart() {
        let tmp = TempVaultDir::new("cold_restart");
        let tokens: Vec<u32> = (0..256).collect(); // 4 pages of 64 tokens
        let hashes = compute_page_hashes(&tokens, 64);

        // Save snapshot from live pools
        let (mut kv_pool, mut kv_backing, mut ssm_pool, _tree) = make_compact_pools(8, 4);
        let pages = kv_pool.allocate_pages(4).unwrap();
        fill_kv_pages(&kv_pool, &mut kv_backing, &pages, 0x3A);
        let expected_ssm: Vec<u8> = (0..512).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
        let expected_conv: Vec<u8> = (0..128).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();
        let ssm_slot = ssm_pool.allocate(SsmSlotRole::PrefixCheckpoint).unwrap();
        ssm_pool
            .write_slot_bytes(ssm_slot, &expected_ssm, &expected_conv)
            .unwrap();

        let mut expected_kv_per_layer_page = Vec::new();
        let page_bytes = kv_pool.config().bytes_per_page_per_layer();
        for &layer in &FULL_LAYERS {
            for &page in &pages {
                let off = kv_pool.page_layer_byte_offset(layer, page).unwrap() as usize;
                expected_kv_per_layer_page.push(kv_backing[off..off + page_bytes].to_vec());
            }
        }

        let stored = {
            let mut vault = SsdPrefixVault::open(SsdVaultConfig::new(tmp.path(), 16 * 1024 * 1024))
                .unwrap();
            let meta = vault
                .store_prefix_snapshot(&PrefixSnapshotInput {
                    page_hashes: &hashes,
                    token_len: tokens.len(),
                    kv_page_ids: &pages,
                    kv_pool: &kv_pool,
                    kv_backing: &kv_backing,
                    ssm_state_bytes: &expected_ssm,
                    conv_state_bytes: &expected_conv,
                })
                .unwrap();
            assert_eq!(meta.num_pages, 4);
            assert_eq!(meta.token_len, 256);
            assert!(meta.path.exists());
            meta
        };

        // Simulate full cold reboot: brand new empty pools, zeroed KV backing, empty RadixTree, re-opened vault
        let (mut cold_kv_pool, mut cold_kv_backing, mut cold_ssm_pool, mut cold_tree) =
            make_compact_pools(8, 4);
        assert_eq!(cold_tree.cached_pages(), 0);

        let mut cold_vault =
            SsdPrefixVault::open(SsdVaultConfig::new(tmp.path(), 16 * 1024 * 1024)).unwrap();
        assert_eq!(cold_vault.entry_count(), 1);
        assert_eq!(cold_vault.used_bytes(), stored.file_bytes);

        // Query a 6-page prompt whose first 4 pages match the persisted prefix
        let mut turn2_tokens = tokens.clone();
        turn2_tokens.extend(10_000..10_128);
        let turn2_hashes = compute_page_hashes(&turn2_tokens, 64);

        let restored = cold_vault
            .lookup_and_restore_prefix(
                &turn2_hashes,
                &mut cold_kv_pool,
                &mut cold_kv_backing,
                &mut cold_ssm_pool,
                &mut cold_tree,
            )
            .unwrap()
            .expect("should restore 4-page prefix from NVMe vault");

        assert_eq!(restored.matched_pages, 4);
        assert_eq!(restored.token_len, 256);
        assert_eq!(restored.kv_page_ids.len(), 4);
        assert_eq!(cold_kv_pool.used_pages(), 4);
        assert_eq!(cold_ssm_pool.used_slots(), 1);

        // Verify bit-exact KV bytes across all 10 full-attention layers
        let page_bytes = cold_kv_pool.config().bytes_per_page_per_layer();
        let mut cursor = 0;
        for &layer in &FULL_LAYERS {
            for &restored_page in &restored.kv_page_ids {
                let off = cold_kv_pool
                    .page_layer_byte_offset(layer, restored_page)
                    .unwrap() as usize;
                assert_eq!(
                    &cold_kv_backing[off..off + page_bytes],
                    expected_kv_per_layer_page[cursor].as_slice()
                );
                cursor += 1;
            }
        }

        // Verify bit-exact SSM + conv bytes
        let restored_ssm = cold_ssm_pool
            .read_slot_bytes(restored.ssm_checkpoint_slot)
            .unwrap()
            .unwrap();
        assert_eq!(restored_ssm.ssm_state, expected_ssm.as_slice());
        assert_eq!(restored_ssm.conv_state, expected_conv.as_slice());

        // Verify RadixTree is repopulated and matches immediately in memory
        let mem_match = cold_tree.match_prefix(&turn2_hashes);
        assert_eq!(mem_match.matched_pages, 4);
        assert_eq!(mem_match.kv_page_ids, restored.kv_page_ids);
        assert_eq!(mem_match.ssm_checkpoint, Some(restored.ssm_checkpoint_slot));
    }

    #[test]
    fn corruption_detection_rejects_tampered_vault_files_without_leaking_pools() {
        let tmp = TempVaultDir::new("corruption");
        let tokens: Vec<u32> = (0..128).collect(); // 2 pages
        let hashes = compute_page_hashes(&tokens, 64);

        let (mut kv_pool, mut kv_backing, _ssm_pool, _tree) = make_compact_pools(8, 4);
        let pages = kv_pool.allocate_pages(2).unwrap();
        fill_kv_pages(&kv_pool, &mut kv_backing, &pages, 0x55);
        let ssm_bytes = vec![0xAAu8; 512];
        let conv_bytes = vec![0xBBu8; 128];

        let mut vault =
            SsdPrefixVault::open(SsdVaultConfig::new(tmp.path(), 16 * 1024 * 1024)).unwrap();
        let stored = vault
            .store_prefix_snapshot(&PrefixSnapshotInput {
                page_hashes: &hashes,
                token_len: tokens.len(),
                kv_page_ids: &pages,
                kv_pool: &kv_pool,
                kv_backing: &kv_backing,
                ssm_state_bytes: &ssm_bytes,
                conv_state_bytes: &conv_bytes,
            })
            .unwrap();

        // Flip a single bit inside the persisted KV payload on disk
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&stored.path)
            .unwrap();
        f.seek(SeekFrom::Start(128)).unwrap();
        f.write_all(&[0xFF]).unwrap();
        f.sync_all().unwrap();
        drop(f);

        let (mut cold_kv, mut cold_buf, mut cold_ssm, mut cold_tree) = make_compact_pools(8, 4);
        let err = vault
            .lookup_and_restore_prefix(
                &hashes,
                &mut cold_kv,
                &mut cold_buf,
                &mut cold_ssm,
                &mut cold_tree,
            )
            .unwrap_err();
        assert!(matches!(err, VaultError::CorruptedSnapshot { .. }));
        // Must not leak KV pages or SSM slots on corruption rejection
        assert_eq!(cold_kv.used_pages(), 0);
        assert_eq!(cold_ssm.used_slots(), 0);
        assert_eq!(cold_tree.cached_pages(), 0);
    }

    #[test]
    fn max_disk_budget_evicts_oldest_lru_vault_entries_cleanly() {
        let tmp = TempVaultDir::new("lru_eviction");
        let (mut kv_pool, mut kv_backing, _ssm_pool, _tree) = make_compact_pools(8, 4);
        let pages = kv_pool.allocate_pages(2).unwrap();
        fill_kv_pages(&kv_pool, &mut kv_backing, &pages, 0x11);
        let ssm_bytes = vec![0x22u8; 512];
        let conv_bytes = vec![0x33u8; 128];

        // First measure one 2-page snapshot size by storing into a generous vault
        let hashes_a = compute_page_hashes(&(0..128u32).collect::<Vec<_>>(), 64);
        let hashes_b = compute_page_hashes(&(1000..1128u32).collect::<Vec<_>>(), 64);
        let hashes_c = compute_page_hashes(&(2000..2128u32).collect::<Vec<_>>(), 64);

        let mut probe_vault =
            SsdPrefixVault::open(SsdVaultConfig::new(tmp.path(), 16 * 1024 * 1024)).unwrap();
        let meta_a = probe_vault
            .store_prefix_snapshot(&PrefixSnapshotInput {
                page_hashes: &hashes_a,
                token_len: 128,
                kv_page_ids: &pages,
                kv_pool: &kv_pool,
                kv_backing: &kv_backing,
                ssm_state_bytes: &ssm_bytes,
                conv_state_bytes: &conv_bytes,
            })
            .unwrap();
        let single_size = meta_a.file_bytes;
        drop(probe_vault);

        // Re-open vault with budget strictly holding ONLY 2 snapshots (2 * single_size)
        let mut vault =
            SsdPrefixVault::open(SsdVaultConfig::new(tmp.path(), single_size * 2)).unwrap();
        assert_eq!(vault.entry_count(), 1);

        let meta_b = vault
            .store_prefix_snapshot(&PrefixSnapshotInput {
                page_hashes: &hashes_b,
                token_len: 128,
                kv_page_ids: &pages,
                kv_pool: &kv_pool,
                kv_backing: &kv_backing,
                ssm_state_bytes: &ssm_bytes,
                conv_state_bytes: &conv_bytes,
            })
            .unwrap();
        assert_eq!(meta_b.evicted_entries, 0);
        assert_eq!(vault.entry_count(), 2);
        assert_eq!(vault.used_bytes(), single_size * 2);

        // Storing C must evict oldest entry A from disk to stay within max_bytes
        let meta_c = vault
            .store_prefix_snapshot(&PrefixSnapshotInput {
                page_hashes: &hashes_c,
                token_len: 128,
                kv_page_ids: &pages,
                kv_pool: &kv_pool,
                kv_backing: &kv_backing,
                ssm_state_bytes: &ssm_bytes,
                conv_state_bytes: &conv_bytes,
            })
            .unwrap();
        assert_eq!(meta_c.evicted_entries, 1);
        assert_eq!(vault.entry_count(), 2);
        assert!(vault.used_bytes() <= vault.max_bytes());
        assert!(!vault.contains_terminal_hash(*hashes_a.last().unwrap()));
        assert!(!meta_a.path.exists());
        assert!(vault.contains_terminal_hash(*hashes_b.last().unwrap()));
        assert!(vault.contains_terminal_hash(*hashes_c.last().unwrap()));
    }

    #[test]
    fn restore_when_subprefix_already_in_radix_tree_returns_live_canonical_pages_and_ssm() {
        let tmp = TempVaultDir::new("existing_subprefix");
        let tokens: Vec<u32> = (0..256).collect(); // 4 pages
        let hashes = compute_page_hashes(&tokens, 64);

        let (mut save_kv, mut save_backing, save_ssm, _save_tree) = make_compact_pools(8, 4);
        let save_pages = save_kv.allocate_pages(4).unwrap();
        fill_kv_pages(&save_kv, &mut save_backing, &save_pages, 0x33);
        let ssm_bytes = vec![0xAAu8; save_ssm.config().ssm_state_bytes];
        let conv_bytes = vec![0xBBu8; save_ssm.config().conv_state_bytes];

        let mut vault =
            SsdPrefixVault::open(SsdVaultConfig::new(tmp.path(), 16 * 1024 * 1024)).unwrap();
        vault
            .store_prefix_snapshot(&PrefixSnapshotInput {
                page_hashes: &hashes,
                token_len: 256,
                kv_page_ids: &save_pages,
                kv_pool: &save_kv,
                kv_backing: &save_backing,
                ssm_state_bytes: &ssm_bytes,
                conv_state_bytes: &conv_bytes,
            })
            .unwrap();

        // Now restore into a tree that ALREADY holds the first 2 pages of this prefix!
        let (mut kv_pool, mut kv_backing, mut ssm_pool, mut tree) = make_compact_pools(12, 4);
        let pre_pages = kv_pool.allocate_pages(2).unwrap();
        fill_kv_pages(&kv_pool, &mut kv_backing, &pre_pages, 0x33);
        tree.insert_prefix(&hashes[..2], &pre_pages, &[], &mut kv_pool, &mut ssm_pool)
            .unwrap();
        kv_pool.release_many(&pre_pages).unwrap();
        assert_eq!(kv_pool.used_pages(), 2);

        let restored = vault
            .lookup_and_restore_prefix(&hashes, &mut kv_pool, &mut kv_backing, &mut ssm_pool, &mut tree)
            .unwrap()
            .expect("should restore 4-page prefix");

        // Every returned page MUST still be live (refcount >= 1) and match the canonical tree pages!
        assert_eq!(restored.kv_page_ids.len(), 4);
        assert_eq!(&restored.kv_page_ids[..2], &pre_pages[..]);
        for &pid in &restored.kv_page_ids {
            assert_eq!(
                kv_pool.refcount(pid).unwrap(),
                1,
                "returned KV page {pid:?} must be live (refcount 1), not freed/dangling"
            );
        }
        assert_eq!(ssm_pool.refcount(restored.ssm_checkpoint_slot).unwrap(), 1);
        assert_eq!(kv_pool.used_pages(), 4);
        assert_eq!(ssm_pool.used_slots(), 1);

        // Restoring the exact same full prefix a second time must also return live pages & SSM slot!
        let restored2 = vault
            .lookup_and_restore_prefix(&hashes, &mut kv_pool, &mut kv_backing, &mut ssm_pool, &mut tree)
            .unwrap()
            .expect("should restore existing 4-page prefix");
        assert_eq!(restored2.kv_page_ids, restored.kv_page_ids);
        assert_eq!(restored2.ssm_checkpoint_slot, restored.ssm_checkpoint_slot);
        assert_eq!(ssm_pool.refcount(restored2.ssm_checkpoint_slot).unwrap(), 1);
        assert_eq!(kv_pool.used_pages(), 4);
        assert_eq!(ssm_pool.used_slots(), 1);
    }
}
