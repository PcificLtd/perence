use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::model_config::{ParallelMode, PrecisionProfile, TensorGroup};
use crate::mxfp4::{
    ConversionAccumulator, Fp8ScaleMode, TargetDtype, TensorFamily, dequantize_fp8_block32k,
    dequantize_fp8_block128x128, dequantize_fp8_row, fp8_scale_mode, quantize_fp8_block32k,
    quantize_fp8_block128x128, quantize_fp8_row, target_dtype,
};

pub const NCBIN_MAGIC: [u8; 8] = *b"NCBINV02";
pub const NCBIN_VERSION: u32 = 2;
pub const PREFIX_LEN: usize = 20;
pub const MAX_HEADER_BYTES: u64 = 32 * 1024 * 1024;
pub const PAYLOAD_ALIGNMENT: u64 = 2 * 1024 * 1024;
pub const TENSOR_ALIGNMENT: u64 = 256;
pub const TAIL_ALIGNMENT: u64 = 4096;
pub const HASH_CHUNK_SIZE: usize = 8 * 1024 * 1024;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Section {
    Main,
    Mtp,
    Vision,
    Combined,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionSidecarMetadata {
    pub file: String,
    pub byte_len: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceShardMetadata {
    pub filename: String,
    pub byte_len: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NcbinMetadata {
    pub model_id: String,
    pub precision_profile: PrecisionProfile,
    pub parallel_mode: ParallelMode,
    pub rank: u32,
    pub world_size: u32,
    pub section: Section,
    pub vision_sidecar: Option<VisionSidecarMetadata>,
    #[serde(default)]
    pub source_revision: String,
    #[serde(default)]
    pub source_index_sha256: String,
    #[serde(default)]
    pub source_shards: Vec<SourceShardMetadata>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NcbinEntry {
    pub name: String,
    pub family: TensorFamily,
    pub dtype: TargetDtype,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub byte_len: u64,
    pub scale_offset: Option<u64>,
    pub scale_byte_len: Option<u64>,
    pub tensor_group: TensorGroup,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NcbinManifest {
    pub format_version: u32,
    pub model_id: String,
    pub precision_profile: PrecisionProfile,
    pub parallel_mode: ParallelMode,
    pub rank: u32,
    pub world_size: u32,
    pub section: Section,
    pub total_payload_bytes: u64,
    pub payload_sha256: String,
    pub weights_fingerprint: String,
    pub entries: Vec<NcbinEntry>,
    pub payload_offset: u64,
    pub payload_byte_len: u64,
    pub vision_sidecar: Option<VisionSidecarMetadata>,
    #[serde(default)]
    pub source_revision: String,
    #[serde(default)]
    pub source_index_sha256: String,
    #[serde(default)]
    pub source_shards: Vec<SourceShardMetadata>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewTensorEntry {
    pub name: String,
    pub family: TensorFamily,
    pub dtype: TargetDtype,
    pub shape: Vec<u64>,
    pub tensor_group: TensorGroup,
}

impl NewTensorEntry {
    pub fn new(
        name: impl Into<String>,
        family: TensorFamily,
        dtype: TargetDtype,
        shape: Vec<u64>,
        tensor_group: TensorGroup,
    ) -> Self {
        Self {
            name: name.into(),
            family,
            dtype,
            shape,
            tensor_group,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcbinTensorBytes {
    pub data: Vec<u8>,
    pub scales: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct NcbinHeader {
    pub manifest: NcbinManifest,
    pub header_len: u64,
    pub file_len: u64,
}

fn align_up(value: u64, alignment: u64) -> Result<u64> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        let increment = alignment
            .checked_sub(remainder)
            .context("alignment underflow")?;
        value.checked_add(increment).context("alignment overflow")
    }
}

pub fn payload_offset_for_header(header_len: u64) -> Result<u64> {
    ensure!(
        header_len <= MAX_HEADER_BYTES,
        "manifest header exceeds 32 MiB"
    );
    let end = (PREFIX_LEN as u64)
        .checked_add(header_len)
        .context("header length overflow")?;
    align_up(end, PAYLOAD_ALIGNMENT)
}

pub fn reserve_payload_offset(entry_count: usize) -> Result<u64> {
    let estimate = (entry_count as u64)
        .checked_mul(320)
        .context("header reservation overflow")?
        .max(64);
    let target = (PREFIX_LEN as u64)
        .checked_add(estimate)
        .context("header length overflow")?;
    let aligned = align_up(target, PAYLOAD_ALIGNMENT)?;
    Ok(aligned.min(MAX_HEADER_BYTES))
}

pub(crate) fn shape_elements(shape: &[u64]) -> Result<u64> {
    shape.iter().try_fold(1u64, |count, dimension| {
        ensure!(*dimension > 0, "tensor dimensions must be nonzero");
        count
            .checked_mul(*dimension)
            .context("tensor element count overflow")
    })
}

pub(crate) fn expected_byte_len(dtype: TargetDtype, shape: &[u64]) -> Result<u64> {
    let elements = shape_elements(shape)?;
    match dtype {
        TargetDtype::Bf16 => elements.checked_mul(2).context("BF16 byte length overflow"),
        TargetDtype::F32 => elements.checked_mul(4).context("F32 byte length overflow"),
        TargetDtype::Fp8E4M3 | TargetDtype::E8M0 | TargetDtype::U8 => Ok(elements),
        TargetDtype::Mxfp4E2M1 => {
            ensure!(
                elements.is_multiple_of(32),
                "MXFP4 logical element count must be block-32 aligned"
            );
            Ok(elements / 2)
        }
    }
}

pub(crate) fn expected_scale_len_for(
    dtype: TargetDtype,
    shape: &[u64],
    mode: Fp8ScaleMode,
) -> Result<Option<u64>> {
    let elements = shape_elements(shape)?;
    match dtype {
        TargetDtype::Fp8E4M3 => {
            let columns = *shape.last().context("FP8 tensor shape cannot be empty")?;
            let rows = elements / columns;
            let count = match mode {
                Fp8ScaleMode::None => bail!("FP8 tensor requires a scale mode"),
                Fp8ScaleMode::Row => rows,
                Fp8ScaleMode::Block128x128 => rows
                    .div_ceil(128)
                    .checked_mul(columns.div_ceil(128))
                    .context("FP8 block128 scale count overflow")?,
                Fp8ScaleMode::Block32K => rows
                    .checked_mul(columns.div_ceil(32))
                    .context("FP8 block32 scale count overflow")?,
            };
            Ok(Some(
                count.checked_mul(4).context("FP8 scale length overflow")?,
            ))
        }
        TargetDtype::Mxfp4E2M1 => {
            ensure!(
                elements.is_multiple_of(32),
                "MXFP4 logical element count must be block-32 aligned"
            );
            Ok(Some(elements / 32))
        }
        _ => Ok(None),
    }
}

pub(crate) fn valid_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_source_provenance(
    source_revision: &str,
    source_index_sha256: &str,
    source_shards: &[SourceShardMetadata],
) -> Result<()> {
    let present = [
        !source_revision.is_empty(),
        !source_index_sha256.is_empty(),
        !source_shards.is_empty(),
    ];
    ensure!(
        present.iter().all(|value| *value) || present.iter().all(|value| !value),
        "incomplete source provenance"
    );
    if present.iter().all(|value| !value) {
        return Ok(());
    }
    ensure!(
        valid_hash(source_index_sha256),
        "invalid source index SHA-256"
    );
    let mut previous = None;
    for shard in source_shards {
        ensure!(
            !shard.filename.is_empty() && shard.byte_len > 0 && valid_hash(&shard.sha256),
            "invalid source shard metadata"
        );
        if let Some(previous) = previous {
            ensure!(
                previous < shard.filename.as_str(),
                "source shards are not strictly ordered"
            );
        }
        previous = Some(shard.filename.as_str());
    }
    Ok(())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0F) as usize] as char);
    }
    output
}

fn compute_fingerprint(manifest: &NcbinManifest) -> Result<String> {
    let mut canonical = serde_json::to_value(manifest)?;
    canonical["weights_fingerprint"] = serde_json::Value::String(String::new());
    canonical.sort_all_objects();
    let canonical = serde_json::to_vec(&canonical)?;
    let mut hasher = Sha256::new();
    hasher.update(b"NCBINV02\0weights\0");
    hasher.update(u64::try_from(canonical.len())?.to_le_bytes());
    hasher.update(&canonical);
    hasher.update(manifest.precision_profile.as_str().as_bytes());
    hasher.update(manifest.rank.to_le_bytes());
    Ok(hex_encode(&hasher.finalize()))
}

pub fn validate_manifest(manifest: &NcbinManifest, header_len: u64, file_len: u64) -> Result<()> {
    ensure!(
        manifest.format_version == NCBIN_VERSION,
        "unsupported ncbin version"
    );
    ensure!(!manifest.model_id.is_empty(), "model_id cannot be empty");
    validate_source_provenance(
        &manifest.source_revision,
        &manifest.source_index_sha256,
        &manifest.source_shards,
    )?;
    ensure!(
        manifest.world_size == 1 || manifest.world_size == 2,
        "world_size must be 1 or 2"
    );
    ensure!(
        manifest.rank < manifest.world_size,
        "rank is outside world_size"
    );
    ensure!(
        manifest.payload_offset == payload_offset_for_header(header_len)?,
        "payload offset does not match header length"
    );
    ensure!(
        manifest.payload_byte_len > 0 && manifest.payload_byte_len.is_multiple_of(TAIL_ALIGNMENT),
        "payload tail is not 4 KiB aligned"
    );
    let payload_end = manifest
        .payload_offset
        .checked_add(manifest.payload_byte_len)
        .context("payload range overflow")?;
    ensure!(
        payload_end == file_len,
        "file length does not match manifest payload"
    );
    ensure!(
        valid_hash(&manifest.payload_sha256),
        "invalid payload SHA-256"
    );
    ensure!(
        valid_hash(&manifest.weights_fingerprint),
        "invalid weights fingerprint"
    );
    ensure!(!manifest.entries.is_empty(), "manifest contains no tensors");

    let mut names = HashSet::with_capacity(manifest.entries.len());
    let interval_capacity = manifest
        .entries
        .len()
        .checked_mul(2)
        .context("interval count overflow")?;
    let mut intervals = Vec::with_capacity(interval_capacity);
    let mut total_bytes = 0u64;
    for entry in &manifest.entries {
        ensure!(
            !entry.name.is_empty() && names.insert(entry.name.clone()),
            "empty or duplicate tensor name"
        );
        ensure!(
            entry.family != TensorFamily::Unknown,
            "unknown tensor family for {}",
            entry.name
        );
        ensure!(
            entry.offset.is_multiple_of(TENSOR_ALIGNMENT),
            "unaligned tensor {}",
            entry.name
        );
        ensure!(
            entry.offset >= manifest.payload_offset
                && entry.byte_len == expected_byte_len(entry.dtype, &entry.shape)?,
            "dtype/shape/offset mismatch for {}",
            entry.name
        );
        let data_end = entry
            .offset
            .checked_add(entry.byte_len)
            .context("tensor range overflow")?;
        ensure!(
            data_end <= payload_end,
            "tensor {} exceeds payload",
            entry.name
        );
        intervals.push((entry.offset, data_end));
        total_bytes = total_bytes
            .checked_add(entry.byte_len)
            .context("payload total overflow")?;

        ensure!(
            entry.dtype == target_dtype(entry.family, manifest.precision_profile),
            "dtype {:?} does not match profile {:?} target for {}",
            entry.dtype,
            manifest.precision_profile,
            entry.name
        );
        let scale_mode = fp8_scale_mode(entry.family, manifest.precision_profile);
        let expected_scales = expected_scale_len_for(entry.dtype, &entry.shape, scale_mode)?;
        match (entry.scale_offset, entry.scale_byte_len) {
            (Some(offset), Some(byte_len)) => {
                ensure!(
                    offset.is_multiple_of(TENSOR_ALIGNMENT),
                    "unaligned scales for {}",
                    entry.name
                );
                ensure!(
                    Some(byte_len) == expected_scales,
                    "scale length mismatch for {}",
                    entry.name
                );
                let end = offset
                    .checked_add(byte_len)
                    .context("scale range overflow")?;
                ensure!(
                    offset >= manifest.payload_offset && end <= payload_end,
                    "scales for {} exceed payload",
                    entry.name
                );
                intervals.push((offset, end));
                total_bytes = total_bytes
                    .checked_add(byte_len)
                    .context("payload total overflow")?;
            }
            (None, None) => ensure!(
                expected_scales.is_none(),
                "missing scales for {}",
                entry.name
            ),
            _ => bail!(
                "scale offset and length must both be present for {}",
                entry.name
            ),
        }
    }
    ensure!(
        total_bytes == manifest.total_payload_bytes,
        "total_payload_bytes mismatch"
    );
    ensure!(
        total_bytes <= manifest.payload_byte_len,
        "payload accounting exceeds padded region"
    );
    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        ensure!(
            pair[0].1 <= pair[1].0,
            "overlapping tensor or scale intervals"
        );
    }
    ensure!(
        compute_fingerprint(manifest)? == manifest.weights_fingerprint,
        "weights fingerprint mismatch"
    );
    if let Some(sidecar) = &manifest.vision_sidecar {
        ensure!(
            !sidecar.file.is_empty() && sidecar.byte_len > 0 && valid_hash(&sidecar.sha256),
            "invalid vision sidecar metadata"
        );
    }
    Ok(())
}

pub fn parse_header(path: impl AsRef<Path>) -> Result<NcbinHeader> {
    let path = path.as_ref();
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let mut prefix = [0u8; PREFIX_LEN];
    file.read_exact(&mut prefix).context("read ncbin prefix")?;
    ensure!(prefix[..8] == NCBIN_MAGIC, "invalid ncbin magic");
    ensure!(
        u32::from_le_bytes(prefix[8..12].try_into()?) == NCBIN_VERSION,
        "unsupported ncbin version"
    );
    let header_len = u64::from_le_bytes(prefix[12..20].try_into()?);
    let payload_offset = payload_offset_for_header(header_len)?;
    ensure!(payload_offset <= file_len, "header exceeds file length");
    let mut json = vec![0u8; usize::try_from(header_len)?];
    file.read_exact(&mut json).context("read ncbin manifest")?;
    let manifest: NcbinManifest = serde_json::from_slice(&json).context("parse ncbin manifest")?;
    validate_manifest(&manifest, header_len, file_len)?;
    let header_end = (PREFIX_LEN as u64)
        .checked_add(header_len)
        .context("header length overflow")?;
    let padding_len = usize::try_from(
        payload_offset
            .checked_sub(header_end)
            .context("header underflow")?,
    )?;
    let mut padding = vec![0u8; padding_len];
    file.read_exact(&mut padding)?;
    ensure!(
        padding.iter().all(|byte| *byte == 0),
        "nonzero header padding"
    );
    Ok(NcbinHeader {
        manifest,
        header_len,
        file_len,
    })
}

fn hash_region(file: &mut File, offset: u64, byte_len: u64) -> Result<String> {
    file.seek(SeekFrom::Start(offset))?;
    let mut remaining = byte_len;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; remaining.min(HASH_CHUNK_SIZE as u64) as usize];
    while remaining > 0 {
        let requested = usize::try_from(remaining.min(HASH_CHUNK_SIZE as u64))?;
        let count = file.read(&mut buffer[..requested])?;
        ensure!(count > 0, "unexpected EOF while hashing");
        hasher.update(&buffer[..count]);
        remaining = remaining
            .checked_sub(count as u64)
            .context("buffer underflow")?;
    }
    Ok(hex_encode(&hasher.finalize()))
}

pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    let mut file = File::open(path.as_ref())?;
    let byte_len = file.metadata()?.len();
    hash_region(&mut file, 0, byte_len)
}

pub fn verify_file(path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let header = parse_header(path)?;
    let mut file = File::open(path)?;
    let actual = hash_region(
        &mut file,
        header.manifest.payload_offset,
        header.manifest.payload_byte_len,
    )?;
    ensure!(
        actual == header.manifest.payload_sha256,
        "payload SHA-256 mismatch"
    );
    Ok(())
}

pub struct NcbinReader {
    file: File,
    header: NcbinHeader,
    index: HashMap<String, usize>,
}

impl NcbinReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let header = parse_header(path.as_ref())?;
        let index = header
            .manifest
            .entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.name.clone(), index))
            .collect();
        Ok(Self {
            file: File::open(path)?,
            header,
            index,
        })
    }

    pub fn manifest(&self) -> &NcbinManifest {
        &self.header.manifest
    }

    pub fn entry(&self, name: &str) -> Result<&NcbinEntry> {
        let index = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(&self.header.manifest.entries[*index])
    }

    pub fn read_entry(&self, entry: &NcbinEntry) -> Result<NcbinTensorBytes> {
        let mut file = self.file.try_clone()?;
        let mut data = vec![0u8; usize::try_from(entry.byte_len)?];
        file.seek(SeekFrom::Start(entry.offset))?;
        file.read_exact(&mut data)?;
        let mut scales = Vec::new();
        if let (Some(offset), Some(byte_len)) = (entry.scale_offset, entry.scale_byte_len) {
            scales.resize(usize::try_from(byte_len)?, 0);
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut scales)?;
        }
        Ok(NcbinTensorBytes { data, scales })
    }
}

pub struct NcbinWriter {
    final_path: PathBuf,
    temp_path: PathBuf,
    fallback_temp_path: Option<PathBuf>,
    file: File,
    reserved_payload_offset: u64,
    metadata: NcbinMetadata,
    entries: Vec<NcbinEntry>,
    names: HashSet<String>,
    hasher: Sha256,
    position: u64,
    total_payload_bytes: u64,
    last_group: Option<TensorGroup>,
    poisoned: bool,
    keep: bool,
}

fn temp_path(final_path: &Path, tag: &str) -> Result<PathBuf> {
    let parent = final_path.parent().context("output path has no parent")?;
    let name = final_path
        .file_name()
        .and_then(|name| name.to_str())
        .context("invalid output filename")?;
    let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!(".{name}.{}.{id}.{tag}", std::process::id())))
}

impl NcbinWriter {
    pub fn create(path: impl AsRef<Path>, metadata: NcbinMetadata) -> Result<Self> {
        Self::create_with_reserved_header(path, metadata, PAYLOAD_ALIGNMENT)
    }

    pub fn create_with_reserved_header(
        path: impl AsRef<Path>,
        metadata: NcbinMetadata,
        reserved_payload_offset: u64,
    ) -> Result<Self> {
        let final_path = path.as_ref().to_path_buf();
        ensure!(
            !final_path.exists(),
            "refusing to overwrite {}",
            final_path.display()
        );
        ensure!(
            reserved_payload_offset >= PAYLOAD_ALIGNMENT
                && reserved_payload_offset.is_multiple_of(PAYLOAD_ALIGNMENT),
            "reserved header region must be a positive multiple of 2 MiB"
        );
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)?;
        }
        ensure!(
            metadata.world_size == 1 || metadata.world_size == 2,
            "world_size must be 1 or 2"
        );
        ensure!(
            metadata.rank < metadata.world_size,
            "rank is outside world_size"
        );
        validate_source_provenance(
            &metadata.source_revision,
            &metadata.source_index_sha256,
            &metadata.source_shards,
        )?;
        let temp_path = temp_path(&final_path, "ncbin.tmp")?;
        let mut file = File::options()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&temp_path)?;
        file.set_len(reserved_payload_offset)?;
        file.seek(SeekFrom::Start(reserved_payload_offset))?;
        Ok(Self {
            final_path,
            temp_path,
            fallback_temp_path: None,
            file,
            reserved_payload_offset,
            metadata,
            entries: Vec::new(),
            names: HashSet::new(),
            hasher: Sha256::new(),
            position: 0,
            total_payload_bytes: 0,
            last_group: None,
            poisoned: false,
            keep: false,
        })
    }

    fn entry_scale_mode(&self, entry: &NewTensorEntry) -> Fp8ScaleMode {
        fp8_scale_mode(entry.family, self.metadata.precision_profile)
    }

    fn validate_new(&self, entry: &NewTensorEntry, scale_len: Option<u64>) -> Result<()> {
        ensure!(!self.poisoned, "writer is poisoned after an earlier error");
        ensure!(
            !entry.name.is_empty() && !self.names.contains(&entry.name),
            "empty or duplicate tensor name"
        );
        ensure!(
            entry.family != TensorFamily::Unknown,
            "unknown tensor family"
        );
        ensure!(
            entry.dtype == target_dtype(entry.family, self.metadata.precision_profile),
            "dtype {:?} does not match profile {:?} target for {}",
            entry.dtype,
            self.metadata.precision_profile,
            entry.name
        );
        expected_byte_len(entry.dtype, &entry.shape)?;
        ensure!(
            scale_len
                == expected_scale_len_for(entry.dtype, &entry.shape, self.entry_scale_mode(entry))?,
            "invalid scale length for {}",
            entry.name
        );
        Ok(())
    }

    fn align_group_boundary(&mut self, group: TensorGroup) -> Result<()> {
        if let Some(previous) = self.last_group
            && previous != group
        {
            self.pad_to(TAIL_ALIGNMENT)?;
        }
        self.last_group = Some(group);
        Ok(())
    }

    fn write_hashed(&mut self, bytes: &[u8]) -> Result<()> {
        self.file.write_all(bytes)?;
        self.hasher.update(bytes);
        let byte_len = u64::try_from(bytes.len()).context("buffer length overflow")?;
        self.position = self
            .position
            .checked_add(byte_len)
            .context("payload position overflow")?;
        Ok(())
    }

    fn pad_to(&mut self, alignment: u64) -> Result<()> {
        let target = align_up(self.position, alignment)?;
        let mut remaining = target
            .checked_sub(self.position)
            .context("padding underflow")?;
        let zeros = [0u8; 4096];
        while remaining > 0 {
            let count = usize::try_from(remaining.min(zeros.len() as u64))?;
            self.write_hashed(&zeros[..count])?;
            remaining = remaining
                .checked_sub(count as u64)
                .context("buffer underflow")?;
        }
        Ok(())
    }

    fn copy_hashed(
        &mut self,
        reader: &mut dyn Read,
        byte_len: u64,
        validate_e8m0: bool,
    ) -> Result<()> {
        let mut remaining = byte_len;
        let mut buffer = vec![0u8; HASH_CHUNK_SIZE];
        while remaining > 0 {
            let requested = usize::try_from(remaining.min(buffer.len() as u64))?;
            let count = reader.read(&mut buffer[..requested])?;
            ensure!(count > 0, "unexpected EOF in tensor payload");
            if validate_e8m0 {
                ensure!(
                    !buffer[..count].contains(&0xFF),
                    "invalid E8M0 scale 0xFF (NaN)"
                );
            }
            self.write_hashed(&buffer[..count])?;
            remaining = remaining
                .checked_sub(count as u64)
                .context("buffer underflow")?;
        }
        Ok(())
    }

    fn add_impl(
        &mut self,
        entry: NewTensorEntry,
        data: &mut dyn Read,
        mut scales: Option<(&mut dyn Read, u64)>,
    ) -> Result<()> {
        let byte_len = expected_byte_len(entry.dtype, &entry.shape)?;
        let scale_len = scales.as_ref().map(|(_, len)| *len);
        let additional = byte_len
            .checked_add(scale_len.unwrap_or(0))
            .context("tensor byte total overflow")?;
        let new_total = self
            .total_payload_bytes
            .checked_add(additional)
            .context("payload total overflow")?;
        self.align_group_boundary(entry.tensor_group)?;
        self.pad_to(TENSOR_ALIGNMENT)?;
        let offset = self.position;
        self.copy_hashed(data, byte_len, false)?;
        let (scale_offset, scale_byte_len) = if let Some((reader, len)) = scales.take() {
            self.pad_to(TENSOR_ALIGNMENT)?;
            let offset = self.position;
            self.copy_hashed(reader, len, entry.dtype == TargetDtype::Mxfp4E2M1)?;
            (Some(offset), Some(len))
        } else {
            (None, None)
        };
        self.entries.push(NcbinEntry {
            name: entry.name.clone(),
            family: entry.family,
            dtype: entry.dtype,
            shape: entry.shape,
            offset,
            byte_len,
            scale_offset,
            scale_byte_len,
            tensor_group: entry.tensor_group,
        });
        self.names.insert(entry.name);
        self.total_payload_bytes = new_total;
        Ok(())
    }

    pub fn add_reader(&mut self, entry: NewTensorEntry, data: &mut dyn Read) -> Result<()> {
        self.validate_new(&entry, None)?;
        let result = self.add_impl(entry, data, None);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    pub fn add_reader_with_scales(
        &mut self,
        entry: NewTensorEntry,
        data: &mut dyn Read,
        scales: &mut dyn Read,
        scale_byte_len: u64,
    ) -> Result<()> {
        self.validate_new(&entry, Some(scale_byte_len))?;
        let result = self.add_impl(entry, data, Some((scales, scale_byte_len)));
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    pub fn add_fp8_rows<I>(
        &mut self,
        entry: NewTensorEntry,
        rows: I,
    ) -> Result<ConversionAccumulator>
    where
        I: IntoIterator<Item = Result<Vec<f32>>>,
    {
        let mode = self.entry_scale_mode(&entry);
        let scale_len = expected_scale_len_for(entry.dtype, &entry.shape, mode)?;
        self.validate_new(&entry, scale_len)?;
        ensure!(
            entry.dtype == TargetDtype::Fp8E4M3,
            "add_fp8_rows requires FP8 output"
        );
        let result = self.add_fp8_rows_impl(entry, rows, mode);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn add_fp8_rows_impl<I>(
        &mut self,
        entry: NewTensorEntry,
        rows: I,
        mode: Fp8ScaleMode,
    ) -> Result<ConversionAccumulator>
    where
        I: IntoIterator<Item = Result<Vec<f32>>>,
    {
        let elements = shape_elements(&entry.shape)?;
        let columns = *entry.shape.last().context("FP8 shape cannot be empty")?;
        let expected_rows = elements / columns;
        let columns = usize::try_from(columns)?;
        let byte_len = expected_byte_len(entry.dtype, &entry.shape)?;
        let scale_len = expected_scale_len_for(entry.dtype, &entry.shape, mode)?.unwrap_or(0);
        let additional = byte_len
            .checked_add(scale_len)
            .context("tensor byte total overflow")?;
        let new_total = self
            .total_payload_bytes
            .checked_add(additional)
            .context("payload total overflow")?;
        self.align_group_boundary(entry.tensor_group)?;
        self.pad_to(TENSOR_ALIGNMENT)?;
        let offset = self.position;
        let mut scales = Vec::with_capacity(usize::try_from(scale_len)?);
        let mut accumulator = ConversionAccumulator::default();
        let mut row_count = 0u64;

        match mode {
            Fp8ScaleMode::None | Fp8ScaleMode::Row => {
                for row in rows {
                    let row = row?;
                    ensure!(row.len() == columns, "FP8 row width mismatch");
                    let quantized = quantize_fp8_row(&row)?;
                    let dequantized = dequantize_fp8_row(&quantized);
                    accumulator.observe(&row, &dequantized);
                    self.write_hashed(&quantized.values)?;
                    scales.extend_from_slice(&quantized.scale.to_le_bytes());
                    row_count = row_count.checked_add(1).context("FP8 row count overflow")?;
                }
            }
            Fp8ScaleMode::Block32K => {
                for row in rows {
                    let row = row?;
                    ensure!(row.len() == columns, "FP8 row width mismatch");
                    let quantized = quantize_fp8_block32k(&row, 1, columns)?;
                    let dequantized = dequantize_fp8_block32k(&quantized);
                    accumulator.observe(&row, &dequantized);
                    self.write_hashed(&quantized.values)?;
                    for scale in quantized.scales {
                        scales.extend_from_slice(&scale.to_le_bytes());
                    }
                    row_count = row_count.checked_add(1).context("FP8 row count overflow")?;
                }
            }
            Fp8ScaleMode::Block128x128 => {
                let mut tile = Vec::with_capacity(128usize.saturating_mul(columns));
                let mut tile_rows = 0usize;
                for row in rows {
                    let row = row?;
                    ensure!(row.len() == columns, "FP8 row width mismatch");
                    tile.extend_from_slice(&row);
                    tile_rows += 1;
                    row_count = row_count.checked_add(1).context("FP8 row count overflow")?;
                    if tile_rows == 128 {
                        let quantized = quantize_fp8_block128x128(&tile, tile_rows, columns)?;
                        let dequantized = dequantize_fp8_block128x128(&quantized);
                        accumulator.observe(&tile, &dequantized);
                        self.write_hashed(&quantized.values)?;
                        for scale in quantized.scales {
                            scales.extend_from_slice(&scale.to_le_bytes());
                        }
                        tile.clear();
                        tile_rows = 0;
                    }
                }
                if tile_rows > 0 {
                    let quantized = quantize_fp8_block128x128(&tile, tile_rows, columns)?;
                    let dequantized = dequantize_fp8_block128x128(&quantized);
                    accumulator.observe(&tile, &dequantized);
                    self.write_hashed(&quantized.values)?;
                    for scale in quantized.scales {
                        scales.extend_from_slice(&scale.to_le_bytes());
                    }
                }
            }
        }

        let written = self
            .position
            .checked_sub(offset)
            .context("FP8 payload underflow")?;
        ensure!(
            row_count == expected_rows && written == byte_len,
            "FP8 row count mismatch"
        );
        ensure!(
            u64::try_from(scales.len())? == scale_len,
            "FP8 scale byte count mismatch"
        );
        self.pad_to(TENSOR_ALIGNMENT)?;
        let scale_offset = self.position;
        self.write_hashed(&scales)?;
        self.entries.push(NcbinEntry {
            name: entry.name.clone(),
            family: entry.family,
            dtype: entry.dtype,
            shape: entry.shape,
            offset,
            byte_len,
            scale_offset: Some(scale_offset),
            scale_byte_len: Some(scale_len),
            tensor_group: entry.tensor_group,
        });
        self.names.insert(entry.name);
        self.total_payload_bytes = new_total;
        Ok(accumulator)
    }

    fn manifest_at_offset(
        &self,
        payload_offset: u64,
        payload_byte_len: u64,
        payload_sha256: &str,
    ) -> Result<NcbinManifest> {
        let entries = self
            .entries
            .iter()
            .map(|entry| {
                let mut entry = entry.clone();
                entry.offset = payload_offset
                    .checked_add(entry.offset)
                    .context("entry offset overflow")?;
                entry.scale_offset = entry
                    .scale_offset
                    .map(|offset| {
                        payload_offset
                            .checked_add(offset)
                            .context("scale offset overflow")
                    })
                    .transpose()?;
                Ok(entry)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(NcbinManifest {
            format_version: NCBIN_VERSION,
            model_id: self.metadata.model_id.clone(),
            precision_profile: self.metadata.precision_profile,
            parallel_mode: self.metadata.parallel_mode,
            rank: self.metadata.rank,
            world_size: self.metadata.world_size,
            section: self.metadata.section,
            total_payload_bytes: self.total_payload_bytes,
            payload_sha256: payload_sha256.into(),
            weights_fingerprint: String::new(),
            entries,
            payload_offset,
            payload_byte_len,
            vision_sidecar: self.metadata.vision_sidecar.clone(),
            source_revision: self.metadata.source_revision.clone(),
            source_index_sha256: self.metadata.source_index_sha256.clone(),
            source_shards: self.metadata.source_shards.clone(),
        })
    }

    pub fn finish(mut self) -> Result<NcbinManifest> {
        ensure!(
            !self.poisoned && !self.entries.is_empty(),
            "cannot finish an invalid or empty writer"
        );
        self.pad_to(TAIL_ALIGNMENT)?;
        let payload_byte_len = self.position;
        let payload_sha256 = hex_encode(&self.hasher.clone().finalize());
        let mut manifest = self.manifest_at_offset(
            self.reserved_payload_offset,
            payload_byte_len,
            &payload_sha256,
        )?;
        manifest.weights_fingerprint = compute_fingerprint(&manifest)?;
        let mut header = serde_json::to_vec(&manifest)?;
        let computed_offset = payload_offset_for_header(u64::try_from(header.len())?)?;
        if computed_offset <= self.reserved_payload_offset
            && self.reserved_payload_offset - (PREFIX_LEN as u64) <= MAX_HEADER_BYTES
        {
            let zero_pad_len = if computed_offset < self.reserved_payload_offset {
                let target_header_len = usize::try_from(
                    self.reserved_payload_offset
                        .checked_sub(PREFIX_LEN as u64)
                        .context("header underflow")?,
                )?;
                header.resize(target_header_len, b' ');
                0usize
            } else {
                usize::try_from(
                    self.reserved_payload_offset
                        .checked_sub((PREFIX_LEN as u64) + u64::try_from(header.len())?)
                        .context("header padding underflow")?,
                )?
            };
            self.file.seek(SeekFrom::Start(0))?;
            self.file.write_all(&NCBIN_MAGIC)?;
            self.file.write_all(&NCBIN_VERSION.to_le_bytes())?;
            self.file
                .write_all(&(u64::try_from(header.len())?).to_le_bytes())?;
            self.file.write_all(&header)?;
            if zero_pad_len > 0 {
                let zeros = vec![0u8; zero_pad_len];
                self.file.write_all(&zeros)?;
            }
            self.file.sync_all()?;
            let temp = self.temp_path.clone();
            self.file.flush()?;
            parse_header(&temp)?;
            fs::rename(&temp, &self.final_path)?;
            self.keep = true;
            return Ok(manifest);
        }

        let mut payload_offset = computed_offset;
        for _ in 0..8 {
            let mut probe =
                self.manifest_at_offset(payload_offset, payload_byte_len, &payload_sha256)?;
            probe.weights_fingerprint = "0".repeat(64);
            let header_len = u64::try_from(serde_json::to_vec(&probe)?.len())?;
            let next = payload_offset_for_header(header_len)?;
            if next == payload_offset {
                break;
            }
            payload_offset = next;
        }
        let mut manifest =
            self.manifest_at_offset(payload_offset, payload_byte_len, &payload_sha256)?;
        manifest.weights_fingerprint = compute_fingerprint(&manifest)?;
        let header = serde_json::to_vec(&manifest)?;
        ensure!(
            payload_offset_for_header(u64::try_from(header.len())?)? == payload_offset,
            "unstable ncbin header layout"
        );
        let fallback_temp = temp_path(&self.final_path, "final")?;
        self.fallback_temp_path = Some(fallback_temp.clone());
        let mut output = File::options()
            .write(true)
            .create_new(true)
            .open(&fallback_temp)?;
        output.write_all(&NCBIN_MAGIC)?;
        output.write_all(&NCBIN_VERSION.to_le_bytes())?;
        output.write_all(&(u64::try_from(header.len())?).to_le_bytes())?;
        output.write_all(&header)?;
        output.seek(SeekFrom::Start(payload_offset))?;
        self.file
            .seek(SeekFrom::Start(self.reserved_payload_offset))?;
        let mut remaining = payload_byte_len;
        let mut buffer = vec![0u8; HASH_CHUNK_SIZE];
        while remaining > 0 {
            let requested = usize::try_from(remaining.min(buffer.len() as u64))?;
            let count = self.file.read(&mut buffer[..requested])?;
            ensure!(count > 0, "unexpected EOF in temporary payload");
            output.write_all(&buffer[..count])?;
            remaining = remaining
                .checked_sub(count as u64)
                .context("buffer underflow")?;
        }
        output.sync_all()?;
        drop(output);
        parse_header(&fallback_temp)?;
        fs::rename(&fallback_temp, &self.final_path)?;
        let _ = fs::remove_file(&self.temp_path);
        self.keep = true;
        Ok(manifest)
    }
}

impl Drop for NcbinWriter {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_file(&self.temp_path);
            if let Some(path) = &self.fallback_temp_path {
                let _ = fs::remove_file(path);
            }
        }
    }
}
