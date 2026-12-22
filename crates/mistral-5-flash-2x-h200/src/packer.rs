use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};

use crate::model_config::{MODEL_ID, ParallelMode, PrecisionProfile, TensorGroup};
use crate::mxfp4::{
    ConversionAccumulator, ConversionMetrics, Sharding, TargetDtype, TensorFamily, TensorSpec,
    classify_tensor_name, fp8_scale_mode, target_dtype,
};
use crate::ncbin::{
    NcbinManifest, NcbinMetadata, NcbinWriter, NewTensorEntry, Section, SourceShardMetadata,
    VisionSidecarMetadata, expected_byte_len, expected_scale_len_for, parse_header,
    reserve_payload_offset, sha256_file, shape_elements, valid_hash,
};

const MAX_SAFETENSORS_HEADER: u64 = 256 * 1024 * 1024;
pub const OFFICIAL_SOURCE_REVISION: &str = "5941d164b2d55751022d52304750b9878eafac29";
pub const OFFICIAL_INDEX_FILENAME: &str = "consolidated.safetensors.index.json";

#[derive(Debug, Clone)]
struct SourceTensor {
    name: String,
    dtype: TargetDtype,
    shape: Vec<u64>,
    path: PathBuf,
    data_offset: u64,
    byte_len: u64,
}

#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    tensors: BTreeMap<String, SourceTensor>,
    shards: Vec<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedTensor(
    String,
    String,
    TargetDtype,
    Vec<u64>,
    TensorFamily,
    TensorGroup,
    Sharding,
);

impl ExpectedTensor {
    pub fn name(&self) -> &str {
        &self.0
    }

    pub fn shape(&self) -> &[u64] {
        &self.3
    }

    pub fn spec(&self) -> TensorSpec {
        TensorSpec {
            family: self.4,
            group: self.5,
            sharding: self.6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CensusProfile {
    pub source_revision: String,
    pub index_filename: String,
    pub source_index_sha256: String,
    pub source_byte_len: u64,
    pub source_tensors: usize,
    pub ncbin_entries: usize,
    pub source_shards: Vec<SourceShardMetadata>,
    pub tensors: Vec<ExpectedTensor>,
}

impl CensusProfile {
    pub fn official() -> Result<Self> {
        #[derive(Deserialize)]
        struct Group {
            layers: Vec<u8>,
            experts: u16,
            tensors: Vec<ExpectedTensor>,
        }
        #[derive(Deserialize)]
        struct Census {
            profile: CensusProfile,
            groups: Vec<Group>,
            shard_runs: Vec<(usize, usize)>,
        }

        let Census {
            mut profile,
            groups,
            shard_runs,
        } = serde_json::from_slice(include_bytes!("../data/official_census.json"))
            .context("parse official census")?;
        profile.tensors.reserve_exact(profile.source_tensors);
        for group in groups {
            for layer in group.layers {
                for tensor in &group.tensors {
                    let pattern = tensor.0.replace("{layer}", &layer.to_string());
                    for expert in 0..group.experts {
                        let name = pattern.replace("{expert}", &expert.to_string());
                        profile.tensors.push(ExpectedTensor(
                            name,
                            String::new(),
                            tensor.2,
                            tensor.3.clone(),
                            tensor.4,
                            tensor.5,
                            tensor.6,
                        ));
                    }
                }
            }
        }
        profile.tensors.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut remaining = profile.tensors.as_mut_slice();
        for (count, shard) in shard_runs {
            let source = profile
                .source_shards
                .get(shard)
                .context("unknown official shard")?;
            let (batch, tail) = remaining
                .split_at_mut_checked(count)
                .context("invalid official shard run")?;
            for tensor in batch {
                tensor.1.clone_from(&source.filename);
            }
            remaining = tail;
        }
        ensure!(remaining.is_empty(), "missing official shard assignments");
        ensure!(
            profile.source_revision == OFFICIAL_SOURCE_REVISION
                && profile.index_filename == OFFICIAL_INDEX_FILENAME,
            "official census identity mismatch"
        );
        Ok(profile)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(!self.source_revision.is_empty(), "empty source revision");
        ensure!(
            !self.index_filename.is_empty()
                && !self.index_filename.contains('/')
                && !self.index_filename.contains('\\'),
            "invalid source index filename"
        );
        ensure!(
            valid_hash(&self.source_index_sha256),
            "invalid source index SHA-256"
        );
        ensure!(
            self.source_tensors == self.tensors.len(),
            "source tensor count mismatch"
        );
        ensure!(!self.source_shards.is_empty(), "empty source shard census");
        let mut shard_names = BTreeSet::new();
        let mut previous = None;
        for shard in &self.source_shards {
            ensure!(
                !shard.filename.is_empty()
                    && !shard.filename.contains('/')
                    && !shard.filename.contains('\\')
                    && shard.byte_len > 0
                    && valid_hash(&shard.sha256),
                "invalid source shard census entry"
            );
            if let Some(previous) = previous {
                ensure!(
                    previous < shard.filename.as_str(),
                    "source shard census is not strictly ordered"
                );
            }
            previous = Some(shard.filename.as_str());
            ensure!(
                shard_names.insert(shard.filename.as_str()),
                "duplicate source shard census entry"
            );
        }
        let mut names = BTreeSet::new();
        let mut source_byte_len = 0u64;
        let mut ncbin_entries = 0usize;
        for expected in &self.tensors {
            ensure!(
                !expected.0.is_empty() && names.insert(expected.0.as_str()),
                "empty or duplicate census tensor name"
            );
            ensure!(
                shard_names.contains(expected.1.as_str()),
                "unknown census shard for {}",
                expected.0
            );
            let spec = expected.spec();
            ensure!(
                spec.family != TensorFamily::Unknown && spec == classify_tensor_name(&expected.0),
                "census family/sharding mismatch for {}",
                expected.0
            );
            source_byte_len = source_byte_len
                .checked_add(fixed_byte_len(expected.2, &expected.3)?)
                .context("census payload length overflow")?;
            if !is_scale_family(spec.family) {
                ncbin_entries = ncbin_entries
                    .checked_add(1)
                    .context("census NCBIN entry count overflow")?;
            }
        }
        ensure!(
            source_byte_len == self.source_byte_len,
            "census payload byte count mismatch"
        );
        ensure!(
            ncbin_entries == self.ncbin_entries,
            "census NCBIN entry count mismatch"
        );
        Ok(())
    }

    fn provenance(&self) -> SourceProvenance {
        SourceProvenance {
            source_revision: self.source_revision.clone(),
            source_index_sha256: self.source_index_sha256.clone(),
            source_shards: self.source_shards.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceProvenance {
    source_revision: String,
    source_index_sha256: String,
    source_shards: Vec<SourceShardMetadata>,
}

#[derive(Debug, Deserialize)]
struct RawSafetensorsIndex {
    metadata: RawIndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct RawIndexMetadata {
    total_size: u64,
}

fn source_dtype(tag: &str) -> Result<TargetDtype> {
    match tag {
        "BF16" => Ok(TargetDtype::Bf16),
        "F32" => Ok(TargetDtype::F32),
        "F8_E4M3" => Ok(TargetDtype::Fp8E4M3),
        "U8" => Ok(TargetDtype::U8),
        other => bail!("unsupported safetensors dtype {other}"),
    }
}

fn fixed_byte_len(dtype: TargetDtype, shape: &[u64]) -> Result<u64> {
    let elements = shape_elements(shape)?;
    match dtype {
        TargetDtype::Bf16 => elements.checked_mul(2).context("BF16 length overflow"),
        TargetDtype::F32 => elements.checked_mul(4).context("F32 length overflow"),
        TargetDtype::Fp8E4M3 | TargetDtype::E8M0 | TargetDtype::U8 => Ok(elements),
        TargetDtype::Mxfp4E2M1 => bail!("packed MXFP4 is read as U8 source storage"),
    }
}

impl SafetensorsIndex {
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let mut paths = fs::read_dir(dir)
            .with_context(|| format!("read model directory {}", dir.display()))?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.retain(|path| {
            path.extension().and_then(|extension| extension.to_str()) == Some("safetensors")
        });
        paths.sort();
        ensure!(
            !paths.is_empty(),
            "no safetensors shards found in {}",
            dir.display()
        );

        let mut tensors = BTreeMap::new();
        for path in &paths {
            let mut file = File::open(path)?;
            let file_len = file.metadata()?.len();
            ensure!(
                file_len >= 8,
                "truncated safetensors shard {}",
                path.display()
            );
            let mut length = [0u8; 8];
            file.read_exact(&mut length)?;
            let header_len = u64::from_le_bytes(length);
            ensure!(
                header_len <= MAX_SAFETENSORS_HEADER,
                "safetensors header exceeds 256 MiB"
            );
            let data_start = 8u64
                .checked_add(header_len)
                .context("safetensors data offset overflow")?;
            ensure!(
                data_start <= file_len,
                "safetensors header exceeds shard length"
            );
            let mut header = vec![0u8; usize::try_from(header_len)?];
            file.read_exact(&mut header)?;
            let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
            let mut intervals = Vec::with_capacity(raw.len());
            for (name, value) in raw {
                if name == "__metadata__" {
                    continue;
                }
                let header: RawTensorHeader = serde_json::from_value(value)?;
                let dtype = source_dtype(&header.dtype)?;
                let [start, end] = header.data_offsets;
                ensure!(start <= end, "invalid data offsets for {name}");
                let byte_len = end - start;
                ensure!(
                    byte_len == fixed_byte_len(dtype, &header.shape)?,
                    "dtype/shape length mismatch for {name}"
                );
                let absolute_start = data_start
                    .checked_add(start)
                    .context("tensor offset overflow")?;
                let absolute_end = data_start
                    .checked_add(end)
                    .context("tensor offset overflow")?;
                ensure!(
                    absolute_end <= file_len,
                    "tensor {name} exceeds shard length"
                );
                intervals.push((start, end));
                let source = SourceTensor {
                    name: name.clone(),
                    dtype,
                    shape: header.shape,
                    path: path.to_path_buf(),
                    data_offset: absolute_start,
                    byte_len,
                };
                ensure!(
                    tensors.insert(name.clone(), source).is_none(),
                    "duplicate tensor {name} across shards"
                );
            }
            intervals.sort_unstable();
            for pair in intervals.windows(2) {
                ensure!(
                    pair[0].1 <= pair[1].0,
                    "overlapping safetensors records in {}",
                    path.display()
                );
            }
        }
        Ok(Self {
            tensors,
            shards: paths,
        })
    }

    fn get(&self, name: &str) -> Result<&SourceTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct FamilyReport {
    pub tensors: u64,
    pub value_bytes: u64,
    pub scale_bytes: u64,
    pub fp8_error: Option<ConversionMetrics>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankReport {
    pub rank: u32,
    pub file: String,
    pub manifest: NcbinManifest,
    pub families: BTreeMap<String, FamilyReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PackReport {
    pub precision: PrecisionProfile,
    pub mode: ParallelMode,
    pub ranks: Vec<RankReport>,
    pub vision: Option<RankReport>,
}

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub model_dir: PathBuf,
    pub out_dir: PathBuf,
    pub precision: PrecisionProfile,
    pub mode: ParallelMode,
    pub split_vision: bool,
    pub verify: bool,
    pub census_profile: Option<CensusProfile>,
}

#[derive(Default)]
struct PackAccumulator {
    families: BTreeMap<String, FamilyReport>,
    errors: BTreeMap<String, ConversionAccumulator>,
}

impl PackAccumulator {
    fn record(&mut self, family: TensorFamily, value_bytes: u64, scale_bytes: u64) -> Result<()> {
        let report = self.families.entry(family.as_str().into()).or_default();
        report.tensors = report
            .tensors
            .checked_add(1)
            .context("report tensor count overflow")?;
        report.value_bytes = report
            .value_bytes
            .checked_add(value_bytes)
            .context("report byte count overflow")?;
        report.scale_bytes = report
            .scale_bytes
            .checked_add(scale_bytes)
            .context("report scale count overflow")?;
        Ok(())
    }

    fn finish(mut self) -> BTreeMap<String, FamilyReport> {
        for (family, error) in self.errors {
            if let Some(report) = self.families.get_mut(&family) {
                report.fp8_error = Some(error.finish());
            }
        }
        self.families
    }
}

fn is_scale_family(family: TensorFamily) -> bool {
    matches!(
        family,
        TensorFamily::MainRoutedScales | TensorFamily::MtpRoutedScales
    )
}

fn is_value_family(family: TensorFamily) -> bool {
    matches!(
        family,
        TensorFamily::MainRoutedValues | TensorFamily::MtpRoutedValues
    )
}

fn paired_scale_family(family: TensorFamily) -> Result<TensorFamily> {
    match family {
        TensorFamily::MainRoutedValues => Ok(TensorFamily::MainRoutedScales),
        TensorFamily::MtpRoutedValues => Ok(TensorFamily::MtpRoutedScales),
        _ => bail!("tensor family {family:?} has no routed scale pair"),
    }
}

fn shard_readers(cpu: usize, shards: usize) -> usize {
    cpu.clamp(1, 8).min(shards)
}

fn source_digests(
    paths: &[PathBuf],
    names: &[String],
    cpu: usize,
) -> Result<Vec<SourceShardMetadata>> {
    ensure!(
        !paths.is_empty() && paths.len() == names.len(),
        "incomplete shard list"
    );
    let mut source_shards = Vec::with_capacity(paths.len());
    let readers = shard_readers(cpu, paths.len());
    for (files, labels) in paths.chunks(readers).zip(names.chunks(readers)) {
        std::thread::scope(|scope| -> Result<()> {
            let mut jobs = Vec::with_capacity(files.len());
            for (path, name) in files.iter().zip(labels) {
                jobs.push(std::thread::Builder::new().spawn_scoped(
                    scope,
                    move || -> Result<_> {
                        let byte_len = fs::metadata(path)
                            .with_context(|| format!("stat {name}"))?
                            .len();
                        let sha256 = sha256_file(path).with_context(|| format!("verify {name}"))?;
                        Ok(SourceShardMetadata {
                            filename: name.clone(),
                            byte_len,
                            sha256,
                        })
                    },
                )?);
            }
            for job in jobs {
                source_shards.push(
                    job.join()
                        .map_err(|_| anyhow::anyhow!("shard verifier panicked"))??,
                );
            }
            Ok(())
        })?;
    }
    Ok(source_shards)
}

fn compute_source_provenance(
    model_dir: &Path,
    index: &SafetensorsIndex,
    profile: &CensusProfile,
) -> Result<SourceProvenance> {
    let actual_names = index
        .shards
        .iter()
        .map(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
                .with_context(|| format!("invalid shard filename {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let expected_names = profile
        .source_shards
        .iter()
        .map(|shard| shard.filename.clone())
        .collect::<Vec<_>>();
    ensure!(
        actual_names == expected_names,
        "source shard set mismatch: expected {expected_names:?}, found {actual_names:?}"
    );
    let index_path = model_dir.join(&profile.index_filename);
    ensure!(
        index_path.is_file(),
        "missing source index {}",
        index_path.display()
    );
    let source_index_sha256 = sha256_file(&index_path)?;
    let cpu = std::thread::available_parallelism().map_or(1, usize::from);
    let source_shards = source_digests(&index.shards, &actual_names, cpu)?;
    Ok(SourceProvenance {
        source_revision: profile.source_revision.clone(),
        source_index_sha256,
        source_shards,
    })
}

fn validate_index(
    index: &SafetensorsIndex,
    profile: &CensusProfile,
    provenance: &SourceProvenance,
    model_dir: &Path,
) -> Result<()> {
    ensure!(
        provenance == &profile.provenance(),
        "source provenance mismatch"
    );
    let index_path = model_dir.join(&profile.index_filename);
    let raw: RawSafetensorsIndex =
        serde_json::from_slice(&fs::read(&index_path)?).context("parse safetensors index")?;
    ensure!(
        raw.metadata.total_size == profile.source_byte_len,
        "safetensors index payload size mismatch"
    );
    ensure!(
        raw.weight_map.len() == profile.source_tensors
            && index.tensors.len() == profile.source_tensors,
        "checkpoint tensor count mismatch"
    );
    for expected in &profile.tensors {
        ensure!(
            raw.weight_map.get(expected.name()) == Some(&expected.1),
            "safetensors index entry mismatch for {}",
            expected.name()
        );
        let source = index.get(expected.name())?;
        let actual_shard = source
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .context("invalid source shard filename")?;
        ensure!(
            actual_shard == expected.1
                && source.dtype == expected.2
                && source.shape.as_slice() == expected.shape()
                && classify_tensor_name(&source.name) == expected.spec(),
            "tensor census mismatch for {}",
            expected.name()
        );
        ensure!(
            source.byte_len == fixed_byte_len(expected.2, expected.shape())?,
            "tensor byte length mismatch for {}",
            expected.name()
        );
    }
    let actual_byte_len = index.tensors.values().try_fold(0u64, |total, source| {
        total
            .checked_add(source.byte_len)
            .context("checkpoint payload length overflow")
    })?;
    ensure!(
        actual_byte_len == profile.source_byte_len,
        "checkpoint payload byte count mismatch"
    );
    for source in index.tensors.values() {
        let spec = classify_tensor_name(&source.name);
        if is_scale_family(spec.family) {
            let value_name = source
                .name
                .strip_suffix("_scale")
                .context("invalid routed scale name")?;
            let value = index.get(value_name)?;
            let value_spec = classify_tensor_name(&value.name);
            ensure!(
                paired_scale_family(value_spec.family)? == spec.family,
                "routed scale pair mismatch for {}",
                source.name
            );
            ensure!(
                value_spec.sharding == spec.sharding,
                "routed scale sharding mismatch for {}",
                source.name
            );
        }
    }
    Ok(())
}

fn tensor_shard(
    shape: &[u64],
    sharding: Sharding,
    rank: u32,
    world_size: u32,
    full: bool,
) -> Result<crate::preflight::TensorShard> {
    let layout = if full { Sharding::Replicated } else { sharding };
    crate::preflight::TensorShard::new(shape, layout, rank, world_size)
}

#[cfg(unix)]
fn read_some_at(file: &File, offset: u64, buffer: &mut [u8]) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;

    file.read_at(buffer, offset)
}

#[cfg(not(unix))]
fn read_some_at(file: &File, offset: u64, buffer: &mut [u8]) -> std::io::Result<usize> {
    use std::io::{Seek, SeekFrom};

    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read(buffer)
}

struct ShardFdCache {
    files: HashMap<PathBuf, Arc<File>>,
}

impl ShardFdCache {
    fn new() -> Self {
        Self {
            files: HashMap::new(),
        }
    }

    fn get(&mut self, path: &Path) -> Result<Arc<File>> {
        if let Some(file) = self.files.get(path) {
            return Ok(Arc::clone(file));
        }
        let file = Arc::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
        self.files.insert(path.to_path_buf(), Arc::clone(&file));
        Ok(file)
    }
}

struct SectionReader {
    file: Arc<File>,
    next_offset: u64,
    remaining: u64,
}

impl SectionReader {
    fn new(
        cache: &mut ShardFdCache,
        source: &SourceTensor,
        offset: u64,
        byte_len: u64,
    ) -> Result<Self> {
        Ok(Self {
            file: cache.get(&source.path)?,
            next_offset: offset,
            remaining: byte_len,
        })
    }
}

impl Read for SectionReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let requested =
            usize::try_from(self.remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        let count = read_some_at(&self.file, self.next_offset, &mut buffer[..requested])?;
        self.next_offset += count as u64;
        self.remaining -= count as u64;
        Ok(count)
    }
}

fn buffered<R: Read>(source: R, bytes: u64) -> BufReader<R> {
    BufReader::with_capacity(bytes.clamp(1, 1 << 20) as usize, source)
}

struct ColumnReader {
    input: BufReader<SectionReader>,
    selected_start: usize,
    selected_len: usize,
    rows_remaining: u64,
    row: Vec<u8>,
    position: usize,
    limit: usize,
}

impl ColumnReader {
    fn new(
        cache: &mut ShardFdCache,
        source: &SourceTensor,
        local_shape: &[u64],
        rank: u32,
    ) -> Result<Self> {
        ensure!(
            source.shape.len() == 2 && local_shape.len() == 2,
            "column sharding requires matrices"
        );
        let element_bytes = fixed_byte_len(source.dtype, &[1])? as usize;
        let source_row_bytes = usize::try_from(source.shape[1])?
            .checked_mul(element_bytes)
            .context("row size overflow")?;
        let local_columns = usize::try_from(local_shape[1])?;
        let selected_len = local_columns
            .checked_mul(element_bytes)
            .context("selected row size overflow")?;
        let selected_start = (rank as usize)
            .checked_mul(selected_len)
            .context("column offset overflow")?;
        ensure!(
            selected_start
                .checked_add(selected_len)
                .is_some_and(|end| end <= source_row_bytes),
            "column range exceeds source row"
        );
        Ok(Self {
            input: buffered(
                SectionReader::new(cache, source, source.data_offset, source.byte_len)?,
                source.byte_len,
            ),
            selected_start,
            selected_len,
            rows_remaining: source.shape[0],
            row: vec![0u8; source_row_bytes],
            position: 0,
            limit: 0,
        })
    }
}

impl Read for ColumnReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let mut written = 0;
        while written < buffer.len() {
            if self.position == self.limit {
                if self.rows_remaining == 0 {
                    break;
                }
                self.input.read_exact(&mut self.row)?;
                self.rows_remaining -= 1;
                self.position = self.selected_start;
                self.limit = self.selected_start + self.selected_len;
            }
            let count = (self.limit - self.position).min(buffer.len() - written);
            buffer[written..written + count]
                .copy_from_slice(&self.row[self.position..self.position + count]);
            self.position += count;
            written += count;
        }
        Ok(written)
    }
}

enum RawShardReader {
    Section(SectionReader),
    Columns(ColumnReader),
}

impl RawShardReader {
    fn new(
        cache: &mut ShardFdCache,
        source: &SourceTensor,
        sharding: Sharding,
        rank: u32,
        world_size: u32,
        full: bool,
    ) -> Result<(Self, u64)> {
        let shard = tensor_shard(&source.shape, sharding, rank, world_size, full)?;
        let local_shape = shard.shape;
        let byte_len = fixed_byte_len(source.dtype, &local_shape)?;
        if full || world_size == 1 || sharding == Sharding::Replicated {
            return Ok((
                Self::Section(SectionReader::new(
                    cache,
                    source,
                    source.data_offset,
                    source.byte_len,
                )?),
                byte_len,
            ));
        }
        match sharding {
            Sharding::Rows => {
                let row_bytes = fixed_byte_len(source.dtype, &source.shape[1..])?;
                let start_row = shard.offset;
                let offset = source
                    .data_offset
                    .checked_add(start_row * row_bytes)
                    .context("row offset overflow")?;
                Ok((
                    Self::Section(SectionReader::new(cache, source, offset, byte_len)?),
                    byte_len,
                ))
            }
            Sharding::Cols => Ok((
                Self::Columns(ColumnReader::new(cache, source, &local_shape, rank)?),
                byte_len,
            )),
            Sharding::Replicated => unreachable!(),
        }
    }
}

impl Read for RawShardReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Section(reader) => reader.read(buffer),
            Self::Columns(reader) => reader.read(buffer),
        }
    }
}

struct Bf16Rows {
    input: BufReader<RawShardReader>,
    rows_remaining: u64,
    row_buf: Vec<u8>,
}

impl Bf16Rows {
    fn new(
        cache: &mut ShardFdCache,
        source: &SourceTensor,
        sharding: Sharding,
        rank: u32,
        world_size: u32,
        full: bool,
        output_shape: &[u64],
    ) -> Result<Self> {
        ensure!(
            source.dtype == TargetDtype::Bf16 && source.shape.len() == 2,
            "FP8 conversion requires a BF16 matrix"
        );
        let shard = tensor_shard(&source.shape, sharding, rank, world_size, full)?;
        let local_shape = shard.shape;
        ensure!(local_shape == output_shape, "FP8 output shape mismatch");
        let row_bytes = usize::try_from(local_shape[1])?
            .checked_mul(2)
            .context("BF16 row size overflow")?;
        let (reader, bytes) = RawShardReader::new(cache, source, sharding, rank, world_size, full)?;
        Ok(Self {
            input: buffered(reader, bytes),
            rows_remaining: local_shape[0],
            row_buf: vec![0u8; row_bytes],
        })
    }

    fn read_row(&mut self) -> Result<Vec<f32>> {
        self.input.read_exact(&mut self.row_buf)?;
        self.rows_remaining -= 1;
        Ok(self
            .row_buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| bf16::from_bits(u16::from_le_bytes(*bytes)).to_f32())
            .collect())
    }
}

impl Iterator for Bf16Rows {
    type Item = Result<Vec<f32>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rows_remaining == 0 {
            return None;
        }
        Some(self.read_row().inspect_err(|_| {
            self.rows_remaining = 0;
        }))
    }
}

fn logical_output_shape(source: &SourceTensor, family: TensorFamily) -> Result<Vec<u64>> {
    let mut shape = source.shape.clone();
    if is_value_family(family) {
        let last = shape
            .last_mut()
            .context("packed MXFP4 shape cannot be empty")?;
        *last = last
            .checked_mul(2)
            .context("MXFP4 logical shape overflow")?;
    }
    Ok(shape)
}

struct PackContext<'a> {
    index: &'a SafetensorsIndex,
    precision: PrecisionProfile,
    rank: u32,
    world_size: u32,
    full: bool,
}

fn group_order(group: TensorGroup) -> u8 {
    match group {
        TensorGroup::Core => 0,
        TensorGroup::Mtp => 1,
        TensorGroup::Vision => 2,
    }
}

fn pack_tensor(
    writer: &mut NcbinWriter,
    fd_cache: &mut ShardFdCache,
    source: &SourceTensor,
    spec: TensorSpec,
    context: &PackContext<'_>,
    accumulator: &mut PackAccumulator,
) -> Result<()> {
    let target = target_dtype(spec.family, context.precision);
    let output_shape = tensor_shard(
        &logical_output_shape(source, spec.family)?,
        spec.sharding,
        context.rank,
        context.world_size,
        context.full,
    )?
    .shape;
    let entry = NewTensorEntry::new(
        &source.name,
        spec.family,
        target,
        output_shape.clone(),
        spec.group,
    );
    let data_len = expected_byte_len(target, &output_shape)?;
    match target {
        TargetDtype::Fp8E4M3 => {
            let mode = fp8_scale_mode(spec.family, context.precision);
            let rows = Bf16Rows::new(
                fd_cache,
                source,
                spec.sharding,
                context.rank,
                context.world_size,
                context.full,
                &output_shape,
            )?;
            let error = writer.add_fp8_rows(entry, rows)?;
            let scale_len = expected_scale_len_for(target, &output_shape, mode)?.unwrap_or(0);
            accumulator.record(spec.family, data_len, scale_len)?;
            accumulator
                .errors
                .entry(spec.family.as_str().into())
                .or_default()
                .merge(&error);
        }
        TargetDtype::Mxfp4E2M1 => {
            ensure!(
                source.dtype == TargetDtype::U8,
                "routed MXFP4 values must be U8 source storage"
            );
            let scale_name = format!("{}_scale", source.name);
            let scale_source = context.index.get(&scale_name)?;
            let scale_spec = classify_tensor_name(&scale_name);
            ensure!(
                scale_source.dtype == TargetDtype::U8
                    && scale_spec.family == paired_scale_family(spec.family)?,
                "invalid routed scale pair for {}",
                source.name
            );
            let scale_len = expected_scale_len_for(
                target,
                &output_shape,
                fp8_scale_mode(spec.family, context.precision),
            )?
            .unwrap_or(0);
            let (mut data, source_data_len) = RawShardReader::new(
                fd_cache,
                source,
                spec.sharding,
                context.rank,
                context.world_size,
                context.full,
            )?;
            let (mut scales, source_scale_len) = RawShardReader::new(
                fd_cache,
                scale_source,
                scale_spec.sharding,
                context.rank,
                context.world_size,
                context.full,
            )?;
            ensure!(
                source_data_len == data_len && source_scale_len == scale_len,
                "sharded MXFP4 length mismatch for {}",
                source.name
            );
            writer.add_reader_with_scales(entry, &mut data, &mut scales, scale_len)?;
            accumulator.record(spec.family, data_len, 0)?;
            accumulator.record(scale_spec.family, scale_len, 0)?;
        }
        TargetDtype::Bf16 | TargetDtype::F32 | TargetDtype::U8 => {
            ensure!(
                source.dtype == target,
                "source/target dtype mismatch for {}",
                source.name
            );
            let (mut data, source_data_len) = RawShardReader::new(
                fd_cache,
                source,
                spec.sharding,
                context.rank,
                context.world_size,
                context.full,
            )?;
            ensure!(
                source_data_len == data_len,
                "sharded length mismatch for {}",
                source.name
            );
            writer.add_reader(entry, &mut data)?;
            accumulator.record(spec.family, data_len, 0)?;
        }
        TargetDtype::E8M0 => bail!("routed scales must be packed with their values"),
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum ImageMode {
    Rank { split_vision: bool },
    Vision,
}

struct ImageTarget<'a> {
    path: &'a Path,
    rank: u32,
    mode: ImageMode,
    section: Section,
    vision_sidecar: Option<VisionSidecarMetadata>,
}

fn pack_image(
    index: &SafetensorsIndex,
    provenance: &SourceProvenance,
    options: &PackOptions,
    target: ImageTarget<'_>,
) -> Result<RankReport> {
    let ImageTarget {
        path,
        rank,
        mode,
        section,
        vision_sidecar,
    } = target;
    let vision_only = matches!(mode, ImageMode::Vision);
    let world_size = if vision_only { 1 } else { 2 };
    let full = vision_only;
    let mut planned: Vec<(&SourceTensor, TensorSpec)> = index
        .tensors
        .values()
        .filter_map(|source| {
            let spec = classify_tensor_name(&source.name);
            let included = match mode {
                ImageMode::Vision => spec.group == TensorGroup::Vision,
                ImageMode::Rank { split_vision } => {
                    !split_vision || spec.group != TensorGroup::Vision
                }
            };
            if !included || is_scale_family(spec.family) {
                None
            } else {
                Some((source, spec))
            }
        })
        .collect();
    planned.sort_unstable_by(|(left, left_spec), (right, right_spec)| {
        let left_shard = left
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        let right_shard = right
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        (
            group_order(left_spec.group),
            left_shard,
            left.data_offset,
            left.name.as_str(),
        )
            .cmp(&(
                group_order(right_spec.group),
                right_shard,
                right.data_offset,
                right.name.as_str(),
            ))
    });
    let reserved_header = reserve_payload_offset(planned.len())?;
    let metadata = NcbinMetadata {
        model_id: MODEL_ID.into(),
        precision_profile: options.precision,
        parallel_mode: options.mode,
        rank,
        world_size,
        section,
        vision_sidecar,
        source_revision: provenance.source_revision.clone(),
        source_index_sha256: provenance.source_index_sha256.clone(),
        source_shards: provenance.source_shards.clone(),
    };
    let mut writer = NcbinWriter::create_with_reserved_header(path, metadata, reserved_header)?;
    let mut fd_cache = ShardFdCache::new();
    let mut accumulator = PackAccumulator::default();
    let context = PackContext {
        index,
        precision: options.precision,
        rank,
        world_size,
        full,
    };
    for (source, spec) in planned {
        pack_tensor(
            &mut writer,
            &mut fd_cache,
            source,
            spec,
            &context,
            &mut accumulator,
        )?;
    }
    let manifest = writer.finish()?;
    if options.verify {
        let checked = parse_header(path)?.manifest;
        ensure!(
            checked.weights_fingerprint == manifest.weights_fingerprint
                && checked.payload_sha256 == manifest.payload_sha256,
            "packed image header verification failed for {}",
            path.display()
        );
    }
    Ok(RankReport {
        rank,
        file: path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .into(),
        manifest,
        families: accumulator.finish(),
    })
}

pub fn pack_model(options: &PackOptions) -> Result<PackReport> {
    let profile = match &options.census_profile {
        Some(profile) => profile.clone(),
        None => CensusProfile::official()?,
    };
    profile.validate()?;
    let index = SafetensorsIndex::open_dir(&options.model_dir)?;
    let provenance = compute_source_provenance(&options.model_dir, &index, &profile)?;
    validate_index(&index, &profile, &provenance, &options.model_dir)?;
    fs::create_dir_all(&options.out_dir)?;
    let has_core = index
        .tensors
        .values()
        .any(|tensor| classify_tensor_name(&tensor.name).group == TensorGroup::Core);
    let has_mtp = index
        .tensors
        .values()
        .any(|tensor| classify_tensor_name(&tensor.name).group == TensorGroup::Mtp);
    let has_vision = index
        .tensors
        .values()
        .any(|tensor| classify_tensor_name(&tensor.name).group == TensorGroup::Vision);
    let groups = u8::from(has_core) + u8::from(has_mtp) + u8::from(has_vision);
    let section = if groups > 1 {
        Section::Combined
    } else if has_mtp {
        Section::Mtp
    } else if has_vision {
        Section::Vision
    } else {
        Section::Main
    };

    let mut vision = None;
    let mut sidecar_metadata = None;
    if options.split_vision {
        let path = options.out_dir.join("vision.ncbin");
        let report = pack_image(
            &index,
            &provenance,
            options,
            ImageTarget {
                path: &path,
                rank: 0,
                mode: ImageMode::Vision,
                section: Section::Vision,
                vision_sidecar: None,
            },
        )?;
        sidecar_metadata = Some(VisionSidecarMetadata {
            file: "vision.ncbin".into(),
            byte_len: fs::metadata(&path)?.len(),
            sha256: sha256_file(&path)?,
        });
        vision = Some(report);
    }

    let rank0_path = options.out_dir.join("rank0.ncbin");
    let rank1_path = options.out_dir.join("rank1.ncbin");
    let (rank0, rank1) = std::thread::scope(|scope| {
        let sidecar_0 = sidecar_metadata.clone();
        let sidecar_1 = sidecar_metadata.clone();
        let handle0 = scope.spawn(|| {
            pack_image(
                &index,
                &provenance,
                options,
                ImageTarget {
                    path: &rank0_path,
                    rank: 0,
                    mode: ImageMode::Rank {
                        split_vision: options.split_vision,
                    },
                    section,
                    vision_sidecar: sidecar_0,
                },
            )
        });
        let handle1 = scope.spawn(|| {
            pack_image(
                &index,
                &provenance,
                options,
                ImageTarget {
                    path: &rank1_path,
                    rank: 1,
                    mode: ImageMode::Rank {
                        split_vision: options.split_vision,
                    },
                    section,
                    vision_sidecar: sidecar_1,
                },
            )
        });
        let r0 = handle0
            .join()
            .map_err(|_| anyhow::anyhow!("rank 0 packer thread panicked"))?;
        let r1 = handle1
            .join()
            .map_err(|_| anyhow::anyhow!("rank 1 packer thread panicked"))?;
        Ok::<_, anyhow::Error>((r0?, r1?))
    })?;
    let ranks = vec![rank0, rank1];
    let vision_entries = vision
        .as_ref()
        .map_or(0, |report| report.manifest.entries.len());
    for rank in &ranks {
        ensure!(
            rank.manifest.entries.len() + vision_entries == profile.ncbin_entries,
            "packed NCBIN entry census mismatch"
        );
    }
    let report = PackReport {
        precision: options.precision,
        mode: options.mode,
        ranks,
        vision,
    };
    fs::write(
        options.out_dir.join("pack_report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}

#[cfg(test)]
mod source_hash_tests {
    use super::*;

    #[test]
    fn bounded_shard_workers_preserve_file_order_and_report_missing_input() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut paths = Vec::new();
        let mut names = Vec::new();
        let mut reference = Vec::new();
        for index in (0..13).rev() {
            let filename = format!("weight-{index:02}.safetensors");
            let path = root.path().join(&filename);
            let bytes = vec![index as u8; index * 197];
            fs::write(&path, &bytes)?;
            reference.push(SourceShardMetadata {
                filename: filename.clone(),
                byte_len: bytes.len() as u64,
                sha256: sha256_file(&path)?,
            });
            paths.push(path);
            names.push(filename);
        }
        for cpu in [0, 1, 2, 3, 4, 6, 8, 64, usize::MAX] {
            assert_eq!(shard_readers(cpu, paths.len()), cpu.clamp(1, 8));
            assert_eq!(shard_readers(cpu, 1), 1);
            assert_eq!(source_digests(&paths, &names, cpu)?, reference);
        }
        assert!(source_digests(&paths, &names[..2], 8).is_err());
        assert!(source_digests(&[], &[], 8).is_err());
        fs::remove_file(&paths[6])?;
        let failure = source_digests(&paths, &names, 4).unwrap_err();
        assert!(format!("{failure:#}").contains(&names[6]));
        Ok(())
    }

    #[test]
    #[ignore = "requires a complete local source checkpoint"]
    fn verify_official_shards_in_parallel() -> Result<()> {
        let directory =
            PathBuf::from(std::env::var_os("H200_PROBE_SOURCE").context("missing source")?);
        let index = SafetensorsIndex::open_dir(&directory)?;
        let profile = CensusProfile::official()?;
        let started = std::time::Instant::now();
        let provenance = compute_source_provenance(&directory, &index, &profile)?;
        ensure!(
            profile.provenance() == provenance,
            "source provenance mismatch"
        );
        let elapsed = started.elapsed().as_secs_f64();
        let bytes: u64 = provenance.source_shards.iter().map(|s| s.byte_len).sum();
        println!(
            "{}",
            serde_json::json!({"seconds": elapsed, "bytes": bytes, "shards": provenance.source_shards.len()})
        );
        Ok(())
    }
}

#[cfg(test)]
mod buffered_shard_tests {
    use super::*;

    fn fixture(path: &Path, rows: u64, cols: u64) -> Result<SourceTensor> {
        let byte_len = rows * cols * 2;
        let mut bytes = vec![17; 5];
        for i in 0..rows * cols {
            bytes.extend_from_slice(&bf16::from_f32((i % 113) as f32).to_le_bytes());
        }
        fs::write(path, bytes)?;
        Ok(SourceTensor {
            name: "layers.1.ffn.ffn.w1.weight".into(),
            dtype: TargetDtype::Bf16,
            shape: vec![rows, cols],
            path: path.to_owned(),
            data_offset: 5,
            byte_len,
        })
    }

    #[test]
    fn columns_and_fp8_conversion_fetch_adjacent_rows_in_one_read() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = fixture(&root.path().join("shard"), 5, 14)?;
        let mut cache = ShardFdCache::new();
        let mut raw = ColumnReader::new(&mut cache, &source, &[5, 7], 1)?;
        let mut fp = Bf16Rows::new(&mut cache, &source, Sharding::Rows, 0, 1, false, &[5, 14])?;
        assert_eq!(fp.next().unwrap()?[0], 0.0);
        let mut bytes = [0u8; 70];
        raw.read_exact(&mut bytes[..3])?;
        File::options().write(true).open(&source.path)?.set_len(5)?;
        raw.read_exact(&mut bytes[3..])?;
        for (index, word) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let expected = (index / 7 * 14 + index % 7 + 7) as f32;
            assert_eq!(bf16::from_le_bytes(*word).to_f32(), expected);
        }
        assert_eq!(fp.next().unwrap()?[0], 14.0);
        assert_eq!(fp.last().unwrap()?[13], 69.0);
        assert_eq!(raw.read(&mut bytes)?, 0);
        Ok(())
    }

    #[test]
    fn irregular_rows_cross_read_windows_without_reordering_or_silent_truncation() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = fixture(&root.path().join("shard"), 2053, 1030)?;
        let mut cache = ShardFdCache::new();
        for rank in 0..2 {
            let rows = Bf16Rows::new(
                &mut cache,
                &source,
                Sharding::Cols,
                rank,
                2,
                false,
                &[2053, 515],
            )?;
            for (row, values) in rows.enumerate() {
                for (col, value) in values?.into_iter().enumerate() {
                    assert_eq!(
                        value,
                        ((row * 1030 + rank as usize * 515 + col) % 113) as f32
                    );
                }
            }
        }
        File::options()
            .write(true)
            .open(&source.path)?
            .set_len(source.data_offset + source.byte_len - 1)?;
        let mut reader = ColumnReader::new(&mut cache, &source, &[2053, 515], 1)?;
        let result = reader.read_to_end(&mut Vec::new()).unwrap_err();
        assert_eq!(result.kind(), std::io::ErrorKind::UnexpectedEof);
        Ok(())
    }
}
