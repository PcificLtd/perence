use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::Mmap;
use qwen4_core::DType;
use qwen4_weights::{
    LoadFilter, PLE_HEAD_DIM, PLE_SPLIT_NGRAM_PARTS, SafetensorsIndex, TensorCategory,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use qwen4_kernels::{FP8_E4M3_MAX, decode_fp8_e4m3, encode_fp8_e4m3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Int8,
    Fp8,
}

impl Format {
    pub fn cache(self, name: Option<&str>) -> Result<qwen4_core::KvCacheDType> {
        use qwen4_core::KvCacheDType::{BF16, FP8E4M3};
        match (self, name) {
            (Self::Fp8, None | Some("fp8")) => Ok(FP8E4M3),
            (Self::Int8, None) | (_, Some("bf16")) => Ok(BF16),
            _ => bail!("unsupported attention cache precision {name:?} for {self:?}"),
        }
    }

    fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::Int8 => b"PRCA8I01",
            Self::Fp8 => b"PRCH8F01",
        }
    }

    fn matrix(self) -> Kind {
        match self {
            Self::Int8 => Kind::I8,
            Self::Fp8 => Kind::E4M3,
        }
    }

    fn scale(self, peak: f32) -> f32 {
        if peak == 0.0 {
            return 1.0;
        }
        match self {
            Self::Int8 => peak / 127.0,
            Self::Fp8 => (peak / FP8_E4M3_MAX).max(f32::from_bits(1)),
        }
    }

    fn encode(self, x: f32) -> u8 {
        match self {
            Self::Int8 => x.round_ties_even().clamp(-127., 127.) as i8 as u8,
            Self::Fp8 => encode_fp8_e4m3(x),
        }
    }

    fn decode(self, value: u8) -> f32 {
        match self {
            Self::Int8 => f32::from(value as i8),
            Self::Fp8 => decode_fp8_e4m3(value),
        }
    }
}

const DATA_START: usize = 2 << 20;
const BLOCK: usize = 8 << 20;
const SHARD_PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
pub const PLE_TABLE: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Kind {
    I8,
    E4M3,
    BF16,
    F32,
    I64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Tensor {
    pub offset: usize,
    pub shape: Vec<usize>,
    pub bytes: usize,
    pub kind: Kind,
}

type Tensors = BTreeMap<String, Tensor>;

#[derive(Serialize, Deserialize)]
struct Header {
    tensors: Tensors,
    digest: [u8; 32],
}

pub struct Image {
    file: File,
    mapping: Mmap,
    header: Header,
    format: Format,
}

fn byte_size(shape: &[usize], kind: Kind) -> Result<usize> {
    let width: usize = match kind {
        Kind::I8 | Kind::E4M3 => 1,
        Kind::BF16 => 2,
        Kind::F32 => 4,
        Kind::I64 => 8,
    };
    ensure!(!shape.contains(&0), "empty tensor");
    shape
        .iter()
        .try_fold(width, |size, &d| size.checked_mul(d))
        .context("tensor size overflow")
}

fn projection(name: &str) -> bool {
    if name == "lm_head.weight" {
        return true;
    }
    let Some((_, suffix)) = name
        .strip_prefix("model.language_model.layers.")
        .and_then(|s| s.split_once('.'))
    else {
        return false;
    };
    matches!(
        suffix,
        "mlp.experts.gate_up_proj"
            | "mlp.experts.down_proj"
            | "mlp.shared_expert.gate_proj.weight"
            | "mlp.shared_expert.up_proj.weight"
            | "mlp.shared_expert.down_proj.weight"
            | "self_attn.q_proj.weight"
            | "self_attn.k_proj.weight"
            | "self_attn.v_proj.weight"
            | "self_attn.o_proj.weight"
            | "linear_attn.in_proj_qkv.weight"
            | "linear_attn.in_proj_z.weight"
            | "linear_attn.out_proj.weight"
    )
}

fn validate(format: Format, tensors: &Tensors, size: usize) -> Result<()> {
    let mut ordered: Vec<_> = tensors.iter().collect();
    ordered.sort_unstable_by_key(|(_, t)| t.offset);
    let mut end = 0;
    for (name, t) in ordered {
        ensure!(
            t.offset.is_multiple_of(256) && t.offset >= end,
            "misaligned or overlapping tensor {name}"
        );
        ensure!(
            t.bytes == byte_size(&t.shape, t.kind)?,
            "incorrect byte count for {name}"
        );
        end = t
            .offset
            .checked_add(t.bytes)
            .context("image offset overflow")?;
        ensure!(end <= size, "truncated tensor {name}");
        ensure!(
            if projection(name) {
                t.kind == format.matrix()
            } else {
                !matches!(t.kind, Kind::I8 | Kind::E4M3)
            },
            "unexpected precision for {name}"
        );
        if t.kind == format.matrix() {
            ensure!(t.shape.len() >= 2, "invalid matrix {name}");
            let scales = tensors
                .get(&format!("{name}.scale"))
                .with_context(|| format!("missing scales for {name}"))?;
            ensure!(
                scales.kind == Kind::F32 && scales.shape == [t.bytes / t.shape[t.shape.len() - 1]],
                "invalid scale array for {name}"
            );
        }
    }
    let table = tensors.get(PLE_TABLE).context("missing ngram table")?;
    ensure!(
        table.kind == Kind::BF16
            && table.shape.len() == 2
            && table.shape[1] == PLE_HEAD_DIM
            && table.shape[0].is_multiple_of(PLE_SPLIT_NGRAM_PARTS)
            && table.offset.is_multiple_of(4096)
            && table.offset + table.bytes == size,
        "invalid ngram table or file size"
    );
    Ok(())
}

impl Format {
    pub fn open(self, path: &Path) -> Result<Image> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mapping = unsafe { Mmap::map(&file)? };
        ensure!(
            mapping.len() >= DATA_START && &mapping[..8] == self.magic(),
            "invalid {self:?} image"
        );
        let len = usize::try_from(u64::from_le_bytes(mapping[8..16].try_into()?))?;
        ensure!(len <= DATA_START - 48, "invalid image header length");
        let json = &mapping[48..48 + len];
        ensure!(
            Sha256::digest(json)[..] == mapping[16..48],
            "model header checksum mismatch"
        );
        let header: Header = serde_json::from_slice(json)?;
        validate(self, &header.tensors, mapping.len() - DATA_START)?;
        Ok(Image {
            format: self,
            file,
            mapping,
            header,
        })
    }
}

impl Image {
    pub fn open(path: &Path) -> Result<Self> {
        Format::Int8.open(path)
    }

    #[cfg(feature = "native")]
    pub(crate) fn digest(&self) -> [u8; 32] {
        self.header.digest
    }

    pub fn source(&self) -> (&File, usize) {
        (&self.file, DATA_START)
    }

    pub fn data(&self) -> &[u8] {
        &self.mapping[DATA_START..]
    }

    pub fn tensors(&self) -> &BTreeMap<String, Tensor> {
        &self.header.tensors
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors()
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn verify(&self) -> Result<()> {
        ensure!(
            payload_digest(self.data())? == self.header.digest,
            "model payload checksum mismatch"
        );
        Ok(())
    }
}

fn parallel<T: Send>(
    items: &mut [T],
    f: impl Fn(usize, &mut T) -> Result<()> + Sync,
) -> Result<()> {
    let n = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(32)
        .min(items.len());
    let work = Mutex::new(items.iter_mut().enumerate());
    thread::scope(|scope| {
        let handles: Vec<_> = (0..n)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    loop {
                        let next = work
                            .lock()
                            .map_err(|_| anyhow!("packing queue poisoned"))?
                            .next();
                        let Some((i, item)) = next else {
                            return Ok(());
                        };
                        f(i, item)?;
                    }
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow!("packing worker failed"))??;
        }
        Ok(())
    })
}

fn payload_digest(bytes: &[u8]) -> Result<[u8; 32]> {
    let mut hashes = vec![[0_u8; 32]; bytes.len().div_ceil(BLOCK)];
    parallel(&mut hashes, |i, h| {
        *h = Sha256::digest(&bytes[i * BLOCK..((i + 1) * BLOCK).min(bytes.len())]).into();
        Ok(())
    })?;
    Ok(Sha256::digest(hashes.as_flattened()).into())
}

fn open_source(dir: &Path) -> Result<SafetensorsIndex> {
    let source = SafetensorsIndex::open_dir(dir, LoadFilter::all())?;
    let index = dir.join("model.safetensors.index.json");
    if index.try_exists()? {
        #[derive(Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        let Index { weight_map } = serde_json::from_reader(File::open(index)?)?;
        ensure!(
            weight_map.len() == source.report().loaded_tensors,
            "checkpoint index and shards disagree"
        );
        for (name, path) in weight_map {
            let t = source
                .tensor_meta(&name)
                .with_context(|| format!("missing original tensor {name}"))?;
            ensure!(
                source.shard_paths()[t.shard_index] == dir.join(path),
                "wrong shard for {name}"
            );
        }
    }
    Ok(source)
}

fn order(name: &str) -> (&str, usize) {
    for (index, suffix) in ["q_proj.weight", "k_proj.weight", "v_proj.weight"]
        .into_iter()
        .enumerate()
    {
        if let Some(prefix) = name.strip_suffix(suffix)
            && prefix.ends_with(".self_attn.")
        {
            return (prefix, index);
        }
    }
    (name, 0)
}

struct Source<'a> {
    name: String,
    data: &'a [u8],
    shape: Vec<usize>,
    kind: Kind,
}

struct Part<'a> {
    data: &'a [u8],
    offset: usize,
    kind: Kind,
    quant: Option<(usize, usize)>,
}

fn reserve(
    tensors: &mut Tensors,
    cursor: &mut usize,
    name: &str,
    kind: Kind,
    shape: Vec<usize>,
) -> Result<()> {
    let alignment = if name == PLE_TABLE { 4096 } else { 256 };
    let offset = cursor
        .checked_next_multiple_of(alignment)
        .context("image too large")?;
    let bytes = byte_size(&shape, kind)?;
    *cursor = offset.checked_add(bytes).context("image size overflow")?;
    ensure!(
        tensors
            .insert(
                name.into(),
                Tensor {
                    offset,
                    shape,
                    bytes,
                    kind
                }
            )
            .is_none(),
        "duplicate tensor {name}"
    );
    Ok(())
}

fn plan<'a>(
    format: Format,
    base: &'a SafetensorsIndex,
    draft: &'a SafetensorsIndex,
) -> Result<(Tensors, Vec<Part<'a>>, usize)> {
    let mut sources = Vec::new();
    let mut shards = BTreeMap::new();
    for (namespace, index) in [("", base), ("draft.", draft)] {
        for key in index.tensor_names() {
            let meta = index.tensor_meta(key).context("missing source metadata")?;
            if namespace.is_empty() && meta.category == TensorCategory::Mtp {
                continue;
            }
            let data = index.tensor_bytes(key)?;
            let name = format!("{namespace}{key}");
            if let Some(id) = name.strip_prefix(SHARD_PREFIX) {
                let i: usize = id
                    .strip_suffix(".weight")
                    .context("invalid ngram shard name")?
                    .parse()?;
                ensure!(
                    meta.dtype == DType::BF16
                        && meta.shape.len() == 2
                        && meta.shape[1] == PLE_HEAD_DIM
                        && i < PLE_SPLIT_NGRAM_PARTS
                        && shards.insert(i, data).is_none(),
                    "invalid ngram shard {key}"
                );
                continue;
            }
            let kind = match meta.dtype {
                DType::BF16 if projection(&name) => format.matrix(),
                DType::BF16 => Kind::BF16,
                DType::I64 => Kind::I64,
                _ => bail!(
                    "expected original BF16 or I64, found {:?} in {name}",
                    meta.dtype
                ),
            };
            sources.push(Source {
                name,
                data,
                shape: meta.shape.clone(),
                kind,
            });
        }
    }
    ensure!(
        shards.len() == PLE_SPLIT_NGRAM_PARTS,
        "incomplete ngram shards"
    );
    let shard_bytes = shards[&0].len();
    ensure!(
        shards.values().all(|data| data.len() == shard_bytes),
        "inconsistent ngram row counts"
    );
    sources.sort_unstable_by(|a, b| order(&a.name).cmp(&order(&b.name)));
    let mut tensors = Tensors::new();
    let mut size = 0;
    for s in &sources {
        reserve(&mut tensors, &mut size, &s.name, s.kind, s.shape.clone())?;
    }
    for s in sources.iter().filter(|s| s.kind == format.matrix()) {
        ensure!(s.shape.len() >= 2, "expected a matrix for {}", s.name);
        let k = s.shape[s.shape.len() - 1];
        ensure!(k <= BLOCK / 2, "row too wide in {}", s.name);
        reserve(
            &mut tensors,
            &mut size,
            &format!("{}.scale", s.name),
            Kind::F32,
            vec![s.data.len() / 2 / k],
        )?;
    }
    reserve(
        &mut tensors,
        &mut size,
        PLE_TABLE,
        Kind::BF16,
        vec![
            shard_bytes / (2 * PLE_HEAD_DIM) * PLE_SPLIT_NGRAM_PARTS,
            PLE_HEAD_DIM,
        ],
    )?;
    validate(format, &tensors, size)?;
    let mut parts = Vec::new();
    for s in sources {
        let t = &tensors[&s.name];
        if s.kind == format.matrix() {
            let k = s.shape[s.shape.len() - 1];
            let scales = &tensors[&format!("{}.scale", s.name)];
            let rows = BLOCK / (2 * k);
            for (i, data) in s.data.chunks(rows * 2 * k).enumerate() {
                parts.push(Part {
                    data,
                    kind: s.kind,
                    offset: t.offset + i * rows * k,
                    quant: Some((k, scales.offset + i * rows * 4)),
                });
            }
        } else {
            parts.push(Part {
                data: s.data,
                kind: s.kind,
                offset: t.offset,
                quant: None,
            });
        }
    }
    let start = tensors[PLE_TABLE].offset;
    for (index, shard) in shards {
        for (i, data) in shard.chunks(BLOCK).enumerate() {
            parts.push(Part {
                data,
                kind: Kind::BF16,
                offset: start + index * shard_bytes + i * BLOCK,
                quant: None,
            });
        }
    }
    parts.sort_unstable_by_key(|part| part.data.as_ptr());
    Ok((tensors, parts, size))
}

fn peak(bits: &[u16]) -> Result<f32> {
    let max = bits.iter().fold(0, |a, &v| a.max(v & 0x7fff));
    ensure!(max < 0x7f80, "nonfinite BF16 weight");
    Ok(f32::from_bits((max as u32) << 16))
}

fn write_part(format: Format, file: &File, part: &Part<'_>) -> Result<()> {
    let write =
        |offset: usize, bytes: &[u8]| file.write_all_at(bytes, (DATA_START + offset) as u64);
    if part.kind == Kind::I64 {
        write(part.offset, part.data)?;
        return Ok(());
    }
    let bits: &[u16] =
        bytemuck::try_cast_slice(part.data).map_err(|_| anyhow!("unaligned BF16 tensor"))?;
    if let Some((k, scale_offset)) = part.quant {
        let mut values = vec![0_u8; bits.len()];
        let mut scales = Vec::with_capacity(bits.len() / k);
        for (row, out) in bits.chunks_exact(k).zip(values.chunks_exact_mut(k)) {
            let maximum = peak(row)?;
            let scale = format.scale(maximum);
            scales.push(scale);
            for (x, y) in row.iter().zip(out) {
                *y = format.encode(f32::from_bits((*x as u32) << 16) / scale);
            }
        }
        write(part.offset, &values)?;
        write(scale_offset, bytemuck::cast_slice(&scales))?;
    } else {
        peak(bits)?;
        write(part.offset, part.data)?;
    }
    Ok(())
}

pub fn pack(model: &Path, dflash: &Path, output: &Path) -> Result<()> {
    Format::Int8.pack(model, dflash, output)
}

impl Format {
    pub fn pack(self, model: &Path, dflash: &Path, output: &Path) -> Result<()> {
        let start = Instant::now();
        let base = open_source(model)?;
        let draft = open_source(dflash)?;
        if output.try_exists()? {
            let target = output.canonicalize()?;
            for path in base.shard_paths().iter().chain(draft.shard_paths()) {
                ensure!(
                    path.canonicalize()? != target,
                    "output would overwrite source {}",
                    path.display()
                );
            }
        }
        let (tensors, mut parts, size) = plan(self, &base, &draft)?;
        eprintln!("packing {} tensors into {size} bytes", tensors.len());
        let mut path = output.as_os_str().to_os_string();
        path.push(format!(".{}.partial", std::process::id()));
        let tmp = Path::new(&path);
        let file = File::options()
            .create_new(true)
            .mode(0o600)
            .read(true)
            .write(true)
            .open(tmp)?;
        let result = (|| -> Result<()> {
            file.set_len(size.checked_add(DATA_START).context("image too large")? as u64)?;
            parallel(&mut parts, |_, part| {
                write_part(self, &file, part)
                    .with_context(|| format!("packing byte {}", part.offset))
            })?;
            eprintln!(
                "packed in {:.3}s, computing payload checksum",
                start.elapsed().as_secs_f64()
            );
            let mapping = unsafe { Mmap::map(&file)? };
            let digest = payload_digest(&mapping[DATA_START..])?;
            drop(mapping);
            let json = serde_json::to_vec(&Header { tensors, digest })?;
            ensure!(json.len() <= DATA_START - 48, "image metadata overflow");
            file.write_all_at(self.magic(), 0)?;
            file.write_all_at(&(json.len() as u64).to_le_bytes(), 8)?;
            file.write_all_at(&Sha256::digest(&json), 16)?;
            file.write_all_at(&json, 48)?;
            file.sync_all()?;
            fs::rename(tmp, output)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }
}

#[derive(Default)]
struct ErrorStats {
    values: usize,
    raw_bytes: usize,
    input_sq: f64,
    output_sq: f64,
    error_sq: f64,
    max_abs: f64,
}

impl ErrorStats {
    fn merge(&mut self, other: &Self) {
        self.values += other.values;
        self.raw_bytes += other.raw_bytes;
        self.input_sq += other.input_sq;
        self.output_sq += other.output_sq;
        self.error_sq += other.error_sq;
        self.max_abs = self.max_abs.max(other.max_abs);
    }
    fn report(&self) -> serde_json::Value {
        let norm = (self.input_sq * self.output_sq).sqrt();
        serde_json::json!({
            "values":self.values,
            "raw_bytes":self.raw_bytes,
            "max_abs":self.max_abs,
            "rmse":(self.error_sq/self.values.max(1) as f64).sqrt(),
            "normalized_rmse":if self.input_sq>0.{(self.error_sq/self.input_sq).sqrt()}else{0.},
            "cosine":if norm>0.{((self.input_sq+self.output_sq-self.error_sq)/(2.*norm)).clamp(-1.,1.)}else{1.},
        })
    }
}

impl Image {
    fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensor(name)?;
        Ok(&self.data()[t.offset..t.offset + t.bytes])
    }

    fn audit_tensor(&self, name: &str, raw: &[u8], stats: &mut ErrorStats) -> Result<()> {
        if let Some(id) = name.strip_prefix(SHARD_PREFIX) {
            let i: usize = id
                .strip_suffix(".weight")
                .context("invalid ngram key")?
                .parse()?;
            let table = self.bytes(PLE_TABLE)?;
            ensure!(
                i < PLE_SPLIT_NGRAM_PARTS && table.len() / PLE_SPLIT_NGRAM_PARTS == raw.len(),
                "invalid ngram geometry"
            );
            ensure!(
                &table[i * raw.len()..(i + 1) * raw.len()] == raw,
                "ngram data mismatch"
            );
            stats.raw_bytes = raw.len();
            return Ok(());
        }
        let bytes = self.bytes(name)?;
        if !projection(name) {
            ensure!(bytes == raw, "unquantized tensor differs");
            stats.raw_bytes = raw.len();
            return Ok(());
        }
        let original: &[half::bf16] =
            bytemuck::try_cast_slice(raw).map_err(|_| anyhow!("invalid BF16 bytes"))?;
        let weights = bytes;
        let scales: &[f32] = bytemuck::cast_slice(self.bytes(&format!("{name}.scale"))?);
        ensure!(original.len() == weights.len(), "matrix length mismatch");
        let k = original.len() / scales.len();
        for (r, (row, packed)) in original
            .chunks_exact(k)
            .zip(weights.chunks_exact(k))
            .enumerate()
        {
            let peak = row.iter().map(|x| x.to_f32().abs()).fold(0.0, f32::max);
            let scale = self.format.scale(peak);
            ensure!(scales[r] == scale, "wrong scale at row {r}");
            for (c, (&source, &value)) in row.iter().zip(packed).enumerate() {
                let x = source.to_f32();
                ensure!(
                    x.is_finite() && self.format.encode(x / scale) == value,
                    "rounding mismatch at [{r},{c}]"
                );
                let x = x as f64;
                let y = f64::from(self.format.decode(value)) * f64::from(scale);
                let error = x - y;
                stats.input_sq += x * x;
                stats.output_sq += y * y;
                stats.error_sq += error * error;
                stats.max_abs = stats.max_abs.max(error.abs());
            }
        }
        stats.values = weights.len();
        Ok(())
    }

    pub fn audit(&self, model: &Path, dflash: &Path) -> Result<serde_json::Value> {
        let base = open_source(model)?;
        let draft = open_source(dflash)?;
        let mut jobs = Vec::new();
        for (prefix, index) in [("", &base), ("draft.", &draft)] {
            for key in index.tensor_names() {
                let meta = index.tensor_meta(key).context("missing metadata")?;
                if prefix.is_empty() && meta.category == TensorCategory::Mtp {
                    continue;
                }
                let name = format!("{prefix}{key}");
                if !name.starts_with(SHARD_PREFIX) {
                    ensure!(
                        self.tensor(&name)?.shape == meta.shape,
                        "shape mismatch for {name}"
                    );
                }
                jobs.push((name, index.tensor_bytes(key)?, ErrorStats::default()));
            }
        }
        parallel(&mut jobs, |_, (name, data, stats)| {
            self.audit_tensor(name, data, stats)
                .with_context(|| format!("auditing {name}"))
        })?;
        let mut total = ErrorStats::default();
        let mut layers = BTreeMap::<&str, ErrorStats>::new();
        for (name, _, stats) in &jobs {
            total.merge(stats);
            if stats.values > 0 {
                let key = name
                    .strip_prefix("model.language_model.layers.")
                    .and_then(|s| s.split_once('.'))
                    .map_or("lm_head", |(idx, _)| idx);
                layers.entry(key).or_default().merge(stats);
            }
        }
        ensure!(total.values > 0, "no quantized rows to audit");
        let layers: BTreeMap<_, _> = layers
            .into_iter()
            .map(|(key, stats)| (key, stats.report()))
            .collect();
        Ok(serde_json::json!({"layers":layers,"total":total.report()}))
    }
}

impl Format {
    pub fn run_packer(self, name: &str) -> Result<()> {
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        let start = Instant::now();
        match args.as_slice() {
            [flag, base, draft, path] if flag == "--audit" => {
                let report = self
                    .open(Path::new(path))?
                    .audit(Path::new(base), Path::new(draft))?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            [flag, path] if flag == "--verify" => self.open(Path::new(path))?.verify()?,
            [base, draft, out] => self.pack(Path::new(base), Path::new(draft), Path::new(out))?,
            _ => bail!(
                "usage: {name} <model-dir> <dflash-dir> <output> | --verify <image> | --audit <model-dir> <dflash-dir> <image>"
            ),
        }
        eprintln!("completed in {:.3}s", start.elapsed().as_secs_f64());
        Ok(())
    }
}
