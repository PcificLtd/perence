use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use half::bf16;
use memmap2::Mmap;
use qwen4_core::DType;
use serde::Deserialize;
use tracing::info;

use crate::WeightsError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorCategory {
    Visual,
    Mtp,
    PleNgram,
    MoeExpert,
    Attention,
    Embedding,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadFilter {
    pub skip_visual: bool,
    pub skip_mtp: bool,
    pub skip_ple_table: bool,
}

impl Default for LoadFilter {
    fn default() -> Self {
        Self::text_only_dflash2()
    }
}

impl LoadFilter {
    pub fn text_only_dflash2() -> Self {
        Self {
            skip_visual: true,
            skip_mtp: true,
            skip_ple_table: false,
        }
    }

    pub fn all() -> Self {
        Self {
            skip_visual: false,
            skip_mtp: false,
            skip_ple_table: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub shard_index: usize,
    pub file_offset: usize,
    pub byte_len: usize,
    pub category: TensorCategory,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadReport {
    pub total_tensors_seen: usize,
    pub loaded_tensors: usize,
    pub loaded_bytes: u64,
    pub skipped_visual_tensors: usize,
    pub skipped_visual_bytes: u64,
    pub skipped_mtp_tensors: usize,
    pub skipped_mtp_bytes: u64,
    pub skipped_ple_tensors: usize,
    pub skipped_ple_bytes: u64,
}

impl LoadReport {
    pub fn total_skipped_bytes(&self) -> u64 {
        self.skipped_visual_bytes + self.skipped_mtp_bytes + self.skipped_ple_bytes
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawTensorHeader {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) data_offsets: [usize; 2],
}

#[derive(Deserialize)]
pub(crate) struct TensorText<'a>(#[serde(borrow)] std::borrow::Cow<'a, str>);

pub(crate) fn tensor_entries<'de, D, T, Skip>(
    deserializer: D,
    include: fn(&str) -> bool,
) -> Result<Vec<(String, T)>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
    Skip: Deserialize<'de>,
{
    struct Entries<T, Skip>(fn(&str) -> bool, std::marker::PhantomData<(T, Skip)>);

    impl<'de, T: Deserialize<'de>, Skip: Deserialize<'de>> serde::de::Visitor<'de> for Entries<T, Skip> {
        type Value = Vec<(String, T)>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a tensor map")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
            let mut selected = Vec::new();
            while let Some(TensorText(name)) = entries.next_key()? {
                if (self.0)(&name) {
                    selected.push((name.into_owned(), entries.next_value()?));
                } else {
                    entries.next_value::<Skip>()?;
                }
            }
            Ok(selected)
        }
    }

    deserializer.deserialize_map(Entries::<T, Skip>(include, std::marker::PhantomData))
}

#[derive(Debug)]
pub struct SafetensorsIndex {
    shard_paths: Vec<PathBuf>,
    shards: Vec<(Mmap, Option<File>)>,
    tensors: BTreeMap<String, TensorMeta>,
    report: LoadReport,
}

impl SafetensorsIndex {
    pub fn open_dir(dir: &Path, filter: LoadFilter) -> Result<Self, WeightsError> {
        Self::open_index(dir, filter, false)
    }

    pub fn open_for_packing(dir: &Path, filter: LoadFilter) -> Result<Self, WeightsError> {
        Self::open_index(dir, filter, true)
    }

    fn open_index(dir: &Path, filter: LoadFilter, keep_files: bool) -> Result<Self, WeightsError> {
        let mut shard_paths = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                shard_paths.push(path);
            }
        }
        shard_paths.sort();

        if shard_paths.is_empty() {
            return Err(WeightsError::InvalidSafetensorsHeader(format!(
                "no .safetensors shards found in {}",
                dir.display()
            )));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = BTreeMap::new();
        let mut report = LoadReport::default();

        for (shard_index, path) in shard_paths.iter().enumerate() {
            let file = File::open(path)?;
            let file_len = usize::try_from(file.metadata()?.len()).map_err(|_| {
                WeightsError::InvalidSafetensorsHeader("shard exceeds addressable size".to_string())
            })?;
            if file_len < 8 {
                return Err(WeightsError::InvalidSafetensorsHeader(format!(
                    "shard {} is smaller than 8-byte header prefix ({file_len} bytes)",
                    path.display()
                )));
            }

            let mmap = unsafe { Mmap::map(&file)? };

            let header_len_bytes: [u8; 8] = mmap[..8].try_into().map_err(|_| {
                WeightsError::InvalidSafetensorsHeader("failed to read 8-byte header len".into())
            })?;
            let header_len = usize::try_from(u64::from_le_bytes(header_len_bytes)).map_err(|_| {
                WeightsError::InvalidSafetensorsHeader("header length overflows usize".into())
            })?;
            let data_base = 8usize.checked_add(header_len).ok_or_else(|| {
                WeightsError::InvalidSafetensorsHeader("header length overflow".into())
            })?;
            if data_base > mmap.len() {
                return Err(WeightsError::InvalidSafetensorsHeader(format!(
                    "header end {data_base} exceeds file length {} in {}",
                    mmap.len(),
                    path.display()
                )));
            }

            let mut parser = serde_json::Deserializer::from_slice(&mmap[8..data_base]);
            let entries = tensor_entries::<_, RawTensorHeader, serde::de::IgnoredAny>(
                &mut parser, |name| name != "__metadata__",
            )?;
            parser.end()?;
            for (name, raw) in entries {
                let [rel_start, rel_end] = raw.data_offsets;
                if rel_start > rel_end {
                    return Err(WeightsError::InvalidSafetensorsHeader(format!(
                        "tensor `{name}` has inverted data_offsets [{rel_start}, {rel_end}]"
                    )));
                }
                let file_offset = data_base.checked_add(rel_start).ok_or_else(|| {
                    WeightsError::InvalidSafetensorsHeader(format!(
                        "tensor `{name}` start offset overflow"
                    ))
                })?;
                let file_end = data_base.checked_add(rel_end).ok_or_else(|| {
                    WeightsError::InvalidSafetensorsHeader(format!(
                        "tensor `{name}` end offset overflow"
                    ))
                })?;
                if file_end > mmap.len() {
                    return Err(WeightsError::TensorOutOfBounds {
                        name,
                        end: file_end,
                        file_len: mmap.len(),
                    });
                }

                let byte_len = rel_end - rel_start;
                let category = Self::classify_tensor(&name);
                report.total_tensors_seen += 1;

                match category {
                    TensorCategory::Visual if filter.skip_visual => {
                        report.skipped_visual_tensors += 1;
                        report.skipped_visual_bytes += byte_len as u64;
                        continue;
                    }
                    TensorCategory::Mtp if filter.skip_mtp => {
                        report.skipped_mtp_tensors += 1;
                        report.skipped_mtp_bytes += byte_len as u64;
                        continue;
                    }
                    TensorCategory::PleNgram if filter.skip_ple_table => {
                        report.skipped_ple_tensors += 1;
                        report.skipped_ple_bytes += byte_len as u64;
                        continue;
                    }
                    _ => {}
                }

                let dtype = parse_safetensors_dtype(&raw.dtype)?;
                let num_elements = checked_num_elements(&raw.shape)?;
                let expected_bytes = checked_fixed_dtype_bytes(dtype, num_elements)?;
                if expected_bytes != byte_len {
                    return Err(WeightsError::ShapeMismatch(format!(
                        "tensor `{name}` shape {:?} ({dtype:?}) requires {expected_bytes} bytes, got {byte_len}",
                        raw.shape
                    )));
                }

                let std::collections::btree_map::Entry::Vacant(slot) = tensors.entry(name.clone()) else {
                    return Err(WeightsError::InvalidSafetensorsHeader(format!(
                        "duplicate tensor `{name}` in checkpoint"
                    )));
                };
                report.loaded_tensors += 1;
                report.loaded_bytes += byte_len as u64;
                slot.insert(TensorMeta {
                    name,
                    dtype,
                    shape: raw.shape,
                    shard_index,
                    file_offset,
                    byte_len,
                    category,
                });
            }

            shards.push((mmap, keep_files.then_some(file)));
        }

        info!(
            shards = shard_paths.len(),
            loaded_tensors = report.loaded_tensors,
            loaded_bytes = report.loaded_bytes,
            skipped_visual_bytes = report.skipped_visual_bytes,
            skipped_mtp_bytes = report.skipped_mtp_bytes,
            skipped_ple_bytes = report.skipped_ple_bytes,
            "indexed safetensors checkpoint directory"
        );

        Ok(Self {
            shard_paths,
            shards,
            tensors,
            report,
        })
    }

    pub fn classify_tensor(name: &str) -> TensorCategory {
        if name.starts_with("model.visual.") || name.starts_with("visual.") {
            TensorCategory::Visual
        } else if name.starts_with("mtp.") || name.starts_with("model.mtp.") {
            TensorCategory::Mtp
        } else if name.contains(".ple.") || name.starts_with("ple.") || name.contains("ngram") {
            TensorCategory::PleNgram
        } else if name.contains(".mlp.experts.") || name.contains(".shared_expert") {
            TensorCategory::MoeExpert
        } else if name.contains(".self_attn.") || name.contains(".linear_attn.") {
            TensorCategory::Attention
        } else if name.contains("embed_tokens") || name.contains("lm_head") {
            TensorCategory::Embedding
        } else {
            TensorCategory::Other
        }
    }

    pub fn report(&self) -> &LoadReport {
        &self.report
    }

    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightsError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))?;
        let (mmap, _) = &self.shards[meta.shard_index];
        Ok(&mmap[meta.file_offset..meta.file_offset + meta.byte_len])
    }

    pub fn packing_bytes<'a>(
        &'a self,
        name: &str,
        scratch: &'a mut Vec<u8>,
        limit: usize,
    ) -> Result<&'a [u8], WeightsError> {
        let meta = self.tensor_meta(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_owned()))?;
        let len = meta.byte_len;
        if self.shards[meta.shard_index].1.is_none() || len > limit {
            return self.tensor_bytes(name);
        }
        if scratch.len() < len {
            if scratch.try_reserve_exact(len - scratch.len()).is_err() {
                return self.tensor_bytes(name);
            }
            scratch.resize(len, 0);
        }
        self.read_tensor_into(name, &mut scratch[..len])?;
        Ok(&scratch[..len])
    }

    pub fn read_tensor_into(&self, name: &str, output: &mut [u8]) -> Result<(), WeightsError> {
        let meta = self.tensor_meta(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_owned()))?;
        if output.len() != meta.byte_len {
            return Err(WeightsError::ShapeMismatch(format!(
                "tensor {name} has {} bytes, expected {}", meta.byte_len, output.len()
            )));
        }
        let (mmap, file) = &self.shards[meta.shard_index];
        if let Some(file) = file {
            if let Err(err) = file.read_exact_at(output, meta.file_offset as u64) {
                output.fill(0);
                return Err(err.into());
            }
        } else {
            output.copy_from_slice(&mmap[meta.file_offset..meta.file_offset + meta.byte_len]);
        }
        Ok(())
    }

    pub fn read_bf16(&self, name: &str) -> Result<Vec<bf16>, WeightsError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))?;
        if meta.dtype != DType::BF16 {
            return Err(WeightsError::UnsupportedDType(format!(
                "expected BF16 for `{name}`, found {:?}",
                meta.dtype
            )));
        }
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for &chunk in bytes.as_chunks::<2>().0 {
            out.push(bf16::from_le_bytes(chunk));
        }
        Ok(out)
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, WeightsError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))?;
        if meta.dtype != DType::F32 {
            return Err(WeightsError::UnsupportedDType(format!(
                "expected F32 for `{name}`, found {:?}",
                meta.dtype
            )));
        }
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for &chunk in bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }
}

pub fn write_safetensors_file(
    path: &Path,
    tensors: &[(&str, DType, &[usize], &[u8])],
) -> Result<(), WeightsError> {
    let mut header = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert("format".to_string(), serde_json::Value::String("pt".into()));
    header.insert(
        "__metadata__".to_string(),
        serde_json::Value::Object(metadata),
    );

    let mut offset = 0usize;
    for &(name, dtype, shape, bytes) in tensors {
        let num_elements = checked_num_elements(shape)?;
        let expected_bytes = checked_fixed_dtype_bytes(dtype, num_elements)?;
        if expected_bytes != bytes.len() {
            return Err(WeightsError::ShapeMismatch(format!(
                "tensor `{name}` shape {shape:?} ({dtype:?}) requires {expected_bytes} bytes, got {}",
                bytes.len()
            )));
        }
        let end = offset.checked_add(bytes.len()).ok_or_else(|| {
            WeightsError::InvalidSafetensorsHeader("tensor payload size overflow".into())
        })?;

        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_string(),
            serde_json::Value::String(dtype_to_safetensors_str(dtype)?.to_string()),
        );
        entry.insert(
            "shape".to_string(),
            serde_json::Value::Array(
                shape
                    .iter()
                    .map(|&d| serde_json::Value::Number((d as u64).into()))
                    .collect(),
            ),
        );
        entry.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![
                serde_json::Value::Number((offset as u64).into()),
                serde_json::Value::Number((end as u64).into()),
            ]),
        );
        header.insert(name.to_string(), serde_json::Value::Object(entry));
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let remainder = header_bytes.len() % 8;
    if remainder != 0 {
        header_bytes.resize(header_bytes.len() + (8 - remainder), b' ');
    }

    let mut file = File::create(path)?;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    for &(_, _, _, bytes) in tensors {
        file.write_all(bytes)?;
    }
    file.flush()?;
    Ok(())
}

fn parse_safetensors_dtype(tag: &str) -> Result<DType, WeightsError> {
    match tag {
        "F32" => Ok(DType::F32),
        "BF16" => Ok(DType::BF16),
        "F8_E4M3" => Ok(DType::FP8E4M3),
        "U8" => Ok(DType::U8),
        "I64" => Ok(DType::I64),
        other => Err(WeightsError::UnsupportedDType(other.to_string())),
    }
}

fn dtype_to_safetensors_str(dtype: DType) -> Result<&'static str, WeightsError> {
    match dtype {
        DType::F32 => Ok("F32"),
        DType::BF16 => Ok("BF16"),
        DType::FP8E4M3 => Ok("F8_E4M3"),
        DType::U8 => Ok("U8"),
        DType::I64 => Ok("I64"),
        DType::NVFP4 => Err(WeightsError::UnsupportedDType(
            "NVFP4 tensors are stored in safetensors as U8 packed weights + F8_E4M3 scales".into(),
        )),
    }
}

fn checked_num_elements(shape: &[usize]) -> Result<usize, WeightsError> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            WeightsError::ShapeMismatch(format!("shape {shape:?} overflows element count"))
        })
    })
}

fn checked_fixed_dtype_bytes(dtype: DType, num_elements: usize) -> Result<usize, WeightsError> {
    let elem_bytes = match dtype {
        DType::F32 => 4,
        DType::BF16 => 2,
        DType::FP8E4M3 | DType::U8 => 1,
        DType::I64 => 8,
        DType::NVFP4 => {
            return Err(WeightsError::UnsupportedDType(
                "NVFP4 is represented via separate U8 and F8_E4M3 tensors".into(),
            ));
        }
    };
    num_elements.checked_mul(elem_bytes).ok_or_else(|| {
        WeightsError::ShapeMismatch("tensor byte length overflow".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qwen4_st_unit_{tag}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rejects_truncated_header_and_skips_ple_when_requested() {
        let dir = unique_temp_dir("trunc");
        let bad = dir.join("broken.safetensors");
        fs::write(&bad, [1u8, 2, 3, 4]).unwrap();
        assert!(SafetensorsIndex::open_dir(&dir, LoadFilter::default()).is_err());
        let _ = fs::remove_dir_all(&dir);

        let dir2 = unique_temp_dir("skip_ple");
        let shard = dir2.join("model.safetensors");
        write_safetensors_file(
            &shard,
            &[
                ("model.layers.2.ple.table", DType::FP8E4M3, &[32], &[1u8; 32]),
                ("model.embed_tokens.weight", DType::F32, &[2], &[0u8; 8]),
            ],
        )
        .unwrap();

        let filter = LoadFilter {
            skip_visual: true,
            skip_mtp: true,
            skip_ple_table: true,
        };
        let idx = SafetensorsIndex::open_dir(&dir2, filter).unwrap();
        assert!(!idx.contains("model.layers.2.ple.table"));
        assert!(idx.contains("model.embed_tokens.weight"));
        assert_eq!(idx.report().skipped_ple_tensors, 1);
        assert_eq!(idx.report().skipped_ple_bytes, 32);
        let _ = fs::remove_dir_all(&dir2);
    }
}
