use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use half::bf16;
use memmap2::Mmap;
use serde::Deserialize;

use crate::WeightsError;

#[derive(Debug, Clone, Deserialize)]
struct SafetensorsIndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
struct TensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct MappedShard {
    mmap: Mmap,
    data_start: usize,
    entries: HashMap<String, TensorHeaderEntry>,
}

#[derive(Debug, Clone)]
pub struct TensorSlice<'a> {
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

pub struct SafetensorsCheckpoint {
    dir: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, MappedShard>,
}

impl SafetensorsCheckpoint {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let dir = dir.as_ref().to_path_buf();
        let index_path = dir.join("consolidated.safetensors.index.json");
        let raw = std::fs::read_to_string(&index_path)?;
        let parsed: SafetensorsIndexJson = serde_json::from_str(&raw)?;

        let mut shard_names: Vec<String> = parsed.weight_map.values().cloned().collect();
        shard_names.sort();
        shard_names.dedup();

        let mut shards = HashMap::with_capacity(shard_names.len());
        for shard_file in shard_names {
            let path = dir.join(&shard_file);
            let file = File::open(&path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            if mmap.len() < 8 {
                return Err(WeightsError::CorruptImage(format!(
                    "shard {} too small",
                    path.display()
                )));
            }
            let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_start = 8 + hlen;
            if data_start > mmap.len() {
                return Err(WeightsError::CorruptImage(format!(
                    "shard {} header length {hlen} exceeds file size {}",
                    path.display(),
                    mmap.len()
                )));
            }
            let hdr_val: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])?;
            let obj = hdr_val.as_object().ok_or_else(|| {
                WeightsError::CorruptImage(format!("shard {} header not object", path.display()))
            })?;
            let mut entries = HashMap::with_capacity(obj.len());
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let entry: TensorHeaderEntry = serde_json::from_value(v.clone())?;
                entries.insert(k.clone(), entry);
            }
            shards.insert(
                shard_file,
                MappedShard {
                    mmap,
                    data_start,
                    entries,
                },
            );
        }

        Ok(Self {
            dir,
            weight_map: parsed.weight_map,
            shards,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Result<TensorSlice<'_>, WeightsError> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
        let shard = self
            .shards
            .get(shard_name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
        let entry = shard
            .entries
            .get(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
        let start = shard.data_start + entry.data_offsets[0];
        let end = shard.data_start + entry.data_offsets[1];
        if end > shard.mmap.len() || start > end {
            return Err(WeightsError::InvalidTensor {
                name: name.to_string(),
                reason: format!("offsets [{start}..{end}) out of bounds {}", shard.mmap.len()),
            });
        }
        Ok(TensorSlice {
            dtype: &entry.dtype,
            shape: &entry.shape,
            bytes: &shard.mmap[start..end],
        })
    }

    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), WeightsError> {
        let t = self.tensor(name)?;
        match t.dtype {
            "F32" => {
                let mut out = Vec::with_capacity(t.bytes.len() / 4);
                for &c in t.bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(c));
                }
                Ok((t.shape.to_vec(), out))
            }
            "BF16" => {
                let mut out = Vec::with_capacity(t.bytes.len() / 2);
                for &c in t.bytes.as_chunks::<2>().0 {
                    out.push(bf16::from_bits(u16::from_le_bytes(c)).to_f32());
                }
                Ok((t.shape.to_vec(), out))
            }
            other => Err(WeightsError::InvalidTensor {
                name: name.to_string(),
                reason: format!("expected BF16/F32, got {other}"),
            }),
        }
    }

    pub fn read_bf16_bytes(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>), WeightsError> {
        let t = self.tensor(name)?;
        match t.dtype {
            "BF16" => Ok((t.shape.to_vec(), t.bytes.to_vec())),
            "F32" => {
                let mut out = Vec::with_capacity(t.bytes.len() / 2);
                for &c in t.bytes.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(c);
                    out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
                Ok((t.shape.to_vec(), out))
            }
            other => Err(WeightsError::InvalidTensor {
                name: name.to_string(),
                reason: format!("expected BF16/F32, got {other}"),
            }),
        }
    }
}
