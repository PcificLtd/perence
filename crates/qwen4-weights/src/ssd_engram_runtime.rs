//! Live SSD-backed multi-shard PLE/Engram n-gram embedding runtime for `Qwen4-35B-A3B-NVFP4`.
//!
//! Keeps the full 20.48 GB FP8 E4M3 table (`128` shards x `[1_250_028, 128]`) mapped directly
//! from the checkpoint `.safetensors` files on NVMe SSD with zero RAM table copies, supports
//! `posix_fadvise(POSIX_FADV_WILLNEED)` asynchronous page prefetching before Layer 0, performs
//! live 16-head n-gram lookup + FP8 E4M3 dequantization, and bounds host `VmRSS` via 1 GiB sliced
//! `madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)` trimming.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use qwen4_core::DType;
use serde::Deserialize;

use crate::WeightsError;
use crate::engram::{DEFAULT_TRIM_SLICE_BYTES, OS_PAGE_SIZE};
use crate::nvfp4::fp8_e4m3_to_f32;
use crate::safetensors::write_safetensors_file;

/// Maximum n-gram order in `Qwen4-35B-A3B` PLE (`n = 2` bigram + `n = 3` trigram).
pub const PLE_NGRAM_SIZE: usize = 3;

/// Number of hash heads per n-gram order (`8` bigram + `8` trigram = `16` total).
pub const PLE_HEADS_PER_NGRAM: usize = 8;

/// Total PLE/Engram n-gram heads (`16`).
pub const PLE_NUM_HEADS: usize = 16;

/// Per-head FP8 E4M3 embedding width (`128` elements = `128` bytes).
pub const PLE_HEAD_DIM: usize = 128;

/// Concatenated 16-head PLE embedding width (`16 * 128 = 2048` floats / logical FP8 bytes).
pub const PLE_EMBED_DIM: usize = PLE_NUM_HEADS * PLE_HEAD_DIM;

/// Default number of sharded n-gram weight tensors in the real `Qwen4-35B-A3B-NVFP4` checkpoint.
pub const PLE_SPLIT_NGRAM_PARTS: usize = 128;

/// Default EOS token ID (`248_044`) used for Qwen4 PLE n-gram prefix and boundary padding.
pub const PLE_DEFAULT_EOS_TOKEN_ID: i32 = 248_044;

const PLE_WEIGHT_SCALE_TENSOR: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
const PLE_LAYER_MULTIPLIERS_TENSOR: &str =
    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers";
const PLE_HEADS_OFFSETS_TENSOR: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets";
const PLE_HEADS_VOCAB_SIZES_TENSOR: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes";
const PLE_SHARD_PREFIX: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
const PLE_SHARD_SUFFIX: &str = ".weight";

/// Descriptor for a single logical Engram shard inside a mapped `.safetensors` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramShardDesc {
    pub shard_idx: usize,
    pub shard_file_idx: usize,
    pub byte_offset: usize,
    pub rows: usize,
    pub dim: usize,
}

/// Telemetry returned by `SsdEngramRuntime::lookup_batch_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramBatchStats {
    pub tokens: usize,
    pub heads_looked_up: usize,
    pub logical_bytes_read: usize,
    pub elapsed_us: u64,
}

/// Parameters for generating a synthetic multi-shard safetensors Engram table in unit tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticEngramConfig {
    pub num_shards: usize,
    pub rows_per_shard: usize,
    pub weight_scale: f32,
    pub layer_multipliers: [i64; PLE_NGRAM_SIZE],
    pub ngram_heads_offsets: [i64; PLE_NUM_HEADS],
    pub ngram_heads_vocab_sizes: [i64; PLE_NUM_HEADS],
}

#[derive(Debug, Deserialize)]
struct SafetensorsWeightIndex {
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug)]
struct MappedShardFile {
    #[cfg(target_os = "linux")]
    file: File,
    mmap: Mmap,
}

/// Zero-copy SSD-backed runtime for the 128-shard FP8 E4M3 PLE/Engram table.
#[derive(Debug)]
pub struct SsdEngramRuntime {
    shard_files: Vec<MappedShardFile>,
    weight_scale: f32,
    layer_multipliers: [i64; PLE_NGRAM_SIZE],
    ngram_heads_offsets: [i64; PLE_NUM_HEADS],
    ngram_heads_vocab_sizes: [i64; PLE_NUM_HEADS],
    shards: Vec<EngramShardDesc>,
    rows_per_shard: usize,
    total_rows: usize,
}

impl SsdEngramRuntime {
    /// Opens ONLY the `.safetensors` files containing the `ple_embedding.*` metadata and
    /// `shard_{0..N-1}.weight` tensors, keeping the entire FP8 table mapped on SSD with zero RAM copies.
    ///
    /// When `model.safetensors.index.json` is present (standard HuggingFace checkpoint layout),
    /// unrelated shards (`model-00007..00011`) are never opened, and files holding only the 4 tiny
    /// metadata tensors (`model-00006`) are read via `File::read_exact` without creating an `mmap`.
    pub fn open_from_safetensors_dir(model_dir: &Path) -> Result<Self, WeightsError> {
        let candidate_paths = discover_ple_safetensors_files(model_dir)?;

        let mut shard_files: Vec<MappedShardFile> = Vec::new();
        let mut shards_by_idx: BTreeMap<usize, EngramShardDesc> = BTreeMap::new();
        let mut weight_scale: Option<f32> = None;
        let mut layer_multipliers: Option<[i64; PLE_NGRAM_SIZE]> = None;
        let mut ngram_heads_offsets: Option<[i64; PLE_NUM_HEADS]> = None;
        let mut ngram_heads_vocab_sizes: Option<[i64; PLE_NUM_HEADS]> = None;

        for path in candidate_paths {
            let mut file = File::open(&path)?;
            let file_len = usize::try_from(file.metadata()?.len()).map_err(|_| {
                WeightsError::InvalidSafetensorsHeader(format!(
                    "shard {} exceeds addressable size",
                    path.display()
                ))
            })?;
            let (data_base, raw_map) = read_safetensors_header(&mut file, file_len, &path)?;

            if let Some(val) = raw_map.get(PLE_WEIGHT_SCALE_TENSOR) {
                let raw: RawTensorEntry = serde_json::from_value(val.clone())?;
                let bytes = read_tensor_payload(
                    &mut file,
                    data_base,
                    file_len,
                    PLE_WEIGHT_SCALE_TENSOR,
                    &raw,
                    "F32",
                    4,
                )?;
                let scale = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                weight_scale = Some(scale);
            }

            if let Some(val) = raw_map.get(PLE_LAYER_MULTIPLIERS_TENSOR) {
                let raw: RawTensorEntry = serde_json::from_value(val.clone())?;
                let bytes = read_tensor_payload(
                    &mut file,
                    data_base,
                    file_len,
                    PLE_LAYER_MULTIPLIERS_TENSOR,
                    &raw,
                    "I64",
                    PLE_NGRAM_SIZE * 8,
                )?;
                layer_multipliers = Some(parse_i64_array::<PLE_NGRAM_SIZE>(&bytes));
            }

            if let Some(val) = raw_map.get(PLE_HEADS_OFFSETS_TENSOR) {
                let raw: RawTensorEntry = serde_json::from_value(val.clone())?;
                let bytes = read_tensor_payload(
                    &mut file,
                    data_base,
                    file_len,
                    PLE_HEADS_OFFSETS_TENSOR,
                    &raw,
                    "I64",
                    PLE_NUM_HEADS * 8,
                )?;
                ngram_heads_offsets = Some(parse_i64_array::<PLE_NUM_HEADS>(&bytes));
            }

            if let Some(val) = raw_map.get(PLE_HEADS_VOCAB_SIZES_TENSOR) {
                let raw: RawTensorEntry = serde_json::from_value(val.clone())?;
                let bytes = read_tensor_payload(
                    &mut file,
                    data_base,
                    file_len,
                    PLE_HEADS_VOCAB_SIZES_TENSOR,
                    &raw,
                    "I64",
                    PLE_NUM_HEADS * 8,
                )?;
                ngram_heads_vocab_sizes = Some(parse_i64_array::<PLE_NUM_HEADS>(&bytes));
            }

            let mut file_shards: Vec<(usize, usize, usize, usize)> = Vec::new();
            for (name, val) in &raw_map {
                let Some(shard_idx) = parse_shard_index(name) else {
                    continue;
                };
                let raw: RawTensorEntry = serde_json::from_value(val.clone())?;
                if raw.dtype != "F8_E4M3" {
                    return Err(WeightsError::UnsupportedDType(format!(
                        "expected F8_E4M3 for `{name}`, found {}",
                        raw.dtype
                    )));
                }
                if raw.shape.len() != 2 || raw.shape[0] == 0 || raw.shape[1] != PLE_HEAD_DIM {
                    return Err(WeightsError::ShapeMismatch(format!(
                        "expected [rows > 0, {PLE_HEAD_DIM}] for `{name}`, found {:?}",
                        raw.shape
                    )));
                }
                let rows = raw.shape[0];
                let dim = raw.shape[1];
                let expected_bytes = rows.checked_mul(dim).ok_or_else(|| {
                    WeightsError::ShapeMismatch(format!("shard `{name}` byte size overflow"))
                })?;
                let (file_offset, byte_len) =
                    checked_tensor_range(data_base, file_len, name, raw.data_offsets)?;
                if byte_len != expected_bytes {
                    return Err(WeightsError::ShapeMismatch(format!(
                        "shard `{name}` shape [{rows}, {dim}] requires {expected_bytes} bytes, got {byte_len}"
                    )));
                }
                file_shards.push((shard_idx, file_offset, rows, dim));
            }

            if !file_shards.is_empty() {
                let shard_file_idx = shard_files.len();
                // SAFETY: Safetensors checkpoint files are immutable read-only weight files.
                let mmap = unsafe { Mmap::map(&file)? };
                shard_files.push(MappedShardFile {
                    #[cfg(target_os = "linux")]
                    file,
                    mmap,
                });

                for (shard_idx, byte_offset, rows, dim) in file_shards {
                    let desc = EngramShardDesc {
                        shard_idx,
                        shard_file_idx,
                        byte_offset,
                        rows,
                        dim,
                    };
                    if shards_by_idx.insert(shard_idx, desc).is_some() {
                        return Err(WeightsError::InvalidEngramTable(format!(
                            "duplicate Engram shard index {shard_idx}"
                        )));
                    }
                }
            }
        }

        let weight_scale = weight_scale
            .ok_or_else(|| WeightsError::TensorNotFound(PLE_WEIGHT_SCALE_TENSOR.to_string()))?;
        if !weight_scale.is_finite() {
            return Err(WeightsError::InvalidEngramTable(format!(
                "Engram weight_scale must be finite, got {weight_scale}"
            )));
        }

        let layer_multipliers = layer_multipliers
            .ok_or_else(|| WeightsError::TensorNotFound(PLE_LAYER_MULTIPLIERS_TENSOR.to_string()))?;
        let ngram_heads_offsets = ngram_heads_offsets
            .ok_or_else(|| WeightsError::TensorNotFound(PLE_HEADS_OFFSETS_TENSOR.to_string()))?;
        let ngram_heads_vocab_sizes = ngram_heads_vocab_sizes.ok_or_else(|| {
            WeightsError::TensorNotFound(PLE_HEADS_VOCAB_SIZES_TENSOR.to_string())
        })?;

        for h in 0..PLE_NUM_HEADS {
            if ngram_heads_offsets[h] < 0 {
                return Err(WeightsError::InvalidEngramTable(format!(
                    "head {h} offset must be >= 0, got {}",
                    ngram_heads_offsets[h]
                )));
            }
            if ngram_heads_vocab_sizes[h] <= 0 {
                return Err(WeightsError::InvalidEngramTable(format!(
                    "head {h} vocab size must be > 0, got {}",
                    ngram_heads_vocab_sizes[h]
                )));
            }
        }

        if shards_by_idx.is_empty() {
            return Err(WeightsError::InvalidEngramTable(
                "no Engram shard_*.weight tensors found in checkpoint directory".to_string(),
            ));
        }

        let num_shards = shards_by_idx.len();
        let mut shards = Vec::with_capacity(num_shards);
        let mut rows_per_shard = 0usize;
        for expected_idx in 0..num_shards {
            let Some(&desc) = shards_by_idx.get(&expected_idx) else {
                return Err(WeightsError::InvalidEngramTable(format!(
                    "missing Engram shard index {expected_idx} (expected contiguous 0..{num_shards})"
                )));
            };
            if expected_idx == 0 {
                rows_per_shard = desc.rows;
            } else if desc.rows != rows_per_shard {
                return Err(WeightsError::InvalidEngramTable(format!(
                    "shard {expected_idx} has {} rows, expected uniform {rows_per_shard}",
                    desc.rows
                )));
            }
            shards.push(desc);
        }

        let total_rows = num_shards.checked_mul(rows_per_shard).ok_or_else(|| {
            WeightsError::InvalidEngramTable("total Engram rows overflow usize".to_string())
        })?;

        Ok(Self {
            shard_files,
            weight_scale,
            layer_multipliers,
            ngram_heads_offsets,
            ngram_heads_vocab_sizes,
            shards,
            rows_per_shard,
            total_rows,
        })
    }

    /// Creates a small synthetic multi-file `.safetensors` Engram checkpoint in `dir` and opens it
    /// through the real `open_from_safetensors_dir` mmap path for fast cross-platform unit testing.
    pub fn from_synthetic_for_tests(
        dir: &Path,
        config: &SyntheticEngramConfig,
        row_fill: impl Fn(usize) -> [u8; PLE_HEAD_DIM],
    ) -> Result<Self, WeightsError> {
        if config.num_shards == 0 || config.rows_per_shard == 0 {
            return Err(WeightsError::InvalidEngramTable(
                "synthetic num_shards and rows_per_shard must be > 0".to_string(),
            ));
        }
        fs::create_dir_all(dir)?;

        let mut shard_names = Vec::with_capacity(config.num_shards);
        let mut shard_buffers = Vec::with_capacity(config.num_shards);
        for shard_idx in 0..config.num_shards {
            shard_names.push(format!("{PLE_SHARD_PREFIX}{shard_idx}{PLE_SHARD_SUFFIX}"));
            let mut buf = Vec::with_capacity(config.rows_per_shard * PLE_HEAD_DIM);
            let base_row = shard_idx * config.rows_per_shard;
            for local_row in 0..config.rows_per_shard {
                buf.extend_from_slice(&row_fill(base_row + local_row));
            }
            shard_buffers.push(buf);
        }

        // Split shards across up to 2 shard files and write metadata into a separate file so
        // synthetic tests exercise multi-file shard mapping + metadata-only file reading.
        let shard_shape = [config.rows_per_shard, PLE_HEAD_DIM];
        let split_at = config.num_shards.div_ceil(2);
        let mut weight_map = BTreeMap::new();

        let file1_name = "model-00001-of-00003.safetensors";
        let mut file1_tensors: Vec<(&str, DType, &[usize], &[u8])> = Vec::new();
        for idx in 0..split_at {
            weight_map.insert(shard_names[idx].clone(), file1_name.to_string());
            file1_tensors.push((
                shard_names[idx].as_str(),
                DType::FP8E4M3,
                &shard_shape,
                shard_buffers[idx].as_slice(),
            ));
        }
        write_safetensors_file(&dir.join(file1_name), &file1_tensors)?;

        if split_at < config.num_shards {
            let file2_name = "model-00002-of-00003.safetensors";
            let mut file2_tensors: Vec<(&str, DType, &[usize], &[u8])> = Vec::new();
            for idx in split_at..config.num_shards {
                weight_map.insert(shard_names[idx].clone(), file2_name.to_string());
                file2_tensors.push((
                    shard_names[idx].as_str(),
                    DType::FP8E4M3,
                    &shard_shape,
                    shard_buffers[idx].as_slice(),
                ));
            }
            write_safetensors_file(&dir.join(file2_name), &file2_tensors)?;
        }

        let scale_bytes = config.weight_scale.to_le_bytes();
        let mult_bytes = encode_i64_slice(&config.layer_multipliers);
        let off_bytes = encode_i64_slice(&config.ngram_heads_offsets);
        let vocab_bytes = encode_i64_slice(&config.ngram_heads_vocab_sizes);

        let meta_file_name = "model-00003-of-00003.safetensors";
        weight_map.insert(
            PLE_WEIGHT_SCALE_TENSOR.to_string(),
            meta_file_name.to_string(),
        );
        weight_map.insert(
            PLE_LAYER_MULTIPLIERS_TENSOR.to_string(),
            meta_file_name.to_string(),
        );
        weight_map.insert(
            PLE_HEADS_OFFSETS_TENSOR.to_string(),
            meta_file_name.to_string(),
        );
        weight_map.insert(
            PLE_HEADS_VOCAB_SIZES_TENSOR.to_string(),
            meta_file_name.to_string(),
        );
        write_safetensors_file(
            &dir.join(meta_file_name),
            &[
                (PLE_WEIGHT_SCALE_TENSOR, DType::F32, &[1], &scale_bytes),
                (
                    PLE_LAYER_MULTIPLIERS_TENSOR,
                    DType::I64,
                    &[PLE_NGRAM_SIZE],
                    &mult_bytes,
                ),
                (
                    PLE_HEADS_OFFSETS_TENSOR,
                    DType::I64,
                    &[PLE_NUM_HEADS],
                    &off_bytes,
                ),
                (
                    PLE_HEADS_VOCAB_SIZES_TENSOR,
                    DType::I64,
                    &[PLE_NUM_HEADS],
                    &vocab_bytes,
                ),
            ],
        )?;

        let index_json = serde_json::json!({ "weight_map": weight_map });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index_json)?,
        )?;

        Self::open_from_safetensors_dir(dir)
    }

    /// Computes the 16 global n-gram table row indices for a token history `[..., tok_{t-2}, tok_{t-1}, tok_t]`
    /// using the default Qwen4 `eos_token_id = 248_044` for missing prefix tokens and EOS boundaries.
    pub fn compute_head_rows(&self, history: &[i32]) -> [usize; PLE_NUM_HEADS] {
        self.compute_head_rows_with_eos(history, PLE_DEFAULT_EOS_TOKEN_ID)
    }

    /// Computes the 16 global n-gram table row indices for a token history `[..., tok_{t-2}, tok_{t-1}, tok_t]`
    /// matching SGLang `Qwen4ExpNGramEmbedding._shift_right_ignore_eos` + `_hash_contexts` verbatim:
    /// - Missing prefix history tokens (`len < 2` or `len < 3`) and tokens across an `eos_token_id`
    ///   boundary are replaced by `eos_token_id` (if `tok_{t-1} == eos_token_id`, both `prev1` and
    ///   `prev2` become `eos_token_id`; if `tok_{t-2} == eos_token_id`, `prev2` becomes `eos_token_id`).
    /// - Heads `0..8` (bigram `n = 2`): `mix = (tok_t * m0) ^ (prev1 * m1)`.
    /// - Heads `8..16` (trigram `n = 3`): `mix = (tok_t * m0) ^ (prev1 * m1) ^ (prev2 * m2)`.
    /// - Positive Euclidean modulo (`rem_euclid`, matching `torch.remainder`) maps `mix` into each
    ///   head's distinct prime `ngram_heads_vocab_sizes[h]`, shifted by `ngram_heads_offsets[h]`.
    pub fn compute_head_rows_with_eos(
        &self,
        history: &[i32],
        eos_token_id: i32,
    ) -> [usize; PLE_NUM_HEADS] {
        let eos = i64::from(eos_token_id);
        let len = history.len();
        let tok_t = if len >= 1 {
            i64::from(history[len - 1])
        } else {
            eos
        };
        let raw_prev1 = if len >= 2 {
            i64::from(history[len - 2])
        } else {
            eos
        };
        let raw_prev2 = if len >= 3 {
            i64::from(history[len - 3])
        } else {
            eos
        };

        let prev1 = if raw_prev1 == eos { eos } else { raw_prev1 };
        let prev2 = if raw_prev1 == eos || raw_prev2 == eos {
            eos
        } else {
            raw_prev2
        };

        let bigram_mix = tok_t
            .wrapping_mul(self.layer_multipliers[0])
            ^ prev1.wrapping_mul(self.layer_multipliers[1]);
        let trigram_mix = bigram_mix ^ prev2.wrapping_mul(self.layer_multipliers[2]);

        let mut rows = [0usize; PLE_NUM_HEADS];
        let max_row = self.total_rows - 1;

        for (h, row_out) in rows.iter_mut().enumerate() {
            let mix = if h < PLE_HEADS_PER_NGRAM {
                bigram_mix
            } else {
                trigram_mix
            };
            let local_row = mix.rem_euclid(self.ngram_heads_vocab_sizes[h]) as usize;
            let global_row = (self.ngram_heads_offsets[h] as usize)
                .saturating_add(local_row)
                .min(max_row);
            *row_out = global_row;
        }

        rows
    }

    /// Resolves a global row index into `(shard_file_idx, file_byte_offset)`.
    #[inline]
    fn locate_row(&self, global_row: usize) -> (usize, usize) {
        let shard_idx = global_row / self.rows_per_shard;
        let row_in_shard = global_row % self.rows_per_shard;
        let desc = self.shards[shard_idx];
        (desc.shard_file_idx, desc.byte_offset + row_in_shard * PLE_HEAD_DIM)
    }

    /// Computes coalesced `(shard_file_idx, page_byte_offset, byte_len)` prefetch runs and total
    /// unique 4 KiB pages for a batch of token histories.
    pub fn plan_prefetch_runs(
        &self,
        token_histories: &[&[i32]],
    ) -> (usize, Vec<(usize, usize, usize)>) {
        if token_histories.is_empty() {
            return (0, Vec::new());
        }

        let mut pages = Vec::with_capacity(token_histories.len() * PLE_NUM_HEADS);
        for history in token_histories {
            let rows = self.compute_head_rows(history);
            for global_row in rows {
                let (shard_file_idx, byte_off) = self.locate_row(global_row);
                let first_page = byte_off / OS_PAGE_SIZE;
                let last_page = (byte_off + PLE_HEAD_DIM - 1) / OS_PAGE_SIZE;
                for page in first_page..=last_page {
                    pages.push((shard_file_idx, page));
                }
            }
        }

        pages.sort_unstable();
        pages.dedup();
        let unique_pages = pages.len();

        let mut runs = Vec::new();
        let mut iter = pages.into_iter();
        let Some((mut cur_file, mut run_start_page)) = iter.next() else {
            return (0, runs);
        };
        let mut run_len_pages = 1usize;

        for (file_idx, page) in iter {
            if file_idx == cur_file && page == run_start_page + run_len_pages {
                run_len_pages += 1;
            } else {
                runs.push(self.page_run_to_bytes(cur_file, run_start_page, run_len_pages));
                cur_file = file_idx;
                run_start_page = page;
                run_len_pages = 1;
            }
        }
        runs.push(self.page_run_to_bytes(cur_file, run_start_page, run_len_pages));

        (unique_pages, runs)
    }

    #[inline]
    fn page_run_to_bytes(
        &self,
        shard_file_idx: usize,
        start_page: usize,
        page_count: usize,
    ) -> (usize, usize, usize) {
        let file_len = self.shard_files[shard_file_idx].mmap.len();
        let page_off = start_page * OS_PAGE_SIZE;
        let page_len = (page_count * OS_PAGE_SIZE).min(file_len.saturating_sub(page_off));
        (shard_file_idx, page_off, page_len)
    }

    /// Issues `posix_fadvise(POSIX_FADV_WILLNEED)` on Linux (clean no-op on macOS) for all
    /// coalesced 4 KiB pages needed by `token_histories`, returning the number of unique 4 KiB
    /// pages prefetched.
    ///
    /// Designed to be called right before Layer 0 launches on GPU so the NVMe SSD fetches the
    /// ~16-64 KiB of n-gram rows asynchronously while Layer 0 runs (~0.4 ms).
    pub fn prefetch_for_tokens(&self, token_histories: &[&[i32]]) -> usize {
        let (unique_pages, runs) = self.plan_prefetch_runs(token_histories);

        #[cfg(target_os = "linux")]
        {
            for (shard_file_idx, page_off, page_len) in runs {
                if page_len == 0 {
                    continue;
                }
                let fd = self.shard_files[shard_file_idx].file.as_raw_fd();
                // SAFETY: `fd` is a valid open read-only file descriptor kept alive by `self`.
                let _ = unsafe {
                    libc::posix_fadvise(
                        fd,
                        page_off as libc::off_t,
                        page_len as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    )
                };
            }
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = runs;
        }

        unique_pages
    }

    /// Performs live 16-head SSD lookup + FP8 E4M3 dequantization directly from the mapped shards
    /// into `out_f32` (`[B, 2048]`, where `B = token_histories.len()`).
    pub fn lookup_batch_f32(
        &self,
        token_histories: &[&[i32]],
        out_f32: &mut [f32],
    ) -> EngramBatchStats {
        let tokens = token_histories.len();
        let required_len = tokens * PLE_EMBED_DIM;
        assert!(
            out_f32.len() >= required_len,
            "out_f32 length {} is smaller than required {} ({tokens} tokens * {PLE_EMBED_DIM})",
            out_f32.len(),
            required_len
        );

        let t0 = Instant::now();
        let scale = self.weight_scale;

        for (b, history) in token_histories.iter().enumerate() {
            let rows = self.compute_head_rows(history);
            let token_out_base = b * PLE_EMBED_DIM;
            for (h, global_row) in rows.into_iter().enumerate() {
                let (shard_file_idx, file_byte_offset) = self.locate_row(global_row);
                let src = &self.shard_files[shard_file_idx].mmap
                    [file_byte_offset..file_byte_offset + PLE_HEAD_DIM];
                let dst_start = token_out_base + h * PLE_HEAD_DIM;
                let dst = &mut out_f32[dst_start..dst_start + PLE_HEAD_DIM];
                for (d, &raw_fp8) in dst.iter_mut().zip(src.iter()) {
                    *d = fp8_e4m3_to_f32(raw_fp8) * scale;
                }
            }
        }

        let elapsed_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        EngramBatchStats {
            tokens,
            heads_looked_up: tokens * PLE_NUM_HEADS,
            logical_bytes_read: required_len,
            elapsed_us,
        }
    }

    /// Advises the kernel to drop mapped pages in 1 GiB slices (`madvise(MADV_DONTNEED)` across
    /// every shard `mmap`, plus `posix_fadvise(POSIX_FADV_DONTNEED)` on the shard FDs on Linux) so
    /// host `VmRSS` remains bounded (`< 50 MiB`) even after thousands of SSD lookups.
    pub fn trim_page_cache(&self) -> Result<usize, WeightsError> {
        let os_page = host_os_page_size();
        let effective_slice = DEFAULT_TRIM_SLICE_BYTES
            .max(os_page)
            .div_ceil(os_page)
            .saturating_mul(os_page);

        let mut total_bytes_trimmed = 0usize;

        for mapped in &self.shard_files {
            let map_len = mapped.mmap.len();
            let mut offset = 0usize;
            while offset < map_len {
                let chunk_len = (map_len - offset).min(effective_slice);

                #[cfg(unix)]
                {
                    // SAFETY: `offset` is a multiple of `os_page`, `mmap.as_ptr()` is page-aligned,
                    // and `offset + chunk_len <= map_len`.
                    let ptr = unsafe { mapped.mmap.as_ptr().add(offset) } as *mut libc::c_void;
                    let rc = unsafe { libc::madvise(ptr, chunk_len, libc::MADV_DONTNEED) };
                    if rc != 0 {
                        let errno = std::io::Error::last_os_error()
                            .raw_os_error()
                            .unwrap_or(rc);
                        return Err(WeightsError::SyscallFailed {
                            op: "madvise(MADV_DONTNEED)",
                            errno,
                        });
                    }
                }

                #[cfg(target_os = "linux")]
                {
                    // SAFETY: `mapped.file` is a valid open read-only FD covering `map_len` bytes.
                    let rc = unsafe {
                        libc::posix_fadvise(
                            mapped.file.as_raw_fd(),
                            offset as libc::off_t,
                            chunk_len as libc::off_t,
                            libc::POSIX_FADV_DONTNEED,
                        )
                    };
                    if rc != 0 {
                        return Err(WeightsError::SyscallFailed {
                            op: "posix_fadvise(POSIX_FADV_DONTNEED)",
                            errno: rc,
                        });
                    }
                }

                offset += chunk_len;
                total_bytes_trimmed += chunk_len;
            }
        }

        Ok(total_bytes_trimmed)
    }

    pub fn weight_scale(&self) -> f32 {
        self.weight_scale
    }

    pub fn layer_multipliers(&self) -> [i64; PLE_NGRAM_SIZE] {
        self.layer_multipliers
    }

    pub fn ngram_heads_offsets(&self) -> [i64; PLE_NUM_HEADS] {
        self.ngram_heads_offsets
    }

    pub fn ngram_heads_vocab_sizes(&self) -> [i64; PLE_NUM_HEADS] {
        self.ngram_heads_vocab_sizes
    }

    pub fn shards(&self) -> &[EngramShardDesc] {
        &self.shards
    }

    pub fn num_shard_files(&self) -> usize {
        self.shard_files.len()
    }

    pub fn rows_per_shard(&self) -> usize {
        self.rows_per_shard
    }

    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    pub fn total_table_bytes(&self) -> usize {
        self.total_rows.saturating_mul(PLE_HEAD_DIM)
    }

    pub fn mapped_file_bytes(&self) -> usize {
        self.shard_files.iter().map(|f| f.mmap.len()).sum()
    }
}

fn discover_ple_safetensors_files(model_dir: &Path) -> Result<Vec<PathBuf>, WeightsError> {
    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let index_bytes = fs::read(&index_path)?;
        let index: SafetensorsWeightIndex = serde_json::from_slice(&index_bytes)?;

        let mut needed_files = BTreeSet::new();
        for required in [
            PLE_WEIGHT_SCALE_TENSOR,
            PLE_LAYER_MULTIPLIERS_TENSOR,
            PLE_HEADS_OFFSETS_TENSOR,
            PLE_HEADS_VOCAB_SIZES_TENSOR,
        ] {
            let filename = index
                .weight_map
                .get(required)
                .ok_or_else(|| WeightsError::TensorNotFound(required.to_string()))?;
            needed_files.insert(filename.clone());
        }

        for (name, filename) in &index.weight_map {
            if parse_shard_index(name).is_some() {
                needed_files.insert(filename.clone());
            }
        }

        return Ok(needed_files
            .into_iter()
            .map(|name| model_dir.join(name))
            .collect());
    }

    let mut paths = Vec::new();
    for entry in fs::read_dir(model_dir)? {
        let path = entry?.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(WeightsError::InvalidSafetensorsHeader(format!(
            "no .safetensors shards found in {}",
            model_dir.display()
        )));
    }
    Ok(paths)
}

fn read_safetensors_header(
    file: &mut File,
    file_len: usize,
    path: &Path,
) -> Result<(usize, serde_json::Map<String, serde_json::Value>), WeightsError> {
    if file_len < 8 {
        return Err(WeightsError::InvalidSafetensorsHeader(format!(
            "shard {} is smaller than 8-byte header prefix ({file_len} bytes)",
            path.display()
        )));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes)?;
    let header_len = usize::try_from(u64::from_le_bytes(header_len_bytes)).map_err(|_| {
        WeightsError::InvalidSafetensorsHeader("header length overflows usize".into())
    })?;
    let data_base = 8usize.checked_add(header_len).ok_or_else(|| {
        WeightsError::InvalidSafetensorsHeader("header length overflow".into())
    })?;
    if data_base > file_len {
        return Err(WeightsError::InvalidSafetensorsHeader(format!(
            "header end {data_base} exceeds file length {file_len} in {}",
            path.display()
        )));
    }

    let mut header_buf = vec![0u8; header_len];
    file.read_exact(&mut header_buf)?;
    let raw_map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header_buf)?;
    Ok((data_base, raw_map))
}

fn checked_tensor_range(
    data_base: usize,
    file_len: usize,
    name: &str,
    data_offsets: [usize; 2],
) -> Result<(usize, usize), WeightsError> {
    let [rel_start, rel_end] = data_offsets;
    if rel_start > rel_end {
        return Err(WeightsError::InvalidSafetensorsHeader(format!(
            "tensor `{name}` has inverted data_offsets [{rel_start}, {rel_end}]"
        )));
    }
    let file_offset = data_base.checked_add(rel_start).ok_or_else(|| {
        WeightsError::InvalidSafetensorsHeader(format!("tensor `{name}` start offset overflow"))
    })?;
    let file_end = data_base.checked_add(rel_end).ok_or_else(|| {
        WeightsError::InvalidSafetensorsHeader(format!("tensor `{name}` end offset overflow"))
    })?;
    if file_end > file_len {
        return Err(WeightsError::TensorOutOfBounds {
            name: name.to_string(),
            end: file_end,
            file_len,
        });
    }
    Ok((file_offset, rel_end - rel_start))
}

fn read_tensor_payload(
    file: &mut File,
    data_base: usize,
    file_len: usize,
    name: &str,
    raw: &RawTensorEntry,
    expected_dtype: &str,
    expected_bytes: usize,
) -> Result<Vec<u8>, WeightsError> {
    if raw.dtype != expected_dtype {
        return Err(WeightsError::UnsupportedDType(format!(
            "expected {expected_dtype} for `{name}`, found {}",
            raw.dtype
        )));
    }
    let (file_offset, byte_len) =
        checked_tensor_range(data_base, file_len, name, raw.data_offsets)?;
    if byte_len != expected_bytes {
        return Err(WeightsError::ShapeMismatch(format!(
            "tensor `{name}` requires {expected_bytes} bytes, got {byte_len}"
        )));
    }
    file.seek(SeekFrom::Start(file_offset as u64))?;
    let mut buf = vec![0u8; byte_len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn parse_i64_array<const N: usize>(bytes: &[u8]) -> [i64; N] {
    let mut out = [0i64; N];
    for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *dst = i64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }
    out
}

fn encode_i64_slice(values: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn parse_shard_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix(PLE_SHARD_PREFIX)?;
    let num_str = rest.strip_suffix(PLE_SHARD_SUFFIX)?;
    num_str.parse::<usize>().ok()
}

fn host_os_page_size() -> usize {
    #[cfg(unix)]
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no memory safety preconditions.
        let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sz > 0 {
            return sz as usize;
        }
    }
    OS_PAGE_SIZE
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::nvfp4::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};

    use super::*;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qwen4_ssd_engram_{tag}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_synthetic_runtime(
        tag: &str,
        num_shards: usize,
        rows_per_shard: usize,
    ) -> (PathBuf, SsdEngramRuntime) {
        let dir = unique_temp_dir(tag);
        let total_rows = num_shards * rows_per_shard;
        let per_head_vocab = (total_rows / PLE_NUM_HEADS) as i64;
        assert!(per_head_vocab > 0);
        let mut offsets = [0i64; PLE_NUM_HEADS];
        let vocab_sizes = [per_head_vocab; PLE_NUM_HEADS];
        for (h, off) in offsets.iter_mut().enumerate() {
            *off = (h as i64) * per_head_vocab;
        }
        let cfg = SyntheticEngramConfig {
            num_shards,
            rows_per_shard,
            weight_scale: 0.25_f32,
            layer_multipliers: [
                23_703_573_157_769_i64,
                20_109_073_645_365_i64,
                8_052_911_324_071_i64,
            ],
            ngram_heads_offsets: offsets,
            ngram_heads_vocab_sizes: vocab_sizes,
        };
        let rt = SsdEngramRuntime::from_synthetic_for_tests(&dir, &cfg, |global_row| {
            let mut row = [0u8; PLE_HEAD_DIM];
            for (lane, slot) in row.iter_mut().enumerate() {
                let val = (((global_row * 7 + lane) % 15) as f32) - 7.0;
                *slot = f32_to_fp8_e4m3(val);
            }
            row
        })
        .unwrap();
        (dir, rt)
    }

    #[test]
    fn exact_16_head_lookup_dequant_and_missing_history_clamping() {
        let (dir, rt) = make_synthetic_runtime("exact_lookup", 4, 64);

        let h0: &[i32] = &[];
        let h1: &[i32] = &[42];
        let h2: &[i32] = &[17, 42];
        let h3: &[i32] = &[999, 17, 42];

        // Bigram heads (0..8) depend ONLY on last 2 tokens -> h2 and h3 must match on heads 0..8.
        let r2 = rt.compute_head_rows(h2);
        let r3 = rt.compute_head_rows(h3);
        assert_eq!(&r2[..PLE_HEADS_PER_NGRAM], &r3[..PLE_HEADS_PER_NGRAM]);
        // Trigram heads (8..16) include tok_{t-2}=999 vs 0 -> at least one trigram head must differ.
        assert_ne!(&r2[PLE_HEADS_PER_NGRAM..], &r3[PLE_HEADS_PER_NGRAM..]);

        // Missing history tokens pad cleanly with PLE_DEFAULT_EOS_TOKEN_ID (248_044).
        let eos = PLE_DEFAULT_EOS_TOKEN_ID;
        assert_eq!(rt.compute_head_rows(h0), rt.compute_head_rows(&[eos, eos, eos]));
        assert_eq!(rt.compute_head_rows(h1), rt.compute_head_rows(&[eos, eos, 42]));
        assert_eq!(rt.compute_head_rows(h2), rt.compute_head_rows(&[eos, 17, 42]));

        let batch: &[&[i32]] = &[h1, h3];
        let mut out = vec![0.0_f32; batch.len() * PLE_EMBED_DIM];
        let stats = rt.lookup_batch_f32(batch, &mut out);
        assert_eq!(stats.tokens, 2);
        assert_eq!(stats.heads_looked_up, 32);
        assert_eq!(stats.logical_bytes_read, 2 * PLE_EMBED_DIM);

        for (b, hist) in batch.iter().enumerate() {
            let rows = rt.compute_head_rows(hist);
            for (h, &global_row) in rows.iter().enumerate() {
                for lane in 0..PLE_HEAD_DIM {
                    let expected_raw =
                        f32_to_fp8_e4m3((((global_row * 7 + lane) % 15) as f32) - 7.0);
                    let expected = fp8_e4m3_to_f32(expected_raw) * rt.weight_scale();
                    let got = out[b * PLE_EMBED_DIM + h * PLE_HEAD_DIM + lane];
                    assert_eq!(
                        got, expected,
                        "mismatch at batch={b} head={h} row={global_row} lane={lane}"
                    );
                }
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shard_boundary_crossing_reads_exact_rows_across_files() {
        // 8 shards * 4 rows/shard = 32 rows across 2 mapped shard files + 1 metadata-only file.
        let (dir, rt) = make_synthetic_runtime("shard_boundary", 8, 4);
        assert_eq!(rt.shards().len(), 8);
        assert_eq!(rt.num_shard_files(), 2);
        assert_eq!(rt.rows_per_shard(), 4);
        assert_eq!(rt.total_rows(), 32);
        assert_eq!(rt.total_table_bytes(), 32 * PLE_HEAD_DIM);

        let hist = &[101, 202, 303];
        let rows = rt.compute_head_rows(hist);
        let min_shard = rows.iter().map(|&r| r / rt.rows_per_shard()).min().unwrap();
        let max_shard = rows.iter().map(|&r| r / rt.rows_per_shard()).max().unwrap();
        assert_eq!(min_shard, 0);
        assert_eq!(max_shard, 7);

        let mut out = vec![0.0_f32; PLE_EMBED_DIM];
        let stats = rt.lookup_batch_f32(&[hist], &mut out);
        assert_eq!(stats.heads_looked_up, PLE_NUM_HEADS);

        for (h, &global_row) in rows.iter().enumerate() {
            let expected_lane0 =
                fp8_e4m3_to_f32(f32_to_fp8_e4m3((((global_row * 7) % 15) as f32) - 7.0))
                    * rt.weight_scale();
            assert_eq!(out[h * PLE_HEAD_DIM], expected_lane0);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefetch_deduplicates_and_coalesces_adjacent_pages() {
        let (dir, rt) = make_synthetic_runtime("prefetch_coalesce", 4, 64);

        let hist = &[11, 22, 33];
        let pages_single = rt.prefetch_for_tokens(&[hist]);
        let pages_dup = rt.prefetch_for_tokens(&[hist, hist, hist]);
        assert!(pages_single > 0);
        assert_eq!(pages_single, pages_dup);
        assert_eq!(rt.prefetch_for_tokens(&[]), 0);

        let (planned_pages, runs) = rt.plan_prefetch_runs(&[hist, &[44, 55, 66], &[77, 88, 99]]);
        assert!(planned_pages >= pages_single);
        assert!(!runs.is_empty());
        assert!(runs.len() <= planned_pages);
        for pair in runs.windows(2) {
            let (f0, off0, len0) = pair[0];
            let (f1, off1, _len1) = pair[1];
            assert!(
                f0 < f1 || (f0 == f1 && off0 + len0 < off1),
                "runs not strictly coalesced: {:?} followed by {:?}",
                pair[0],
                pair[1]
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_page_cache_succeeds_and_preserves_subsequent_lookups() {
        let (dir, rt) = make_synthetic_runtime("trim_cache", 4, 64);

        let hist = &[5, 10, 15];
        let mut before = vec![0.0_f32; PLE_EMBED_DIM];
        rt.lookup_batch_f32(&[hist], &mut before);

        let trimmed_bytes = rt.trim_page_cache().unwrap();
        assert_eq!(trimmed_bytes, rt.mapped_file_bytes());
        assert!(trimmed_bytes >= rt.total_table_bytes());

        let mut after = vec![0.0_f32; PLE_EMBED_DIM];
        rt.lookup_batch_f32(&[hist], &mut after);
        assert_eq!(before, after);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn eos_boundary_and_exact_sglang_ngram_hash() {
        let dir = unique_temp_dir("eos_boundary");
        // Use distinct prime vocab sizes per head (like the real Qwen4 checkpoint).
        let primes: [i64; PLE_NUM_HEADS] = [
            11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        ];
        let mut offsets = [0i64; PLE_NUM_HEADS];
        let mut acc = 0i64;
        for h in 0..PLE_NUM_HEADS {
            offsets[h] = acc;
            acc += primes[h];
        }
        let cfg = SyntheticEngramConfig {
            num_shards: 4,
            rows_per_shard: 256,
            weight_scale: 0.5_f32,
            layer_multipliers: [
                23_703_573_157_769_i64,
                20_109_073_645_365_i64,
                8_052_911_324_071_i64,
            ],
            ngram_heads_offsets: offsets,
            ngram_heads_vocab_sizes: primes,
        };
        let rt = SsdEngramRuntime::from_synthetic_for_tests(&dir, &cfg, |_| [0u8; PLE_HEAD_DIM])
            .unwrap();

        let eos = PLE_DEFAULT_EOS_TOKEN_ID;
        assert_eq!(eos, 248_044);

        // 1. Missing prefix tokens pad with eos_token_id = 248_044 (NOT 0).
        assert_eq!(
            rt.compute_head_rows(&[42]),
            rt.compute_head_rows(&[eos, eos, 42])
        );
        assert_ne!(
            rt.compute_head_rows(&[42]),
            rt.compute_head_rows(&[0, 0, 42])
        );

        // 2. EOS at t-1 resets BOTH prev1 and prev2 to eos_token_id (matching _shift_right_ignore_eos).
        assert_eq!(
            rt.compute_head_rows(&[999, eos, 42]),
            rt.compute_head_rows(&[eos, eos, 42])
        );
        assert_eq!(
            rt.compute_head_rows(&[999, eos, 42]),
            rt.compute_head_rows(&[42])
        );

        // 3. EOS at t-2 resets prev2 to eos_token_id while preserving prev1.
        assert_eq!(
            rt.compute_head_rows(&[eos, 17, 42]),
            rt.compute_head_rows(&[17, 42])
        );
        let with_prev2 = rt.compute_head_rows(&[999, 17, 42]);
        let with_eos_prev2 = rt.compute_head_rows(&[eos, 17, 42]);
        assert_eq!(
            &with_prev2[..PLE_HEADS_PER_NGRAM],
            &with_eos_prev2[..PLE_HEADS_PER_NGRAM]
        );
        assert_ne!(
            &with_prev2[PLE_HEADS_PER_NGRAM..],
            &with_eos_prev2[PLE_HEADS_PER_NGRAM..]
        );

        // 4. Exact formula verification against SGLang _hash_contexts / _qwen4_ngram_hash_kernel.
        let m = cfg.layer_multipliers;
        let expected_bi = 42_i64.wrapping_mul(m[0]) ^ 17_i64.wrapping_mul(m[1]);
        let expected_tri = expected_bi ^ 999_i64.wrapping_mul(m[2]);
        for h in 0..PLE_NUM_HEADS {
            let mix = if h < PLE_HEADS_PER_NGRAM {
                expected_bi
            } else {
                expected_tri
            };
            let expected_row = (offsets[h] + mix.rem_euclid(primes[h])) as usize;
            assert_eq!(with_prev2[h], expected_row, "head {h} mismatch");
        }

        // 5. Custom eos_token_id via compute_head_rows_with_eos.
        let custom_eos = 151_645;
        assert_eq!(
            rt.compute_head_rows_with_eos(&[777, custom_eos, 42], custom_eos),
            rt.compute_head_rows_with_eos(&[42], custom_eos)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn opens_without_index_file_and_handles_negative_tokens_cleanly() {
        let (dir, rt_indexed) = make_synthetic_runtime("no_index", 4, 32);

        // Removing model.safetensors.index.json exercises direct header-scan fallback.
        fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();
        // Add an unrelated corrupt/dummy file that should not be mapped because it has no PLE shards.
        write_safetensors_file(
            &dir.join("model-00004-of-00004.safetensors"),
            &[("model.visual.dummy", DType::F32, &[2], &[0u8; 8])],
        )
        .unwrap();

        let rt_scanned = SsdEngramRuntime::open_from_safetensors_dir(&dir).unwrap();
        assert_eq!(rt_scanned.num_shard_files(), 2);
        assert_eq!(rt_scanned.shards().len(), rt_indexed.shards().len());

        let weird = &[i32::MIN, -1, i32::MAX];
        let rows = rt_scanned.compute_head_rows(weird);
        assert_eq!(rows, rt_indexed.compute_head_rows(weird));
        for &r in &rows {
            assert!(r < rt_scanned.total_rows());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    fn read_vm_rss_mib() -> Option<f64> {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kib: f64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kib / 1024.0);
            }
        }
        None
    }

    #[cfg(not(target_os = "linux"))]
    fn read_vm_rss_mib() -> Option<f64> {
        None
    }

    /// Live hardware verification against the real 20.48 GB `Qwen4-35B-A3B-NVFP4` checkpoint
    /// on `node-1` (run with `cargo test -p qwen4-weights --release -- --ignored --nocapture`).
    #[test]
    #[ignore = "requires live 44 GB Qwen4-35B-A3B-NVFP4 checkpoint on node-1"]
    fn spark_0799_live_20gb_ssd_engram_benchmark() {
        let default_dir = "/home/maximillan/models/qwen4-35b-a3b/RadixArk--Qwen4-35B-A3B-NVFP4";
        let model_dir =
            PathBuf::from(std::env::var("QWEN4_CHECKPOINT_DIR").unwrap_or_else(|_| default_dir.into()));

        let rss_before_open = read_vm_rss_mib();
        let open_t0 = Instant::now();
        let rt = SsdEngramRuntime::open_from_safetensors_dir(&model_dir)
            .expect("failed to open real 20.48 GB Engram checkpoint");
        let open_ms = open_t0.elapsed().as_secs_f64() * 1000.0;
        let rss_after_open = read_vm_rss_mib();

        assert_eq!(rt.shards().len(), PLE_SPLIT_NGRAM_PARTS);
        assert_eq!(rt.rows_per_shard(), 1_250_028);
        assert_eq!(rt.num_shard_files(), 5);
        assert_eq!(rt.total_table_bytes(), 20_480_458_752);

        println!("=== node-1 Live 20.48 GB SSD Engram Benchmark ===");
        println!(
            "open_ms={open_ms:.2} shards={} shard_files={} rows_per_shard={} total_table_gb={:.4} weight_scale={}",
            rt.shards().len(),
            rt.num_shard_files(),
            rt.rows_per_shard(),
            rt.total_table_bytes() as f64 / 1e9,
            rt.weight_scale(),
        );
        println!(
            "rss_before_open_mib={:?} rss_after_open_mib={:?}",
            rss_before_open, rss_after_open
        );

        let mut out_b1 = vec![0.0_f32; PLE_EMBED_DIM];
        let mut out_b4 = vec![0.0_f32; 4 * PLE_EMBED_DIM];

        // Cold SSD B=1 (trim page cache before each unique token history)
        let mut cold_b1_us = Vec::new();
        for iter in 0..5_i32 {
            let trimmed = rt.trim_page_cache().unwrap();
            assert!(trimmed >= rt.total_table_bytes());
            let hist = [10_000 + iter * 131, 25_000 + iter * 257, 42_000 + iter * 521];
            let stats = rt.lookup_batch_f32(&[&hist], &mut out_b1);
            cold_b1_us.push(stats.elapsed_us);
        }
        assert!(out_b1.iter().all(|v| v.is_finite()));
        assert!(out_b1.iter().any(|&v| v != 0.0));

        // Cold SSD B=4
        let mut cold_b4_us = Vec::new();
        for iter in 0..5_i32 {
            rt.trim_page_cache().unwrap();
            let h0 = [1_000 + iter * 17, 2_000 + iter * 31, 3_000 + iter * 43];
            let h1 = [51_000 + iter * 19, 62_000 + iter * 37, 73_000 + iter * 53];
            let h2 = [101_000 + iter * 23, 112_000 + iter * 41, 123_000 + iter * 59];
            let h3 = [151_000 + iter * 29, 162_000 + iter * 47, 173_000 + iter * 61];
            let stats = rt.lookup_batch_f32(&[&h0, &h1, &h2, &h3], &mut out_b4);
            cold_b4_us.push(stats.elapsed_us);
        }
        assert!(out_b4.iter().all(|v| v.is_finite()));
        assert!(out_b4.iter().any(|&v| v != 0.0));

        // Prefetched SSD B=1 (+ 400 us simulated Layer-0 GPU overlap)
        let mut pref_b1_us = Vec::new();
        let mut pref_b1_pages = 0usize;
        for iter in 0..5_i32 {
            rt.trim_page_cache().unwrap();
            let hist = [80_000 + iter * 139, 95_000 + iter * 263, 110_000 + iter * 523];
            pref_b1_pages = rt.prefetch_for_tokens(&[&hist]);
            std::thread::sleep(std::time::Duration::from_micros(400));
            let stats = rt.lookup_batch_f32(&[&hist], &mut out_b1);
            pref_b1_us.push(stats.elapsed_us);
        }

        // Prefetched SSD B=4 (+ 400 us simulated Layer-0 GPU overlap)
        let mut pref_b4_us = Vec::new();
        let mut pref_b4_pages = 0usize;
        for iter in 0..5_i32 {
            rt.trim_page_cache().unwrap();
            let h0 = [12_000 + iter * 67, 22_000 + iter * 71, 32_000 + iter * 73];
            let h1 = [42_000 + iter * 79, 52_000 + iter * 83, 62_000 + iter * 89];
            let h2 = [72_000 + iter * 97, 82_000 + iter * 101, 92_000 + iter * 103];
            let h3 = [132_000 + iter * 107, 142_000 + iter * 109, 152_000 + iter * 113];
            pref_b4_pages = rt.prefetch_for_tokens(&[&h0, &h1, &h2, &h3]);
            std::thread::sleep(std::time::Duration::from_micros(400));
            let stats = rt.lookup_batch_f32(&[&h0, &h1, &h2, &h3], &mut out_b4);
            pref_b4_us.push(stats.elapsed_us);
        }

        let rss_before_final_trim = read_vm_rss_mib();
        let trimmed_bytes = rt.trim_page_cache().unwrap();
        let rss_after_trim = read_vm_rss_mib();

        cold_b1_us.sort_unstable();
        cold_b4_us.sort_unstable();
        pref_b1_us.sort_unstable();
        pref_b4_us.sort_unstable();

        println!("cold_b1_us={cold_b1_us:?} median={} us", cold_b1_us[cold_b1_us.len() / 2]);
        println!("cold_b4_us={cold_b4_us:?} median={} us", cold_b4_us[cold_b4_us.len() / 2]);
        println!(
            "prefetched_b1_us={pref_b1_us:?} median={} us (unique_4k_pages={pref_b1_pages})",
            pref_b1_us[pref_b1_us.len() / 2]
        );
        println!(
            "prefetched_b4_us={pref_b4_us:?} median={} us (unique_4k_pages={pref_b4_pages})",
            pref_b4_us[pref_b4_us.len() / 2]
        );
        println!(
            "trimmed_bytes={} ({:.4} GB) rss_before_final_trim_mib={:?} rss_after_trim_mib={:?}",
            trimmed_bytes,
            trimmed_bytes as f64 / 1e9,
            rss_before_final_trim,
            rss_after_trim
        );

        if let Some(rss) = rss_after_trim {
            assert!(
                rss < 100.0,
                "post-trim VmRSS {rss:.2} MiB exceeded 100 MiB budget (20.48 GB table must stay on SSD)"
            );
        }
    }
}
