use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use memmap2::Mmap;
#[cfg(test)]
use qwen4_core::DType;
use serde::Deserialize;

use crate::WeightsError;
use crate::engram::{DEFAULT_TRIM_SLICE_BYTES, OS_PAGE_SIZE};
use crate::flat_image::{FlatLoadMode, ShardUploadPlan, detect_flat_load_mode};
use crate::nvfp4::fp8_e4m3_to_f32;
#[cfg(test)]
use crate::safetensors::write_safetensors_file;
use crate::safetensors::{RawTensorHeader, TensorText, tensor_entries};

pub const PLE_NGRAM_SIZE: usize = 3;

pub const PLE_HEADS_PER_NGRAM: usize = qwen4_core::HEADS_PER_NGRAM;

pub const PLE_NUM_HEADS: usize = 16;

pub const PLE_HEAD_DIM: usize = 128;

pub const PLE_EMBED_DIM: usize = PLE_NUM_HEADS * PLE_HEAD_DIM;

pub const PLE_SPLIT_NGRAM_PARTS: usize = 128;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramShardDesc {
    pub shard_idx: usize,
    pub shard_file_idx: usize,
    pub byte_offset: usize,
    pub rows: usize,
    pub dim: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngramAtsTableLayout {
    pub shard_base_ptrs: Vec<u64>,
    pub layer_multipliers: [i64; PLE_NGRAM_SIZE],
    pub head_offsets: [i64; PLE_NUM_HEADS],
    pub head_vocabs: [i64; PLE_NUM_HEADS],
    pub rows_per_shard: u64,
    pub total_rows: u64,
    pub weight_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramBatchStats {
    pub tokens: usize,
    pub heads_looked_up: usize,
    pub logical_bytes_read: usize,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngramCachePolicy {
    TrimHostRss,
    RetainInHostRam,
}

impl EngramCachePolicy {
    pub fn from_profile(profile: &qwen4_core::HardwareProfile) -> Self {
        if profile.trim_engram_page_cache {
            Self::TrimHostRss
        } else {
            Self::RetainInHostRam
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticEngramConfig {
    pub num_shards: usize,
    pub rows_per_shard: usize,
    pub weight_scale: f32,
    pub layer_multipliers: [i64; PLE_NGRAM_SIZE],
    pub ngram_heads_offsets: [i64; PLE_NUM_HEADS],
    pub ngram_heads_vocab_sizes: [i64; PLE_NUM_HEADS],
}

fn ple_tensor(name: &str) -> bool {
    matches!(name, PLE_WEIGHT_SCALE_TENSOR | PLE_LAYER_MULTIPLIERS_TENSOR
        | PLE_HEADS_OFFSETS_TENSOR | PLE_HEADS_VOCAB_SIZES_TENSOR)
        || parse_shard_index(name).is_some()
}

fn select_ple_files<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<String, String>, D::Error> {
    Ok(tensor_entries::<_, _, TensorText<'de>>(d, ple_tensor)?.into_iter().collect())
}

#[derive(Debug, Deserialize)]
struct SafetensorsWeightIndex {
    #[serde(deserialize_with = "select_ple_files")]
    weight_map: BTreeMap<String, String>,
}

const WARM_SEQUENTIAL_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const WARM_PARALLEL_MAX_THREADS: usize = 16;
#[cfg(target_os = "linux")]
const MADV_POPULATE_READ: libc::c_int = 22;
const WARM_PAUSE_POLL: std::time::Duration = std::time::Duration::from_millis(2);
const SMALL_FP8_BATCH_FAST_PATH: usize = 8;
const PARALLEL_FP8_LOOKUP_THRESHOLD: usize = 32;

pub fn recommended_engram_warm_threads(mode: FlatLoadMode) -> usize {
    match mode {
        FlatLoadMode::Network => 8,
        FlatLoadMode::Direct | FlatLoadMode::Warm | FlatLoadMode::Auto => WARM_PARALLEL_MAX_THREADS,
    }
}

#[derive(Debug)]
struct MappedShardFile {
    path: PathBuf,
    file: File,
    mmap: Mmap,
}

struct ParsedCandidateFile {
    weight_scale: Option<f32>,
    layer_multipliers: Option<[i64; PLE_NGRAM_SIZE]>,
    ngram_heads_offsets: Option<[i64; PLE_NUM_HEADS]>,
    ngram_heads_vocab_sizes: Option<[i64; PLE_NUM_HEADS]>,
    mapped: Option<MappedShardFile>,
    file_shards: Vec<(usize, usize, usize, usize)>,
}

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
    cache_policy: EngramCachePolicy,
    prefetch_deferred: bool,
    prefetched: AtomicBool,
    willneed_files_advised: AtomicUsize,
    warmup_paused: AtomicBool,
}

impl SsdEngramRuntime {
    pub fn open_from_safetensors_dir(model_dir: &Path) -> Result<Self, WeightsError> {
        Self::open_from_safetensors_dir_with_policy(model_dir, EngramCachePolicy::TrimHostRss)
    }

    pub fn open_from_safetensors_dir_with_policy(
        model_dir: &Path,
        policy: EngramCachePolicy,
    ) -> Result<Self, WeightsError> {
        Ok(Self::prepare_from_safetensors_dir(model_dir)?.with_cache_policy(policy))
    }

    pub fn open_from_safetensors_dir_deferred(
        model_dir: &Path,
        policy: EngramCachePolicy,
    ) -> Result<Self, WeightsError> {
        Ok(Self::prepare_from_safetensors_dir(model_dir)?.with_deferred_cache_policy(policy))
    }

    pub fn prepare_from_safetensors_dir(model_dir: &Path) -> Result<Self, WeightsError> {
        let index_start = Instant::now();
        let candidate_paths = discover_ple_safetensors_files(model_dir)?;
        let index_ms = index_start.elapsed().as_secs_f64() * 1000.0;
        let header_start = Instant::now();

        let parsed_results: Vec<Result<ParsedCandidateFile, WeightsError>> =
            if candidate_paths.len() <= 1 {
                candidate_paths
                    .iter()
                    .map(|p| open_and_parse_candidate_file(p))
                    .collect()
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = candidate_paths
                        .iter()
                        .map(|path| {
                            scope.spawn(move || {
                                qwen4_core::thread_affinity::restore_service_cpus();
                                open_and_parse_candidate_file(path)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("Engram shard open thread panicked"))
                        .collect()
                })
            };

        tracing::info!(
            index_ms = format_args!("{index_ms:.2}"),
            headers_ms = format_args!("{:.2}", header_start.elapsed().as_secs_f64() * 1000.0),
            files = candidate_paths.len(),
            "read Engram index and tensor headers"
        );
        let mut shard_files: Vec<MappedShardFile> = Vec::new();
        let mut shards_by_idx: BTreeMap<usize, EngramShardDesc> = BTreeMap::new();
        let mut weight_scale: Option<f32> = None;
        let mut layer_multipliers: Option<[i64; PLE_NGRAM_SIZE]> = None;
        let mut ngram_heads_offsets: Option<[i64; PLE_NUM_HEADS]> = None;
        let mut ngram_heads_vocab_sizes: Option<[i64; PLE_NUM_HEADS]> = None;

        for parsed in parsed_results {
            let parsed = parsed?;
            if let Some(scale) = parsed.weight_scale {
                weight_scale = Some(scale);
            }
            if let Some(mults) = parsed.layer_multipliers {
                layer_multipliers = Some(mults);
            }
            if let Some(offs) = parsed.ngram_heads_offsets {
                ngram_heads_offsets = Some(offs);
            }
            if let Some(vocabs) = parsed.ngram_heads_vocab_sizes {
                ngram_heads_vocab_sizes = Some(vocabs);
            }

            if let Some(mapped) = parsed.mapped {
                let shard_file_idx = shard_files.len();
                shard_files.push(mapped);

                for (shard_idx, byte_offset, rows, dim) in parsed.file_shards {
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
            cache_policy: EngramCachePolicy::TrimHostRss,
            prefetch_deferred: true,
            prefetched: AtomicBool::new(false),
            willneed_files_advised: AtomicUsize::new(0),
            warmup_paused: AtomicBool::new(false),
        })
    }

    pub fn with_cache_policy(mut self, policy: EngramCachePolicy) -> Self {
        self.set_cache_policy(policy);
        self
    }

    pub fn set_cache_policy(&mut self, policy: EngramCachePolicy) {
        self.configure_cache(policy, false);
    }

    pub fn with_deferred_cache_policy(mut self, policy: EngramCachePolicy) -> Self {
        self.configure_cache(policy, true);
        self
    }

    fn configure_cache(&mut self, policy: EngramCachePolicy, deferred: bool) {
        self.cache_policy = policy;
        self.prefetch_deferred = deferred;
        if !deferred && policy == EngramCachePolicy::RetainInHostRam {
            let _ = self.advise_hugepages_for_retention();
            return;
        }
        for mapped in &self.shard_files {
            match policy {
                EngramCachePolicy::RetainInHostRam => advise_mmap_hugepage(&mapped.mmap),
                EngramCachePolicy::TrimHostRss => {
                    advise_mmap_random(&mapped.mmap);
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let _ = libc::posix_fadvise(mapped.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
                    }
                }
            }
        }
    }

    pub fn trigger_deferred_prefetch(&self) -> usize {
        if self.cache_policy != EngramCachePolicy::RetainInHostRam
            || self.prefetched.swap(true, Ordering::AcqRel)
        {
            return 0;
        }
        for mapped in &self.shard_files {
            fadvise_willneed(mapped);
        }
        self.willneed_files_advised
            .fetch_add(self.shard_files.len(), Ordering::AcqRel);
        self.shard_files.len()
    }

    pub fn is_prefetch_deferred(&self) -> bool {
        self.prefetch_deferred
    }

    pub fn is_prefetched(&self) -> bool {
        self.prefetched.load(Ordering::Acquire)
    }

    pub fn willneed_files_advised(&self) -> usize {
        self.willneed_files_advised.load(Ordering::Acquire)
    }

    pub fn advise_hugepages_for_retention(&self) -> usize {
        if self.cache_policy != EngramCachePolicy::RetainInHostRam {
            return 0;
        }
        for mapped in &self.shard_files {
            advise_mmap_hugepage(&mapped.mmap);
            fadvise_willneed(mapped);
        }
        self.prefetched.store(true, Ordering::Release);
        self.willneed_files_advised
            .fetch_add(self.shard_files.len(), Ordering::AcqRel);
        self.shard_files.len()
    }

    pub fn cache_policy(&self) -> EngramCachePolicy {
        self.cache_policy
    }

    #[cfg(test)]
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

    pub fn compute_head_rows(&self, history: &[i32]) -> [usize; PLE_NUM_HEADS] {
        self.compute_head_rows_with_eos(history, PLE_DEFAULT_EOS_TOKEN_ID)
    }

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
            let local_row = ple_bucket_index(mix, self.ngram_heads_vocab_sizes[h]);
            let global_row = (self.ngram_heads_offsets[h] as usize)
                .saturating_add(local_row)
                .min(max_row);
            *row_out = global_row;
        }

        rows
    }

    #[inline]
    fn locate_row(&self, global_row: usize) -> (usize, usize) {
        let shard_idx = global_row / self.rows_per_shard;
        let row_in_shard = global_row % self.rows_per_shard;
        let desc = self.shards[shard_idx];
        (desc.shard_file_idx, desc.byte_offset + row_in_shard * PLE_HEAD_DIM)
    }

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

    pub fn prefetch_for_tokens(&self, token_histories: &[&[i32]]) -> usize {
        self.prefetch_for_tokens_with_policy(token_histories, self.cache_policy)
    }

    pub fn prefetch_for_tokens_with_policy(
        &self,
        token_histories: &[&[i32]],
        policy: EngramCachePolicy,
    ) -> usize {
        if policy == EngramCachePolicy::RetainInHostRam {
            return 0;
        }
        let (unique_pages, runs) = self.plan_prefetch_runs(token_histories);

        #[cfg(target_os = "linux")]
        {
            for (shard_file_idx, page_off, page_len) in runs {
                if page_len == 0 {
                    continue;
                }
                let fd = self.shard_files[shard_file_idx].file.as_raw_fd();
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

    pub fn warm_all_shards_sequential(&self) -> anyhow::Result<u64> {
        self.warm_all_shards_auto()
    }

    pub fn pause_warmup(&self, paused: bool) {
        self.warmup_paused.store(paused, Ordering::Release);
    }

    pub fn is_warmup_paused(&self) -> bool {
        self.warmup_paused.load(Ordering::Acquire)
    }

    fn wait_while_warmup_paused(&self) {
        while self.is_warmup_paused() {
            std::thread::sleep(WARM_PAUSE_POLL);
        }
    }

    pub fn warm_all_shards_auto(&self) -> anyhow::Result<u64> {
        let mode = self
            .shard_files
            .first()
            .map(|f| detect_flat_load_mode(&f.path))
            .unwrap_or(FlatLoadMode::Warm);
        let threads = recommended_engram_warm_threads(mode);
        tracing::info!(
            mode = mode.as_str(),
            workers = threads,
            strategy = "parallel-pread",
            shard_files = self.shard_files.len(),
            "SSD Engram page-cache warmup starting"
        );
        self.warm_all_shards_parallel(threads).map(|n| n as u64)
    }

    pub fn ats_table_layout(&self) -> EngramAtsTableLayout {
        let shard_base_ptrs = self
            .shards
            .iter()
            .map(|desc| {
                let base = self.shard_files[desc.shard_file_idx].mmap.as_ptr() as u64;
                base + desc.byte_offset as u64
            })
            .collect();
        EngramAtsTableLayout {
            shard_base_ptrs,
            layer_multipliers: self.layer_multipliers,
            head_offsets: self.ngram_heads_offsets,
            head_vocabs: self.ngram_heads_vocab_sizes,
            rows_per_shard: self.rows_per_shard as u64,
            total_rows: self.total_rows as u64,
            weight_scale: self.weight_scale,
        }
    }

    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn shard_bytes(&self, shard_idx: usize) -> Option<&[u8]> {
        let desc = self.shards.get(shard_idx)?;
        let file = self.shard_files.get(desc.shard_file_idx)?;
        let len = desc.rows.checked_mul(desc.dim)?;
        let end = desc.byte_offset.checked_add(len)?;
        file.mmap.get(desc.byte_offset..end)
    }

    pub fn shards_on_tmpfs(&self) -> bool {
        !self.shard_files.is_empty() && self.shard_files.iter().all(|file| {
            crate::flat_image::probe_flat_filesystem(&file.path).fs_name == "tmpfs"
        })
    }

    pub fn shard_upload_plan(
        &self,
        mode: FlatLoadMode,
        reusable_bytes: usize,
        readers: usize,
    ) -> Result<ShardUploadPlan, WeightsError> {
        let spans = self.shard_file_spans();
        if spans.len() != self.num_shards() {
            return Err(WeightsError::InvalidEngramTable("incomplete Engram shard spans".into()));
        }
        ShardUploadPlan::from_files(&spans, mode, reusable_bytes, readers, |path| {
            self.shard_files.iter()
                .find(|mapped| mapped.path == path)
                .ok_or(std::io::ErrorKind::NotFound)?
                .file.try_clone()
        })
    }

    pub fn shard_file_spans(&self) -> Vec<(PathBuf, u64, usize)> {
        self.shards
            .iter()
            .filter_map(|desc| {
                let file = self.shard_files.get(desc.shard_file_idx)?;
                let len = desc.rows.checked_mul(desc.dim)?;
                Some((file.path.clone(), desc.byte_offset as u64, len))
            })
            .collect()
    }

    #[inline]
    pub fn normalized_ngram_triple(history: &[i32]) -> [i32; PLE_NGRAM_SIZE] {
        let [prev2, prev1, tok_t] = normalized_ngram_key(history, PLE_DEFAULT_EOS_TOKEN_ID);
        [tok_t, prev1, prev2]
    }

    pub fn warm_all_shards_parallel(&self, num_threads: usize) -> anyhow::Result<usize> {
        if self.cache_policy == EngramCachePolicy::TrimHostRss {
            return Ok(0);
        }
        let _ = self.advise_hugepages_for_retention();

        let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
        for (file_idx, mapped) in self.shard_files.iter().enumerate() {
            let file_len = mapped.mmap.len();
            let mut offset = 0usize;
            while offset < file_len {
                let len = (file_len - offset).min(WARM_SEQUENTIAL_CHUNK_BYTES);
                chunks.push((file_idx, offset, len));
                offset += len;
            }
        }
        if chunks.is_empty() {
            return Ok(0);
        }

        let workers = num_threads
            .clamp(1, WARM_PARALLEL_MAX_THREADS)
            .min(chunks.len());
        let next_chunk = AtomicUsize::new(0);
        let total_warmed = AtomicUsize::new(0);

        let chunks_ref = &chunks;
        let shard_files_ref = &self.shard_files;
        let next_ref = &next_chunk;
        let total_ref = &total_warmed;

        let run_worker = move || {
            qwen4_core::thread_affinity::restore_service_cpus();
            let mut local_bytes = 0usize;
            let mut sink: u8 = 0;
            loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= chunks_ref.len() {
                    break;
                }
                self.wait_while_warmup_paused();
                let (file_idx, chunk_off, chunk_len) = chunks_ref[idx];
                let slice = &shard_files_ref[file_idx].mmap[chunk_off..chunk_off + chunk_len];

                #[cfg(target_os = "linux")]
                let populated_via_madvise = {
                    let addr = slice.as_ptr() as usize;
                    let aligned_addr = addr & !(OS_PAGE_SIZE - 1);
                    let delta = addr - aligned_addr;
                    let madv_len = slice.len().saturating_add(delta);
                    unsafe {
                        libc::madvise(
                            aligned_addr as *mut libc::c_void,
                            madv_len,
                            MADV_POPULATE_READ,
                        ) == 0
                    }
                };
                #[cfg(not(target_os = "linux"))]
                let populated_via_madvise = false;

                if !populated_via_madvise {
                    let mut pos = 0usize;
                    while pos < slice.len() {
                        sink ^= unsafe { std::ptr::read_volatile(slice.as_ptr().add(pos)) };
                        pos += OS_PAGE_SIZE;
                    }
                    if let Some(&last) = slice.last() {
                        sink ^= last;
                    }
                }
                local_bytes += chunk_len;
            }
            std::hint::black_box(sink);
            total_ref.fetch_add(local_bytes, Ordering::Relaxed);
        };

        if workers == 1 {
            run_worker();
        } else {
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(run_worker);
                }
            });
        }

        Ok(total_warmed.load(Ordering::Relaxed))
    }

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

    pub fn lookup_batch_fp8(
        &self,
        token_histories: &[&[i32]],
        out_fp8: &mut [u8],
    ) -> EngramBatchStats {
        let tokens = token_histories.len();
        let required_len = tokens * PLE_EMBED_DIM;
        assert!(
            out_fp8.len() >= required_len,
            "out_fp8 length {} is smaller than required {} ({tokens} tokens * {PLE_EMBED_DIM})",
            out_fp8.len(),
            required_len
        );

        let t0 = Instant::now();
        if tokens == 0 {
            return EngramBatchStats {
                tokens: 0,
                heads_looked_up: 0,
                logical_bytes_read: 0,
                elapsed_us: 0,
            };
        }

        if tokens == 1 {
            self.copy_single_token_fp8(token_histories[0], &mut out_fp8[..PLE_EMBED_DIM]);
        } else if tokens <= SMALL_FP8_BATCH_FAST_PATH {
            let mut seen = [([0i32; 3], 0usize); SMALL_FP8_BATCH_FAST_PATH];
            let mut seen_len = 0usize;

            for (b, history) in token_histories.iter().enumerate() {
                let key = normalized_ngram_key(history, PLE_DEFAULT_EOS_TOKEN_ID);
                let mut dup_of: Option<usize> = None;
                for &(prev_key, first_b) in &seen[..seen_len] {
                    if prev_key == key {
                        dup_of = Some(first_b);
                        break;
                    }
                }
                let dst_start = b * PLE_EMBED_DIM;
                if let Some(src_b) = dup_of {
                    let src_start = src_b * PLE_EMBED_DIM;
                    out_fp8.copy_within(src_start..src_start + PLE_EMBED_DIM, dst_start);
                } else {
                    seen[seen_len] = (key, b);
                    seen_len += 1;
                    self.copy_single_token_fp8(
                        history,
                        &mut out_fp8[dst_start..dst_start + PLE_EMBED_DIM],
                    );
                }
            }
        } else {
            let mut seen: HashMap<[i32; 3], usize> = HashMap::with_capacity(tokens);
            let mut unique_indices: Vec<usize> = Vec::with_capacity(tokens);
            let mut duplicates: Vec<(usize, usize)> = Vec::new();

            for (b, history) in token_histories.iter().enumerate() {
                let key = normalized_ngram_key(history, PLE_DEFAULT_EOS_TOKEN_ID);
                if let Some(&first_b) = seen.get(&key) {
                    duplicates.push((b, first_b));
                } else {
                    seen.insert(key, b);
                    unique_indices.push(b);
                }
            }

            if tokens >= PARALLEL_FP8_LOOKUP_THRESHOLD && unique_indices.len() > 1 {
                let out_base = out_fp8.as_mut_ptr() as usize;
                let pool = qwen4_core::thread_affinity::p_core_pool();
                let workers = pool.worker_count().min(8).min(unique_indices.len()).max(1);
                let chunk = unique_indices.len().div_ceil(workers);
                let parts: Vec<&[usize]> = unique_indices.chunks(chunk).collect();
                pool.parallel_for(parts.len(), |part_idx| {
                    for &b in parts[part_idx] {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_base + b * PLE_EMBED_DIM) as *mut u8,
                                PLE_EMBED_DIM,
                            )
                        };
                        self.copy_single_token_fp8(token_histories[b], dst);
                    }
                });
            } else {
                for &b in &unique_indices {
                    let dst_start = b * PLE_EMBED_DIM;
                    self.copy_single_token_fp8(
                        token_histories[b],
                        &mut out_fp8[dst_start..dst_start + PLE_EMBED_DIM],
                    );
                }
            }

            for (dst_b, src_b) in duplicates {
                let src_start = src_b * PLE_EMBED_DIM;
                let dst_start = dst_b * PLE_EMBED_DIM;
                out_fp8.copy_within(src_start..src_start + PLE_EMBED_DIM, dst_start);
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

    #[inline]
    fn copy_single_token_fp8(&self, history: &[i32], dst: &mut [u8]) {
        let rows = self.compute_head_rows(history);
        for (h, global_row) in rows.into_iter().enumerate() {
            let (shard_file_idx, file_byte_offset) = self.locate_row(global_row);
            let src = &self.shard_files[shard_file_idx].mmap
                [file_byte_offset..file_byte_offset + PLE_HEAD_DIM];
            let head_start = h * PLE_HEAD_DIM;
            dst[head_start..head_start + PLE_HEAD_DIM].copy_from_slice(src);
        }
    }

    pub fn maybe_trim_page_cache(&self, policy: EngramCachePolicy) -> Result<usize, WeightsError> {
        match policy {
            EngramCachePolicy::TrimHostRss => self.trim_page_cache(),
            EngramCachePolicy::RetainInHostRam => Ok(0),
        }
    }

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

#[inline]
fn ple_bucket_index(mix: i64, vocab: i64) -> usize {
    if vocab > 0 && (vocab & (vocab - 1)) == 0 {
        (mix & (vocab - 1)) as usize
    } else if mix >= 0 {
        (mix % vocab) as usize
    } else {
        mix.rem_euclid(vocab) as usize
    }
}

fn normalized_ngram_key(history: &[i32], eos_token_id: i32) -> [i32; 3] {
    let len = history.len();
    let tok_t = if len >= 1 {
        history[len - 1]
    } else {
        eos_token_id
    };
    let raw_prev1 = if len >= 2 {
        history[len - 2]
    } else {
        eos_token_id
    };
    let raw_prev2 = if len >= 3 {
        history[len - 3]
    } else {
        eos_token_id
    };
    let prev1 = if raw_prev1 == eos_token_id {
        eos_token_id
    } else {
        raw_prev1
    };
    let prev2 = if raw_prev1 == eos_token_id || raw_prev2 == eos_token_id {
        eos_token_id
    } else {
        raw_prev2
    };
    [prev2, prev1, tok_t]
}

fn fadvise_willneed(mapped: &MappedShardFile) {
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let _ = libc::posix_fadvise(mapped.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_WILLNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = mapped;
}

fn advise_mmap_random(mmap: &Mmap) {
    #[cfg(unix)]
    {
        if !mmap.is_empty() {
            unsafe {
                let _ = libc::madvise(
                    mmap.as_ptr() as *mut libc::c_void,
                    mmap.len(),
                    libc::MADV_RANDOM,
                );
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = mmap;
    }
}

fn advise_mmap_hugepage(mmap: &Mmap) {
    #[cfg(target_os = "linux")]
    {
        if !mmap.is_empty() {
            unsafe {
                let _ = libc::madvise(
                    mmap.as_ptr() as *mut libc::c_void,
                    mmap.len(),
                    libc::MADV_HUGEPAGE,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = mmap;
    }
}

fn open_and_parse_candidate_file(path: &Path) -> Result<ParsedCandidateFile, WeightsError> {
    let mut file = File::open(path)?;
    let file_len = usize::try_from(file.metadata()?.len()).map_err(|_| {
        WeightsError::InvalidSafetensorsHeader(format!(
            "shard {} exceeds addressable size",
            path.display()
        ))
    })?;
    let (data_base, raw_map) = read_safetensors_header(&mut file, file_len, path)?;

    let mut weight_scale = None;
    let mut layer_multipliers = None;
    let mut ngram_heads_offsets = None;
    let mut ngram_heads_vocab_sizes = None;

    if let Some(raw) = raw_map.get(PLE_WEIGHT_SCALE_TENSOR) {
        let bytes = read_tensor_payload(
            &mut file,
            data_base,
            file_len,
            PLE_WEIGHT_SCALE_TENSOR,
            raw,
            "F32",
            4,
        )?;
        weight_scale = Some(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    }

    if let Some(raw) = raw_map.get(PLE_LAYER_MULTIPLIERS_TENSOR) {
        let bytes = read_tensor_payload(
            &mut file,
            data_base,
            file_len,
            PLE_LAYER_MULTIPLIERS_TENSOR,
            raw,
            "I64",
            PLE_NGRAM_SIZE * 8,
        )?;
        layer_multipliers = Some(parse_i64_array::<PLE_NGRAM_SIZE>(&bytes));
    }

    if let Some(raw) = raw_map.get(PLE_HEADS_OFFSETS_TENSOR) {
        let bytes = read_tensor_payload(
            &mut file,
            data_base,
            file_len,
            PLE_HEADS_OFFSETS_TENSOR,
            raw,
            "I64",
            PLE_NUM_HEADS * 8,
        )?;
        ngram_heads_offsets = Some(parse_i64_array::<PLE_NUM_HEADS>(&bytes));
    }

    if let Some(raw) = raw_map.get(PLE_HEADS_VOCAB_SIZES_TENSOR) {
        let bytes = read_tensor_payload(
            &mut file,
            data_base,
            file_len,
            PLE_HEADS_VOCAB_SIZES_TENSOR,
            raw,
            "I64",
            PLE_NUM_HEADS * 8,
        )?;
        ngram_heads_vocab_sizes = Some(parse_i64_array::<PLE_NUM_HEADS>(&bytes));
    }

    let mut file_shards: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (name, raw) in &raw_map {
        let Some(shard_idx) = parse_shard_index(name) else {
            continue;
        };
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

    let mapped = if !file_shards.is_empty() {
        let mmap = unsafe { Mmap::map(&file)? };
        Some(MappedShardFile {
            path: path.to_path_buf(),
            file,
            mmap,
        })
    } else {
        None
    };

    Ok(ParsedCandidateFile {
        weight_scale,
        layer_multipliers,
        ngram_heads_offsets,
        ngram_heads_vocab_sizes,
        mapped,
        file_shards,
    })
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

        return needed_files.into_iter().map(|name| {
            use std::path::Component;
            let path = Path::new(&name);
            if path.file_name().is_none() || path.components().any(|part| {
                !matches!(part, Component::Normal(_) | Component::CurDir)
            }) {
                return Err(WeightsError::InvalidSafetensorsHeader(
                    "expected a relative Engram shard path within the model directory".into(),
                ));
            }
            Ok(model_dir.join(path))
        }).collect();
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
) -> Result<(usize, BTreeMap<String, RawTensorHeader>), WeightsError> {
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
    let mut parser = serde_json::Deserializer::from_slice(&header_buf);
    let raw_map = tensor_entries::<_, _, serde::de::IgnoredAny>(&mut parser, ple_tensor)?;
    parser.end()?;
    Ok((data_base, raw_map.into_iter().collect()))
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
    raw: &RawTensorHeader,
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
    for (dst, &chunk) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *dst = i64::from_le_bytes(chunk);
    }
    out
}

#[cfg(test)]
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

    #[test]
    fn metadata_can_finish_before_device_detection_without_prefetch_or_policy_bias() {
        let (dir, original) = make_synthetic_runtime("untouched_headers", 9, 128);
        let histories: &[&[i32]] = &[&[1, 2, 3], &[], &[301, 401], &[i32::MIN, i32::MAX]];
        let mut expected = vec![0; histories.len() * PLE_EMBED_DIM];
        original.lookup_batch_fp8(histories, &mut expected);
        for policy in [EngramCachePolicy::RetainInHostRam, EngramCachePolicy::TrimHostRss] {
            let prepared = SsdEngramRuntime::prepare_from_safetensors_dir(&dir).unwrap();
            assert!(prepared.is_prefetch_deferred());
            assert!(!prepared.is_prefetched());
            assert_eq!(prepared.willneed_files_advised(), 0);
            let runtime = prepared.with_deferred_cache_policy(policy);
            assert_eq!(runtime.cache_policy(), policy);
            assert_eq!(runtime.willneed_files_advised(), 0);
            assert!(runtime.is_prefetch_deferred());
            let mut actual = vec![0; expected.len()];
            runtime.lookup_batch_fp8(histories, &mut actual);
            assert_eq!(actual, expected);
            let files = if policy == EngramCachePolicy::RetainInHostRam {
                runtime.num_shard_files()
            } else {
                0
            };
            assert_eq!(runtime.trigger_deferred_prefetch(), files);
            assert_eq!(runtime.trigger_deferred_prefetch(), 0);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn upload_never_switches_to_an_unvalidated_replacement_after_the_headers_were_opened() {
        use std::sync::Mutex;

        let (dir, rt) = make_synthetic_runtime("stale_path", 8, 128);
        let expected: Vec<_> = (0..rt.num_shards()).flat_map(|i| {
            rt.shard_bytes(i).unwrap().iter().copied()
        }).collect();
        for (idx, source) in rt.shard_files.iter().enumerate() {
            fs::rename(&source.path, dir.join(format!("validated-{idx}"))).unwrap();
            fs::write(&source.path, vec![0x77; source.mmap.len()]).unwrap();
        }
        for mode in [FlatLoadMode::Auto, FlatLoadMode::Warm, FlatLoadMode::Direct] {
            let plan = rt.shard_upload_plan(mode, 0, 0).unwrap();
            let mut staging = vec![0; plan.staging_bytes()];
            let result = Mutex::new(vec![0; plan.data_bytes()]);
            plan.stream(&mut staging, |_, offset, bytes| {
                result.lock().unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }).unwrap();
            assert!(result.into_inner().unwrap() == expected, "source changed in mode {mode:?}");
        }
        let plan = rt.shard_upload_plan(FlatLoadMode::Auto, 0, 0).unwrap();
        drop(rt);
        fs::remove_dir_all(dir).unwrap();
        let mut staging = vec![0; plan.staging_bytes()];
        plan.stream(&mut staging, |_, offset, bytes| {
            assert_eq!(bytes, &expected[offset..offset + bytes.len()]);
            Ok(())
        }).unwrap();
    }

    #[test]
    fn engram_index_retains_only_table_names_including_escaped_keys() {
        let json = br#"{
            "metadata":{"total_size":100},
            "weight_map":{
                "model.language_model.layers.37.mlp.experts.117.down_proj.weight":"later.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_12.weight":"early.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_X.weight":"unused.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads\u005foffsets":"\u0061.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale":"scale.safetensors"
            }
        }"#;
        let index: SafetensorsWeightIndex = serde_json::from_slice(json).unwrap();
        assert_eq!(index.weight_map.len(), 3);
        assert_eq!(index.weight_map[PLE_HEADS_OFFSETS_TENSOR], "a.safetensors");
        assert_eq!(index.weight_map[PLE_WEIGHT_SCALE_TENSOR], "scale.safetensors");
        assert_eq!(index.weight_map[&format!("{PLE_SHARD_PREFIX}12.weight")], "early.safetensors");
        let bad = br#"{"weight_map":{"other":null}}"#;
        assert!(serde_json::from_slice::<SafetensorsWeightIndex>(bad).is_err());
    }

    #[test]
    fn table_header_keeps_only_selected_entries_and_rejects_trailing_json() {
        let dir = unique_temp_dir("selected_header");
        let path = dir.join("shard.safetensors");
        let read = |json: &[u8]| {
            let bytes = [&(json.len() as u64).to_le_bytes()[..], json].concat();
            fs::write(&path, &bytes).unwrap();
            read_safetensors_header(&mut File::open(&path).unwrap(), bytes.len(), &path)
        };
        let json = br#"{
            "__metadata__":{"format":"pt"},
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"F8_E4M3","shape":[1,128],"data_offsets":[0,128]},
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers":{"dtype":"I64","shape":[3],"data_offsets":[128,152]},
            "model.language_model.layers.11.down_proj.weight":{"dtype":"BF16","shape":[257,545],"data_offsets":[152,280282]}
        }"#;
        let (base, map) = read(json).unwrap();
        assert_eq!(base, json.len() + 8);
        assert_eq!(map.len(), 2);
        assert!(map.contains_key(PLE_LAYER_MULTIPLIERS_TENSOR));
        assert!(map.contains_key(&format!("{PLE_SHARD_PREFIX}0.weight")));
        assert!(read(br#"{"metadata":[]}{}"#).is_err());
        assert!(read(br#"{"metadata":{"bad":}}"#).is_err());
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn table_index_rejects_absolute_and_parent_paths_but_allows_relative_subfolders() {
        let dir = unique_temp_dir("index_paths");
        let index = dir.join("model.safetensors.index.json");
        for name in ["", "../other.safetensors", "shards/../../model", "/other/model", "shards/model.safetensors"] {
            let mut map = BTreeMap::new();
            for key in [PLE_WEIGHT_SCALE_TENSOR, PLE_LAYER_MULTIPLIERS_TENSOR,
                PLE_HEADS_OFFSETS_TENSOR, PLE_HEADS_VOCAB_SIZES_TENSOR]
            {
                map.insert(key.to_string(), "metadata.safetensors");
            }
            map.insert(format!("{PLE_SHARD_PREFIX}0.weight"), name);
            fs::write(&index, serde_json::json!({"weight_map": map}).to_string()).unwrap();
            let found = discover_ple_safetensors_files(&dir);
            if name == "shards/model.safetensors" {
                assert_eq!(found.unwrap(), [dir.join("metadata.safetensors"), dir.join(name)]);
            } else {
                assert!(found.is_err());
            }
        }
        fs::remove_file(index).unwrap();
        fs::remove_dir(dir).unwrap();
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

        let r2 = rt.compute_head_rows(h2);
        let r3 = rt.compute_head_rows(h3);
        assert_eq!(&r2[..PLE_HEADS_PER_NGRAM], &r3[..PLE_HEADS_PER_NGRAM]);
        assert_ne!(&r2[PLE_HEADS_PER_NGRAM..], &r3[PLE_HEADS_PER_NGRAM..]);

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
    fn engram_cache_policy_retain_in_host_ram_skips_trim_and_trim_host_rss_trims() {
        let (dir, rt) = make_synthetic_runtime("cache_policy", 4, 64);

        assert_eq!(
            EngramCachePolicy::from_profile(&qwen4_core::HardwareProfile::gb10_spark()),
            EngramCachePolicy::TrimHostRss
        );
        assert_eq!(
            EngramCachePolicy::from_profile(&qwen4_core::HardwareProfile::rtx_5090()),
            EngramCachePolicy::RetainInHostRam
        );

        let retained = rt
            .maybe_trim_page_cache(EngramCachePolicy::RetainInHostRam)
            .unwrap();
        assert_eq!(retained, 0);

        let trimmed = rt
            .maybe_trim_page_cache(EngramCachePolicy::TrimHostRss)
            .unwrap();
        assert_eq!(trimmed, rt.mapped_file_bytes());
        assert!(trimmed >= rt.total_table_bytes());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lookup_batch_fp8_matches_f32_dequant_with_4x_smaller_buffer() {
        let (dir, rt) = make_synthetic_runtime("lookup_fp8", 4, 64);

        let h0: &[i32] = &[42];
        let h1: &[i32] = &[17, 42];
        let h2: &[i32] = &[999, 17, 42];
        let batch: &[&[i32]] = &[h0, h1, h2];

        let mut out_f32 = vec![0.0_f32; batch.len() * PLE_EMBED_DIM];
        let mut out_fp8 = vec![0u8; batch.len() * PLE_EMBED_DIM];
        assert_eq!(
            std::mem::size_of_val(out_f32.as_slice()),
            4 * std::mem::size_of_val(out_fp8.as_slice())
        );

        let stats_f32 = rt.lookup_batch_f32(batch, &mut out_f32);
        let stats_fp8 = rt.lookup_batch_fp8(batch, &mut out_fp8);
        assert_eq!(stats_fp8.tokens, batch.len());
        assert_eq!(stats_fp8.heads_looked_up, stats_f32.heads_looked_up);
        assert_eq!(stats_fp8.logical_bytes_read, batch.len() * PLE_EMBED_DIM);

        let scale = rt.weight_scale();
        for (i, (&raw_fp8, &expected_f32)) in out_fp8.iter().zip(out_f32.iter()).enumerate() {
            let dequant = fp8_e4m3_to_f32(raw_fp8) * scale;
            assert_eq!(dequant, expected_f32, "FP8/F32 mismatch at index {i}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn eos_boundary_and_exact_sglang_ngram_hash() {
        let dir = unique_temp_dir("eos_boundary");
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

        assert_eq!(
            rt.compute_head_rows(&[42]),
            rt.compute_head_rows(&[eos, eos, 42])
        );
        assert_ne!(
            rt.compute_head_rows(&[42]),
            rt.compute_head_rows(&[0, 0, 42])
        );

        assert_eq!(
            rt.compute_head_rows(&[999, eos, 42]),
            rt.compute_head_rows(&[eos, eos, 42])
        );
        assert_eq!(
            rt.compute_head_rows(&[999, eos, 42]),
            rt.compute_head_rows(&[42])
        );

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

        fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();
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

    #[test]
    fn retain_in_host_ram_skips_prefetch_and_warm_all_shards_reads_full_mapped_bytes() {
        let (dir, rt) = make_synthetic_runtime("warm_and_policy", 8, 64);
        let hist = &[11, 22, 33];

        assert_eq!(rt.cache_policy(), EngramCachePolicy::TrimHostRss);
        assert!(rt.prefetch_for_tokens(&[hist]) > 0);
        assert_eq!(
            rt.prefetch_for_tokens_with_policy(&[hist], EngramCachePolicy::RetainInHostRam),
            0
        );

        let rt_retained = rt.with_cache_policy(EngramCachePolicy::RetainInHostRam);
        assert_eq!(rt_retained.cache_policy(), EngramCachePolicy::RetainInHostRam);
        assert_eq!(rt_retained.prefetch_for_tokens(&[hist]), 0);

        let mut before = vec![0u8; PLE_EMBED_DIM];
        rt_retained.lookup_batch_fp8(&[hist], &mut before);

        let warmed = rt_retained.warm_all_shards_sequential().unwrap();
        assert_eq!(warmed, rt_retained.mapped_file_bytes() as u64);
        assert!(warmed >= rt_retained.total_table_bytes() as u64);

        let mut after = vec![0u8; PLE_EMBED_DIM];
        rt_retained.lookup_batch_fp8(&[hist], &mut after);
        assert_eq!(before, after);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deferred_prefetch_opens_without_willneed_and_trigger_prefetches_exactly_once() {
        let (dir, rt) = make_synthetic_runtime("deferred_prefetch", 8, 64);
        let hist = &[11, 22, 33];
        let mut reference = vec![0u8; PLE_EMBED_DIM];
        rt.lookup_batch_fp8(&[hist], &mut reference);

        let deferred = SsdEngramRuntime::open_from_safetensors_dir_deferred(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert_eq!(deferred.cache_policy(), EngramCachePolicy::RetainInHostRam);
        assert!(deferred.is_prefetch_deferred());
        assert!(!deferred.is_prefetched());
        assert_eq!(deferred.willneed_files_advised(), 0);

        let deferred_builder = rt.with_deferred_cache_policy(EngramCachePolicy::RetainInHostRam);
        assert!(deferred_builder.is_prefetch_deferred());
        assert!(!deferred_builder.is_prefetched());
        assert_eq!(deferred_builder.willneed_files_advised(), 0);

        let files = deferred.num_shard_files();
        assert!(files > 0);
        assert_eq!(deferred.trigger_deferred_prefetch(), files);
        assert!(deferred.is_prefetched());
        assert_eq!(deferred.willneed_files_advised(), files);
        assert_eq!(deferred.trigger_deferred_prefetch(), 0);
        assert_eq!(deferred.willneed_files_advised(), files);

        let mut after = vec![0u8; PLE_EMBED_DIM];
        deferred.lookup_batch_fp8(&[hist], &mut after);
        assert_eq!(after, reference);

        let eager = SsdEngramRuntime::open_from_safetensors_dir_with_policy(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert!(!eager.is_prefetch_deferred());
        assert!(eager.is_prefetched());
        assert!(eager.willneed_files_advised() >= eager.num_shard_files());

        let trim = SsdEngramRuntime::open_from_safetensors_dir_deferred(
            &dir,
            EngramCachePolicy::TrimHostRss,
        )
        .unwrap();
        assert_eq!(trim.trigger_deferred_prefetch(), 0);
        assert!(!trim.is_prefetched());
        assert_eq!(trim.willneed_files_advised(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lookup_batch_fp8_deduplicates_repeated_histories_and_parallel_matches_f32_for_large_batch() {
        let (dir, rt) = make_synthetic_runtime("dedup_parallel_fp8", 8, 64);

        const IMG_PAD: i32 = 248_056;
        let mut seq: Vec<i32> = Vec::with_capacity(96);
        for i in 0..16 {
            seq.push(100 + i);
        }
        seq.extend(std::iter::repeat_n(IMG_PAD, 48));
        seq.push(PLE_DEFAULT_EOS_TOKEN_ID);
        for i in 0..31 {
            seq.push(500 + i * 3);
        }

        let histories: Vec<&[i32]> = (1..=seq.len()).map(|end| &seq[..end]).collect();
        assert_eq!(histories.len(), 96);

        let mut out_f32 = vec![0.0_f32; histories.len() * PLE_EMBED_DIM];
        let mut out_fp8 = vec![0u8; histories.len() * PLE_EMBED_DIM];

        let stats_f32 = rt.lookup_batch_f32(&histories, &mut out_f32);
        let stats_fp8 = rt.lookup_batch_fp8(&histories, &mut out_fp8);
        assert_eq!(stats_fp8.tokens, 96);
        assert_eq!(stats_fp8.heads_looked_up, stats_f32.heads_looked_up);
        assert_eq!(stats_fp8.logical_bytes_read, 96 * PLE_EMBED_DIM);

        let scale = rt.weight_scale();
        for (i, (&raw_fp8, &expected_f32)) in out_fp8.iter().zip(out_f32.iter()).enumerate() {
            let dequant = fp8_e4m3_to_f32(raw_fp8) * scale;
            assert_eq!(dequant, expected_f32, "dedup/parallel FP8 mismatch at index {i}");
        }

        let first_triple_pad = &out_fp8[18 * PLE_EMBED_DIM..19 * PLE_EMBED_DIM];
        for b in 19..64 {
            assert_eq!(
                &out_fp8[b * PLE_EMBED_DIM..(b + 1) * PLE_EMBED_DIM],
                first_triple_pad,
                "repeated image_pad token {b} differed"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v8_retain_in_host_ram_advises_hugepages_and_small_batch_fp8_fast_path_matches_f32() {
        let (dir, mut rt) = make_synthetic_runtime("v8_hugepage_and_small_fp8", 8, 64);

        assert_eq!(rt.cache_policy(), EngramCachePolicy::TrimHostRss);
        assert_eq!(rt.advise_hugepages_for_retention(), 0);

        rt.set_cache_policy(EngramCachePolicy::RetainInHostRam);
        assert_eq!(rt.advise_hugepages_for_retention(), rt.num_shard_files());

        let rt_opened_retained = SsdEngramRuntime::open_from_safetensors_dir_with_policy(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert_eq!(
            rt_opened_retained.cache_policy(),
            EngramCachePolicy::RetainInHostRam
        );
        assert_eq!(
            rt_opened_retained.advise_hugepages_for_retention(),
            rt_opened_retained.num_shard_files()
        );
        let warmed = rt_opened_retained.warm_all_shards_sequential().unwrap();
        assert_eq!(warmed, rt_opened_retained.mapped_file_bytes() as u64);

        let eos = PLE_DEFAULT_EOS_TOKEN_ID;
        let h_a: &[i32] = &[42];
        let h_a_eos: &[i32] = &[999, eos, 42];
        let h_b: &[i32] = &[17, 42];
        let h_c: &[i32] = &[101, 17, 42];
        let h_d: &[i32] = &[202, 303, 404];
        let h_e: &[i32] = &[505, 606, 707];
        let h_f: &[i32] = &[808, 909, 1010];
        let h_g: &[i32] = &[1111, 1212, 1313];
        let h_h: &[i32] = &[1414, 1515, 1616];
        let pool: [&[i32]; 12] = [
            h_a, h_b, h_a_eos, h_c, h_b, h_d, h_e, h_a, h_f, h_g, h_c, h_h,
        ];

        let scale = rt_opened_retained.weight_scale();
        for batch_len in 0..=pool.len() {
            let batch = &pool[..batch_len];
            let mut out_f32 = vec![0.0_f32; batch_len * PLE_EMBED_DIM];
            let mut out_fp8 = vec![0u8; batch_len * PLE_EMBED_DIM];

            let stats_f32 = rt_opened_retained.lookup_batch_f32(batch, &mut out_f32);
            let stats_fp8 = rt_opened_retained.lookup_batch_fp8(batch, &mut out_fp8);
            assert_eq!(stats_fp8.tokens, batch_len);
            assert_eq!(stats_fp8.heads_looked_up, stats_f32.heads_looked_up);
            assert_eq!(stats_fp8.logical_bytes_read, batch_len * PLE_EMBED_DIM);

            for (i, (&raw_fp8, &expected_f32)) in out_fp8.iter().zip(out_f32.iter()).enumerate() {
                let dequant = fp8_e4m3_to_f32(raw_fp8) * scale;
                assert_eq!(
                    dequant, expected_f32,
                    "batch_len={batch_len} FP8/F32 mismatch at index {i}"
                );
            }
        }

        let mut out_b8 = vec![0u8; 8 * PLE_EMBED_DIM];
        rt_opened_retained.lookup_batch_fp8(&pool[..8], &mut out_b8);
        assert_eq!(
            &out_b8[0..PLE_EMBED_DIM],
            &out_b8[2 * PLE_EMBED_DIM..3 * PLE_EMBED_DIM],
            "EOS-equivalent history must match slot 0"
        );
        assert_eq!(
            &out_b8[0..PLE_EMBED_DIM],
            &out_b8[7 * PLE_EMBED_DIM..8 * PLE_EMBED_DIM],
            "duplicate history at slot 7 must match slot 0"
        );
        assert_eq!(
            &out_b8[PLE_EMBED_DIM..2 * PLE_EMBED_DIM],
            &out_b8[4 * PLE_EMBED_DIM..5 * PLE_EMBED_DIM],
            "duplicate history at slot 4 must match slot 1"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v9_parallel_engram_warmer_and_retain_policy_auto_selects_threads() {
        use crate::flat_image::FlatLoadMode;

        assert_eq!(recommended_engram_warm_threads(FlatLoadMode::Direct), 16);
        assert_eq!(recommended_engram_warm_threads(FlatLoadMode::Warm), 16);
        assert_eq!(recommended_engram_warm_threads(FlatLoadMode::Auto), 16);
        assert_eq!(recommended_engram_warm_threads(FlatLoadMode::Network), 8);

        let (dir, _rt_default) = make_synthetic_runtime("v9_parallel_warm", 16, 1024);
        let rt = SsdEngramRuntime::open_from_safetensors_dir_with_policy(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert_eq!(rt.cache_policy(), EngramCachePolicy::RetainInHostRam);

        let hist = &[11, 22, 33];
        let mut before = vec![0u8; PLE_EMBED_DIM];
        rt.lookup_batch_fp8(&[hist], &mut before);

        let expected = rt.mapped_file_bytes();
        assert!(expected >= rt.total_table_bytes());

        assert_eq!(rt.warm_all_shards_parallel(16).unwrap(), expected);
        assert_eq!(rt.warm_all_shards_parallel(4).unwrap(), expected);
        assert_eq!(rt.warm_all_shards_parallel(1).unwrap(), expected);
        assert_eq!(rt.warm_all_shards_parallel(0).unwrap(), expected);

        assert_eq!(rt.warm_all_shards_auto().unwrap(), expected as u64);
        assert_eq!(rt.warm_all_shards_sequential().unwrap(), expected as u64);

        let mut after = vec![0u8; PLE_EMBED_DIM];
        rt.lookup_batch_fp8(&[hist], &mut after);
        assert_eq!(before, after);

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

    #[test]
    #[ignore = "requires live 44 GB Qwen4-35B-A3B-NVFP4 checkpoint on node-1"]
    fn gb10_live_20gb_ssd_engram_benchmark() {
        let default_dir = "./models/Qwen4-35B-A3B-NVFP4";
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

    #[test]
    fn pause_warmup_holds_background_warming_until_resumed() {
        use std::time::Duration;

        let (dir, _rt_default) = make_synthetic_runtime("pause_warmup", 16, 1024);
        let rt = SsdEngramRuntime::open_from_safetensors_dir_with_policy(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        let expected = rt.mapped_file_bytes() as u64;
        assert!(!rt.is_warmup_paused());

        rt.pause_warmup(true);
        assert!(rt.is_warmup_paused());
        std::thread::scope(|scope| {
            let warm = scope.spawn(|| rt.warm_all_shards_sequential());
            std::thread::sleep(Duration::from_millis(200));
            assert!(
                !warm.is_finished(),
                "warmup must not run while foreground prefill holds the pause"
            );
            rt.pause_warmup(false);
            assert!(!rt.is_warmup_paused());
            assert_eq!(warm.join().unwrap().unwrap(), expected);
        });

        assert_eq!(rt.warm_all_shards_parallel(4).unwrap() as u64, expected);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_host_rss_never_warms_into_ram_and_ats_layout_matches_cpu_lookup() {
        let (dir, rt_trim) = make_synthetic_runtime("ats_and_trim", 8, 256);
        assert_eq!(rt_trim.cache_policy(), EngramCachePolicy::TrimHostRss);
        assert_eq!(rt_trim.warm_all_shards_parallel(4).unwrap(), 0);

        let rt_retain = SsdEngramRuntime::open_from_safetensors_dir_deferred(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert_eq!(rt_retain.cache_policy(), EngramCachePolicy::RetainInHostRam);
        let warmed = rt_retain.warm_all_shards_parallel(4).unwrap();
        assert_eq!(warmed, rt_retain.mapped_file_bytes());

        let layout = rt_retain.ats_table_layout();
        let history = &[42, 7, 999];
        let triple = SsdEngramRuntime::normalized_ngram_triple(history);
        let mut expected = vec![0.0f32; PLE_EMBED_DIM];
        rt_retain.lookup_batch_f32(&[history], &mut expected);

        let bigram = (i64::from(triple[0]).wrapping_mul(layout.layer_multipliers[0]))
            ^ (i64::from(triple[1]).wrapping_mul(layout.layer_multipliers[1]));
        let trigram = bigram ^ (i64::from(triple[2]).wrapping_mul(layout.layer_multipliers[2]));
        for h in 0..PLE_NUM_HEADS {
            let mix = if h < PLE_HEADS_PER_NGRAM { bigram } else { trigram };
            let local_row = mix.rem_euclid(layout.head_vocabs[h]) as u64;
            let global_row = (layout.head_offsets[h] as u64 + local_row).min(layout.total_rows - 1);
            let shard_idx = (global_row / layout.rows_per_shard) as usize;
            let row_in_shard = (global_row % layout.rows_per_shard) as usize;
            let ptr = (layout.shard_base_ptrs[shard_idx] + (row_in_shard * PLE_HEAD_DIM) as u64)
                as *const u8;
            let bytes = unsafe { std::slice::from_raw_parts(ptr, PLE_HEAD_DIM) };
            for d in 0..PLE_HEAD_DIM {
                let got = fp8_e4m3_to_f32(bytes[d]) * layout.weight_scale;
                assert_eq!(got.to_bits(), expected[h * PLE_HEAD_DIM + d].to_bits());
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vram_resident_shard_upload_matches_cpu_lookup_bit_for_bit() {
        let (dir, rt) = make_synthetic_runtime("vram_ple_parity", 8, 256);
        assert_eq!(rt.num_shards(), 8);
        assert_eq!(rt.total_table_bytes(), 8 * 256 * PLE_HEAD_DIM);

        let vram_copies: Vec<Vec<u8>> = (0..rt.num_shards())
            .map(|i| rt.shard_bytes(i).expect("shard slice").to_vec())
            .collect();
        assert!(rt.shard_bytes(rt.num_shards()).is_none());

        let layout = rt.ats_table_layout();
        let histories: [&[i32]; 3] = [&[11, 22, 33], &[999, 4], &[0, 1, 2, 3, 4]];
        let mut cpu_out = vec![0.0f32; histories.len() * PLE_EMBED_DIM];
        rt.lookup_batch_f32(&histories, &mut cpu_out);

        for (b, hist) in histories.iter().enumerate() {
            let triple = SsdEngramRuntime::normalized_ngram_triple(hist);
            let bigram = (i64::from(triple[0]).wrapping_mul(layout.layer_multipliers[0]))
                ^ (i64::from(triple[1]).wrapping_mul(layout.layer_multipliers[1]));
            let trigram = bigram ^ (i64::from(triple[2]).wrapping_mul(layout.layer_multipliers[2]));
            for h in 0..PLE_NUM_HEADS {
                let mix = if h < PLE_HEADS_PER_NGRAM { bigram } else { trigram };
                let local_row = mix.rem_euclid(layout.head_vocabs[h]) as u64;
                let global_row =
                    (layout.head_offsets[h] as u64 + local_row).min(layout.total_rows - 1);
                let shard_idx = (global_row / layout.rows_per_shard) as usize;
                let row_in_shard = (global_row % layout.rows_per_shard) as usize;
                let row = &vram_copies[shard_idx]
                    [row_in_shard * PLE_HEAD_DIM..(row_in_shard + 1) * PLE_HEAD_DIM];
                for d in 0..PLE_HEAD_DIM {
                    let got = fp8_e4m3_to_f32(row[d]) * layout.weight_scale;
                    let want = cpu_out[b * PLE_EMBED_DIM + h * PLE_HEAD_DIM + d];
                    assert_eq!(got.to_bits(), want.to_bits());
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shard_file_spans_match_mapped_shard_bytes_bit_for_bit() {
        use std::io::{Read, Seek, SeekFrom};
        let (dir, rt) = make_synthetic_runtime("vram_ple_spans", 4, 128);
        let spans = rt.shard_file_spans();
        assert_eq!(spans.len(), rt.num_shards());
        for (i, (path, offset, len)) in spans.into_iter().enumerate() {
            let expected = rt.shard_bytes(i).expect("shard slice");
            assert_eq!(len, expected.len());
            let mut f = File::open(&path).expect("open shard file");
            f.seek(SeekFrom::Start(offset)).expect("seek shard");
            let mut buf = vec![0u8; len];
            f.read_exact(&mut buf).expect("read shard");
            assert_eq!(buf.as_slice(), expected);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_heads_per_ngram_reuses_qwen4_core_and_bucket_index_matches_rem_euclid() {
        assert_eq!(PLE_HEADS_PER_NGRAM, qwen4_core::HEADS_PER_NGRAM);
        let vocabs = [1i64, 2, 8, 1024, 17, 1_000_003];
        let mixes = [
            i64::MIN,
            i64::MIN + 1,
            -1025,
            -17,
            -1,
            0,
            1,
            7,
            16,
            17,
            1024,
            1_000_003,
            i64::MAX - 1,
            i64::MAX,
        ];
        for &vocab in &vocabs {
            for &mix in &mixes {
                assert_eq!(
                    ple_bucket_index(mix, vocab),
                    mix.rem_euclid(vocab) as usize,
                    "mismatch for mix={mix}, vocab={vocab}"
                );
            }
        }
    }
}
