//! Live SSD-backed multi-shard PLE/Engram n-gram embedding runtime for `Qwen4-35B-A3B-NVFP4`.
//!
//! Keeps the full 20.48 GB FP8 E4M3 table (`128` shards x `[1_250_028, 128]`) mapped directly
//! from the checkpoint `.safetensors` files on NVMe SSD with zero RAM table copies, supports
//! `posix_fadvise(POSIX_FADV_WILLNEED)` asynchronous page prefetching before Layer 0, performs
//! live 16-head n-gram lookup + FP8 E4M3 dequantization, and bounds host `VmRSS` via 1 GiB sliced
//! `madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)` trimming.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Context;

use memmap2::Mmap;
use qwen4_core::DType;
use serde::Deserialize;

use crate::WeightsError;
use crate::engram::{DEFAULT_TRIM_SLICE_BYTES, OS_PAGE_SIZE};
use crate::flat_image::{FlatLoadMode, detect_flat_load_mode};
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

/// Host virtual-address table layout exported for GB10 GPU-direct ATS (Address Translation
/// Services) gather + FP8->F32 dequantization over resident `mmap(MAP_SHARED)` Engram shards.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramAtsTableLayout {
    /// Virtual base pointer (`mapped.mmap.as_ptr() + desc.byte_offset`) per logical shard.
    pub shard_base_ptrs: Vec<u64>,
    pub layer_multipliers: [i64; PLE_NGRAM_SIZE],
    pub head_offsets: [i64; PLE_NUM_HEADS],
    pub head_vocabs: [i64; PLE_NUM_HEADS],
    pub rows_per_shard: u64,
    pub total_rows: u64,
    pub weight_scale: f32,
}

/// Telemetry returned by `SsdEngramRuntime::lookup_batch_f32` and `lookup_batch_fp8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramBatchStats {
    pub tokens: usize,
    pub heads_looked_up: usize,
    pub logical_bytes_read: usize,
    pub elapsed_us: u64,
}

/// Host page-cache retention policy for the 20.48 GB SSD-backed Engram embedding table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngramCachePolicy {
    /// Actively trim mapped pages (`madvise`/`posix_fadvise` `DONTNEED`) so host `VmRSS` stays
    /// bounded on unified-memory hosts like NVIDIA GB10.
    TrimHostRss,
    /// Retain hot Engram pages in dedicated host DDR5 RAM with zero trim syscalls (discrete
    /// RTX 5090 servers with separate host RAM).
    RetainInHostRam,
}

impl EngramCachePolicy {
    /// Selects the appropriate retention policy for a [`qwen4_core::HardwareProfile`].
    pub fn from_profile(profile: &qwen4_core::HardwareProfile) -> Self {
        if profile.trim_engram_page_cache {
            Self::TrimHostRss
        } else {
            Self::RetainInHostRam
        }
    }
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

/// Sequential chunk size (`16 MiB`) used by Engram page-cache warmers.
const WARM_SEQUENTIAL_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Maximum parallel worker threads used when warming Engram shards from local NVMe.
const WARM_PARALLEL_MAX_THREADS: usize = 16;
/// Linux kernel 5.14+ `madvise` verb that faults read-only page-table entries (`PTE`s) for a
/// mapped file range in bulk without copying bytes into userspace.
#[cfg(target_os = "linux")]
const MADV_POPULATE_READ: libc::c_int = 22;
/// Poll interval while [`SsdEngramRuntime::pause_warmup`] holds warming (`2 ms` resume latency).
const WARM_PAUSE_POLL: std::time::Duration = std::time::Duration::from_millis(2);
/// Maximum batch size for the zero-allocation stack-dedup fast path in `lookup_batch_fp8`
/// (covers every decode/verify step `B = 2..=8` with zero heap allocations and zero hashing).
const SMALL_FP8_BATCH_FAST_PATH: usize = 8;
/// Minimum batch size to parallelize unique FP8 Engram lookups across scoped CPU threads.
const PARALLEL_FP8_LOOKUP_THRESHOLD: usize = 32;

/// Returns the optimal number of Engram warmer threads for a detected [`FlatLoadMode`]:
/// `8` parallel readers on network/FUSE filesystems (MooseFS / Cloud network volumes), matching
/// the 8-reader parallel FUSE loader that doubled load throughput, and `16` parallel workers on
/// local NVMe/warm storage to saturate 30+ GB/s PCIe SSDs.
pub fn recommended_engram_warm_threads(mode: FlatLoadMode) -> usize {
    match mode {
        FlatLoadMode::Network => 8,
        FlatLoadMode::Direct | FlatLoadMode::Warm | FlatLoadMode::Auto => WARM_PARALLEL_MAX_THREADS,
    }
}

#[derive(Debug)]
struct MappedShardFile {
    path: PathBuf,
    #[cfg(target_os = "linux")]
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
    cache_policy: EngramCachePolicy,
    /// `true` when bulk `POSIX_FADV_WILLNEED` was held back at open so it does not compete with
    /// the `.q4bin` weight load for the same disk; [`Self::trigger_deferred_prefetch`] fires it.
    prefetch_deferred: bool,
    prefetched: AtomicBool,
    willneed_files_advised: AtomicUsize,
    /// Set by [`Self::pause_warmup`]; warmers stop between slices until it clears.
    warmup_paused: AtomicBool,
}

impl SsdEngramRuntime {
    /// Opens ONLY the `.safetensors` files containing the `ple_embedding.*` metadata and
    /// `shard_{0..N-1}.weight` tensors in parallel via `std::thread::scope`, keeping the entire
    /// FP8 table mapped on SSD with zero RAM copies under [`EngramCachePolicy::TrimHostRss`].
    ///
    /// When `model.safetensors.index.json` is present (standard HuggingFace checkpoint layout),
    /// unrelated shards (`model-00007..00011`) are never opened, and files holding only the 4 tiny
    /// metadata tensors (`model-00006`) are read via `File::read_exact` without creating an `mmap`.
    pub fn open_from_safetensors_dir(model_dir: &Path) -> Result<Self, WeightsError> {
        Self::open_from_safetensors_dir_with_policy(model_dir, EngramCachePolicy::TrimHostRss)
    }

    /// Opens the Engram shards from `model_dir` with an explicit [`EngramCachePolicy`].
    ///
    /// - Under [`EngramCachePolicy::TrimHostRss`], advises `MADV_RANDOM` + `POSIX_FADV_RANDOM` so
    ///   random 128-byte lookups never trigger FUSE/MooseFS readahead amplification.
    /// - Under [`EngramCachePolicy::RetainInHostRam`], omits `MADV_RANDOM` / `POSIX_FADV_RANDOM`
    ///   (which fight kernel readahead during warming) and instead advises `MADV_HUGEPAGE` +
    ///   `POSIX_FADV_WILLNEED` so the 20.48 GB table warms rapidly into 2 MiB transparent hugepages.
    pub fn open_from_safetensors_dir_with_policy(
        model_dir: &Path,
        policy: EngramCachePolicy,
    ) -> Result<Self, WeightsError> {
        Self::open_inner(model_dir, policy, false)
    }

    /// Opens and mmaps the Engram shards like [`Self::open_from_safetensors_dir_with_policy`] but
    /// issues ZERO `POSIX_FADV_WILLNEED`, so a cold boot does not make 20.48 GB of Engram
    /// readahead fight the 22 GB `.q4bin` load on the same disk. Call
    /// [`Self::trigger_deferred_prefetch`] once the weights are resident on the GPU.
    pub fn open_from_safetensors_dir_deferred(
        model_dir: &Path,
        policy: EngramCachePolicy,
    ) -> Result<Self, WeightsError> {
        Self::open_inner(model_dir, policy, true)
    }

    fn open_inner(
        model_dir: &Path,
        policy: EngramCachePolicy,
        defer_prefetch: bool,
    ) -> Result<Self, WeightsError> {
        let fire_willneed = !defer_prefetch;
        let candidate_paths = discover_ple_safetensors_files(model_dir)?;

        let parsed_results: Vec<Result<ParsedCandidateFile, WeightsError>> =
            if candidate_paths.len() <= 1 {
                candidate_paths
                    .iter()
                    .map(|p| open_and_parse_candidate_file(p, policy, fire_willneed))
                    .collect()
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = candidate_paths
                        .iter()
                        .map(|path| {
                            scope.spawn(move || {
                                qwen4_core::thread_affinity::restore_service_cpus();
                                open_and_parse_candidate_file(path, policy, fire_willneed)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("Engram shard open thread panicked"))
                        .collect()
                })
            };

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

        let willneed_issued = if fire_willneed && policy == EngramCachePolicy::RetainInHostRam {
            shard_files.len()
        } else {
            0
        };
        Ok(Self {
            shard_files,
            weight_scale,
            layer_multipliers,
            ngram_heads_offsets,
            ngram_heads_vocab_sizes,
            shards,
            rows_per_shard,
            total_rows,
            cache_policy: policy,
            prefetch_deferred: defer_prefetch,
            prefetched: AtomicBool::new(willneed_issued > 0),
            willneed_files_advised: AtomicUsize::new(willneed_issued),
            warmup_paused: AtomicBool::new(false),
        })
    }

    /// Configures the host page-cache retention policy (builder pattern).
    ///
    /// On Linux, enabling [`EngramCachePolicy::RetainInHostRam`] advises `MADV_HUGEPAGE`
    /// (best-effort) across all mapped shard files so the 20.48 GB table uses 2 MiB transparent
    /// hugepages instead of 4 KiB pages.
    pub fn with_cache_policy(mut self, policy: EngramCachePolicy) -> Self {
        self.set_cache_policy(policy);
        self
    }

    /// Updates the host page-cache retention policy in place, advising `MADV_HUGEPAGE` on Linux
    /// when [`EngramCachePolicy::RetainInHostRam`] is selected.
    pub fn set_cache_policy(&mut self, policy: EngramCachePolicy) {
        self.cache_policy = policy;
        self.prefetch_deferred = false;
        let _ = self.advise_hugepages_for_retention();
    }

    /// Builder variant of [`Self::set_cache_policy`] that advises only `MADV_HUGEPAGE` and holds
    /// back the bulk `POSIX_FADV_WILLNEED` until [`Self::trigger_deferred_prefetch`].
    pub fn with_deferred_cache_policy(mut self, policy: EngramCachePolicy) -> Self {
        self.cache_policy = policy;
        self.prefetch_deferred = true;
        if policy == EngramCachePolicy::RetainInHostRam {
            for mapped in &self.shard_files {
                advise_mmap_hugepage(&mapped.mmap);
            }
        }
        self
    }

    /// Fires the held-back `POSIX_FADV_WILLNEED` across every mapped shard file. Intended to run
    /// once the `.q4bin` weights are fully on the GPU, so Engram readahead gets the disk to itself.
    ///
    /// Returns the number of shard files advised: `0` under [`EngramCachePolicy::TrimHostRss`]
    /// (random lookups must not warm the whole table) and `0` on every call after the first.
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

    /// `true` when the runtime was opened (or reconfigured) with deferred bulk prefetch.
    pub fn is_prefetch_deferred(&self) -> bool {
        self.prefetch_deferred
    }

    /// `true` once bulk `POSIX_FADV_WILLNEED` has been issued for the shard files.
    pub fn is_prefetched(&self) -> bool {
        self.prefetched.load(Ordering::Acquire)
    }

    /// Cumulative number of shard files that received a bulk `POSIX_FADV_WILLNEED` hint.
    pub fn willneed_files_advised(&self) -> usize {
        self.willneed_files_advised.load(Ordering::Acquire)
    }

    /// Advises `MADV_HUGEPAGE` + `POSIX_FADV_WILLNEED` on Linux (best-effort, ignoring non-fatal
    /// errors) for every mapped Engram shard file when [`EngramCachePolicy::RetainInHostRam`] is
    /// active.
    ///
    /// Returns the number of mapped shard files advised (`0` when [`EngramCachePolicy::TrimHostRss`]).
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

    /// Returns the active host page-cache retention policy.
    pub fn cache_policy(&self) -> EngramCachePolicy {
        self.cache_policy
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
    /// When `self.cache_policy == EngramCachePolicy::RetainInHostRam`, returns `0` immediately
    /// without issuing blocking `posix_fadvise` syscalls.
    pub fn prefetch_for_tokens(&self, token_histories: &[&[i32]]) -> usize {
        self.prefetch_for_tokens_with_policy(token_histories, self.cache_policy)
    }

    /// Policy-explicit variant of [`Self::prefetch_for_tokens`]. Returns `0` immediately when
    /// `policy == EngramCachePolicy::RetainInHostRam`.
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

    /// Warms every mapped Engram shard file into host DDR5 page cache. Despite the historical
    /// name this is a parallel scan (delegates to [`Self::warm_all_shards_auto`]):
    /// - Local NVMe / warm storage: up to 16 parallel `pread` workers over 16 MiB chunks (~0.70 s
    ///   for 20.48 GB on 30+ GB/s NVMe).
    /// - Network / FUSE storage (MooseFS / Cloud network volumes): 8 parallel `pread` workers
    ///   over 16 MiB chunks, matching the 8-reader parallel FUSE loader.
    ///
    /// Workers stop between 4 MiB slices while [`Self::pause_warmup`] is set.
    pub fn warm_all_shards_sequential(&self) -> anyhow::Result<u64> {
        self.warm_all_shards_auto()
    }

    /// Pauses (`true`) or resumes (`false`) background shard warming. Warmers finish the slice in
    /// flight, then wait, so foreground prefill reads do not queue behind bulk warm reads on a
    /// shared network mount.
    pub fn pause_warmup(&self, paused: bool) {
        self.warmup_paused.store(paused, Ordering::Release);
    }

    /// Returns `true` while [`Self::pause_warmup`] holds background warming.
    pub fn is_warmup_paused(&self) -> bool {
        self.warmup_paused.load(Ordering::Acquire)
    }

    fn wait_while_warmup_paused(&self) {
        while self.is_warmup_paused() {
            std::thread::sleep(WARM_PAUSE_POLL);
        }
    }

    /// Auto-selects parallel NVMe warming (`16` threads) vs parallel network warming (`8` threads
    /// on MooseFS/NFS/FUSE) by inspecting the first shard's backing filesystem via
    /// [`detect_flat_load_mode`].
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
            strategy = if threads <= 1 { "single-stream" } else { "parallel-pread" },
            shard_files = self.shard_files.len(),
            "SSD Engram page-cache warmup starting"
        );
        if threads <= 1 {
            self.warm_all_shards_single_stream()
        } else {
            self.warm_all_shards_parallel(threads).map(|n| n as u64)
        }
    }

    /// Exports host virtual base pointers and n-gram hash metadata for GPU-direct ATS gather on
    /// unified-memory SoCs (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES=1`)
    /// after `warm_all_shards_parallel` has populated all `mmap` PTEs.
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

    /// Number of logical FP8 Engram shards.
    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Raw mapped FP8 byte slice of logical shard `shard_idx` for direct GPU VRAM upload
    /// (allowing `>= 80 GiB` discrete GPUs to host the entire PLE table in GDDR7 and release
    /// host page cache via [`Self::trim_page_cache`]).
    pub fn shard_bytes(&self, shard_idx: usize) -> Option<&[u8]> {
        let desc = self.shards.get(shard_idx)?;
        let file = self.shard_files.get(desc.shard_file_idx)?;
        let len = desc.rows.checked_mul(desc.dim)?;
        let end = desc.byte_offset.checked_add(len)?;
        file.mmap.get(desc.byte_offset..end)
    }

    /// File path, exact byte offset, and byte length of every logical FP8 Engram shard, enabling
    /// parallel `O_DIRECT` + pinned-ring async DMA into GPU VRAM without faulting 19+ GiB into
    /// process RSS via `mmap`.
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

    /// Normalizes a token history slice into `[tok_t, prev1, prev2]` with EOS boundary padding,
    /// matching [`Self::compute_head_rows`] and the GPU ATS gather kernel byte-for-byte.
    #[inline]
    pub fn normalized_ngram_triple(history: &[i32]) -> [i32; PLE_NGRAM_SIZE] {
        let [prev2, prev1, tok_t] = normalized_ngram_key(history, PLE_DEFAULT_EOS_TOKEN_ID);
        [tok_t, prev1, prev2]
    }

    /// Warms every mapped Engram shard file into host RAM AND populates the process's `mmap` PTEs
    /// directly in parallel across `num_threads.clamp(1, 16)` workers, eliminating post-warm minor
    /// page faults and preparing the table for GB10 GPU-direct ATS gather.
    ///
    /// Hard product rule: under [`EngramCachePolicy::TrimHostRss`] (`< 32 GiB` hosts), refuses to
    /// retain/populate the 20.48 GB table into host RAM and returns `Ok(0)`.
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
                    // SAFETY: `slice` is a valid read-only `mmap` slice owned by `self.shard_files`.
                    // `MADV_POPULATE_READ` prefaults read-only page-table entries directly.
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
                        // SAFETY: `pos < slice.len()` and `slice` is a live read-only mmap.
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

    fn warm_all_shards_single_stream(&self) -> anyhow::Result<u64> {
        let _ = self.advise_hugepages_for_retention();

        let max_file_len = self
            .shard_files
            .iter()
            .map(|f| f.mmap.len())
            .max()
            .unwrap_or(0);
        if max_file_len == 0 {
            return Ok(0);
        }
        let buf_len = max_file_len.min(WARM_SEQUENTIAL_CHUNK_BYTES);
        let mut scratch = vec![0u8; buf_len];
        let mut total_bytes = 0u64;

        for mapped in &self.shard_files {
            let mut reader = File::open(&mapped.path).with_context(|| {
                format!("failed to open Engram shard {} for warming", mapped.path.display())
            })?;

            #[cfg(target_os = "linux")]
            {
                // SAFETY: Valid open read-only FD; advise sequential read-ahead during warm scan.
                unsafe {
                    let _ = libc::posix_fadvise(
                        reader.as_raw_fd(),
                        0,
                        0,
                        libc::POSIX_FADV_SEQUENTIAL,
                    );
                }
            }

            let read_res: anyhow::Result<u64> = (|| {
                let mut shard_bytes = 0u64;
                loop {
                    self.wait_while_warmup_paused();
                    let n = reader.read(&mut scratch).with_context(|| {
                        format!(
                            "sequential read failed while warming Engram shard {}",
                            mapped.path.display()
                        )
                    })?;
                    if n == 0 {
                        break;
                    }
                    shard_bytes = shard_bytes.saturating_add(n as u64);
                }
                Ok(shard_bytes)
            })();

            // Restore random-access hints only under TrimHostRss; RetainInHostRam keeps
            // MADV_HUGEPAGE + WILLNEED without fighting readahead.
            if self.cache_policy == EngramCachePolicy::TrimHostRss {
                #[cfg(target_os = "linux")]
                {
                    unsafe {
                        let _ = libc::posix_fadvise(
                            reader.as_raw_fd(),
                            0,
                            0,
                            libc::POSIX_FADV_RANDOM,
                        );
                        let _ = libc::posix_fadvise(
                            mapped.file.as_raw_fd(),
                            0,
                            0,
                            libc::POSIX_FADV_RANDOM,
                        );
                    }
                }
                advise_mmap_random(&mapped.mmap);
            }

            total_bytes = total_bytes.saturating_add(read_res?);
        }

        Ok(total_bytes)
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

    /// Performs live 16-head SSD lookup returning raw FP8 E4M3 bytes directly into `out_fp8`
    /// (`[B, 2048]` bytes = 2 KiB/token, 4x smaller PCIe transfer than F32 so GPU dequantizes
    /// inside Layer 1).
    ///
    /// Deduplicates identical normalized `(prev2, prev1, tok_t)` n-gram histories (e.g., long
    /// `<|image_pad|>` runs on multi-photo vision requests) and parallelizes unique lookups across
    /// `std::thread::scope` when `token_histories.len() >= 32`.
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

        // Fast path for B = 1 decode steps (zero HashMap or thread-spawn overhead).
        if tokens == 1 {
            self.copy_single_token_fp8(token_histories[0], &mut out_fp8[..PLE_EMBED_DIM]);
        } else if tokens <= SMALL_FP8_BATCH_FAST_PATH {
            // Zero-allocation stack-dedup fast path for decode/verify steps (B = 2..=8).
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
            // 1. Deduplicate identical normalized `(prev2, prev1, tok_t)` n-gram keys.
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

            // 2. Resolve unique histories across the dedicated P-core worker pool when batch >= 32,
            //    so workers never inherit single-core GPU-worker affinity or pay thread-spawn latency.
            if tokens >= PARALLEL_FP8_LOOKUP_THRESHOLD && unique_indices.len() > 1 {
                let out_base = out_fp8.as_mut_ptr() as usize;
                let pool = qwen4_core::thread_affinity::p_core_pool();
                let workers = pool.worker_count().min(8).min(unique_indices.len()).max(1);
                let chunk = unique_indices.len().div_ceil(workers);
                let parts: Vec<&[usize]> = unique_indices.chunks(chunk).collect();
                pool.parallel_for(parts.len(), |part_idx| {
                    qwen4_core::thread_affinity::restore_service_cpus();
                    for &b in parts[part_idx] {
                        // SAFETY: Every `b` in `unique_indices` is strictly distinct and
                        // `< tokens`, so `[b * PLE_EMBED_DIM .. (b + 1) * PLE_EMBED_DIM)`
                        // is disjoint across all worker threads and within `out_fp8`.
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

            // 3. Replicate deduplicated rows from L1/L2 cache instead of re-reading SSD shards.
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

    /// Conditionally trims mapped Engram pages according to `policy`.
    ///
    /// Under [`EngramCachePolicy::RetainInHostRam`] (RTX 5090 servers with dedicated host DDR5
    /// RAM), returns `Ok(0)` immediately with zero syscalls.
    pub fn maybe_trim_page_cache(&self, policy: EngramCachePolicy) -> Result<usize, WeightsError> {
        match policy {
            EngramCachePolicy::TrimHostRss => self.trim_page_cache(),
            EngramCachePolicy::RetainInHostRam => Ok(0),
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
        // SAFETY: Valid open read-only FD; advise asynchronous page-cache readahead.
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
            // SAFETY: `mmap.as_ptr()` and `mmap.len()` cover the valid mapped region.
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
            // SAFETY: `mmap.as_ptr()` and `mmap.len()` cover the valid mapped region.
            // Best-effort transparent hugepage advice; non-fatal errors are ignored.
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

fn open_and_parse_candidate_file(
    path: &Path,
    policy: EngramCachePolicy,
    fire_willneed: bool,
) -> Result<ParsedCandidateFile, WeightsError> {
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
        weight_scale = Some(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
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

    let mapped = if !file_shards.is_empty() {
        // SAFETY: Safetensors checkpoint files are immutable read-only weight files.
        let mmap = unsafe { Mmap::map(&file)? };
        match policy {
            EngramCachePolicy::TrimHostRss => {
                advise_mmap_random(&mmap);
                #[cfg(target_os = "linux")]
                {
                    // SAFETY: Valid open read-only FD; disable kernel/FUSE readahead amplification
                    // on random 128-byte Engram lookups.
                    unsafe {
                        let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
                    }
                }
            }
            // Keep kernel readahead enabled (no RANDOM) so warming is not fought.
            EngramCachePolicy::RetainInHostRam => advise_mmap_hugepage(&mmap),
        }
        let mapped = MappedShardFile {
            path: path.to_path_buf(),
            #[cfg(target_os = "linux")]
            file,
            mmap,
        };
        if fire_willneed && policy == EngramCachePolicy::RetainInHostRam {
            fadvise_willneed(&mapped);
        }
        Some(mapped)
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

    #[test]
    fn retain_in_host_ram_skips_prefetch_and_warm_all_shards_reads_full_mapped_bytes() {
        let (dir, rt) = make_synthetic_runtime("warm_and_policy", 8, 64);
        let hist = &[11, 22, 33];

        // Default policy is TrimHostRss so prefetch returns unique pages > 0.
        assert_eq!(rt.cache_policy(), EngramCachePolicy::TrimHostRss);
        assert!(rt.prefetch_for_tokens(&[hist]) > 0);
        assert_eq!(
            rt.prefetch_for_tokens_with_policy(&[hist], EngramCachePolicy::RetainInHostRam),
            0
        );

        // Switching to RetainInHostRam skips prefetch completely (returns 0 immediately).
        let rt_retained = rt.with_cache_policy(EngramCachePolicy::RetainInHostRam);
        assert_eq!(rt_retained.cache_policy(), EngramCachePolicy::RetainInHostRam);
        assert_eq!(rt_retained.prefetch_for_tokens(&[hist]), 0);

        // Sequential DDR5 warmer reads every byte of every mapped shard file cleanly and leaves
        // subsequent lookups bit-exact.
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

        // Deferred open: mmaps every shard file but issues ZERO `POSIX_FADV_WILLNEED`.
        let deferred = SsdEngramRuntime::open_from_safetensors_dir_deferred(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert_eq!(deferred.cache_policy(), EngramCachePolicy::RetainInHostRam);
        assert!(deferred.is_prefetch_deferred());
        assert!(!deferred.is_prefetched());
        assert_eq!(deferred.willneed_files_advised(), 0);

        // Builder variant on an already-open runtime also defers.
        let deferred_builder = rt.with_deferred_cache_policy(EngramCachePolicy::RetainInHostRam);
        assert!(deferred_builder.is_prefetch_deferred());
        assert!(!deferred_builder.is_prefetched());
        assert_eq!(deferred_builder.willneed_files_advised(), 0);

        // Trigger (after `.q4bin` is on the GPU) advises every shard file exactly once.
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

        // Eager RetainInHostRam open keeps the old behavior: WILLNEED fires during open.
        let eager = SsdEngramRuntime::open_from_safetensors_dir_with_policy(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert!(!eager.is_prefetch_deferred());
        assert!(eager.is_prefetched());
        assert!(eager.willneed_files_advised() >= eager.num_shard_files());

        // TrimHostRss never bulk-prefetches, even when triggered.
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

        // Simulate a 96-token multimodal prefill with a long run of repeated `<|image_pad|>` tokens
        // interleaved with distinct text tokens and EOS boundaries (exercises both dedup & >=32 parallel).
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

        // Verify all repeated `(IMG_PAD, IMG_PAD, IMG_PAD)` tokens produced identical 2048-byte rows.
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

        // 1. Hugepage advice activates only when RetainInHostRam is set.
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

        // 2. Small-batch zero-allocation stack dedup fast path (B = 0..=8) and boundary B = 9..=12
        //    match lookup_batch_f32 bit-for-bit, including duplicate & EOS-equivalent histories.
        let eos = PLE_DEFAULT_EOS_TOKEN_ID;
        let h_a: &[i32] = &[42];
        let h_a_eos: &[i32] = &[999, eos, 42]; // normalizes identically to h_a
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

        // Verify exact deduplication of EOS-equivalent & repeated rows inside B = 8 fast path.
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

        // Create a multi-file synthetic Engram table (~2 MiB across 2 mapped shard files).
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

        // Parallel warmer with 16 threads, 4 threads, 1 thread, and 0 (clamped) all warm exact bytes.
        assert_eq!(rt.warm_all_shards_parallel(16).unwrap(), expected);
        assert_eq!(rt.warm_all_shards_parallel(4).unwrap(), expected);
        assert_eq!(rt.warm_all_shards_parallel(1).unwrap(), expected);
        assert_eq!(rt.warm_all_shards_parallel(0).unwrap(), expected);

        // Auto warmer and backward-compatible warm_all_shards_sequential both warm exact bytes.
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

    /// Live hardware verification against the real 20.48 GB `Qwen4-35B-A3B-NVFP4` checkpoint
    /// on `node-1` (run with `cargo test -p qwen4-weights --release -- --ignored --nocapture`).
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

        // Unpaused runtime warms immediately with exact byte counts on every strategy.
        assert_eq!(rt.warm_all_shards_parallel(4).unwrap() as u64, expected);
        assert_eq!(rt.warm_all_shards_single_stream().unwrap(), expected);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_host_rss_never_warms_into_ram_and_ats_layout_matches_cpu_lookup() {
        let (dir, rt_trim) = make_synthetic_runtime("ats_and_trim", 8, 256);
        assert_eq!(rt_trim.cache_policy(), EngramCachePolicy::TrimHostRss);
        // Hard <32 GiB SSD rule: TrimHostRss refuses bulk RAM warming.
        assert_eq!(rt_trim.warm_all_shards_parallel(4).unwrap(), 0);

        let rt_retain = SsdEngramRuntime::open_from_safetensors_dir_deferred(
            &dir,
            EngramCachePolicy::RetainInHostRam,
        )
        .unwrap();
        assert_eq!(rt_retain.cache_policy(), EngramCachePolicy::RetainInHostRam);
        let warmed = rt_retain.warm_all_shards_parallel(4).unwrap();
        assert_eq!(warmed, rt_retain.mapped_file_bytes());

        // Emulate the GPU ATS kernel's exact address calculation using `ats_table_layout()` and
        // confirm 0 mismatches against `lookup_batch_f32`.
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
            // SAFETY: `rt_retain` keeps the mmap alive for the duration of this test.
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

        // Simulate uploading every logical shard into independent GPU VRAM allocations and
        // gathering via `shard_base_ptrs` exactly as `engram_gather_dequant_dual_f32_fp16_v35_sm120` does.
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
}
