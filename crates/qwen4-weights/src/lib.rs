// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Selective safetensors loader, horizontal weight fusion, NVFP4 packing, and SSD-backed Engram mmap.

pub mod engram;
pub mod expert_layout;
pub mod flat_image;
pub mod fusion;
pub mod hugepages;
pub mod nvfp4;
pub mod safetensors;
pub mod ssd_engram_runtime;

use thiserror::Error;

pub use engram::{
    DEFAULT_TRIM_SLICE_BYTES, EngramTable, NgramHasher, OS_PAGE_SIZE, PrefetchStats, TrimStats,
    coalesce_page_runs, pages_for_rows,
};
pub use expert_layout::{
    ExpertFrequencyTracker, ExpertPermutation, ReorderedNvfp4Experts, reorder_nvfp4_experts,
};
pub use flat_image::{
    DIRECT_IO_BLOCK_SIZE, FLAT_DATA_ALIGN, FLAT_IMAGE_MAGIC, FLAT_TENSOR_ALIGN, FlatDType,
    FlatImageHeader, FlatImageLayout, FlatLoadMode, FlatLoadOptions, FlatLoadStats,
    FlatStreamOptions, FlatTensorMeta, FlatWeightImage, MmapHugeAnon, NetworkRingPlan,
    drop_file_page_cache,
    load_flat_payload_into_slice, load_flat_payload_into_slice_with_options,
    read_flat_image_header, save_flat_payload_atomic, stream_flat_payload_ordered_pipelined,
    stream_flat_payload_parallel, stream_flat_payload_pipelined,
    stream_flat_payload_sequential_pipelined, swizzle_nvfp4_scales_128x4,
    unswizzle_nvfp4_scales_128x4,
};
pub use fusion::{
    FusedMatrix, MatrixView, fuse_gate_up_bf16, fuse_matrices_rowwise, fuse_nvfp4_rowwise,
    fuse_qkv_bf16,
};
pub use hugepages::{AlignedHugeBuffer, HUGE_PAGE_SIZE, HugePageReport, advise_hugepages};
pub use nvfp4::{
    FP4_E2M1_MAX, FP8_E4M3_MAX, Nvfp4Tensor, e2m1_nibble_to_f32, f32_to_e2m1_nibble,
    f32_to_fp8_e4m3, fp8_e4m3_to_f32,
};
pub use safetensors::{
    LoadFilter, LoadReport, SafetensorsIndex, TensorCategory, TensorMeta, write_safetensors_file,
};
pub use ssd_engram_runtime::{
    EngramAtsTableLayout, EngramBatchStats, EngramCachePolicy, EngramShardDesc, PLE_EMBED_DIM,
    PLE_HEAD_DIM, PLE_HEADS_PER_NGRAM, PLE_NGRAM_SIZE, PLE_NUM_HEADS, PLE_SPLIT_NGRAM_PARTS,
    SsdEngramRuntime, SyntheticEngramConfig,
};

/// Errors produced by `qwen4-weights` loading, fusion, quantization, and mmap operations.
#[derive(Debug, Error)]
pub enum WeightsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid safetensors header: {0}")]
    InvalidSafetensorsHeader(String),
    #[error("tensor not found: {0}")]
    TensorNotFound(String),
    #[error("tensor `{name}` byte range ends at {end}, exceeding file length {file_len}")]
    TensorOutOfBounds {
        name: String,
        end: usize,
        file_len: usize,
    },
    #[error("unsupported tensor dtype: {0}")]
    UnsupportedDType(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("invalid NVFP4 layout: {0}")]
    InvalidNvfp4Layout(String),
    #[error("invalid Engram table: {0}")]
    InvalidEngramTable(String),
    #[error("invalid huge-page allocation: {0}")]
    InvalidHugePageAllocation(String),
    #[error("invalid MoE expert layout: {0}")]
    InvalidExpertLayout(String),
    #[error("invalid flat weight image: {0}")]
    InvalidFlatImage(String),
    #[error("OS memory advice syscall `{op}` failed with errno {errno}")]
    SyscallFailed { op: &'static str, errno: i32 },
}
