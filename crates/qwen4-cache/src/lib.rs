// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Hybrid BF16/FP8 paged KV cache, BF16 SSM state slot pool, DFlash2 sliding window, and Hybrid Radix tree.

pub mod draft_cache;
pub mod ephemeral_blind_cache;
pub mod kv_pool;
pub mod paged_slot_pool;
pub mod radix;
pub mod run_fence;
pub mod session_patterns;
pub mod ssd_vault;
pub mod ssm_pool;
pub mod state_snapshot;
pub mod suffix_drafter;
pub mod thread_affinity;
pub mod ttl_session_cache;

pub use ephemeral_blind_cache::{
    BlindCacheError, ConcurrentEphemeralRunCache, EphemeralRunCache, EphemeralRunCacheConfig,
    MemoryProtectionMode, MemoryProtectionStatus, ObjectKind, OpenRequest, RunBinding, SealOutcome,
    SealRequest, protect_secret_region,
};
pub use run_fence::{RunAdmission, RunDeletionFence, RunGeneration};
pub use ssd_vault::SsdPrefixVault;
pub use state_snapshot::{
    DEFAULT_MAX_HOST_BYTES, FrozenToolState, FrozenToolStateInput, HEADER_BOUNDARY_BYTES,
    PAYLOAD_SECTION_ALIGN, STATE_SNAPSHOT_MAGIC, STATE_SNAPSHOT_VERSION, SectionSpan,
    StateSnapshotError, StateSnapshotHeader, ToolStateBank, ToolStateKey, crc32c_combine,
    crc32c_hw, crc32c_parallel, crc32c_sw, fnv1a64_bytes, fnv1a64_tokens,
};
pub use session_patterns::{
    DEFAULT_MAX_PATTERN_SESSIONS, DEFAULT_SESSION_PATTERN_TTL, MAX_SESSION_PATTERN_TOKENS,
    SessionPatternKey, SessionPatternProposal, SessionPatternStore,
};
pub use suffix_drafter::{SuffixDrafter, SuffixProposal, merge_suffix_and_dflash2_drafts};

use qwen4_core::DType;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CacheError {
    #[error("unsupported KV cache dtype {0:?}: only BF16 and FP8E4M3 are permitted (4-bit KV cache is forbidden)")]
    UnsupportedKvDtype(DType),
    #[error("invalid cache configuration: {0}")]
    InvalidConfig(String),
    #[error("out of KV cache pages: requested {requested}, available {available}")]
    OutOfKvPages { requested: usize, available: usize },
    #[error("invalid or unallocated KV page id {0}")]
    InvalidKvPage(u32),
    #[error("layer {0} is a linear-attention layer and has no full-attention KV cache")]
    NotFullAttentionLayer(usize),
    #[error("out of SSM state slots: requested {requested}, available {available}")]
    OutOfSsmSlots { requested: usize, available: usize },
    #[error("invalid or unallocated SSM slot id {0}")]
    InvalidSsmSlot(u32),
    #[error("SSM payload length mismatch: expected {expected} bytes, got {actual}")]
    SsmByteLengthMismatch { expected: usize, actual: usize },
    #[error("out of DFlash2 draft streams: max {max_streams}")]
    OutOfDraftStreams { max_streams: usize },
    #[error("DFlash2 stream {0} not found")]
    DraftStreamNotFound(u64),
    #[error("DFlash2 rollback target {target} is outside active window [{window_start}..={current_len}]")]
    InvalidDraftRollback {
        target: usize,
        window_start: usize,
        current_len: usize,
    },
    #[error("radix tree operation invalid: {0}")]
    InvalidRadixOperation(String),
}
