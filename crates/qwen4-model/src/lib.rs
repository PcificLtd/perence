// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 40-layer Qwen4-35B-A3B forward pass, Hyper-Connections, PLE/Engram, QSA, NVFP4 MoE,
//! compact CUDA graph capture planner, and 5-layer DFlash2 speculative block verifier.

pub mod cuda_graph;
pub mod dflash2;
pub mod forward;
pub mod layers;

use qwen4_cache::CacheError;
use qwen4_core::CoreError;
use qwen4_kernels::KernelError;
use qwen4_weights::WeightsError;
use thiserror::Error;

pub use cuda_graph::{DEFAULT_GRAPH_BUDGET_BYTES, GraphCapturePlan};
pub use dflash2::{
    AdaptiveDraftController, DFlash2DraftModel, DraftProposal, PromptLookupDrafter,
    VerifyBlockResult, VerifyPools,
};
pub use forward::{
    DecodeBlockOutput, KvCacheStorage, ModelGeometrySummary, PrefillOutput, Qwen4Model,
    RollbackCheckpoint, SequenceState, export_ssm_slot_to_buffer, import_ssm_slot_from_buffer,
};
pub use layers::{
    DecoderLayer, FullAttentionLayer, FullAttnContext, HyperConnectionLayer, LinearAttentionLayer,
    PleEngramLayer, SparseMoeBlock,
};

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("kernel error: {0}")]
    Kernel(#[from] KernelError),
    #[error("cache error: {0}")]
    Cache(#[from] CacheError),
    #[error("weights error: {0}")]
    Weights(#[from] WeightsError),
    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("invalid runtime state: {0}")]
    InvalidState(String),
    #[error("CUDA graph memory budget exceeded: estimated {estimated_bytes} bytes > budget {budget_bytes} bytes")]
    GraphBudgetExceeded {
        estimated_bytes: usize,
        budget_bytes: usize,
    },
}

pub type Result<T> = std::result::Result<T, ModelError>;
