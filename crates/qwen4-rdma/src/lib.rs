// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 1P1D disaggregated KV + SSM RDMA transport over ConnectX-7 RoCE v2 (libibverbs) with 3-queue lifecycle.

pub mod protocol;
pub mod queues;
pub mod transport;

use qwen4_cache::CacheError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RdmaError {
    #[error("cache error: {0}")]
    Cache(#[from] CacheError),
    #[error("unknown request id: {0}")]
    UnknownRequest(String),
    #[error("invalid protocol transition: {0}")]
    InvalidState(String),
    #[error("decode worker backpressure: insufficient KV pages or SSM slots")]
    Backpressure,
    #[error("unknown memory region id: {0}")]
    UnknownRegion(u32),
    #[error("invalid remote key (rkey) {0}")]
    InvalidRkey(u32),
    #[error("RDMA write out of bounds: offset={offset}, len={len}, region_len={region_len}")]
    OutOfBounds {
        offset: u64,
        len: usize,
        region_len: usize,
    },
    #[error("unknown work request id: {0}")]
    UnknownWorkRequest(u64),
    #[error("ibverbs FFI error: {0}")]
    Ibverbs(String),
}
