//! Compact CUDA Graph Capture Planner keeping graph memory strictly under 1 GiB
//! (vs SGLang's 7.49 GB over-captured graph pool).

use qwen4_core::{EngineRole, Qwen4Config};
use serde::{Deserialize, Serialize};

use crate::{ModelError, Result};

/// Default memory budget for captured CUDA graphs + shared static activation workspace (1 GiB).
pub const DEFAULT_GRAPH_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

/// Compact decode batch sizes captured as full CUDA graphs on `EngineRole::Decode` / `Hybrid`.
pub const COMPACT_DECODE_BATCH_SIZES: [usize; 6] = [1, 2, 4, 8, 12, 16];

/// Piecewise prefill chunk sizes captured on `EngineRole::Prefill` / `Hybrid`.
pub const COMPACT_PREFILL_CHUNK_SIZES: [usize; 3] = [2048, 4096, 8192];

/// Approximate CUDA driver graph node + kernel launch metadata per layer per captured graph (32 KiB).
const METADATA_BYTES_PER_LAYER_GRAPH: usize = 32 * 1024;

/// Compact CUDA graph capture plan parameterized by 1P1D `EngineRole` and `Qwen4Config`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphCapturePlan {
    role: EngineRole,
    decode_batch_sizes: Vec<usize>,
    prefill_chunk_sizes: Vec<usize>,
    shared_workspace_bytes: usize,
    graph_metadata_bytes: usize,
}

impl GraphCapturePlan {
    /// Builds a role-specific compact CUDA graph capture plan sharing one static scratch workspace
    /// across all captured graphs so memory footprint stays well under 1 GiB.
    pub fn for_role(role: EngineRole, config: &Qwen4Config) -> Self {
        let decode_batch_sizes = match role {
            EngineRole::Decode | EngineRole::Hybrid => COMPACT_DECODE_BATCH_SIZES.to_vec(),
            EngineRole::Prefill | EngineRole::Router => Vec::new(),
        };
        let prefill_chunk_sizes = match role {
            EngineRole::Prefill | EngineRole::Hybrid => COMPACT_PREFILL_CHUNK_SIZES.to_vec(),
            EngineRole::Decode | EngineRole::Router => Vec::new(),
        };

        // Shared static activation workspace is sized once for the single largest captured token batch
        // (reused across all captured graphs via CUDA Graph memory pool aliasing).
        let max_decode_tokens = decode_batch_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_mul(8); // up to DFlash2 block_size = 8 verify tokens per stream
        let max_prefill_tokens = prefill_chunk_sizes.iter().copied().max().unwrap_or(0);
        let max_tokens = max_decode_tokens.max(max_prefill_tokens);

        // Activation workspace per token (BF16/FP32 scratch for HC 4-stream + QKV + MoE top-8 scratch):
        // ~12 * hidden_size * 2 bytes (24 bytes per hidden element) for piecewise/full execution.
        let bytes_per_token_workspace = config.hidden_size.saturating_mul(24);
        let shared_workspace_bytes = max_tokens.saturating_mul(bytes_per_token_workspace);

        let total_graphs = decode_batch_sizes.len() + prefill_chunk_sizes.len();
        let graph_metadata_bytes = total_graphs
            .saturating_mul(config.num_hidden_layers)
            .saturating_mul(METADATA_BYTES_PER_LAYER_GRAPH);

        Self {
            role,
            decode_batch_sizes,
            prefill_chunk_sizes,
            shared_workspace_bytes,
            graph_metadata_bytes,
        }
    }

    pub fn role(&self) -> EngineRole {
        self.role
    }

    pub fn decode_batch_sizes(&self) -> &[usize] {
        &self.decode_batch_sizes
    }

    pub fn prefill_chunk_sizes(&self) -> &[usize] {
        &self.prefill_chunk_sizes
    }

    pub fn shared_workspace_bytes(&self) -> usize {
        self.shared_workspace_bytes
    }

    pub fn graph_metadata_bytes(&self) -> usize {
        self.graph_metadata_bytes
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.shared_workspace_bytes + self.graph_metadata_bytes
    }

    pub fn estimated_memory_mb(&self) -> f64 {
        self.estimated_memory_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// Selects the smallest captured decode CUDA graph covering `batch_size`.
    pub fn select_decode_graph(&self, batch_size: usize) -> Option<usize> {
        if batch_size == 0 {
            return None;
        }
        self.decode_batch_sizes
            .iter()
            .copied()
            .find(|&cap| cap >= batch_size)
    }

    /// Selects the smallest captured piecewise prefill chunk graph covering `num_tokens`.
    pub fn select_prefill_chunk_graph(&self, num_tokens: usize) -> Option<usize> {
        if num_tokens == 0 {
            return None;
        }
        self.prefill_chunk_sizes
            .iter()
            .copied()
            .find(|&cap| cap >= num_tokens)
    }

    /// Verifies that the total captured graph metadata + shared workspace fits under `max_bytes`.
    pub fn verify_under_budget(&self, max_bytes: usize) -> Result<()> {
        let est = self.estimated_memory_bytes();
        if est > max_bytes {
            return Err(ModelError::GraphBudgetExceeded {
                estimated_bytes: est,
                budget_bytes: max_bytes,
            });
        }
        Ok(())
    }
}
