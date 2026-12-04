use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Compile-time architecture constants for `RadixArk--Qwen4-35B-A3B-NVFP4`.
pub const HIDDEN_SIZE: usize = 2048;
pub const NUM_LAYERS: usize = 40;
pub const FULL_ATTENTION_INTERVAL: usize = 4;
pub const NUM_FULL_ATTENTION_LAYERS: usize = 10;
pub const NUM_LINEAR_ATTENTION_LAYERS: usize = 30;
pub const HC_COUNT: usize = 4;
pub const HC_LOWRANK: usize = 256;
pub const NUM_ATTENTION_HEADS: usize = 16;
pub const NUM_KV_HEADS: usize = 2;
pub const FULL_HEAD_DIM: usize = 256;
pub const PARTIAL_ROTARY_FACTOR: f32 = 0.25;
pub const INDEXER_BUDGET: usize = 2048;
pub const INDEXER_COMPRESS_RATIO: usize = 4;
pub const INDEXER_HEAD_DIM: usize = 128;
pub const INDEXER_N_HEADS: usize = 4;
pub const INDEXER_KV_HEADS: usize = 1;
pub const LINEAR_NUM_KEY_HEADS: usize = 16;
pub const LINEAR_KEY_HEAD_DIM: usize = 128;
pub const LINEAR_NUM_VALUE_HEADS: usize = 32;
pub const LINEAR_VALUE_HEAD_DIM: usize = 128;
pub const LINEAR_CONV_KERNEL_DIM: usize = 4;
pub const NUM_EXPERTS: usize = 256;
pub const NUM_EXPERTS_PER_TOK: usize = 8;
pub const MOE_INTERMEDIATE_SIZE: usize = 512;
pub const SHARED_EXPERT_INTERMEDIATE_SIZE: usize = 512;
pub const VOCAB_SIZE: usize = 248_320;
pub const PLE_LAYER_ID: usize = 2;
pub const PLE_EMBED_DIM: usize = 2048;
pub const PLE_CONV_KERNEL_SIZE: usize = 4;
pub const NGRAM_SIZE: usize = 3;
pub const HEADS_PER_NGRAM: usize = 8;
pub const NGRAM_VOCAB_SIZE_BASE: usize = 10_000_000;
pub const NVFP4_GROUP_SIZE: usize = 16;

/// Target Spark hardware constants queried directly from GB10 (`sm_121`).
pub const GB10_SM_COUNT: usize = 48;
pub const GB10_L2_CACHE_BYTES: usize = 24 * 1024 * 1024;
pub const GB10_MAX_PERSISTING_L2_BYTES: usize = 18 * 1024 * 1024;
pub const GB10_SHARED_MEM_PER_SM_BYTES: usize = 100 * 1024;
pub const GB10_REGISTERS_PER_SM: usize = 65_536;

/// Default serving budget for 1P1D Spark deployment.
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 300_000;
pub const DEFAULT_PAGE_SIZE: usize = 64;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("unsupported KV cache dtype {0:?}: KV cache must be BF16 or FP8")]
    UnsupportedKvDtype(DType),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    BF16,
    FP8E4M3,
    NVFP4,
    U8,
    I64,
}

impl DType {
    /// Storage size in bytes for `num_elements`, including block-16 FP8 scales for NVFP4.
    pub fn storage_bytes(self, num_elements: usize) -> usize {
        match self {
            DType::F32 => num_elements * 4,
            DType::BF16 => num_elements * 2,
            DType::FP8E4M3 | DType::U8 => num_elements,
            DType::I64 => num_elements * 8,
            DType::NVFP4 => {
                let packed = num_elements.div_ceil(2);
                let scales = num_elements.div_ceil(NVFP4_GROUP_SIZE);
                packed + scales
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvCacheDType {
    BF16,
    FP8E4M3,
}

impl KvCacheDType {
    pub fn bytes_per_element(self) -> usize {
        match self {
            KvCacheDType::BF16 => 2,
            KvCacheDType::FP8E4M3 => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EngineRole {
    Prefill,
    Decode,
    Router,
    Hybrid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub full_attention_interval: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub vocab_size: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub max_context_tokens: usize,
    pub kv_cache_dtype: KvCacheDType,
}

impl Default for Qwen4Config {
    fn default() -> Self {
        Self::qwen4_35b_a3b()
    }
}

impl Qwen4Config {
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            hidden_size: HIDDEN_SIZE,
            num_hidden_layers: NUM_LAYERS,
            full_attention_interval: FULL_ATTENTION_INTERVAL,
            hc_count: HC_COUNT,
            hc_lowrank: HC_LOWRANK,
            num_attention_heads: NUM_ATTENTION_HEADS,
            num_key_value_heads: NUM_KV_HEADS,
            head_dim: FULL_HEAD_DIM,
            partial_rotary_factor: PARTIAL_ROTARY_FACTOR,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            indexer_budget: INDEXER_BUDGET,
            indexer_compress_ratio: INDEXER_COMPRESS_RATIO,
            indexer_head_dim: INDEXER_HEAD_DIM,
            indexer_n_heads: INDEXER_N_HEADS,
            indexer_kv_heads: INDEXER_KV_HEADS,
            linear_num_key_heads: LINEAR_NUM_KEY_HEADS,
            linear_key_head_dim: LINEAR_KEY_HEAD_DIM,
            linear_num_value_heads: LINEAR_NUM_VALUE_HEADS,
            linear_value_head_dim: LINEAR_VALUE_HEAD_DIM,
            linear_conv_kernel_dim: LINEAR_CONV_KERNEL_DIM,
            num_experts: NUM_EXPERTS,
            num_experts_per_tok: NUM_EXPERTS_PER_TOK,
            moe_intermediate_size: MOE_INTERMEDIATE_SIZE,
            shared_expert_intermediate_size: SHARED_EXPERT_INTERMEDIATE_SIZE,
            vocab_size: VOCAB_SIZE,
            ple_layer_ids: vec![PLE_LAYER_ID],
            ple_embed_dim: PLE_EMBED_DIM,
            ple_conv_kernel_size: PLE_CONV_KERNEL_SIZE,
            ngram_size: NGRAM_SIZE,
            heads_per_ngram: HEADS_PER_NGRAM,
            max_context_tokens: DEFAULT_MAX_CONTEXT_TOKENS,
            kv_cache_dtype: KvCacheDType::BF16,
        }
    }

    pub fn layer_kind(&self, layer_idx: usize) -> LayerKind {
        if (layer_idx + 1).is_multiple_of(self.full_attention_interval) {
            LayerKind::FullAttention
        } else {
            LayerKind::LinearAttention
        }
    }

    pub fn num_full_attention_layers(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&i| self.layer_kind(i) == LayerKind::FullAttention)
            .count()
    }

    pub fn num_linear_attention_layers(&self) -> usize {
        self.num_hidden_layers - self.num_full_attention_layers()
    }

    /// Bytes per token in the target full-attention KV cache (K + V across all full layers).
    pub fn kv_bytes_per_token(&self) -> usize {
        self.num_full_attention_layers()
            * 2
            * self.num_key_value_heads
            * self.head_dim
            * self.kv_cache_dtype.bytes_per_element()
    }

    /// Bytes for one linear-attention SSM recurrent state slot across all linear layers (BF16).
    pub fn ssm_state_bytes_per_slot(&self) -> usize {
        self.num_linear_attention_layers()
            * self.linear_num_value_heads
            * self.linear_key_head_dim
            * self.linear_value_head_dim
            * 2
    }

    /// Bytes for one linear-attention conv window slot across all linear layers (BF16).
    pub fn conv_state_bytes_per_slot(&self) -> usize {
        let qkv_dim = self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim;
        self.num_linear_attention_layers() * qkv_dim * self.linear_conv_kernel_dim * 2
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor) as usize
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            hidden_size: HIDDEN_SIZE,
            num_hidden_layers: 5,
            intermediate_size: 6144,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            sliding_window: 2048,
            block_size: 8,
            mask_token_id: 248_077,
            target_layer_ids: vec![19, 23, 27, 31, 35],
            selector_rank: 256,
            selector_top_k: 16,
        }
    }
}

impl DFlash2Config {
    /// Bytes per token in the draft KV cache (BF16).
    pub fn kv_bytes_per_token(&self) -> usize {
        self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * 2
    }

    /// Fixed sliding-window KV bytes for one active request (bounded to `sliding_window`).
    pub fn kv_bytes_per_stream(&self) -> usize {
        self.kv_bytes_per_token() * self.sliding_window
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_35b_a3b_exact_geometry_and_memory_math() {
        let cfg = Qwen4Config::qwen4_35b_a3b();
        assert_eq!(cfg.num_full_attention_layers(), 10);
        assert_eq!(cfg.num_linear_attention_layers(), 30);
        assert_eq!(cfg.layer_kind(0), LayerKind::LinearAttention);
        assert_eq!(cfg.layer_kind(3), LayerKind::FullAttention);
        assert_eq!(cfg.layer_kind(39), LayerKind::FullAttention);
        assert_eq!(cfg.rotary_dim(), 64);

        // 10 layers * 2 (K+V) * 2 kv_heads * 256 head_dim * 2 bytes = 20,480 B/token (20 KiB)
        assert_eq!(cfg.kv_bytes_per_token(), 20_480);
        // 300,000 tokens in BF16 = 6,144,000,000 bytes (~6.14 GB)
        assert_eq!(cfg.kv_bytes_per_token() * 300_000, 6_144_000_000);

        // 30 layers * 32 value_heads * 128 * 128 * 2 bytes = 31,457,280 bytes (30 MiB)
        assert_eq!(cfg.ssm_state_bytes_per_slot(), 30 * 1024 * 1024);
    }

    #[test]
    fn dflash2_sliding_window_is_bounded_to_10_mib_per_stream() {
        let draft = DFlash2Config::default();
        assert_eq!(draft.kv_bytes_per_token(), 5_120);
        assert_eq!(draft.kv_bytes_per_stream(), 10 * 1024 * 1024);
    }

    #[test]
    fn nvfp4_storage_includes_block16_scales() {
        // 16 elements -> 8 packed bytes + 1 FP8 scale byte = 9 bytes
        assert_eq!(DType::NVFP4.storage_bytes(16), 9);
        assert_eq!(DType::BF16.storage_bytes(16), 32);
        assert_eq!(DType::FP8E4M3.storage_bytes(16), 16);
    }
}
