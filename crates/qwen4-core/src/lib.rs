// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod thread_affinity;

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
/// Zero-indexed layer containing Layer-1 PLE/Engram (`model.language_model.layers.1.ple`).
/// Note: upstream HuggingFace `config.json` records this 1-indexed as `"ple_layer_ids": [2]`.
pub const PLE_LAYER_ID: usize = 1;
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

/// Target RTX 5090 (`sm_120a` GB202) hardware constants.
pub const RTX5090_SM_COUNT: usize = 170;
pub const RTX5090_L2_CACHE_BYTES: usize = 96 * 1024 * 1024;
/// Safe default ceiling when not queried live via `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`
/// (measured `60.0 MiB` on RTX 5090 `sm_120a`).
pub const RTX5090_MAX_PERSISTING_L2_BYTES: usize = 60 * 1024 * 1024;
pub const RTX5090_SHARED_MEM_PER_SM_BYTES: usize = 100 * 1024;
pub const RTX5090_VRAM_BYTES: usize = 32 * 1024 * 1024 * 1024;

/// Target RTX PRO 6000 Blackwell (`sm_120a` uncut GB202) hardware constants.
pub const RTX_PRO_6000_SM_COUNT: usize = 188;
pub const RTX_PRO_6000_L2_CACHE_BYTES: usize = 128 * 1024 * 1024;
/// Safe default ceiling when not queried live via `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`.
pub const RTX_PRO_6000_MAX_PERSISTING_L2_BYTES: usize = 96 * 1024 * 1024;
pub const RTX_PRO_6000_SHARED_MEM_PER_SM_BYTES: usize = 100 * 1024;
pub const RTX_PRO_6000_VRAM_BYTES: usize = 96 * 1024 * 1024 * 1024;

/// Default serving budget for 1P1D Spark deployment.
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 300_000;
/// Live GPU paged KV block size (16 tokens per page).
pub const DEFAULT_PAGE_SIZE: usize = 16;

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

/// Hardware-specific tuning profile for Blackwell GPUs (GB10 `sm_121a` vs RTX 5090 `sm_120a`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub target_arch: String,
    pub sm_count: usize,
    pub l2_cache_bytes: usize,
    pub max_persisting_l2_bytes: usize,
    pub unified_memory: bool,
    pub default_prefill_chunk: usize,
    pub default_kv_dtype: KvCacheDType,
    pub trim_engram_page_cache: bool,
    pub default_mtp_steps: usize,
    pub use_cuda_graphs: bool,
    pub pin_ssm_in_l2: bool,
}

impl HardwareProfile {
    /// NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2 / 18 MiB persisting, 121 GiB unified LPDDR5X).
    pub fn gb10_spark() -> Self {
        Self {
            target_arch: "sm_121a".to_string(),
            sm_count: GB10_SM_COUNT,
            l2_cache_bytes: GB10_L2_CACHE_BYTES,
            max_persisting_l2_bytes: GB10_MAX_PERSISTING_L2_BYTES,
            unified_memory: true,
            default_prefill_chunk: 2048,
            default_kv_dtype: KvCacheDType::FP8E4M3,
            trim_engram_page_cache: true,
            default_mtp_steps: 1,
            use_cuda_graphs: true,
            pin_ssm_in_l2: false,
        }
    }

    /// NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs, 96 MiB L2 / 64 MiB default persisting ceiling,
    /// 32 GiB discrete GDDR7 VRAM + dedicated host DDR5 RAM).
    pub fn rtx_5090() -> Self {
        Self {
            target_arch: "sm_120a".to_string(),
            sm_count: RTX5090_SM_COUNT,
            l2_cache_bytes: RTX5090_L2_CACHE_BYTES,
            max_persisting_l2_bytes: RTX5090_MAX_PERSISTING_L2_BYTES,
            unified_memory: false,
            default_prefill_chunk: 1024,
            default_kv_dtype: KvCacheDType::FP8E4M3,
            trim_engram_page_cache: false,
            default_mtp_steps: 3,
            use_cuda_graphs: true,
            pin_ssm_in_l2: true,
        }
    }

    /// NVIDIA RTX PRO 6000 Blackwell (`sm_120a` uncut GB202, 188 SMs, 128 MiB L2 / 96 MiB default
    /// persisting ceiling, 96 GiB discrete GDDR7 VRAM).
    pub fn rtx_pro_6000() -> Self {
        Self::from_cuda_props(
            12,
            0,
            RTX_PRO_6000_SM_COUNT,
            RTX_PRO_6000_L2_CACHE_BYTES,
            RTX_PRO_6000_MAX_PERSISTING_L2_BYTES,
            false,
        )
    }

    /// Derives a [`HardwareProfile`] dynamically from live CUDA device attributes.
    pub fn from_cuda_props(
        sm_major: u32,
        sm_minor: u32,
        sm_count: usize,
        l2_bytes: usize,
        max_persisting_l2_bytes: usize,
        unified_memory: bool,
    ) -> Self {
        let target_arch = if sm_major >= 9 {
            format!("sm_{sm_major}{sm_minor}a")
        } else {
            format!("sm_{sm_major}{sm_minor}")
        };
        let high_throughput_discrete = !unified_memory && sm_count >= 96;
        let ssm_slot_bytes = Qwen4Config::qwen4_35b_a3b().ssm_state_bytes_per_slot();
        let pin_ssm_in_l2 =
            max_persisting_l2_bytes >= ssm_slot_bytes && l2_bytes >= ssm_slot_bytes;

        Self {
            target_arch,
            sm_count,
            l2_cache_bytes: l2_bytes,
            max_persisting_l2_bytes,
            unified_memory,
            default_prefill_chunk: if high_throughput_discrete {
                1024
            } else if unified_memory && sm_count >= GB10_SM_COUNT {
                2048
            } else {
                256
            },
            default_kv_dtype: if sm_major >= 12 || !unified_memory {
                KvCacheDType::FP8E4M3
            } else {
                KvCacheDType::BF16
            },
            trim_engram_page_cache: unified_memory,
            default_mtp_steps: if high_throughput_discrete { 3 } else { 1 },
            use_cuda_graphs: sm_major >= 8,
            pin_ssm_in_l2,
        }
    }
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

    /// Bytes for one linear-attention conv window slot across all linear layers (`[8192, 3]` F32).
    pub fn conv_state_bytes_per_slot(&self) -> usize {
        let qkv_dim = self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim;
        let conv_history = self.linear_conv_kernel_dim.saturating_sub(1).max(1);
        self.num_linear_attention_layers() * qkv_dim * conv_history * 4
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
        // 30 layers * 8192 channels * (kernel_dim - 1 = 3) * 4 bytes (F32) = 2,949,120 bytes (2.8125 MiB)
        assert_eq!(cfg.conv_state_bytes_per_slot(), 2_949_120);
        assert_eq!(DEFAULT_PAGE_SIZE, 16);
        assert_eq!(PLE_LAYER_ID, 1);
        assert_eq!(cfg.ple_layer_ids, vec![1]);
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

    #[test]
    fn rtx_pro_6000_constants_profile_and_96gb_vram_budget() {
        assert_eq!(RTX_PRO_6000_SM_COUNT, 188);
        assert_eq!(RTX_PRO_6000_L2_CACHE_BYTES, 128 * 1024 * 1024);
        assert_eq!(RTX_PRO_6000_MAX_PERSISTING_L2_BYTES, 96 * 1024 * 1024);
        assert_eq!(RTX_PRO_6000_SHARED_MEM_PER_SM_BYTES, 100 * 1024);
        assert_eq!(RTX_PRO_6000_VRAM_BYTES, 96 * 1024 * 1024 * 1024);

        let pro = HardwareProfile::rtx_pro_6000();
        assert_eq!(
            pro,
            HardwareProfile::from_cuda_props(
                12,
                0,
                RTX_PRO_6000_SM_COUNT,
                RTX_PRO_6000_L2_CACHE_BYTES,
                RTX_PRO_6000_MAX_PERSISTING_L2_BYTES,
                false,
            )
        );
        assert_eq!(pro.target_arch, "sm_120a");
        assert!(!pro.unified_memory);
        assert_eq!(pro.default_kv_dtype, KvCacheDType::FP8E4M3);
        assert!(pro.pin_ssm_in_l2);

        // 300K FP8 KV tokens (10 KiB/token) + 64 x 30 MiB SSM slots + 24 GiB model/overhead.
        let cfg = Qwen4Config::qwen4_35b_a3b();
        let kv_fp8 = cfg.kv_bytes_per_token() / 2 * DEFAULT_MAX_CONTEXT_TOKENS;
        assert_eq!(kv_fp8, 3_072_000_000);
        let ssm = 64 * cfg.ssm_state_bytes_per_slot();
        assert_eq!(ssm, 64 * 30 * 1024 * 1024);
        let headroom = 24 * 1024 * 1024 * 1024;
        let total = kv_fp8 + ssm + headroom;
        assert!(
            total < RTX_PRO_6000_VRAM_BYTES / 2,
            "{total} bytes must fit comfortably"
        );
    }

    #[test]
    fn rtx5090_constants_and_hardware_profiles_match_architecture() {
        assert_eq!(RTX5090_SM_COUNT, 170);
        assert_eq!(RTX5090_L2_CACHE_BYTES, 96 * 1024 * 1024);
        assert_eq!(RTX5090_MAX_PERSISTING_L2_BYTES, 60 * 1024 * 1024);
        assert_eq!(RTX5090_SHARED_MEM_PER_SM_BYTES, 100 * 1024);
        assert_eq!(RTX5090_VRAM_BYTES, 32 * 1024 * 1024 * 1024);

        let gb10 = HardwareProfile::gb10_spark();
        assert_eq!(gb10.target_arch, "sm_121a");
        assert_eq!(gb10.sm_count, GB10_SM_COUNT);
        assert_eq!(gb10.l2_cache_bytes, GB10_L2_CACHE_BYTES);
        assert_eq!(gb10.max_persisting_l2_bytes, GB10_MAX_PERSISTING_L2_BYTES);
        assert!(gb10.unified_memory);
        assert_eq!(gb10.default_prefill_chunk, 2048);
        assert_eq!(gb10.default_kv_dtype, KvCacheDType::FP8E4M3);
        assert!(gb10.trim_engram_page_cache);
        assert_eq!(gb10.default_mtp_steps, 1);
        assert!(!gb10.pin_ssm_in_l2);
        assert_eq!(PLE_LAYER_ID, 1);

        let rtx = HardwareProfile::rtx_5090();
        assert_eq!(rtx.target_arch, "sm_120a");
        assert_eq!(rtx.sm_count, RTX5090_SM_COUNT);
        assert_eq!(rtx.l2_cache_bytes, RTX5090_L2_CACHE_BYTES);
        assert_eq!(rtx.max_persisting_l2_bytes, RTX5090_MAX_PERSISTING_L2_BYTES);
        assert!(!rtx.unified_memory);
        assert_eq!(rtx.default_prefill_chunk, 1024);
        assert_eq!(rtx.default_kv_dtype, KvCacheDType::FP8E4M3);
        assert!(!rtx.trim_engram_page_cache);
        assert_eq!(rtx.default_mtp_steps, 3);
        assert!(rtx.use_cuda_graphs);
        assert!(rtx.pin_ssm_in_l2);

        assert_eq!(
            HardwareProfile::from_cuda_props(
                12,
                1,
                GB10_SM_COUNT,
                GB10_L2_CACHE_BYTES,
                GB10_MAX_PERSISTING_L2_BYTES,
                true,
            ),
            gb10
        );
        assert_eq!(
            HardwareProfile::from_cuda_props(
                12,
                0,
                RTX5090_SM_COUNT,
                RTX5090_L2_CACHE_BYTES,
                RTX5090_MAX_PERSISTING_L2_BYTES,
                false,
            ),
            rtx
        );

        // Live CUDA query reporting 48 MiB persisting L2 still fits 30 MiB SSM state;
        // a 20 MiB persisting L2 ceiling must disable L2 SSM pinning.
        let rtx_48m = HardwareProfile::from_cuda_props(
            12,
            0,
            170,
            96 * 1024 * 1024,
            48 * 1024 * 1024,
            false,
        );
        assert_eq!(rtx_48m.max_persisting_l2_bytes, 48 * 1024 * 1024);
        assert!(rtx_48m.pin_ssm_in_l2);

        let small_l2 = HardwareProfile::from_cuda_props(
            12,
            0,
            170,
            96 * 1024 * 1024,
            20 * 1024 * 1024,
            false,
        );
        assert!(!small_l2.pin_ssm_in_l2);

        // Verify Serialize + Deserialize trait bounds
        fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
        assert_serde::<HardwareProfile>();
    }
}
