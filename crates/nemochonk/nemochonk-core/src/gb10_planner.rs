use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{FfnType, KvCacheDType, MixerType, NemoChonkConfig};

pub const GB10_UMA_BYTES: usize = 121 * 1024 * 1024 * 1024;
pub const GB10_TP2_NUM_RANKS: usize = 2;
pub const GB10_TP2_TOTAL_UMA_BYTES: usize = GB10_TP2_NUM_RANKS * GB10_UMA_BYTES;
pub const GB10_TP2_RDMA_RING_BYTES: usize = 128 * 1024 * 1024;
pub const GB10_L2_BYTES: usize = 24 * 1024 * 1024;
pub const MAX_L2_PERSIST_BYTES: usize = 12 * 1024 * 1024;
pub const GB10_HW_MAX_L2_PERSIST_BYTES: usize = 18 * 1024 * 1024;
pub const GB10_HW_MAX_ACCESS_POLICY_WINDOW_BYTES: usize = 128 * 1024 * 1024;
pub const SOLO_DECODE_L2_ARENA_DEFAULT_BYTES: usize = 8 * 1024 * 1024;
pub const STREAMING_WINDOW_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_OS_RESERVE_BYTES: usize = 10 * 1024 * 1024 * 1024;
pub const GB10_STREAMING_BW_GBS: f64 = 252.8;

pub const RAGGED_INLINE_MAX_PREFILL_TOKENS: usize = 512;
pub const LIGHT_MIXED_MIN_PREFILL_TOKENS: usize = 1024;
pub const HEAVY_MIXED_MIN_PREFILL_TOKENS: usize = 8192;
pub const LONG_CTX_FALLBACK_KV_BYTES: usize = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LmHeadQuant {
    Bf16,
    Fp8TargetNvfp4Draft,
    Nvfp4,
}

pub const LM_HEAD_QUANT_MODE: LmHeadQuant = LmHeadQuant::Bf16;

#[derive(Debug, Error)]
pub enum Gb10PlanError {
    #[error("GB10 UMA budget exhausted: required {required_bytes} B > available {available_bytes} B")]
    OutOfMemory {
        required_bytes: usize,
        available_bytes: usize,
    },
    #[error("invalid L2 persist window {requested_bytes} B (GB10 cap is {MAX_L2_PERSIST_BYTES} B)")]
    L2CapExceeded { requested_bytes: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BwContentionGate {
    pub enabled: bool,
    pub streaming_window_bytes: usize,
    pub access_property_streaming: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Gb10GreenCtxLadder {
    FullGpu,
    RaggedInline,
    LightMixed,
    HeavyMixed,
    LongCtxFallback,
}

impl Gb10GreenCtxLadder {
    pub const fn sm_split(self) -> (usize, usize) {
        match self {
            Self::FullGpu | Self::RaggedInline => (48, 0),
            Self::LightMixed => (32, 16),
            Self::HeavyMixed => (40, 8),
            Self::LongCtxFallback => (24, 24),
        }
    }

    pub const fn is_split(self) -> bool {
        matches!(
            self,
            Self::LightMixed | Self::HeavyMixed | Self::LongCtxFallback
        )
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::FullGpu => "full_gpu_48_0",
            Self::RaggedInline => "ragged_inline_48_0",
            Self::LightMixed => "light_mixed_32_16",
            Self::HeavyMixed => "heavy_mixed_40_8",
            Self::LongCtxFallback => "long_ctx_24_24",
        }
    }

    pub const fn gate(self) -> BwContentionGate {
        if self.is_split() {
            BwContentionGate {
                enabled: true,
                streaming_window_bytes: STREAMING_WINDOW_BYTES,
                access_property_streaming: true,
            }
        } else {
            BwContentionGate {
                enabled: false,
                streaming_window_bytes: 0,
                access_property_streaming: false,
            }
        }
    }
}

pub const fn plan_gb10_split(
    prefill_remaining_tokens: usize,
    active_kv_bytes: usize,
    has_concurrent_decode: bool,
) -> Gb10GreenCtxLadder {
    if !has_concurrent_decode || prefill_remaining_tokens == 0 {
        return Gb10GreenCtxLadder::FullGpu;
    }
    if active_kv_bytes > LONG_CTX_FALLBACK_KV_BYTES {
        return Gb10GreenCtxLadder::LongCtxFallback;
    }
    if prefill_remaining_tokens <= RAGGED_INLINE_MAX_PREFILL_TOKENS {
        return Gb10GreenCtxLadder::RaggedInline;
    }
    if prefill_remaining_tokens >= HEAVY_MIXED_MIN_PREFILL_TOKENS {
        return Gb10GreenCtxLadder::HeavyMixed;
    }
    Gb10GreenCtxLadder::LightMixed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gb10L2Policy {
    pub solo_decode_persist_bytes: usize,
    pub prefill_or_mixed_persist_bytes: usize,
}

impl Gb10L2Policy {
    pub const fn default_gb10() -> Self {
        Self {
            solo_decode_persist_bytes: SOLO_DECODE_L2_ARENA_DEFAULT_BYTES,
            prefill_or_mixed_persist_bytes: 0,
        }
    }

    pub fn validate(self) -> Result<(), Gb10PlanError> {
        if self.solo_decode_persist_bytes > MAX_L2_PERSIST_BYTES {
            return Err(Gb10PlanError::L2CapExceeded {
                requested_bytes: self.solo_decode_persist_bytes,
            });
        }
        if self.prefill_or_mixed_persist_bytes > 0 {
            return Err(Gb10PlanError::L2CapExceeded {
                requested_bytes: self.prefill_or_mixed_persist_bytes,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightFootprint {
    pub routed_experts_nvfp4_bytes: usize,
    pub dense_trunk_nvfp4_bytes: usize,
    pub dense_swizzled_scales_bytes: usize,
    pub embeddings_bf16_bytes: usize,
    pub lm_head_bytes: usize,
    pub sensitive_misc_bytes: usize,
    pub mtp_weights_bytes: usize,
}

impl WeightFootprint {
    pub const fn total_bytes(self) -> usize {
        self.routed_experts_nvfp4_bytes
            + self.dense_trunk_nvfp4_bytes
            + self.dense_swizzled_scales_bytes
            + self.embeddings_bf16_bytes
            + self.lm_head_bytes
            + self.sensitive_misc_bytes
            + self.mtp_weights_bytes
    }

    pub fn estimate(cfg: &NemoChonkConfig, lm_head_quant: LmHeadQuant, include_mtp: bool) -> Self {
        Self::estimate_with_tp2_layout(cfg, lm_head_quant, include_mtp, None)
    }

    pub fn estimate_tp2(
        cfg: &NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        include_mtp: bool,
        layout: &Tp2ShardLayout,
    ) -> Self {
        Self::estimate_with_tp2_layout(cfg, lm_head_quant, include_mtp, Some(layout))
    }

    fn estimate_with_tp2_layout(
        cfg: &NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        include_mtp: bool,
        tp2: Option<&Tp2ShardLayout>,
    ) -> Self {
        let nvfp4_bytes = |elems: usize| elems / 2 + elems / 16;
        let swz_scale_bytes = |elems: usize| elems / 16;
        let d = cfg.hidden_size;
        let tp_div = if tp2.is_some() { GB10_TP2_NUM_RANKS } else { 1 };
        let rep_dense = tp2.is_some_and(|l| l.replicate_dense);
        let rep_shared = tp2.is_some_and(|l| l.replicate_shared);
        let rep_gdp_wo = tp2.is_some_and(|l| l.replicate_gdp_wo);
        let rep_dsa_wo = tp2.is_some_and(|l| l.replicate_dsa_wo);
        let shard_lm_head = tp2.is_some_and(|l| l.shard_lm_head);
        let shard_latent_up = tp2.is_some_and(|l| l.shard_latent_up);

        let local_moe_inter = cfg.moe_expert_hidden_dim / tp_div;
        let expert_elems_per_layer =
            cfg.moe_num_experts * 2 * local_moe_inter * cfg.moe_expert_latent_dim;
        let routed_experts_nvfp4_bytes =
            cfg.num_moe_blocks() * nvfp4_bytes(expert_elems_per_layer);

        let gdp_qkv_rows = (cfg.gdp_conv_dim() + cfg.gdp_output_dim()) / tp_div;
        let gdp_wo_cols = if rep_gdp_wo {
            cfg.gdp_output_dim()
        } else {
            cfg.gdp_output_dim() / tp_div
        };
        let dsa_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        let dsa_local_q_dim = dsa_q_dim / tp_div;
        let dsa_kv_dim = cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
        let dsa_wo_cols = if rep_dsa_wo { dsa_q_dim } else { dsa_local_q_dim };
        let dense_inter = if rep_dense {
            cfg.dense_ffn_hidden_dim
        } else {
            cfg.dense_ffn_hidden_dim / tp_div
        };
        let shared_inter = if rep_shared {
            cfg.moe_expert_hidden_dim
        } else {
            local_moe_inter
        };
        let latent_up_cols = if shard_latent_up {
            cfg.moe_expert_latent_dim / tp_div
        } else {
            cfg.moe_expert_latent_dim
        };

        let mut dense_elems = 0usize;
        for b in &cfg.blocks {
            match b.mixer {
                MixerType::GdpLinear => {
                    dense_elems += gdp_qkv_rows * d + d * gdp_wo_cols;
                }
                MixerType::DsaSparseMqa => {
                    dense_elems += (dsa_local_q_dim + 2 * dsa_kv_dim) * d + d * dsa_wo_cols;
                    if b.has_indexer {
                        dense_elems += cfg.dsa_indexer_n_heads * cfg.dsa_indexer_head_dim * d;
                    }
                }
            }
            match b.ffn {
                FfnType::Dense => {
                    dense_elems += 2 * dense_inter * d;
                }
                FfnType::LatentMoe => {
                    let shared = 2 * shared_inter * cfg.moe_num_shared_experts * d;
                    let latent = (cfg.moe_expert_latent_dim + latent_up_cols) * d;
                    dense_elems += shared + latent;
                }
                FfnType::None => {}
            }
        }
        let dense_trunk_nvfp4_bytes = nvfp4_bytes(dense_elems);
        let dense_swizzled_scales_bytes = swz_scale_bytes(dense_elems);

        let embeddings_bf16_bytes = cfg.vocab_size * d * 2;
        let lm_head_vocab = if shard_lm_head {
            cfg.vocab_size / tp_div
        } else {
            cfg.vocab_size
        };
        let lm_head_elems = lm_head_vocab * d;
        let lm_head_bytes = match lm_head_quant {
            LmHeadQuant::Bf16 => lm_head_elems * 2,
            LmHeadQuant::Fp8TargetNvfp4Draft => {
                lm_head_elems + lm_head_elems / 32 * 4 + nvfp4_bytes(lm_head_elems)
            }
            LmHeadQuant::Nvfp4 => nvfp4_bytes(lm_head_elems),
        };

        let routers = cfg.num_moe_blocks() * (cfg.moe_num_experts * d * 2 + cfg.moe_num_experts * 4);
        let gdp_local_nv = cfg.gdp_n_v_heads / tp_div;
        let gdp_local_conv = cfg.gdp_conv_dim() / tp_div;
        let gdp_misc = cfg.num_gdp_blocks()
            * (gdp_local_nv * (1 + cfg.gdp_num_householder) * d * 2
                + cfg.gdp_conv_kernel * gdp_local_conv * 4
                + gdp_local_nv * 8);
        let dsa_misc = cfg.num_dsa_blocks()
            * ((cfg.dsa_indexer_head_dim + cfg.dsa_indexer_n_heads) * d * 2);
        let norms = 256 * d * 4;
        let sensitive_misc_bytes = routers + gdp_misc + dsa_misc + norms;

        let mtp_weights_bytes = if include_mtp && cfg.mtp_num_layers > 0 {
            let mtp_experts = nvfp4_bytes(expert_elems_per_layer);
            let mtp_dense_elems = (2 * d * d)
                + (dsa_local_q_dim + 2 * dsa_kv_dim) * d
                + d * dsa_wo_cols
                + cfg.dsa_indexer_n_heads * cfg.dsa_indexer_head_dim * d
                + 2 * shared_inter * d
                + (cfg.moe_expert_latent_dim + latent_up_cols) * d;
            let mtp_dense = nvfp4_bytes(mtp_dense_elems) + swz_scale_bytes(mtp_dense_elems);
            let mtp_misc = cfg.moe_num_experts * d * 2 + 16 * d * 4;
            cfg.mtp_num_layers * (mtp_experts + mtp_dense + mtp_misc)
        } else {
            0
        };

        Self {
            routed_experts_nvfp4_bytes,
            dense_trunk_nvfp4_bytes,
            dense_swizzled_scales_bytes,
            embeddings_bf16_bytes,
            lm_head_bytes,
            sensitive_misc_bytes,
            mtp_weights_bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Gb10UmaRequest {
    pub max_context_tokens: usize,
    pub max_concurrent_slots: usize,
    pub main_kv_dtype: KvCacheDType,
    pub lm_head_quant: LmHeadQuant,
    pub include_mtp: bool,
    pub os_reserve_bytes: usize,
}

impl Default for Gb10UmaRequest {
    fn default() -> Self {
        Self {
            max_context_tokens: 1_048_576,
            max_concurrent_slots: 64,
            main_kv_dtype: KvCacheDType::Fp8E4M3,
            lm_head_quant: LmHeadQuant::Fp8TargetNvfp4Draft,
            include_mtp: true,
            os_reserve_bytes: DEFAULT_OS_RESERVE_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Gb10UmaPlan {
    pub weights: WeightFootprint,
    pub gdp_state_pool_bytes: usize,
    pub kv_and_indexer_pool_bytes: usize,
    pub scratch_and_cublas_bytes: usize,
    pub os_reserve_bytes: usize,
    pub used_bytes: usize,
    pub headroom_bytes: usize,
    pub max_kv_tokens_capacity: usize,
}

pub fn plan_gb10_uma_budget(
    cfg: &NemoChonkConfig,
    req: &Gb10UmaRequest,
) -> Result<Gb10UmaPlan, Gb10PlanError> {
    let weights = WeightFootprint::estimate(cfg, req.lm_head_quant, req.include_mtp);
    let gdp_state_pool_bytes = cfg.gdp_state_bytes_per_slot() * req.max_concurrent_slots;
    let bytes_per_tok = cfg.kv_and_indexer_bytes_per_token(req.main_kv_dtype, req.include_mtp);
    let kv_and_indexer_pool_bytes = bytes_per_tok * req.max_context_tokens;
    let scratch_and_cublas_bytes = 1536 * 1024 * 1024;

    let used_bytes = weights.total_bytes()
        + gdp_state_pool_bytes
        + kv_and_indexer_pool_bytes
        + scratch_and_cublas_bytes
        + req.os_reserve_bytes;

    if used_bytes > GB10_UMA_BYTES {
        return Err(Gb10PlanError::OutOfMemory {
            required_bytes: used_bytes,
            available_bytes: GB10_UMA_BYTES,
        });
    }

    let headroom_bytes = GB10_UMA_BYTES - used_bytes;
    let max_kv_tokens_capacity = (kv_and_indexer_pool_bytes + headroom_bytes) / bytes_per_tok;

    Ok(Gb10UmaPlan {
        weights,
        gdp_state_pool_bytes,
        kv_and_indexer_pool_bytes,
        scratch_and_cublas_bytes,
        os_reserve_bytes: req.os_reserve_bytes,
        used_bytes,
        headroom_bytes,
        max_kv_tokens_capacity,
    })
}

pub const DEFAULT_PREFIX_CHECKPOINTS: usize = 16;
pub const DEFAULT_GDP_SNAPSHOT_SLOTS: usize = 4;
pub const DEFAULT_HOST_STAGING_BYTES: usize = 128 * 1024 * 1024;
pub const DEFAULT_CUDA_RUNTIME_RESERVE_BYTES: usize = 512 * 1024 * 1024;
pub const SAFETY_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;

pub fn w2_layer_transpose_tmp_bytes(cfg: &NemoChonkConfig) -> usize {
    let elems = cfg.moe_num_experts * cfg.moe_expert_latent_dim * cfg.moe_expert_hidden_dim;
    elems / 2 + elems / 16
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Gb10UmaDetailedRequest {
    pub base: Gb10UmaRequest,
    pub prefix_checkpoints: usize,
    pub gdp_snapshot_slots: usize,
    pub host_staging_bytes: usize,
    pub w2_transpose_tmp_bytes: usize,
    pub cuda_runtime_reserve_bytes: usize,
}

impl Default for Gb10UmaDetailedRequest {
    fn default() -> Self {
        let cfg = NemoChonkConfig::nano_95b_a7b();
        Self {
            base: Gb10UmaRequest::default(),
            prefix_checkpoints: DEFAULT_PREFIX_CHECKPOINTS,
            gdp_snapshot_slots: DEFAULT_GDP_SNAPSHOT_SLOTS,
            host_staging_bytes: DEFAULT_HOST_STAGING_BYTES,
            w2_transpose_tmp_bytes: w2_layer_transpose_tmp_bytes(&cfg),
            cuda_runtime_reserve_bytes: DEFAULT_CUDA_RUNTIME_RESERVE_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Gb10UmaDetailedPlan {
    pub base: Gb10UmaPlan,
    pub prefix_cache_bytes: usize,
    pub gdp_snapshots_bytes: usize,
    pub host_staging_bytes: usize,
    pub w2_transpose_tmp_bytes: usize,
    pub cuda_runtime_reserve_bytes: usize,
    pub runtime_used_bytes: usize,
    pub peak_boot_bytes: usize,
    pub runtime_headroom_bytes: usize,
    pub recommended_max_prefix_checkpoints: usize,
}

pub fn plan_gb10_uma_budget_detailed(
    cfg: &NemoChonkConfig,
    req: &Gb10UmaDetailedRequest,
) -> Result<Gb10UmaDetailedPlan, Gb10PlanError> {
    let base = plan_gb10_uma_budget(cfg, &req.base)?;
    let gdp_slot_bytes = cfg.gdp_state_bytes_per_slot();
    let prefix_cache_bytes = gdp_slot_bytes.saturating_mul(req.prefix_checkpoints);
    let gdp_snapshots_bytes = gdp_slot_bytes.saturating_mul(req.gdp_snapshot_slots);

    let runtime_used_bytes = base
        .used_bytes
        .saturating_add(prefix_cache_bytes)
        .saturating_add(gdp_snapshots_bytes)
        .saturating_add(req.cuda_runtime_reserve_bytes);
    let peak_boot_bytes = runtime_used_bytes
        .saturating_add(req.host_staging_bytes)
        .saturating_add(req.w2_transpose_tmp_bytes);
    let required_peak = runtime_used_bytes.max(peak_boot_bytes);

    if required_peak > GB10_UMA_BYTES {
        return Err(Gb10PlanError::OutOfMemory {
            required_bytes: required_peak,
            available_bytes: GB10_UMA_BYTES,
        });
    }

    let runtime_headroom_bytes = GB10_UMA_BYTES - runtime_used_bytes;
    let boot_extras = req.host_staging_bytes.saturating_add(req.w2_transpose_tmp_bytes);
    let usable_for_prefix = runtime_headroom_bytes
        .saturating_add(prefix_cache_bytes)
        .saturating_sub(boot_extras.max(SAFETY_HEADROOM_BYTES));
    let recommended_max_prefix_checkpoints =
        usable_for_prefix.checked_div(gdp_slot_bytes).unwrap_or(0);

    Ok(Gb10UmaDetailedPlan {
        base,
        prefix_cache_bytes,
        gdp_snapshots_bytes,
        host_staging_bytes: req.host_staging_bytes,
        w2_transpose_tmp_bytes: req.w2_transpose_tmp_bytes,
        cuda_runtime_reserve_bytes: req.cuda_runtime_reserve_bytes,
        runtime_used_bytes,
        peak_boot_bytes,
        runtime_headroom_bytes,
        recommended_max_prefix_checkpoints,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tp2ShardLayout {
    pub replicate_shared: bool,
    pub replicate_dense: bool,
    pub replicate_gdp_wo: bool,
    pub replicate_dsa_wo: bool,
    pub shard_lm_head: bool,
    pub shard_latent_up: bool,
    pub pretransposed_w2: bool,
}

impl Tp2ShardLayout {
    pub const fn replicated_all() -> Self {
        Self {
            replicate_shared: true,
            replicate_dense: true,
            replicate_gdp_wo: true,
            replicate_dsa_wo: true,
            shard_lm_head: false,
            shard_latent_up: false,
            pretransposed_w2: false,
        }
    }

    pub const fn default_sharded() -> Self {
        Self {
            replicate_shared: false,
            replicate_dense: false,
            replicate_gdp_wo: false,
            replicate_dsa_wo: false,
            shard_lm_head: false,
            shard_latent_up: false,
            pretransposed_w2: false,
        }
    }

    pub const fn fully_sharded_with_lm_head() -> Self {
        Self {
            replicate_shared: false,
            replicate_dense: false,
            replicate_gdp_wo: false,
            replicate_dsa_wo: false,
            shard_lm_head: true,
            shard_latent_up: true,
            pretransposed_w2: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Tp2UmaRequest {
    pub max_context_tokens_total: usize,
    pub max_concurrent_slots: usize,
    pub main_kv_dtype: KvCacheDType,
    pub lm_head_quant: LmHeadQuant,
    pub include_mtp: bool,
    pub layout: Tp2ShardLayout,
    pub prefix_checkpoints: usize,
    pub gdp_snapshot_slots: usize,
    pub rdma_ring_bytes_per_rank: usize,
    pub host_staging_bytes: usize,
    pub cuda_runtime_reserve_bytes: usize,
    pub os_reserve_bytes: usize,
}

impl Tp2UmaRequest {
    pub const fn replicated_all() -> Self {
        Self {
            max_context_tokens_total: 2 * 1_048_576,
            max_concurrent_slots: 64,
            main_kv_dtype: KvCacheDType::Fp8E4M3,
            lm_head_quant: LmHeadQuant::Fp8TargetNvfp4Draft,
            include_mtp: true,
            layout: Tp2ShardLayout::replicated_all(),
            prefix_checkpoints: 32,
            gdp_snapshot_slots: 6,
            rdma_ring_bytes_per_rank: GB10_TP2_RDMA_RING_BYTES,
            host_staging_bytes: DEFAULT_HOST_STAGING_BYTES,
            cuda_runtime_reserve_bytes: DEFAULT_CUDA_RUNTIME_RESERVE_BYTES,
            os_reserve_bytes: DEFAULT_OS_RESERVE_BYTES,
        }
    }

    pub const fn fully_sharded_with_lm_head() -> Self {
        Self {
            layout: Tp2ShardLayout::fully_sharded_with_lm_head(),
            ..Self::replicated_all()
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Tp2UmaPlan {
    pub cluster_total_uma_bytes: usize,
    pub weights_per_rank: WeightFootprint,
    pub gdp_state_pool_bytes_per_rank: usize,
    pub kv_and_indexer_pool_bytes_per_rank: usize,
    pub prefix_cache_bytes_per_rank: usize,
    pub gdp_snapshots_bytes_per_rank: usize,
    pub rdma_ring_bytes_per_rank: usize,
    pub scratch_and_cublas_bytes_per_rank: usize,
    pub w2_transpose_tmp_bytes: usize,
    pub per_rank_used_bytes: usize,
    pub per_rank_peak_boot_bytes: usize,
    pub per_rank_headroom_bytes: usize,
    pub max_kv_tokens_capacity_per_rank: usize,
    pub fits_two_1m_contexts: bool,
    pub recommended_max_prefix_checkpoints: usize,
}

pub fn plan_tp2_uma_budget(
    cfg: &NemoChonkConfig,
    req: &Tp2UmaRequest,
) -> Result<Tp2UmaPlan, Gb10PlanError> {
    let local_cfg = cfg.clone().with_tp_size(GB10_TP2_NUM_RANKS as u32);
    let weights_per_rank =
        WeightFootprint::estimate_tp2(cfg, req.lm_head_quant, req.include_mtp, &req.layout);
    let gdp_slot_bytes = local_cfg.gdp_state_bytes_per_slot();
    let gdp_state_pool_bytes_per_rank = gdp_slot_bytes.saturating_mul(req.max_concurrent_slots);
    let bytes_per_tok = cfg.kv_and_indexer_bytes_per_token(req.main_kv_dtype, req.include_mtp);
    let kv_and_indexer_pool_bytes_per_rank =
        bytes_per_tok.saturating_mul(req.max_context_tokens_total);
    let prefix_cache_bytes_per_rank = gdp_slot_bytes.saturating_mul(req.prefix_checkpoints);
    let gdp_snapshots_bytes_per_rank = gdp_slot_bytes.saturating_mul(req.gdp_snapshot_slots);
    let scratch_and_cublas_bytes_per_rank = 1536 * 1024 * 1024;
    let w2_transpose_tmp_bytes = if req.layout.pretransposed_w2 {
        0
    } else {
        w2_layer_transpose_tmp_bytes(&local_cfg)
    };

    let per_rank_used_bytes = weights_per_rank
        .total_bytes()
        .saturating_add(gdp_state_pool_bytes_per_rank)
        .saturating_add(kv_and_indexer_pool_bytes_per_rank)
        .saturating_add(prefix_cache_bytes_per_rank)
        .saturating_add(gdp_snapshots_bytes_per_rank)
        .saturating_add(req.rdma_ring_bytes_per_rank)
        .saturating_add(scratch_and_cublas_bytes_per_rank)
        .saturating_add(req.cuda_runtime_reserve_bytes)
        .saturating_add(req.os_reserve_bytes);
    let per_rank_peak_boot_bytes = per_rank_used_bytes
        .saturating_add(req.host_staging_bytes)
        .saturating_add(w2_transpose_tmp_bytes);
    let required_peak = per_rank_used_bytes.max(per_rank_peak_boot_bytes);
    if required_peak > GB10_UMA_BYTES {
        return Err(Gb10PlanError::OutOfMemory {
            required_bytes: required_peak,
            available_bytes: GB10_UMA_BYTES,
        });
    }

    let per_rank_headroom_bytes = GB10_UMA_BYTES - per_rank_used_bytes;
    let max_kv_tokens_capacity_per_rank =
        kv_and_indexer_pool_bytes_per_rank.saturating_add(per_rank_headroom_bytes) / bytes_per_tok;
    let fits_two_1m_contexts = max_kv_tokens_capacity_per_rank >= 2 * 1_048_576;
    let boot_extras = req.host_staging_bytes.saturating_add(w2_transpose_tmp_bytes);
    let usable_for_prefix = per_rank_headroom_bytes
        .saturating_add(prefix_cache_bytes_per_rank)
        .saturating_sub(boot_extras.max(SAFETY_HEADROOM_BYTES));
    let recommended_max_prefix_checkpoints =
        usable_for_prefix.checked_div(gdp_slot_bytes).unwrap_or(0);

    Ok(Tp2UmaPlan {
        cluster_total_uma_bytes: GB10_TP2_TOTAL_UMA_BYTES,
        weights_per_rank,
        gdp_state_pool_bytes_per_rank,
        kv_and_indexer_pool_bytes_per_rank,
        prefix_cache_bytes_per_rank,
        gdp_snapshots_bytes_per_rank,
        rdma_ring_bytes_per_rank: req.rdma_ring_bytes_per_rank,
        scratch_and_cublas_bytes_per_rank,
        w2_transpose_tmp_bytes,
        per_rank_used_bytes,
        per_rank_peak_boot_bytes,
        per_rank_headroom_bytes,
        max_kv_tokens_capacity_per_rank,
        fits_two_1m_contexts,
        recommended_max_prefix_checkpoints,
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ActiveBytesRoofline {
    pub active_bytes_per_step: usize,
    pub expected_emitted_tokens: f64,
    pub theoretical_tok_per_sec: f64,
}

impl ActiveBytesRoofline {
    pub fn c1_estimate(
        cfg: &NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        mtp_depth: usize,
        avg_accepted_total_tokens: f64,
    ) -> Self {
        Self::c1_estimate_inner(cfg, lm_head_quant, None, mtp_depth, avg_accepted_total_tokens)
    }

    pub fn c1_tp2_estimate(
        cfg: &NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        layout: &Tp2ShardLayout,
        mtp_depth: usize,
        avg_accepted_total_tokens: f64,
    ) -> Self {
        Self::c1_estimate_inner(
            cfg,
            lm_head_quant,
            Some(layout),
            mtp_depth,
            avg_accepted_total_tokens,
        )
    }

    fn c1_estimate_inner(
        cfg: &NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        tp2: Option<&Tp2ShardLayout>,
        mtp_depth: usize,
        avg_accepted_total_tokens: f64,
    ) -> Self {
        let fp = WeightFootprint::estimate_with_tp2_layout(cfg, lm_head_quant, mtp_depth > 0, tp2);
        let w = (1 + mtp_depth) as f64;
        let e = cfg.moe_num_experts as f64;
        let k = cfg.moe_top_k as f64;
        let unique_frac = 1.0 - ((e - k) / e).powf(w);
        let active_routed_bytes = (fp.routed_experts_nvfp4_bytes as f64 * unique_frac) as usize;
        let lm_div = if tp2.is_some_and(|l| l.shard_lm_head) {
            GB10_TP2_NUM_RANKS
        } else {
            1
        };
        let lm_vocab = cfg.vocab_size / lm_div;
        let target_lm_bytes = match lm_head_quant {
            LmHeadQuant::Bf16 => lm_vocab * cfg.hidden_size * 2,
            LmHeadQuant::Fp8TargetNvfp4Draft => lm_vocab * cfg.hidden_size,
            LmHeadQuant::Nvfp4 => lm_vocab * cfg.hidden_size * 9 / 16,
        };
        let draft_lm_bytes = match lm_head_quant {
            LmHeadQuant::Bf16 => lm_vocab * cfg.hidden_size * 2,
            LmHeadQuant::Fp8TargetNvfp4Draft | LmHeadQuant::Nvfp4 => {
                lm_vocab * cfg.hidden_size * 9 / 16
            }
        };
        let mtp_dense_approx = if tp2.is_some() {
            24 * 1024 * 1024
        } else {
            48 * 1024 * 1024
        };
        let one_mtp_layer_bytes = (fp.routed_experts_nvfp4_bytes / cfg.num_moe_blocks())
            * cfg.moe_top_k
            / cfg.moe_num_experts
            + mtp_dense_approx
            + draft_lm_bytes;

        let active_bytes_per_step = fp.dense_trunk_nvfp4_bytes
            + active_routed_bytes
            + target_lm_bytes
            + fp.sensitive_misc_bytes
            + mtp_depth * one_mtp_layer_bytes;

        let step_s = (active_bytes_per_step as f64) / (GB10_STREAMING_BW_GBS * 1e9);
        let theoretical_tok_per_sec = avg_accepted_total_tokens / step_s;
        Self {
            active_bytes_per_step,
            expected_emitted_tokens: avg_accepted_total_tokens,
            theoretical_tok_per_sec,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gb10_uma_plan_fits_1m_context_and_64_slots_with_mtp() {
        let cfg = NemoChonkConfig::nano_95b_a7b();
        let plan = plan_gb10_uma_budget(&cfg, &Gb10UmaRequest::default()).unwrap();
        assert!(plan.weights.total_bytes() < 65 * 1024 * 1024 * 1024);
        assert!(plan.headroom_bytes > 30 * 1024 * 1024 * 1024);
        assert!(plan.max_kv_tokens_capacity >= 1_048_576);
    }

    #[test]
    fn green_ctx_ladder_selects_expected_gb10_splits() {
        assert_eq!(plan_gb10_split(4096, 0, false), Gb10GreenCtxLadder::FullGpu);
        assert_eq!(plan_gb10_split(0, 0, true), Gb10GreenCtxLadder::FullGpu);
        assert_eq!(
            plan_gb10_split(512, 0, true),
            Gb10GreenCtxLadder::RaggedInline
        );
        assert_eq!(
            plan_gb10_split(2048, 0, true),
            Gb10GreenCtxLadder::LightMixed
        );
        assert_eq!(Gb10GreenCtxLadder::LightMixed.sm_split(), (32, 16));
        assert_eq!(
            plan_gb10_split(8192, 0, true),
            Gb10GreenCtxLadder::HeavyMixed
        );
        assert_eq!(Gb10GreenCtxLadder::HeavyMixed.sm_split(), (40, 8));
        assert_eq!(
            plan_gb10_split(8192, LONG_CTX_FALLBACK_KV_BYTES + 1, true),
            Gb10GreenCtxLadder::LongCtxFallback
        );
        assert_eq!(Gb10GreenCtxLadder::LongCtxFallback.sm_split(), (24, 24));
        assert!(Gb10GreenCtxLadder::HeavyMixed.gate().enabled);
        assert!(!Gb10GreenCtxLadder::FullGpu.gate().enabled);
    }

    #[test]
    fn l2_policy_enforces_gb10_12mib_cap() {
        assert!(Gb10L2Policy::default_gb10().validate().is_ok());
        assert!(
            Gb10L2Policy {
                solo_decode_persist_bytes: 18 * 1024 * 1024,
                prefill_or_mixed_persist_bytes: 0,
            }
            .validate()
            .is_err()
        );
        assert!(
            Gb10L2Policy {
                solo_decode_persist_bytes: 8 * 1024 * 1024,
                prefill_or_mixed_persist_bytes: 4 * 1024 * 1024,
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn mtp_depth3_roofline_exceeds_70_tok_per_sec() {
        let cfg = NemoChonkConfig::nano_95b_a7b();
        let no_mtp = ActiveBytesRoofline::c1_estimate(&cfg, LmHeadQuant::Fp8TargetNvfp4Draft, 0, 1.0);
        let with_mtp =
            ActiveBytesRoofline::c1_estimate(&cfg, LmHeadQuant::Fp8TargetNvfp4Draft, 3, 3.0);
        assert!(no_mtp.theoretical_tok_per_sec > 55.0);
        assert!(with_mtp.theoretical_tok_per_sec > 90.0);
    }

    #[test]
    fn detailed_uma_plan_accounts_for_prefix_cache_and_boot_peak() {
        let cfg = NemoChonkConfig::nano_95b_a7b();
        let req = Gb10UmaDetailedRequest::default();
        let plan = plan_gb10_uma_budget_detailed(&cfg, &req).unwrap();
        let per_ckpt = cfg.gdp_state_bytes_per_slot();
        assert_eq!(plan.prefix_cache_bytes, req.prefix_checkpoints * per_ckpt);
        assert_eq!(plan.gdp_snapshots_bytes, req.gdp_snapshot_slots * per_ckpt);
        assert_eq!(plan.w2_transpose_tmp_bytes, w2_layer_transpose_tmp_bytes(&cfg));
        assert!(plan.w2_transpose_tmp_bytes > 800 * 1024 * 1024);
        assert!(plan.peak_boot_bytes > plan.runtime_used_bytes);
        assert!(plan.peak_boot_bytes <= GB10_UMA_BYTES);
        assert!(plan.recommended_max_prefix_checkpoints >= 128);

        let zero_copy_req = Gb10UmaDetailedRequest {
            host_staging_bytes: 0,
            w2_transpose_tmp_bytes: 0,
            ..req
        };
        let zc_plan = plan_gb10_uma_budget_detailed(&cfg, &zero_copy_req).unwrap();
        assert_eq!(zc_plan.peak_boot_bytes, zc_plan.runtime_used_bytes);

        let oom_req = Gb10UmaDetailedRequest {
            prefix_checkpoints: 4096,
            ..req
        };
        assert!(matches!(
            plan_gb10_uma_budget_detailed(&cfg, &oom_req),
            Err(Gb10PlanError::OutOfMemory { .. })
        ));
    }

    #[test]
    fn tp2_uma_plan_models_2x_121gib_and_two_concurrent_1m_contexts() {
        let cfg = NemoChonkConfig::nano_95b_a7b();
        let tp2_rep = Tp2UmaRequest::replicated_all();
        let rep_plan = plan_tp2_uma_budget(&cfg, &tp2_rep).unwrap();
        assert_eq!(rep_plan.cluster_total_uma_bytes, 2 * GB10_UMA_BYTES);
        assert_eq!(rep_plan.kv_and_indexer_pool_bytes_per_rank, cfg.kv_and_indexer_bytes_per_token(KvCacheDType::Fp8E4M3, true) * 2 * 1_048_576);
        assert!(rep_plan.fits_two_1m_contexts);
        // GDP state is halved per rank under TP=2 (12 heads/rank instead of 24).
        let tp1_gdp_64 = cfg.gdp_state_bytes_per_slot() * 64;
        assert!(rep_plan.gdp_state_pool_bytes_per_rank < tp1_gdp_64 * 6 / 10);
        // Replicated-all TP=2 weight footprint is ~28.81 GiB per rank.
        let rep_gib = rep_plan.weights_per_rank.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(rep_gib > 28.0 && rep_gib < 29.5, "got {rep_gib:.2} GiB");

        let sharded_req = Tp2UmaRequest::fully_sharded_with_lm_head();
        let sh_plan = plan_tp2_uma_budget(&cfg, &sharded_req).unwrap();
        assert!(sh_plan.weights_per_rank.total_bytes() < rep_plan.weights_per_rank.total_bytes());
        assert_eq!(sh_plan.w2_transpose_tmp_bytes, 0);
        assert!(sh_plan.fits_two_1m_contexts);
        assert!(sh_plan.max_kv_tokens_capacity_per_rank >= 2 * 1_048_576);
        assert!(sh_plan.recommended_max_prefix_checkpoints >= 256);

        // OOM fails closed when impossible context/checkpoints requested.
        let oom_tp2 = Tp2UmaRequest {
            max_context_tokens_total: 16 * 1_048_576,
            prefix_checkpoints: 2048,
            ..sharded_req
        };
        assert!(matches!(
            plan_tp2_uma_budget(&cfg, &oom_tp2),
            Err(Gb10PlanError::OutOfMemory { .. })
        ));

        // C=1 roofline drops dramatically when dense/shared/wo/lm_head are sharded.
        let r_rep = ActiveBytesRoofline::c1_tp2_estimate(
            &cfg,
            LmHeadQuant::Fp8TargetNvfp4Draft,
            &Tp2ShardLayout::replicated_all(),
            0,
            1.0,
        );
        let r_sh = ActiveBytesRoofline::c1_tp2_estimate(
            &cfg,
            LmHeadQuant::Fp8TargetNvfp4Draft,
            &Tp2ShardLayout::fully_sharded_with_lm_head(),
            0,
            1.0,
        );
        assert!(r_rep.active_bytes_per_step > r_sh.active_bytes_per_step + 700 * 1024 * 1024);
        assert!(r_sh.theoretical_tok_per_sec > 115.0, "got {:.1}", r_sh.theoretical_tok_per_sec);
    }
}
