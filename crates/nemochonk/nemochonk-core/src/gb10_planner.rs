use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{FfnType, KvCacheDType, MixerType, NemoChonkConfig};

pub const GB10_UMA_BYTES: usize = 121 * 1024 * 1024 * 1024;
pub const GB10_L2_BYTES: usize = 24 * 1024 * 1024;
pub const MAX_L2_PERSIST_BYTES: usize = 12 * 1024 * 1024;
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
        let nvfp4_bytes = |elems: usize| elems / 2 + elems / 16;
        let swz_scale_bytes = |elems: usize| elems / 16;
        let d = cfg.hidden_size;

        let expert_elems_per_layer =
            cfg.moe_num_experts * 2 * cfg.moe_expert_hidden_dim * cfg.moe_expert_latent_dim;
        let routed_experts_nvfp4_bytes =
            cfg.num_moe_blocks() * nvfp4_bytes(expert_elems_per_layer);

        let mut dense_elems = 0usize;
        for b in &cfg.blocks {
            match b.mixer {
                MixerType::GdpLinear => {
                    dense_elems += (cfg.gdp_conv_dim() + cfg.gdp_output_dim()) * d;
                    dense_elems += d * cfg.gdp_output_dim();
                }
                MixerType::DsaSparseMqa => {
                    let q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
                    let kv_dim = cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
                    dense_elems += (q_dim + 2 * kv_dim) * d + d * q_dim;
                    if b.has_indexer {
                        dense_elems += cfg.dsa_indexer_n_heads * cfg.dsa_indexer_head_dim * d;
                    }
                }
            }
            match b.ffn {
                FfnType::Dense => {
                    dense_elems += 2 * cfg.dense_ffn_hidden_dim * d;
                }
                FfnType::LatentMoe => {
                    let shared =
                        2 * cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts * d;
                    let latent = 2 * cfg.moe_expert_latent_dim * d;
                    dense_elems += shared + latent;
                }
                FfnType::None => {}
            }
        }
        let dense_trunk_nvfp4_bytes = nvfp4_bytes(dense_elems);
        let dense_swizzled_scales_bytes = swz_scale_bytes(dense_elems);

        let embeddings_bf16_bytes = cfg.vocab_size * d * 2;
        let lm_head_elems = cfg.vocab_size * d;
        let lm_head_bytes = match lm_head_quant {
            LmHeadQuant::Bf16 => lm_head_elems * 2,
            LmHeadQuant::Fp8TargetNvfp4Draft => {
                lm_head_elems + lm_head_elems / 32 * 4 + nvfp4_bytes(lm_head_elems)
            }
            LmHeadQuant::Nvfp4 => nvfp4_bytes(lm_head_elems),
        };

        let routers = cfg.num_moe_blocks() * (cfg.moe_num_experts * d * 2 + cfg.moe_num_experts * 4);
        let gdp_misc = cfg.num_gdp_blocks()
            * (cfg.gdp_n_v_heads * (1 + cfg.gdp_num_householder) * d * 2
                + cfg.gdp_conv_kernel * cfg.gdp_conv_dim() * 4
                + cfg.gdp_n_v_heads * 8);
        let dsa_misc = cfg.num_dsa_blocks()
            * ((cfg.dsa_indexer_head_dim + cfg.dsa_indexer_n_heads) * d * 2);
        let norms = 256 * d * 4;
        let sensitive_misc_bytes = routers + gdp_misc + dsa_misc + norms;

        let mtp_weights_bytes = if include_mtp && cfg.mtp_num_layers > 0 {
            let mtp_experts = nvfp4_bytes(expert_elems_per_layer);
            let q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
            let kv_dim = cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
            let mtp_dense_elems = (2 * d * d)
                + (q_dim + 2 * kv_dim) * d
                + d * q_dim
                + cfg.dsa_indexer_n_heads * cfg.dsa_indexer_head_dim * d
                + 2 * cfg.moe_expert_hidden_dim * d
                + 2 * cfg.moe_expert_latent_dim * d;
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
        let fp = WeightFootprint::estimate(cfg, lm_head_quant, mtp_depth > 0);
        let w = (1 + mtp_depth) as f64;
        let e = cfg.moe_num_experts as f64;
        let k = cfg.moe_top_k as f64;
        let unique_frac = 1.0 - ((e - k) / e).powf(w);
        let active_routed_bytes = (fp.routed_experts_nvfp4_bytes as f64 * unique_frac) as usize;
        let target_lm_bytes = match lm_head_quant {
            LmHeadQuant::Bf16 => cfg.vocab_size * cfg.hidden_size * 2,
            LmHeadQuant::Fp8TargetNvfp4Draft => cfg.vocab_size * cfg.hidden_size,
            LmHeadQuant::Nvfp4 => cfg.vocab_size * cfg.hidden_size * 9 / 16,
        };
        let draft_lm_bytes = match lm_head_quant {
            LmHeadQuant::Bf16 => cfg.vocab_size * cfg.hidden_size * 2,
            LmHeadQuant::Fp8TargetNvfp4Draft | LmHeadQuant::Nvfp4 => {
                cfg.vocab_size * cfg.hidden_size * 9 / 16
            }
        };
        let one_mtp_layer_bytes = (fp.routed_experts_nvfp4_bytes / cfg.num_moe_blocks())
            * cfg.moe_top_k
            / cfg.moe_num_experts
            + 48 * 1024 * 1024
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
}
