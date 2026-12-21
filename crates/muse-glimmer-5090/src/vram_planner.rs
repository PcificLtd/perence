use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::model_config::{
    DFLASH2_HEAD_DIM, DFLASH2_KV_HEADS, DFLASH2_NUM_LAYERS, DFLASH2_SWA_WINDOW, HEAD_DIM,
    KvCacheDType, MAX_POSITION_EMBEDDINGS, NUM_GLOBAL_NOPE_LAYERS, NUM_KEY_VALUE_HEADS,
    NUM_SWA_LAYERS, SWA_WINDOW,
};
use crate::{RTX5090_FP4_DENSE_TFLOPS, RTX5090_FP16_FP32ACC_TFLOPS, RTX5090_SUSTAINED_BW_GBS};

pub const MIN_CONTEXT_TOKENS: usize = 4_096;
pub const MAX_CONTEXT_TOKENS: usize = MAX_POSITION_EMBEDDINGS;
pub const MAX_CONCURRENT_SLOTS: usize = 64;
pub const KV_PAGE_SIZE_TOKENS: usize = 64;
pub const ELASTIC_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;
pub const MIN_VRAM_HEADROOM_BYTES: usize = 1_536 * 1024 * 1024;
pub const VISION_SCRATCH_BYTES: usize = 512 * 1024 * 1024;
pub const DFLASH2_TAPS_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextPreset {
    Ctx64K,
    Ctx128K,
    Ctx256K,
    Ctx300K,
    Ctx512K,
    Ctx1M,
}

impl ContextPreset {
    pub const fn tokens(self) -> usize {
        match self {
            Self::Ctx64K => 65_536,
            Self::Ctx128K => 131_072,
            Self::Ctx256K => 262_144,
            Self::Ctx300K => 307_200,
            Self::Ctx512K => 524_288,
            Self::Ctx1M => 1_048_576,
        }
    }

    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "64k" | "65536" => Some(Self::Ctx64K),
            "128k" | "131072" => Some(Self::Ctx128K),
            "256k" | "262144" => Some(Self::Ctx256K),
            "300k" | "307200" => Some(Self::Ctx300K),
            "512k" | "524288" => Some(Self::Ctx512K),
            "1m" | "1024k" | "1048576" => Some(Self::Ctx1M),
            _ => None,
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum VramPlanError {
    #[error("unsupported context length {0}: must be in 4096..=1048576")]
    UnsupportedContext(usize),
    #[error("unsupported slot count {0}: must be in 1..=64")]
    UnsupportedSlots(usize),
    #[error(
        "insufficient VRAM: need {required_bytes} bytes (weights={weights_bytes}) in {total_vram_bytes}"
    )]
    InsufficientVram {
        total_vram_bytes: usize,
        weights_bytes: usize,
        required_bytes: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Muse5090VramRequest {
    pub total_vram_bytes: usize,
    pub model_weights_bytes: usize,
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub kv_dtype: KvCacheDType,
    pub swa_dtype: KvCacheDType,
    pub enable_dflash2: bool,
    pub enable_vision_scratch: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Muse5090VramPlan {
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub kv_dtype: KvCacheDType,
    pub swa_dtype: KvCacheDType,
    pub unified_elastic_vmm: bool,
    pub elastic_vmm_granularity_bytes: usize,
    pub elastic_vmm_initial_mapped_bytes: usize,
    pub global_kv_pages: usize,
    pub global_kv_pool_bytes: usize,
    pub target_swa_bytes_per_slot: usize,
    pub draft_swa_bytes_per_slot: usize,
    pub swa_ring_bytes_per_slot: usize,
    pub total_swa_pool_bytes: usize,
    pub runtime_headroom_bytes: usize,
    pub total_committed_bytes: usize,
    pub free_vram_bytes: usize,
}

pub const fn global_kv_page_bytes(kv_dtype: KvCacheDType) -> usize {
    let payload = NUM_GLOBAL_NOPE_LAYERS
        * 2
        * NUM_KEY_VALUE_HEADS
        * HEAD_DIM
        * KV_PAGE_SIZE_TOKENS
        * kv_dtype.bytes_per_elem();
    let scales = match kv_dtype {
        KvCacheDType::Fp8E4M3 => NUM_GLOBAL_NOPE_LAYERS * 2 * NUM_KEY_VALUE_HEADS * KV_PAGE_SIZE_TOKENS * 4,
        KvCacheDType::Bf16 => 0,
    };
    payload + scales
}

pub const fn target_swa_ring_bytes(swa_dtype: KvCacheDType) -> usize {
    let payload =
        NUM_SWA_LAYERS * 2 * NUM_KEY_VALUE_HEADS * HEAD_DIM * SWA_WINDOW * swa_dtype.bytes_per_elem();
    let scales = match swa_dtype {
        KvCacheDType::Fp8E4M3 => NUM_SWA_LAYERS * 2 * NUM_KEY_VALUE_HEADS * SWA_WINDOW * 4,
        KvCacheDType::Bf16 => 0,
    };
    payload + scales
}

pub const fn draft_swa_ring_bytes(swa_dtype: KvCacheDType) -> usize {
    let payload = DFLASH2_NUM_LAYERS
        * 2
        * DFLASH2_KV_HEADS
        * DFLASH2_HEAD_DIM
        * DFLASH2_SWA_WINDOW
        * swa_dtype.bytes_per_elem();
    let scales = match swa_dtype {
        KvCacheDType::Fp8E4M3 => DFLASH2_NUM_LAYERS * 2 * DFLASH2_KV_HEADS * DFLASH2_SWA_WINDOW * 4,
        KvCacheDType::Bf16 => 0,
    };
    payload + scales
}

pub fn plan_muse5090_vram(req: Muse5090VramRequest) -> Result<Muse5090VramPlan, VramPlanError> {
    if !(MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&req.max_seq_len) {
        return Err(VramPlanError::UnsupportedContext(req.max_seq_len));
    }
    if req.max_concurrent_slots == 0 || req.max_concurrent_slots > MAX_CONCURRENT_SLOTS {
        return Err(VramPlanError::UnsupportedSlots(req.max_concurrent_slots));
    }

    let global_kv_pages = req.max_seq_len.div_ceil(KV_PAGE_SIZE_TOKENS);
    let global_kv_pool_bytes = align_up(
        global_kv_pages * global_kv_page_bytes(req.kv_dtype),
        ELASTIC_VMM_GRANULARITY_BYTES,
    );
    let initial_tokens = req.max_seq_len.min(16_384);
    let elastic_vmm_initial_mapped_bytes = align_up(
        initial_tokens.div_ceil(KV_PAGE_SIZE_TOKENS) * global_kv_page_bytes(req.kv_dtype),
        ELASTIC_VMM_GRANULARITY_BYTES,
    );

    let target_swa_bytes_per_slot = target_swa_ring_bytes(req.swa_dtype);
    let draft_swa_bytes_per_slot = if req.enable_dflash2 {
        draft_swa_ring_bytes(req.swa_dtype)
    } else {
        0
    };
    let swa_ring_bytes_per_slot = target_swa_bytes_per_slot + draft_swa_bytes_per_slot;
    let total_swa_pool_bytes = req.max_concurrent_slots * swa_ring_bytes_per_slot;

    let runtime_headroom_bytes = MIN_VRAM_HEADROOM_BYTES
        + if req.enable_vision_scratch {
            VISION_SCRATCH_BYTES
        } else {
            0
        }
        + if req.enable_dflash2 {
            DFLASH2_TAPS_SCRATCH_BYTES
        } else {
            0
        };

    let required_bytes = req
        .model_weights_bytes
        .saturating_add(global_kv_pool_bytes)
        .saturating_add(total_swa_pool_bytes)
        .saturating_add(runtime_headroom_bytes);

    if required_bytes > req.total_vram_bytes {
        return Err(VramPlanError::InsufficientVram {
            total_vram_bytes: req.total_vram_bytes,
            weights_bytes: req.model_weights_bytes,
            required_bytes,
        });
    }

    Ok(Muse5090VramPlan {
        max_seq_len: req.max_seq_len,
        max_concurrent_slots: req.max_concurrent_slots,
        kv_dtype: req.kv_dtype,
        swa_dtype: req.swa_dtype,
        unified_elastic_vmm: true,
        elastic_vmm_granularity_bytes: ELASTIC_VMM_GRANULARITY_BYTES,
        elastic_vmm_initial_mapped_bytes,
        global_kv_pages,
        global_kv_pool_bytes,
        target_swa_bytes_per_slot,
        draft_swa_bytes_per_slot,
        swa_ring_bytes_per_slot,
        total_swa_pool_bytes,
        runtime_headroom_bytes,
        total_committed_bytes: required_bytes,
        free_vram_bytes: req.total_vram_bytes - required_bytes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Muse5090Roofline {
    pub target_blocks_nvfp4_gb: f64,
    pub target_lm_head_nvfp4_gb: f64,
    pub dflash2_read_gb: f64,
    pub bw_utilization: f64,
    pub round_mem_ms: f64,
    pub plain_decode_tps: f64,
    pub expected_accepted_tokens: f64,
    pub dflash2_decode_tps: f64,
    pub w4a16_attn_plus_w4a4_mlp_knee_b: usize,
}

pub fn compute_muse5090_roofline(bw_utilization: f64, expected_accepted: f64) -> Muse5090Roofline {
    let attn_params = 52.0 * (6656.0 * 4096.0 * 3.0 + 6656.0 * 256.0 * 2.0);
    let mlp_params = 52.0 * (3.0 * 6656.0 * 19968.0);
    let target_blocks_nvfp4_gb = (attn_params + mlp_params) * 0.5625 / 1e9;
    let target_lm_head_nvfp4_gb = (202_048.0 * 6_656.0) * 0.5625 / 1e9;
    let dflash2_read_gb = (5.0 * 6656.0 * 6656.0
        + 5.0 * (6656.0 * (32.0 * 128.0 * 2.0 + 8.0 * 128.0 * 2.0) + 3.0 * 6656.0 * 19968.0))
        * 0.5625
        / 1e9;

    let eff_bw = RTX5090_SUSTAINED_BW_GBS * bw_utilization.clamp(0.1, 1.0);
    let plain_ms = (target_blocks_nvfp4_gb + target_lm_head_nvfp4_gb) / eff_bw * 1000.0;
    let round_ms = (target_blocks_nvfp4_gb + target_lm_head_nvfp4_gb + dflash2_read_gb) / eff_bw * 1000.0;

    let mem_s = (attn_params + mlp_params) * 0.5625 / (RTX5090_SUSTAINED_BW_GBS * 1e9);
    let comp_per_b_s =
        2.0 * attn_params / (RTX5090_FP16_FP32ACC_TFLOPS * 1e12)
        + 2.0 * mlp_params / (RTX5090_FP4_DENSE_TFLOPS * 1e12);
    let knee_b = (mem_s / comp_per_b_s).floor() as usize;

    Muse5090Roofline {
        target_blocks_nvfp4_gb,
        target_lm_head_nvfp4_gb,
        dflash2_read_gb,
        bw_utilization,
        round_mem_ms: round_ms,
        plain_decode_tps: 1000.0 / plain_ms,
        expected_accepted_tokens: expected_accepted,
        dflash2_decode_tps: expected_accepted * (1000.0 / round_ms),
        w4a16_attn_plus_w4a4_mlp_knee_b: knee_b,
    }
}
