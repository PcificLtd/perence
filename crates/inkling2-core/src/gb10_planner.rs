use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{
    DrafterKind, Inkling2Config, Inkling2DFlash2Config, Inkling2DSparkConfig, Inkling2VisionConfig,
    KvCacheDType, QuantMode, WeightQuantDtype,
};
use crate::schedule::VisitSchedule;

const GIB: usize = 1024 * 1024 * 1024;
const MIB: usize = 1024 * 1024;

pub const GB10_UMA_BYTES: usize = (1217 * GIB) / 10;
pub const DEFAULT_OS_RESERVE_BYTES: usize = 10 * GIB;
pub const MIN_OS_RESERVE_BYTES: usize = 8 * GIB;
pub const MAX_OS_RESERVE_BYTES: usize = 12 * GIB;
pub const DEFAULT_REQUESTED_SLOTS: usize = 8;
pub const LONG_CTX_FALLBACK_GLOBAL_KV_BYTES: usize = 8 * GIB;
pub const RAGGED_INLINE_MAX_PREFILL_TOKENS: usize = 512;
pub const LIGHT_MIXED_MIN_PREFILL_TOKENS: usize = 1024;
pub const HEAVY_MIXED_MIN_PREFILL_TOKENS: usize = 8192;
pub const STREAMING_WINDOW_BYTES: usize = 16 * MIB;
pub const SOLO_DECODE_L2_ARENA_MAX_BYTES: usize = 8 * MIB;

#[derive(Debug, Error)]
pub enum Gb10PlanError {
    #[error("weights ({weights} B) plus OS reserve ({reserve} B) exceed UMA ({uma} B)")]
    WeightsExceedUma {
        weights: usize,
        reserve: usize,
        uma: usize,
    },
    #[error(
        "OS reserve {0} B outside accepted range {MIN_OS_RESERVE_BYTES}..={MAX_OS_RESERVE_BYTES} B"
    )]
    InvalidOsReserve(usize),
    #[error("no memory for even one sequence slot (per-slot fixed cost {per_slot} B)")]
    InsufficientMemoryForOneSlot { per_slot: usize },
    #[error("speculative emit {0} outside supported range 1..=8")]
    InvalidEmit(usize),
    #[error("invalid L2 policy: persisted {persisted} B with experts_pinned={experts}")]
    InvalidL2Policy { persisted: usize, experts: bool },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gb10HardwareSpec {
    pub sm_count: usize,
    pub l2_cache_bytes: usize,
    pub max_persisting_l2_bytes: usize,
    pub shared_mem_per_sm_bytes: usize,
    pub registers_per_sm: usize,
    pub measured_bandwidth_bytes_per_sec: f64,
    pub uma_bytes: usize,
    pub p_core_count: usize,
    pub e_core_count: usize,
    pub supports_pdl: bool,
    pub supports_cp_async_cg: bool,
    pub supports_cuda_managed: bool,
}

impl Default for Gb10HardwareSpec {
    fn default() -> Self {
        Self::gb10()
    }
}

impl Gb10HardwareSpec {
    pub fn gb10() -> Self {
        Self {
            sm_count: 48,
            l2_cache_bytes: 24 * MIB,
            max_persisting_l2_bytes: 18 * MIB,
            shared_mem_per_sm_bytes: 100 * 1024,
            registers_per_sm: 65_536,
            measured_bandwidth_bytes_per_sec: 252.8e9,
            uma_bytes: GB10_UMA_BYTES,
            p_core_count: 10,
            e_core_count: 10,
            supports_pdl: false,
            supports_cp_async_cg: false,
            supports_cuda_managed: false,
        }
    }

    pub fn bandwidth_gb_s(&self) -> f64 {
        self.measured_bandwidth_bytes_per_sec / 1e9
    }

    pub fn uma_gib(&self) -> f64 {
        self.uma_bytes as f64 / GIB as f64
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightBreakdown {
    pub experts_bytes: usize,
    pub dense_attention_bytes: usize,
    pub lm_head_bytes: usize,
    pub embedding_bytes: usize,
    pub router_bytes: usize,
    pub norms_bytes: usize,
    pub controllers_bytes: usize,
    pub sconv_and_sink_bytes: usize,
    pub vision_bytes: usize,
    pub dflash2_bytes: usize,
    pub dspark_bytes: usize,
    pub total_bytes: usize,
}

fn router_elements(config: &Inkling2Config) -> usize {
    let bias = if config.use_gate_bias {
        config.n_routed_experts
    } else {
        0
    };
    config.hidden_size * config.n_routed_experts + bias
}

fn controller_elements(config: &Inkling2Config) -> usize {
    2 * config.hidden_size * config.gate_rank
}

fn controller_dtype(nvfp4_controllers: bool) -> WeightQuantDtype {
    if nvfp4_controllers {
        WeightQuantDtype::NVFP4
    } else {
        WeightQuantDtype::BF16
    }
}

pub fn weight_breakdown(config: &Inkling2Config, request: &Gb10UmaRequest) -> WeightBreakdown {
    let mode = request.quant_mode;
    let mut experts = 0usize;
    let mut dense = 0usize;
    let mut router = 0usize;
    let mut norms = 0usize;
    let mut controllers = 0usize;
    let mut sconv_and_sink = 0usize;

    let router_bf16 = WeightQuantDtype::BF16.storage_bytes(router_elements(config));
    let norms_per_layer = WeightQuantDtype::BF16.storage_bytes(2 * config.hidden_size);
    let sconv_weights =
        WeightQuantDtype::BF16.storage_bytes(config.sconv_channels() * config.sconv_kernel_size);
    let sink_bytes = config.num_attention_heads * 4;
    let controller_bytes =
        controller_dtype(request.nvfp4_controllers).storage_bytes(controller_elements(config));

    for layer in 0..config.num_hidden_layers {
        experts += config.expert_weight_bytes_per_layer(layer, mode);
        dense += config.dense_attention_weight_bytes_per_layer(mode);
        router += router_bf16;
        norms += norms_per_layer;
        sconv_and_sink += sconv_weights + sink_bytes;
        if config.n_layers_per_attn_res_block > 0 && layer % config.n_layers_per_attn_res_block == 0
        {
            norms += WeightQuantDtype::BF16.storage_bytes(config.hidden_size);
        }
        if layer >= config.core_start && layer < config.core_end {
            controllers += controller_bytes;
        }
    }
    norms += WeightQuantDtype::BF16.storage_bytes(config.hidden_size);

    let vision_bytes = if request.include_vision {
        Inkling2VisionConfig::inkling2_vision().weight_bytes_bf16()
    } else {
        0
    };
    let (dflash2_bytes, dspark_bytes) = match request.drafter {
        Some(DrafterKind::DFlash2) => (
            Inkling2DFlash2Config::inkling2_dflash2().weight_bytes_bf16(),
            0,
        ),
        Some(DrafterKind::DSpark) => (
            0,
            Inkling2DSparkConfig::inkling2_dspark().weight_bytes_bf16(config.vocab_size),
        ),
        None => (0, 0),
    };

    let lm_head_bytes = config.lm_head_weight_bytes(mode);
    let embedding_bytes = config.embedding_weight_bytes();
    let total_bytes = experts
        + dense
        + lm_head_bytes
        + embedding_bytes
        + router
        + norms
        + controllers
        + sconv_and_sink
        + vision_bytes
        + dflash2_bytes
        + dspark_bytes;

    WeightBreakdown {
        experts_bytes: experts,
        dense_attention_bytes: dense,
        lm_head_bytes,
        embedding_bytes,
        router_bytes: router,
        norms_bytes: norms,
        controllers_bytes: controllers,
        sconv_and_sink_bytes: sconv_and_sink,
        vision_bytes,
        dflash2_bytes,
        dspark_bytes,
        total_bytes,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gb10UmaRequest {
    pub quant_mode: QuantMode,
    pub kv_dtype: KvCacheDType,
    pub include_vision: bool,
    pub drafter: Option<DrafterKind>,
    pub nvfp4_controllers: bool,
    pub requested_slots: usize,
    pub os_reserve_bytes: Option<usize>,
}

impl Default for Gb10UmaRequest {
    fn default() -> Self {
        Self {
            quant_mode: QuantMode::Strict,
            kv_dtype: KvCacheDType::FP8E4M3,
            include_vision: false,
            drafter: None,
            nvfp4_controllers: false,
            requested_slots: DEFAULT_REQUESTED_SLOTS,
            os_reserve_bytes: None,
        }
    }
}

impl Gb10UmaRequest {
    pub fn os_reserve(&self) -> usize {
        self.os_reserve_bytes.unwrap_or(DEFAULT_OS_RESERVE_BYTES)
    }

    fn effective_requested_slots(&self) -> usize {
        self.requested_slots.max(1)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gb10UmaPlan {
    pub quant_mode: QuantMode,
    pub kv_dtype: KvCacheDType,
    pub weights: WeightBreakdown,
    pub uma_bytes: usize,
    pub os_reserve_bytes: usize,
    pub global_kv_bytes_per_token: usize,
    pub global_kv_pool_bytes: usize,
    pub max_global_kv_tokens: usize,
    pub swa_ring_bytes_per_slot: usize,
    pub sconv_state_bytes_per_seq: usize,
    pub drafter_kv_bytes_per_stream: usize,
    pub per_slot_fixed_bytes: usize,
    pub requested_slots: usize,
    pub safe_slot_count: usize,
    pub used_bytes: usize,
    pub headroom_bytes: usize,
}

impl Gb10UmaPlan {
    pub fn per_slot_global_kv_tokens(&self) -> usize {
        self.max_global_kv_tokens
            .checked_div(self.safe_slot_count)
            .unwrap_or(0)
    }

    pub fn slots_at_context_tokens(&self, context_tokens: usize) -> usize {
        let cost = context_tokens.saturating_mul(self.global_kv_bytes_per_token);
        let by_pool = self
            .global_kv_pool_bytes
            .checked_div(cost)
            .unwrap_or(usize::MAX);
        self.safe_slot_count.min(by_pool)
    }
}

fn drafter_kv_bytes_per_stream(config: &Inkling2Config, drafter: Option<DrafterKind>) -> usize {
    match drafter {
        Some(DrafterKind::DFlash2) => {
            Inkling2DFlash2Config::inkling2_dflash2().kv_bytes_per_stream()
        }
        Some(DrafterKind::DSpark) => {
            let _ = config;
            Inkling2DSparkConfig::inkling2_dspark().local_kv_bytes_per_stream()
        }
        None => 0,
    }
}

pub fn plan_gb10_uma_budget(
    config: &Inkling2Config,
    request: &Gb10UmaRequest,
) -> Result<Gb10UmaPlan, Gb10PlanError> {
    let reserve = request.os_reserve();
    if !(MIN_OS_RESERVE_BYTES..=MAX_OS_RESERVE_BYTES).contains(&reserve) {
        return Err(Gb10PlanError::InvalidOsReserve(reserve));
    }
    let hardware = Gb10HardwareSpec::gb10();
    let uma = hardware.uma_bytes;
    let weights = weight_breakdown(config, request);
    if weights.total_bytes + reserve > uma {
        return Err(Gb10PlanError::WeightsExceedUma {
            weights: weights.total_bytes,
            reserve,
            uma,
        });
    }
    let usable = uma - reserve - weights.total_bytes;

    let swa_ring = config.swa_ring_bytes_per_slot(request.kv_dtype);
    let sconv = config.sconv_state_bytes_per_seq();
    let drafter_kv = drafter_kv_bytes_per_stream(config, request.drafter);
    let per_slot_fixed = swa_ring + sconv + drafter_kv;

    let affordable = usable.checked_div(per_slot_fixed).unwrap_or(usize::MAX);
    let requested = request.effective_requested_slots();
    let safe_slot_count = requested.min(affordable);
    if safe_slot_count == 0 {
        return Err(Gb10PlanError::InsufficientMemoryForOneSlot {
            per_slot: per_slot_fixed,
        });
    }

    let bytes_per_token = config.global_kv_bytes_per_token(request.kv_dtype);
    let pool_allocable = usable - safe_slot_count * per_slot_fixed;
    let max_global_kv_tokens = pool_allocable / bytes_per_token;
    let global_kv_pool_bytes = max_global_kv_tokens * bytes_per_token;
    let used_bytes =
        reserve + weights.total_bytes + safe_slot_count * per_slot_fixed + global_kv_pool_bytes;

    Ok(Gb10UmaPlan {
        quant_mode: request.quant_mode,
        kv_dtype: request.kv_dtype,
        weights,
        uma_bytes: uma,
        os_reserve_bytes: reserve,
        global_kv_bytes_per_token: bytes_per_token,
        global_kv_pool_bytes,
        max_global_kv_tokens,
        swa_ring_bytes_per_slot: swa_ring,
        sconv_state_bytes_per_seq: sconv,
        drafter_kv_bytes_per_stream: drafter_kv,
        per_slot_fixed_bytes: per_slot_fixed,
        requested_slots: requested,
        safe_slot_count,
        used_bytes,
        headroom_bytes: uma - used_bytes,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveBytesRoofline {
    pub quant_mode: QuantMode,
    pub drafter: Option<DrafterKind>,
    pub emit: usize,
    pub target_pass_bytes: usize,
    pub drafter_pass_bytes: usize,
    pub active_bytes_per_token: f64,
    pub theoretical_tok_per_sec: f64,
    pub bandwidth_bytes_per_sec: f64,
}

impl ActiveBytesRoofline {
    pub fn new(
        config: &Inkling2Config,
        quant_mode: QuantMode,
        drafter: Option<DrafterKind>,
        emit: usize,
        nvfp4_controllers: bool,
    ) -> Result<Self, Gb10PlanError> {
        if !(1..=8).contains(&emit) {
            return Err(Gb10PlanError::InvalidEmit(emit));
        }
        let target_pass_bytes = Self::target_pass_bytes(config, quant_mode, nvfp4_controllers);
        let drafter_pass_bytes = drafter.map_or(0, |kind| Self::drafter_pass_bytes(config, kind));
        let active_bytes_per_token = match drafter {
            Some(_) => (target_pass_bytes + drafter_pass_bytes) as f64 / emit as f64,
            None => target_pass_bytes as f64,
        };
        let bandwidth = Gb10HardwareSpec::gb10().measured_bandwidth_bytes_per_sec;
        let theoretical_tok_per_sec = bandwidth / active_bytes_per_token;
        Ok(Self {
            quant_mode,
            drafter,
            emit,
            target_pass_bytes,
            drafter_pass_bytes,
            active_bytes_per_token,
            theoretical_tok_per_sec,
            bandwidth_bytes_per_sec: bandwidth,
        })
    }

    pub fn target_pass_bytes(
        config: &Inkling2Config,
        quant_mode: QuantMode,
        nvfp4_controllers: bool,
    ) -> usize {
        let schedule = VisitSchedule::new(config);
        let bf16 = WeightQuantDtype::BF16;
        let expert_active = |layer: usize| {
            quant_mode
                .expert_dtype_for_layer(layer)
                .storage_bytes(config.expert_elements_per_expert())
                * config.num_experts_per_tok
        };
        let dense_bytes = quant_mode
            .dense_attention_dtype()
            .storage_bytes(config.dense_attention_elements_per_layer());
        let router_bytes = bf16.storage_bytes(router_elements(config));
        let norms_bytes = bf16.storage_bytes(2 * config.hidden_size);
        let attn_res_norm_bytes = bf16.storage_bytes(config.hidden_size);
        let sconv_weight_bytes =
            bf16.storage_bytes(config.sconv_channels() * config.sconv_kernel_size);
        let sink_bytes = config.num_attention_heads * 4;
        let controller_bytes =
            controller_dtype(nvfp4_controllers).storage_bytes(controller_elements(config));
        let misc_per_visit = router_bytes + norms_bytes + sconv_weight_bytes + sink_bytes;

        let mut total = 0usize;
        for visit in schedule.visits() {
            total += expert_active(visit.physical_layer);
            total += dense_bytes;
            total += misc_per_visit;
            if visit.is_attn_res_boundary {
                total += attn_res_norm_bytes;
            }
            if visit.uses_controllers {
                total += controller_bytes;
            }
        }
        total += config.lm_head_weight_bytes(quant_mode);
        total += bf16.storage_bytes(config.hidden_size);
        total += bf16.storage_bytes(config.hidden_size);
        total
    }

    pub fn drafter_pass_bytes(config: &Inkling2Config, kind: DrafterKind) -> usize {
        match kind {
            DrafterKind::DFlash2 => Inkling2DFlash2Config::inkling2_dflash2().weight_bytes_bf16(),
            DrafterKind::DSpark => {
                Inkling2DSparkConfig::inkling2_dspark().weight_bytes_bf16(config.vocab_size)
            }
        }
    }

    pub fn sweep(
        config: &Inkling2Config,
        quant_mode: QuantMode,
        drafter: Option<DrafterKind>,
        nvfp4_controllers: bool,
    ) -> Vec<Self> {
        (1..=8)
            .map(|emit| {
                Self::new(config, quant_mode, drafter, emit, nvfp4_controllers)
                    .expect("emit in 1..=8")
            })
            .collect()
    }

    pub fn matrix(config: &Inkling2Config, nvfp4_controllers: bool) -> Vec<Self> {
        let mut out = Vec::with_capacity(48);
        for mode in [QuantMode::Strict, QuantMode::SparkFullNvfp4] {
            for drafter in [None, Some(DrafterKind::DFlash2), Some(DrafterKind::DSpark)] {
                out.extend(Self::sweep(config, mode, drafter, nvfp4_controllers));
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BwContentionGate {
    pub enabled: bool,
    pub streaming_window_bytes: usize,
    pub access_property_streaming: bool,
}

impl BwContentionGate {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            streaming_window_bytes: 0,
            access_property_streaming: false,
        }
    }

    pub fn enabled() -> Self {
        Self {
            enabled: true,
            streaming_window_bytes: STREAMING_WINDOW_BYTES,
            access_property_streaming: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Gb10GreenCtxLadder {
    FullGpu(usize, usize),
    LightMixed(usize, usize),
    HeavyMixed(usize, usize),
    LongCtxFallback(usize, usize),
    RaggedInline,
}

impl Gb10GreenCtxLadder {
    pub const FULL_GPU: Self = Gb10GreenCtxLadder::FullGpu(48, 0);
    pub const LIGHT_MIXED: Self = Gb10GreenCtxLadder::LightMixed(32, 16);
    pub const HEAVY_MIXED: Self = Gb10GreenCtxLadder::HeavyMixed(40, 8);
    pub const LONG_CTX_FALLBACK: Self = Gb10GreenCtxLadder::LongCtxFallback(24, 24);

    pub fn sm_split(self) -> (usize, usize) {
        match self {
            Gb10GreenCtxLadder::FullGpu(compute, decode)
            | Gb10GreenCtxLadder::LightMixed(compute, decode)
            | Gb10GreenCtxLadder::HeavyMixed(compute, decode)
            | Gb10GreenCtxLadder::LongCtxFallback(compute, decode) => (compute, decode),
            Gb10GreenCtxLadder::RaggedInline => (48, 0),
        }
    }

    pub fn is_mixed(self) -> bool {
        matches!(
            self,
            Gb10GreenCtxLadder::LightMixed(..)
                | Gb10GreenCtxLadder::HeavyMixed(..)
                | Gb10GreenCtxLadder::LongCtxFallback(..)
        )
    }

    pub fn gate(self) -> BwContentionGate {
        if self.is_mixed() {
            BwContentionGate::enabled()
        } else {
            BwContentionGate::disabled()
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Gb10GreenCtxLadder::FullGpu(..) => "full_gpu",
            Gb10GreenCtxLadder::LightMixed(..) => "light_mixed",
            Gb10GreenCtxLadder::HeavyMixed(..) => "heavy_mixed",
            Gb10GreenCtxLadder::LongCtxFallback(..) => "long_ctx_fallback",
            Gb10GreenCtxLadder::RaggedInline => "ragged_inline",
        }
    }
}

pub fn plan_gb10_split(
    prefill_remaining_tokens: usize,
    decode_global_kv_bytes: usize,
    has_vision_work: bool,
    has_concurrent_decode: bool,
) -> Gb10GreenCtxLadder {
    if has_concurrent_decode && decode_global_kv_bytes > LONG_CTX_FALLBACK_GLOBAL_KV_BYTES {
        return Gb10GreenCtxLadder::LONG_CTX_FALLBACK;
    }
    if !has_concurrent_decode {
        return Gb10GreenCtxLadder::FULL_GPU;
    }
    if has_vision_work || prefill_remaining_tokens >= HEAVY_MIXED_MIN_PREFILL_TOKENS {
        return Gb10GreenCtxLadder::HEAVY_MIXED;
    }
    if prefill_remaining_tokens > RAGGED_INLINE_MAX_PREFILL_TOKENS {
        return Gb10GreenCtxLadder::LIGHT_MIXED;
    }
    Gb10GreenCtxLadder::RaggedInline
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Gb10L2Policy {
    pub persisted_bytes: usize,
    pub include_routers: bool,
    pub include_controllers: bool,
    pub include_norms: bool,
    pub include_experts: bool,
}

impl Gb10L2Policy {
    fn zero() -> Self {
        Self {
            persisted_bytes: 0,
            include_routers: false,
            include_controllers: false,
            include_norms: false,
            include_experts: false,
        }
    }

    pub fn prefill() -> Self {
        Self::zero()
    }

    pub fn mixed() -> Self {
        Self::zero()
    }

    pub fn solo_decode(requested_bytes: usize) -> Self {
        Self {
            persisted_bytes: requested_bytes.min(SOLO_DECODE_L2_ARENA_MAX_BYTES),
            include_routers: true,
            include_controllers: true,
            include_norms: true,
            include_experts: false,
        }
    }

    pub fn for_phase(solo_decode: bool, requested_bytes: usize) -> Self {
        if solo_decode {
            Self::solo_decode(requested_bytes)
        } else {
            Self::prefill()
        }
    }

    pub fn validate(&self) -> Result<(), Gb10PlanError> {
        if self.include_experts || self.persisted_bytes > SOLO_DECODE_L2_ARENA_MAX_BYTES {
            return Err(Gb10PlanError::InvalidL2Policy {
                persisted: self.persisted_bytes,
                experts: self.include_experts,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Inkling2Config {
        Inkling2Config::inkling2_mini()
    }

    #[test]
    fn gb10_hardware_spec_matches_verified_facts() {
        let hw = Gb10HardwareSpec::gb10();
        assert_eq!(hw.sm_count, 48);
        assert_eq!(hw.l2_cache_bytes, 24 * 1024 * 1024);
        assert_eq!(hw.max_persisting_l2_bytes, 18 * 1024 * 1024);
        assert_eq!(hw.shared_mem_per_sm_bytes, 100 * 1024);
        assert_eq!(hw.registers_per_sm, 65_536);
        assert_eq!(hw.measured_bandwidth_bytes_per_sec, 252.8e9);
        assert!((hw.bandwidth_gb_s() - 252.8).abs() < 1e-9);
        assert_eq!(hw.uma_bytes, GB10_UMA_BYTES);
        assert_eq!(GB10_UMA_BYTES, (1217 * 1024 * 1024 * 1024) / 10);
        assert!((hw.uma_gib() - 121.7).abs() < 0.01);
        assert_eq!(hw.p_core_count, 10);
        assert_eq!(hw.e_core_count, 10);
        assert!(!hw.supports_pdl);
        assert!(!hw.supports_cp_async_cg);
        assert!(!hw.supports_cuda_managed);
        assert_eq!(Gb10HardwareSpec::default(), hw);
    }

    #[test]
    fn weight_breakdown_strict_and_spark_are_exact() {
        let strict_req = Gb10UmaRequest::default();
        let strict = weight_breakdown(&cfg(), &strict_req);
        assert_eq!(strict.experts_bytes, 15_670_444_032);
        assert_eq!(strict.dense_attention_bytes, 1_288_175_616);
        assert_eq!(strict.lm_head_bytes, 926_318_592);
        assert_eq!(strict.embedding_bytes, 926_318_592);
        assert_eq!(strict.controllers_bytes, 7_077_888);
        assert_eq!(strict.vision_bytes, 0);
        assert_eq!(strict.dflash2_bytes, 0);
        assert_eq!(strict.total_bytes, 18_834_021_120);

        let spark_req = Gb10UmaRequest {
            quant_mode: QuantMode::SparkFullNvfp4,
            ..Gb10UmaRequest::default()
        };
        let spark = weight_breakdown(&cfg(), &spark_req);
        assert_eq!(spark.experts_bytes, 13_759_414_272);
        assert_eq!(spark.dense_attention_bytes, 362_299_392);
        assert_eq!(spark.lm_head_bytes, 260_527_104);
        assert_eq!(spark.embedding_bytes, 926_318_592);
        assert_eq!(spark.total_bytes, 15_331_323_648);
        assert!(spark.total_bytes < strict.total_bytes);
        assert_eq!(spark.embedding_bytes, strict.embedding_bytes);

        let ctrl_req = Gb10UmaRequest {
            nvfp4_controllers: true,
            ..Gb10UmaRequest::default()
        };
        let ctrl = weight_breakdown(&cfg(), &ctrl_req);
        assert_eq!(ctrl.controllers_bytes, 1_990_656);
        assert_eq!(ctrl.total_bytes, strict.total_bytes - 5_087_232);

        let vis_req = Gb10UmaRequest {
            include_vision: true,
            drafter: Some(DrafterKind::DFlash2),
            ..Gb10UmaRequest::default()
        };
        let vis = weight_breakdown(&cfg(), &vis_req);
        assert_eq!(vis.vision_bytes, 635_797_504);
        assert_eq!(vis.dflash2_bytes, 714_958_848);
        assert_eq!(
            vis.total_bytes,
            strict.total_bytes + 635_797_504 + 714_958_848
        );

        let dspark_req = Gb10UmaRequest {
            drafter: Some(DrafterKind::DSpark),
            ..Gb10UmaRequest::default()
        };
        let dspark = weight_breakdown(&cfg(), &dspark_req);
        assert_eq!(dspark.dspark_bytes, 599_583_744);
    }

    #[test]
    fn uma_plan_strict_one_slot_fp8_exact_tokens() {
        let req = Gb10UmaRequest {
            requested_slots: 1,
            ..Gb10UmaRequest::default()
        };
        let plan = plan_gb10_uma_budget(&cfg(), &req).unwrap();
        assert_eq!(plan.os_reserve_bytes, 10 * GIB);
        assert_eq!(plan.global_kv_bytes_per_token, 16 * 1024);
        assert_eq!(plan.swa_ring_bytes_per_slot, 80 * 1024 * 1024);
        assert_eq!(plan.sconv_state_bytes_per_seq, 3_833_856);
        assert_eq!(plan.drafter_kv_bytes_per_stream, 0);
        assert_eq!(plan.per_slot_fixed_bytes, 87_719_936);
        assert_eq!(plan.safe_slot_count, 1);
        assert_eq!(plan.max_global_kv_tokens, 6_165_479);
        assert_eq!(plan.global_kv_pool_bytes, 6_165_479 * 16 * 1024);
        assert_eq!(plan.used_bytes + plan.headroom_bytes, plan.uma_bytes);
        assert!(plan.headroom_bytes < 16 * 1024);
        assert_eq!(plan.per_slot_global_kv_tokens(), 6_165_479);
    }

    #[test]
    fn uma_plan_bf16_kv_halves_the_token_pool() {
        let req = Gb10UmaRequest {
            requested_slots: 1,
            kv_dtype: KvCacheDType::BF16,
            ..Gb10UmaRequest::default()
        };
        let plan = plan_gb10_uma_budget(&cfg(), &req).unwrap();
        assert_eq!(plan.global_kv_bytes_per_token, 32 * 1024);
        assert_eq!(plan.swa_ring_bytes_per_slot, 160 * 1024 * 1024);
        assert_eq!(plan.max_global_kv_tokens, 3_080_179);
    }

    #[test]
    fn uma_plan_default_eight_slots_and_spark_mode() {
        let plan = plan_gb10_uma_budget(&cfg(), &Gb10UmaRequest::default()).unwrap();
        assert_eq!(plan.requested_slots, 8);
        assert_eq!(plan.safe_slot_count, 8);
        assert_eq!(plan.max_global_kv_tokens, 6_128_001);
        assert_eq!(plan.per_slot_global_kv_tokens(), 766_000);
        assert_eq!(plan.slots_at_context_tokens(1_000_000), 6);

        let spark_req = Gb10UmaRequest {
            quant_mode: QuantMode::SparkFullNvfp4,
            requested_slots: 1,
            ..Gb10UmaRequest::default()
        };
        let spark = plan_gb10_uma_budget(&cfg(), &spark_req).unwrap();
        assert_eq!(spark.max_global_kv_tokens, 6_379_267);
        assert!(spark.max_global_kv_tokens > 6_165_479);
    }

    #[test]
    fn uma_plan_with_vision_and_dflash2_exact_tokens() {
        let req = Gb10UmaRequest {
            quant_mode: QuantMode::SparkFullNvfp4,
            include_vision: true,
            drafter: Some(DrafterKind::DFlash2),
            requested_slots: 1,
            ..Gb10UmaRequest::default()
        };
        let plan = plan_gb10_uma_budget(&cfg(), &req).unwrap();
        assert_eq!(plan.drafter_kv_bytes_per_stream, 41_943_040);
        assert_eq!(plan.weights.total_bytes, 16_682_080_000);
        assert_eq!(plan.max_global_kv_tokens, 6_294_263);
    }

    #[test]
    fn uma_plan_rejects_bad_reserve_and_oversized_weights() {
        let low = Gb10UmaRequest {
            os_reserve_bytes: Some(4 * GIB),
            ..Gb10UmaRequest::default()
        };
        assert!(matches!(
            plan_gb10_uma_budget(&cfg(), &low),
            Err(Gb10PlanError::InvalidOsReserve(_))
        ));
        let high = Gb10UmaRequest {
            os_reserve_bytes: Some(16 * GIB),
            ..Gb10UmaRequest::default()
        };
        assert!(plan_gb10_uma_budget(&cfg(), &high).is_err());
        for reserve in [8 * GIB, 12 * GIB] {
            let req = Gb10UmaRequest {
                os_reserve_bytes: Some(reserve),
                ..Gb10UmaRequest::default()
            };
            assert!(plan_gb10_uma_budget(&cfg(), &req).is_ok());
        }

        let mut huge = cfg();
        huge.vocab_size = 60_000_000;
        assert!(matches!(
            plan_gb10_uma_budget(&huge, &Gb10UmaRequest::default()),
            Err(Gb10PlanError::WeightsExceedUma { .. })
        ));
    }

    #[test]
    fn uma_plan_clamps_zero_slots_to_one() {
        let req = Gb10UmaRequest {
            requested_slots: 0,
            ..Gb10UmaRequest::default()
        };
        let plan = plan_gb10_uma_budget(&cfg(), &req).unwrap();
        assert_eq!(plan.requested_slots, 1);
        assert_eq!(plan.safe_slot_count, 1);
    }

    #[test]
    fn roofline_target_passes_are_exact() {
        let strict = ActiveBytesRoofline::new(&cfg(), QuantMode::Strict, None, 1, false).unwrap();
        assert_eq!(strict.target_pass_bytes, 5_387_564_544);
        assert_eq!(strict.drafter_pass_bytes, 0);
        assert_eq!(strict.active_bytes_per_token, 5_387_564_544.0);
        assert!((strict.theoretical_tok_per_sec - 46.92).abs() < 0.01);

        let spark =
            ActiveBytesRoofline::new(&cfg(), QuantMode::SparkFullNvfp4, None, 1, false).unwrap();
        assert_eq!(spark.target_pass_bytes, 2_750_581_248);
        assert!((spark.theoretical_tok_per_sec - 91.91).abs() < 0.01);
        assert!(spark.theoretical_tok_per_sec > 1.9 * strict.theoretical_tok_per_sec);

        let strict8 = ActiveBytesRoofline::new(&cfg(), QuantMode::Strict, None, 8, false).unwrap();
        assert_eq!(
            strict8.active_bytes_per_token,
            strict.active_bytes_per_token
        );
        assert_eq!(
            strict8.theoretical_tok_per_sec,
            strict.theoretical_tok_per_sec
        );
    }

    #[test]
    fn roofline_drafter_sweeps_amortize_over_emit() {
        let dflash = ActiveBytesRoofline::drafter_pass_bytes(&cfg(), DrafterKind::DFlash2);
        assert_eq!(dflash, 714_958_848);
        let dspark = ActiveBytesRoofline::drafter_pass_bytes(&cfg(), DrafterKind::DSpark);
        assert_eq!(dspark, 599_583_744);

        let sweep = ActiveBytesRoofline::sweep(
            &cfg(),
            QuantMode::SparkFullNvfp4,
            Some(DrafterKind::DFlash2),
            false,
        );
        assert_eq!(sweep.len(), 8);
        let emit1 = &sweep[0];
        let emit8 = &sweep[7];
        assert_eq!(emit1.emit, 1);
        assert_eq!(emit8.emit, 8);
        assert!((emit8.active_bytes_per_token - 433_192_512.0).abs() < 1e-6);
        assert!((emit8.theoretical_tok_per_sec - 583.57).abs() < 0.1);
        let none =
            ActiveBytesRoofline::new(&cfg(), QuantMode::SparkFullNvfp4, None, 1, false).unwrap();
        assert!(emit1.theoretical_tok_per_sec < none.theoretical_tok_per_sec);
        assert!(emit8.theoretical_tok_per_sec > none.theoretical_tok_per_sec);
        for window in sweep.windows(2) {
            assert!(window[1].theoretical_tok_per_sec > window[0].theoretical_tok_per_sec);
        }

        let matrix = ActiveBytesRoofline::matrix(&cfg(), false);
        assert_eq!(matrix.len(), 48);
    }

    #[test]
    fn roofline_rejects_emit_outside_1_to_8() {
        assert!(matches!(
            ActiveBytesRoofline::new(&cfg(), QuantMode::Strict, None, 0, false),
            Err(Gb10PlanError::InvalidEmit(0))
        ));
        assert!(ActiveBytesRoofline::new(&cfg(), QuantMode::Strict, None, 9, false).is_err());
    }

    #[test]
    fn green_ctx_ladder_boundaries_and_splits_are_exact() {
        let light = |prefill: usize| plan_gb10_split(prefill, 0, false, true);
        assert_eq!(light(512), Gb10GreenCtxLadder::RaggedInline);
        assert_eq!(light(513), Gb10GreenCtxLadder::LIGHT_MIXED);
        assert_eq!(light(1024), Gb10GreenCtxLadder::LIGHT_MIXED);
        assert_eq!(light(8191), Gb10GreenCtxLadder::LIGHT_MIXED);
        assert_eq!(light(8192), Gb10GreenCtxLadder::HEAVY_MIXED);
        assert_eq!(light(100_000), Gb10GreenCtxLadder::HEAVY_MIXED);

        assert_eq!(
            plan_gb10_split(100, 0, true, true),
            Gb10GreenCtxLadder::HEAVY_MIXED
        );
        assert_eq!(
            plan_gb10_split(8192, 0, false, false),
            Gb10GreenCtxLadder::FULL_GPU
        );
        assert_eq!(
            plan_gb10_split(2048, LONG_CTX_FALLBACK_GLOBAL_KV_BYTES + 1, false, true),
            Gb10GreenCtxLadder::LONG_CTX_FALLBACK
        );
        assert_eq!(
            plan_gb10_split(2048, LONG_CTX_FALLBACK_GLOBAL_KV_BYTES, false, true),
            Gb10GreenCtxLadder::LIGHT_MIXED
        );
        assert_eq!(
            plan_gb10_split(2048, LONG_CTX_FALLBACK_GLOBAL_KV_BYTES + 1, false, false),
            Gb10GreenCtxLadder::FULL_GPU
        );

        for ladder in [
            Gb10GreenCtxLadder::FULL_GPU,
            Gb10GreenCtxLadder::LIGHT_MIXED,
            Gb10GreenCtxLadder::HEAVY_MIXED,
            Gb10GreenCtxLadder::LONG_CTX_FALLBACK,
            Gb10GreenCtxLadder::RaggedInline,
        ] {
            let (compute, decode) = ladder.sm_split();
            assert_eq!(compute + decode, 48, "{ladder:?}");
        }
        assert_eq!(Gb10GreenCtxLadder::FULL_GPU.sm_split(), (48, 0));
        assert_eq!(Gb10GreenCtxLadder::LIGHT_MIXED.sm_split(), (32, 16));
        assert_eq!(Gb10GreenCtxLadder::HEAVY_MIXED.sm_split(), (40, 8));
        assert_eq!(Gb10GreenCtxLadder::LONG_CTX_FALLBACK.sm_split(), (24, 24));
        assert_eq!(Gb10GreenCtxLadder::RaggedInline.sm_split(), (48, 0));
    }

    #[test]
    fn bw_contention_gate_only_on_mixed_rungs() {
        for ladder in [
            Gb10GreenCtxLadder::LIGHT_MIXED,
            Gb10GreenCtxLadder::HEAVY_MIXED,
            Gb10GreenCtxLadder::LONG_CTX_FALLBACK,
        ] {
            let gate = ladder.gate();
            assert!(gate.enabled);
            assert_eq!(gate.streaming_window_bytes, 16 * 1024 * 1024);
            assert!(gate.access_property_streaming);
            assert!(ladder.is_mixed());
        }
        for ladder in [
            Gb10GreenCtxLadder::FULL_GPU,
            Gb10GreenCtxLadder::RaggedInline,
        ] {
            let gate = ladder.gate();
            assert!(!gate.enabled);
            assert_eq!(gate.streaming_window_bytes, 0);
            assert!(!gate.access_property_streaming);
            assert!(!ladder.is_mixed());
        }
    }

    #[test]
    fn l2_policy_persists_nothing_except_solo_decode_arena() {
        assert_eq!(Gb10L2Policy::prefill().persisted_bytes, 0);
        assert_eq!(Gb10L2Policy::mixed().persisted_bytes, 0);
        assert!(!Gb10L2Policy::prefill().include_experts);

        let solo = Gb10L2Policy::solo_decode(usize::MAX);
        assert_eq!(solo.persisted_bytes, 8 * 1024 * 1024);
        assert!(solo.include_routers);
        assert!(solo.include_controllers);
        assert!(solo.include_norms);
        assert!(!solo.include_experts);
        assert!(solo.validate().is_ok());

        assert_eq!(
            Gb10L2Policy::solo_decode(4 * 1024 * 1024).persisted_bytes,
            4 * 1024 * 1024
        );
        assert_eq!(Gb10L2Policy::solo_decode(0).persisted_bytes, 0);
        assert_eq!(
            Gb10L2Policy::for_phase(false, usize::MAX).persisted_bytes,
            0
        );
        assert_eq!(
            Gb10L2Policy::for_phase(true, usize::MAX).persisted_bytes,
            8 * 1024 * 1024
        );
        assert!(SOLO_DECODE_L2_ARENA_MAX_BYTES <= Gb10HardwareSpec::gb10().max_persisting_l2_bytes);
    }
}
