
use qwen4_core::HardwareProfile;

use super::config_and_types::*;
#[cfg(any(feature = "cuda", test))]
use super::scheduler::*;
#[cfg(feature = "cuda")]
use super::prefix_and_caches::*;
#[cfg(feature = "cuda")]
use super::spec_and_grammar::*;

pub fn l2_pin_mb_after_attempt<E>(attempt: &Result<(), E>, bytes: usize) -> f64 {
    if attempt.is_ok() {
        bytes as f64 / (1024.0 * 1024.0)
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicL2PinPlan {
    PinSsm { bytes: usize },
    PinSharedPrefixKv { bytes: usize },
    Unpin,
}

pub fn plan_dynamic_l2_pin(
    profile: &HardwareProfile,
    active_slots: usize,
    ssm_pool_bytes: usize,
    has_shared_prefix_kv: bool,
    shared_prefix_kv_bytes: usize,
) -> DynamicL2PinPlan {
    if profile.max_persisting_l2_bytes == 0 {
        return DynamicL2PinPlan::Unpin;
    }
    if active_slots <= 1
        || (!profile.unified_memory
            && profile.l2_cache_bytes >= 64 * 1024 * 1024
            && active_slots == 2
            && !has_shared_prefix_kv)
    {
        if profile.pin_ssm_in_l2 {
            let bytes = ssm_pool_bytes.min(profile.max_persisting_l2_bytes);
            if bytes > 0 {
                DynamicL2PinPlan::PinSsm { bytes }
            } else {
                DynamicL2PinPlan::Unpin
            }
        } else {
            DynamicL2PinPlan::Unpin
        }
    } else if active_slots >= 4 && has_shared_prefix_kv && shared_prefix_kv_bytes > 0 {
        let cap = if !profile.unified_memory && profile.l2_cache_bytes >= 64 * 1024 * 1024 {
            profile.max_persisting_l2_bytes
        } else {
            (16 * 1024 * 1024).min(profile.max_persisting_l2_bytes)
        };
        let bytes = shared_prefix_kv_bytes.min(cap);
        if bytes > 0 {
            DynamicL2PinPlan::PinSharedPrefixKv { bytes }
        } else {
            DynamicL2PinPlan::Unpin
        }
    } else {
        DynamicL2PinPlan::Unpin
    }
}

pub fn plan_concurrent_l2_pin_safe(
    profile: &HardwareProfile,
    active_slots: usize,
    ssm_pool_bytes: usize,
    has_shared_prefix_kv: bool,
    shared_prefix_kv_bytes: usize,
) -> DynamicL2PinPlan {
    let plan = plan_dynamic_l2_pin(
        profile,
        active_slots,
        ssm_pool_bytes,
        has_shared_prefix_kv,
        shared_prefix_kv_bytes,
    );
    if matches!(plan, DynamicL2PinPlan::PinSharedPrefixKv { .. }) {
        DynamicL2PinPlan::Unpin
    } else {
        plan
    }
}

pub fn common_prefix_page_count(tables: &[&[u32]]) -> usize {
    let Some(first) = tables.first() else {
        return 0;
    };
    let mut len = first.len();
    for table in &tables[1..] {
        len = len.min(table.len());
        let mut matched = 0;
        while matched < len && table[matched] == first[matched] {
            matched += 1;
        }
        len = matched;
        if len == 0 {
            return 0;
        }
    }
    len
}

pub fn plan_concurrent_l2_pin_for_arena(
    profile: &HardwareProfile,
    active_slots: usize,
    ssm_pool_bytes: usize,
    shared_prefix_pages: usize,
    shared_prefix_plane_bytes: usize,
    kv_arena_contiguous: bool,
    plane_stride_bytes: usize,
) -> DynamicL2PinPlan {
    let has_prefix = shared_prefix_pages > 0 && shared_prefix_plane_bytes > 0;
    if active_slots < 4
        || !has_prefix
        || profile.unified_memory
        || profile.l2_cache_bytes < 64 * 1024 * 1024
        || profile.max_persisting_l2_bytes == 0
    {
        return plan_concurrent_l2_pin_safe(
            profile,
            active_slots,
            ssm_pool_bytes,
            has_prefix,
            shared_prefix_plane_bytes,
        );
    }
    let cap = profile.max_persisting_l2_bytes;
    if kv_arena_contiguous && plane_stride_bytes > 0 {
        let num_planes = qwen4_core::NUM_FULL_ATTENTION_LAYERS * 2;
        let full_span = (num_planes - 1)
            .saturating_mul(plane_stride_bytes)
            .saturating_add(shared_prefix_plane_bytes);
        if full_span <= cap {
            return DynamicL2PinPlan::PinSharedPrefixKv { bytes: full_span };
        }
    }
    let bounded = shared_prefix_plane_bytes.min(cap / 3);
    if bounded > 0 {
        DynamicL2PinPlan::PinSharedPrefixKv { bytes: bounded }
    } else {
        DynamicL2PinPlan::Unpin
    }
}

pub fn plan_single_stream_l2_pin_for_batch(
    profile: &HardwareProfile,
    batch_b: usize,
    bank0_ssm_bytes: usize,
) -> DynamicL2PinPlan {
    if batch_b >= 64 || !profile.pin_ssm_in_l2 || profile.max_persisting_l2_bytes == 0 {
        return DynamicL2PinPlan::Unpin;
    }
    let bytes = bank0_ssm_bytes.min(profile.max_persisting_l2_bytes);
    if bytes > 0 {
        DynamicL2PinPlan::PinSsm { bytes }
    } else {
        DynamicL2PinPlan::Unpin
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualStreamSmMode {
    FullGpu,
    LightMixed,
    HeavyMixed,
    MegaPrefillMixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualStreamDispatchPlan {
    pub mode: DualStreamSmMode,
    pub use_dual_stream: bool,
    pub prefill_sms: u32,
    pub decode_sms: u32,
    pub prefill_chunk_tokens: usize,
    pub prefill_l2_streaming: bool,
    pub decode_l2_persist: bool,
}

pub const DUAL_STREAM_COMPUTE_BW_MIN_TOKENS: usize = 512;

#[cfg(any(feature = "cuda", test))]
pub(crate) fn prefill_limit_for_decode_graph(
    planned: usize,
    remaining: usize,
    active_decode: usize,
    b_cliff: usize,
    mut cached_buckets: impl Iterator<Item = usize>,
) -> usize {
    const COLD_CHUNK: usize = 384;
    if active_decode > 1
        && remaining >= 1024 + COLD_CHUNK
        && let Some(bucket) = super::concurrent_decode_graph_bucket(
            active_decode,
            b_cliff,
            qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS,
        )
        && !cached_buckets.any(|b| b == bucket)
    {
        return planned.min(COLD_CHUNK);
    }
    planned
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn checkpoint_tail_plan(
    hw: &HardwareProfile,
    job: &ConcurrentJob,
    active_decode: usize,
    start: usize,
    split: Option<usize>,
    static_split: Option<usize>,
    mut warm: impl FnMut(u32, DualStreamSmMode) -> bool,
) -> Option<DualStreamDispatchPlan> {
    let end = split?;
    let rows = end.checked_sub(start)?;
    let prompt = job.input.prompt_tokens.len();
    if hw.sm_count != qwen4_core::RTX_PRO_6000_SM_COUNT || hw.unified_memory
        || !(1..=4).contains(&active_decode) || start == 0 || end >= prompt
        || rows <= MAX_DECODE_BATCH || prompt - start > DUAL_STREAM_COMPUTE_BW_MIN_TOKENS
        || static_split.is_some() || job.is_cancelled()
        || job.ext.contract.is_some() || job.ext.tools_json.is_some()
        || job.input.tool_hint.is_some() || job.input.json_schema.is_some()
        || job.input.json_lookahead.is_some() || !job.input.images.is_empty()
        || !resolve_static_prefix_policy(&job.ext).is_some_and(|(_, _, save)| save)
    {
        return None;
    }
    let (prefill_sms, mode) = [(112, DualStreamSmMode::HeavyMixed), (96, DualStreamSmMode::LightMixed)]
        .into_iter().find(|&(target, mode)| warm(target, mode))?;
    Some(DualStreamDispatchPlan {
        mode,
        use_dual_stream: true,
        prefill_sms,
        decode_sms: hw.sm_count as u32 - prefill_sms,
        prefill_chunk_tokens: rows,
        prefill_l2_streaming: true,
        decode_l2_persist: true,
    })
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn checkpoint_tail_owner<'a>(
    bg: Option<&'a PendingBgPrefill>,
    owner: &(u64, std::sync::Arc<std::sync::atomic::AtomicBool>),
    state: (usize, usize, usize, Option<usize>),
    start: usize,
    end: usize,
) -> anyhow::Result<Option<&'a ConcurrentJob>> {
    let Some(bg) = bg.filter(|bg| {
        !bg.parked_in_slot && bg.cursor == start
            && state == (bg.slot, start, bg.job.input.prompt_tokens.len(), Some(end))
            && bg.job.job_id == owner.0 && std::sync::Arc::ptr_eq(&bg.job.stop_flag, &owner.1)
    }) else {
        anyhow::bail!("background checkpoint no longer belongs to the submitting request");
    };
    Ok((!bg.job.is_cancelled()).then_some(&bg.job))
}

pub const DUAL_STREAM_ACTIVATION_MIN_REMAINING: usize = 3072;

pub(crate) const RTX5090_LONG_DECODE_SMS: u32 = 80;

pub const PRO6000_DUAL_STREAM_ACTIVATION_MIN_REMAINING: usize = 1024;
pub const PRO6000_MIN_DECODE_SMS: u32 = 60;
const PRO6000_HANDOFF_ROWS: usize = 256;

fn pro6000_resumed_prompt(sm_count: usize, active_decode: usize, prompt_len: usize, remaining: usize) -> bool {
    sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT && (1..=4).contains(&active_decode) && remaining < prompt_len
}

pub fn plan_dual_stream_green_ctx_dispatch(
    sm_count: usize,
    unified_memory: bool,
    active_decode: usize,
    prefill_remaining: usize,
    max_chunk: usize,
) -> DualStreamDispatchPlan {
    plan_green_ctx_chunk(
        sm_count, unified_memory, active_decode, prefill_remaining, prefill_remaining, max_chunk,
    )
}

pub(crate) fn plan_green_ctx_chunk(
    sm_count: usize,
    unified_memory: bool,
    active_decode: usize,
    prompt_len: usize,
    prefill_remaining: usize,
    max_chunk: usize,
) -> DualStreamDispatchPlan {
    let rtx5090 = sm_count == 170 && !unified_memory;
    let long_5090 = rtx5090 && prompt_len > 4096;
    let total_sms = sm_count as u32;
    let is_pro6000 = !unified_memory && sm_count >= 180;
    let is_gb10 = unified_memory && sm_count == 48;
    let activation_min = if is_pro6000 {
        PRO6000_DUAL_STREAM_ACTIVATION_MIN_REMAINING
    } else if is_gb10 || (rtx5090 && prompt_len >= DUAL_STREAM_ACTIVATION_MIN_REMAINING) {
        1024
    } else {
        DUAL_STREAM_ACTIVATION_MIN_REMAINING
    };
    if sm_count < 16 || active_decode == 0 || prefill_remaining < activation_min {
        return DualStreamDispatchPlan {
            mode: DualStreamSmMode::FullGpu,
            use_dual_stream: false,
            prefill_sms: 0,
            decode_sms: total_sms,
            prefill_chunk_tokens: prefill_remaining.min(max_chunk.max(1)),
            prefill_l2_streaming: false,
            decode_l2_persist: true,
        };
    }

    let (mode, prefill_sms, min_dual, max_dual) = if is_gb10 {
        if prefill_remaining >= 8192 {
            (DualStreamSmMode::HeavyMixed, 40, 1024, 2048)
        } else {
            (DualStreamSmMode::LightMixed, 32, 512, 2048)
        }
    } else if is_pro6000 {
        let rung_prefill: (DualStreamSmMode, u32, usize, usize) = match active_decode {
            1..=4 => {
                if prefill_remaining >= 32_768 {
                    (DualStreamSmMode::MegaPrefillMixed, 128, 1024, 4096)
                } else if prefill_remaining >= 4096 {
                    (DualStreamSmMode::HeavyMixed, 112, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 4096)
                } else if prefill_remaining >= 2048 {
                    let limit = if sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT {
                        (prefill_remaining - PRO6000_HANDOFF_ROWS).max(2800)
                    } else {
                        2800
                    };
                    (DualStreamSmMode::LightMixed, 96, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, limit)
                } else {
                    let pf = if active_decode <= 2 { 96 } else { 80 };
                    (DualStreamSmMode::LightMixed, pf, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 1536)
                }
            }
            5..=8 => {
                if prefill_remaining >= 16_384 {
                    (DualStreamSmMode::HeavyMixed, 112, 1024, 4096)
                } else if prefill_remaining >= 4096 {
                    (DualStreamSmMode::HeavyMixed, 96, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 2048)
                } else {
                    (DualStreamSmMode::LightMixed, 80, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 1536)
                }
            }
            9..=16 => {
                if prefill_remaining >= 16_384 {
                    (DualStreamSmMode::HeavyMixed, 80, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 2048)
                } else if prefill_remaining >= 4096 {
                    (DualStreamSmMode::LightMixed, 64, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 1536)
                } else {
                    (DualStreamSmMode::LightMixed, 48, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 1024)
                }
            }
            17..=32 => {
                if prefill_remaining >= 8192 {
                    (DualStreamSmMode::LightMixed, 48, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 1536)
                } else {
                    (DualStreamSmMode::LightMixed, 32, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 1024)
                }
            }
            _ => (DualStreamSmMode::LightMixed, 16, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 1024),
        };
        (
            rung_prefill.0,
            rung_prefill
                .1
                .min(total_sms.saturating_sub(PRO6000_MIN_DECODE_SMS)),
            rung_prefill.2,
            rung_prefill.3,
        )
    } else if long_5090 && active_decode <= 4 {
        (DualStreamSmMode::MegaPrefillMixed, total_sms - RTX5090_LONG_DECODE_SMS, 1024, 2048)
    } else if active_decode <= 4 {
        (
            DualStreamSmMode::LightMixed,
            40u32.min(total_sms.saturating_sub(96)),
            DUAL_STREAM_COMPUTE_BW_MIN_TOKENS,
            1024usize,
        )
    } else {
        (
            DualStreamSmMode::HeavyMixed,
            72u32.min(total_sms.saturating_sub(96)),
            1024usize,
            2048usize,
        )
    };
    if max_chunk < min_dual || prefill_remaining < min_dual {
        return DualStreamDispatchPlan {
            mode: DualStreamSmMode::FullGpu,
            use_dual_stream: false,
            prefill_sms: 0,
            decode_sms: total_sms,
            prefill_chunk_tokens: prefill_remaining.min(max_chunk.max(1)),
            prefill_l2_streaming: false,
            decode_l2_persist: true,
        };
    }
    let decode_sms = total_sms.saturating_sub(prefill_sms);
    let resumed = is_pro6000 && pro6000_resumed_prompt(sm_count, active_decode, prompt_len, prefill_remaining);
    let cap = max_chunk.min(if resumed { 4096 } else { max_dual });
    let chunk = if rtx5090 || resumed {
        let handoff = if resumed || mode == DualStreamSmMode::MegaPrefillMixed { 64 } else { 256 };
        let chunk = prefill_remaining.saturating_sub(handoff).min(cap);
        let next = prefill_remaining - chunk;
        if (long_5090 || resumed) && (handoff + 1..activation_min).contains(&next)
            && prefill_remaining >= activation_min + DUAL_STREAM_COMPUTE_BW_MIN_TOKENS
        {
            prefill_remaining - activation_min
        } else {
            chunk
        }
    } else {
        prefill_remaining.min(cap)
    };
    DualStreamDispatchPlan {
        mode,
        use_dual_stream: true,
        prefill_sms,
        decode_sms,
        prefill_chunk_tokens: chunk,
        prefill_l2_streaming: true,
        decode_l2_persist: true,
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn mixed_slot_window(
    slots: impl Iterator<Item = usize>,
    stride: usize,
    cap: usize,
) -> (usize, usize) {
    let mask = slots.fold(0u64, |mask, slot| mask | (1u64 << slot));
    if mask == 0 || cap == 0 {
        return (0, 0);
    }
    let adjacent = mask & (mask >> 1);
    if adjacent != 0 {
        (adjacent.trailing_zeros() as usize * stride, cap.min(2 * stride))
    } else {
        (mask.trailing_zeros() as usize * stride, cap.min(stride))
    }
}

pub fn dual_stream_decode_scratch_budget_bytes(max_b: usize) -> usize {
    let b = max_b.max(32);
    let per_row_bytes = (3 * 8192 + 8192 + 4 * 4096 + 4096 + 8 * 512 + 8 * 1024) * 4;
    b.saturating_mul(per_row_bytes)
        .saturating_add(32 * 1024 * 1024)
        .saturating_add(16 * 1024 * 1024)
        .saturating_add(18 * 1024 * 1024)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveEngineShmSnapshot {
    pub decode_sms: u32,
    pub prefill_sms: u32,
    pub l2_pinned_bytes: u64,
    pub l2_owner_code: u32,
    pub active_batch: u32,
    pub prefill_tokens_in_flight: u32,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub decode_step_ms: f32,
    pub prefill_step_ms: f32,
    pub decode_tok_per_s: f32,
    pub prefill_tok_per_s: f32,
    pub active_kernel_code: u32,
}

pub(in crate::gpu_engine) struct LiveEngineShmAtomics {
    pub(in crate::gpu_engine) populated: std::sync::atomic::AtomicBool,
    pub(in crate::gpu_engine) decode_sms: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) prefill_sms: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) l2_pinned_bytes: std::sync::atomic::AtomicU64,
    pub(in crate::gpu_engine) l2_owner_code: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) active_batch: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) prefill_tokens_in_flight: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) kv_used_pages: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) kv_total_pages: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) decode_step_ms_bits: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) prefill_step_ms_bits: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) decode_tok_per_s_bits: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) prefill_tok_per_s_bits: std::sync::atomic::AtomicU32,
    pub(in crate::gpu_engine) active_kernel_code: std::sync::atomic::AtomicU32,
}

pub fn publish_live_engine_shm_snapshot(snap: LiveEngineShmSnapshot) {
    use std::sync::atomic::Ordering;
    LIVE_ENGINE_SHM.decode_sms.store(snap.decode_sms, Ordering::Relaxed);
    LIVE_ENGINE_SHM.prefill_sms.store(snap.prefill_sms, Ordering::Relaxed);
    LIVE_ENGINE_SHM.l2_pinned_bytes.store(snap.l2_pinned_bytes, Ordering::Relaxed);
    LIVE_ENGINE_SHM.l2_owner_code.store(snap.l2_owner_code, Ordering::Relaxed);
    LIVE_ENGINE_SHM.active_batch.store(snap.active_batch, Ordering::Relaxed);
    LIVE_ENGINE_SHM
        .prefill_tokens_in_flight
        .store(snap.prefill_tokens_in_flight, Ordering::Relaxed);
    LIVE_ENGINE_SHM.kv_used_pages.store(snap.kv_used_pages, Ordering::Relaxed);
    LIVE_ENGINE_SHM.kv_total_pages.store(snap.kv_total_pages, Ordering::Relaxed);
    LIVE_ENGINE_SHM
        .decode_step_ms_bits
        .store(snap.decode_step_ms.to_bits(), Ordering::Relaxed);
    LIVE_ENGINE_SHM
        .prefill_step_ms_bits
        .store(snap.prefill_step_ms.to_bits(), Ordering::Relaxed);
    LIVE_ENGINE_SHM
        .decode_tok_per_s_bits
        .store(snap.decode_tok_per_s.to_bits(), Ordering::Relaxed);
    LIVE_ENGINE_SHM
        .prefill_tok_per_s_bits
        .store(snap.prefill_tok_per_s.to_bits(), Ordering::Relaxed);
    LIVE_ENGINE_SHM
        .active_kernel_code
        .store(snap.active_kernel_code, Ordering::Relaxed);
    LIVE_ENGINE_SHM.populated.store(true, Ordering::Release);
}

pub fn read_live_engine_shm_snapshot() -> Option<LiveEngineShmSnapshot> {
    use std::sync::atomic::Ordering;
    if !LIVE_ENGINE_SHM.populated.load(Ordering::Acquire) {
        return None;
    }
    Some(LiveEngineShmSnapshot {
        decode_sms: LIVE_ENGINE_SHM.decode_sms.load(Ordering::Relaxed),
        prefill_sms: LIVE_ENGINE_SHM.prefill_sms.load(Ordering::Relaxed),
        l2_pinned_bytes: LIVE_ENGINE_SHM.l2_pinned_bytes.load(Ordering::Relaxed),
        l2_owner_code: LIVE_ENGINE_SHM.l2_owner_code.load(Ordering::Relaxed),
        active_batch: LIVE_ENGINE_SHM.active_batch.load(Ordering::Relaxed),
        prefill_tokens_in_flight: LIVE_ENGINE_SHM
            .prefill_tokens_in_flight
            .load(Ordering::Relaxed),
        kv_used_pages: LIVE_ENGINE_SHM.kv_used_pages.load(Ordering::Relaxed),
        kv_total_pages: LIVE_ENGINE_SHM.kv_total_pages.load(Ordering::Relaxed),
        decode_step_ms: f32::from_bits(LIVE_ENGINE_SHM.decode_step_ms_bits.load(Ordering::Relaxed)),
        prefill_step_ms: f32::from_bits(LIVE_ENGINE_SHM.prefill_step_ms_bits.load(Ordering::Relaxed)),
        decode_tok_per_s: f32::from_bits(
            LIVE_ENGINE_SHM.decode_tok_per_s_bits.load(Ordering::Relaxed),
        ),
        prefill_tok_per_s: f32::from_bits(
            LIVE_ENGINE_SHM.prefill_tok_per_s_bits.load(Ordering::Relaxed),
        ),
        active_kernel_code: LIVE_ENGINE_SHM.active_kernel_code.load(Ordering::Relaxed),
    })
}

pub const PLE_VRAM_MIN_TOTAL_VRAM_BYTES: usize = 80 * 1024 * 1024 * 1024;
pub const PLE_VRAM_MIN_FREE_HEADROOM_BYTES: usize = 16 * 1024 * 1024 * 1024;
pub const PLE_VRAM_FORCE_MIN_FREE_HEADROOM_BYTES: usize = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleVramMode {
    Auto,
    ForceOn,
    ForceOff,
}

impl PleVramMode {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "1" | "true" | "on" | "yes" => Some(Self::ForceOn),
            "0" | "false" | "off" | "no" => Some(Self::ForceOff),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("QWEN4_PLE_VRAM")
            .ok()
            .and_then(|s| Self::parse_str(&s))
            .unwrap_or(Self::Auto)
    }
}

pub fn should_use_vram_resident_ple(
    mode: PleVramMode,
    total_vram_bytes: usize,
    free_vram_bytes: usize,
    table_bytes: usize,
    unified_memory: bool,
) -> bool {
    if unified_memory || table_bytes == 0 {
        return false;
    }
    match mode {
        PleVramMode::ForceOff => false,
        PleVramMode::ForceOn => {
            free_vram_bytes >= table_bytes.saturating_add(PLE_VRAM_FORCE_MIN_FREE_HEADROOM_BYTES)
        }
        PleVramMode::Auto => {
            total_vram_bytes >= PLE_VRAM_MIN_TOTAL_VRAM_BYTES
                && free_vram_bytes
                    >= table_bytes.saturating_add(PLE_VRAM_MIN_FREE_HEADROOM_BYTES)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2ArenaPackMode {
    SsmOnly,
    SsmPlusSharedExpert,
    SsmPlusHotRouted,
    SharedExpertOnly,
    Unpinned,
}

impl L2ArenaPackMode {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ssm-only" | "ssm_only" | "ssm" => Some(Self::SsmOnly),
            "ssm-shared" | "ssm_shared" | "ssm-plus-shared-expert" => {
                Some(Self::SsmPlusSharedExpert)
            }
            "ssm-hot-routed" | "ssm_hot_routed" | "ssm-plus-hot-routed" => {
                Some(Self::SsmPlusHotRouted)
            }
            "shared" | "shared_full" | "shared-full" | "shared-experts" | "shared_experts" => {
                Some(Self::SharedExpertOnly)
            }
            "unpinned" | "off" | "none" => Some(Self::Unpinned),
            _ => None,
        }
    }

    pub fn packs_shared_experts(self) -> bool {
        matches!(self, Self::SsmPlusSharedExpert | Self::SharedExpertOnly)
    }

    pub fn from_env() -> Self {
        std::env::var("QWEN4_L2_ARENA_MODE")
            .ok()
            .and_then(|s| Self::parse_str(&s))
            .unwrap_or(Self::SsmOnly)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContiguousL2ArenaLayout {
    pub mode: L2ArenaPackMode,
    pub bank0_offset: usize,
    pub payload_offset: usize,
    pub payload_bytes: usize,
    pub bank1_offset: usize,
    pub total_pinned_bytes: usize,
    pub total_arena_bytes: usize,
}

pub fn plan_contiguous_l2_arena_layout(
    mode: L2ArenaPackMode,
    ssm_bank_bytes: usize,
    shared_expert_bytes: usize,
    max_persisting_l2_bytes: usize,
    total_l2_bytes: usize,
) -> ContiguousL2ArenaLayout {
    let min_headroom = if total_l2_bytes >= 96 * 1024 * 1024 {
        32 * 1024 * 1024
    } else {
        0
    };
    let effective_cap = max_persisting_l2_bytes.min(total_l2_bytes.saturating_sub(min_headroom));
    let bank0_aligned = align_up_256(ssm_bank_bytes);
    match mode {
        L2ArenaPackMode::SsmOnly => {
            let total_arena_bytes = bank0_aligned.saturating_mul(2);
            let total_pinned_bytes = total_arena_bytes.min(effective_cap);
            ContiguousL2ArenaLayout {
                mode,
                bank0_offset: 0,
                payload_offset: bank0_aligned,
                payload_bytes: 0,
                bank1_offset: bank0_aligned,
                total_pinned_bytes,
                total_arena_bytes,
            }
        }
        L2ArenaPackMode::SsmPlusSharedExpert => {
            let two_banks = bank0_aligned.saturating_mul(2);
            if effective_cap >= two_banks {
                let rem = effective_cap.saturating_sub(two_banks);
                let payload_bytes = (shared_expert_bytes.min(rem)) & !255;
                let payload_offset = two_banks;
                let total_pinned_bytes = (two_banks + payload_bytes).min(effective_cap);
                ContiguousL2ArenaLayout {
                    mode,
                    bank0_offset: 0,
                    payload_offset,
                    payload_bytes,
                    bank1_offset: bank0_aligned,
                    total_pinned_bytes,
                    total_arena_bytes: payload_offset + payload_bytes,
                }
            } else {
                let rem = effective_cap.saturating_sub(bank0_aligned);
                let payload_bytes = (shared_expert_bytes.min(rem)) & !255;
                let total_pinned_bytes = (bank0_aligned + payload_bytes).min(effective_cap);
                let bank1_offset = align_up_256(bank0_aligned + payload_bytes);
                ContiguousL2ArenaLayout {
                    mode,
                    bank0_offset: 0,
                    payload_offset: bank0_aligned,
                    payload_bytes,
                    bank1_offset,
                    total_pinned_bytes,
                    total_arena_bytes: bank1_offset + bank0_aligned,
                }
            }
        }
        L2ArenaPackMode::SsmPlusHotRouted => {
            let two_banks = bank0_aligned.saturating_mul(2);
            if effective_cap >= two_banks {
                let payload_bytes = effective_cap.saturating_sub(two_banks) & !255;
                let payload_offset = two_banks;
                let total_pinned_bytes = (two_banks + payload_bytes).min(effective_cap);
                ContiguousL2ArenaLayout {
                    mode,
                    bank0_offset: 0,
                    payload_offset,
                    payload_bytes,
                    bank1_offset: bank0_aligned,
                    total_pinned_bytes,
                    total_arena_bytes: payload_offset + payload_bytes,
                }
            } else {
                let payload_bytes = effective_cap.saturating_sub(bank0_aligned) & !255;
                let total_pinned_bytes = (bank0_aligned + payload_bytes).min(effective_cap);
                let bank1_offset = align_up_256(bank0_aligned + payload_bytes);
                ContiguousL2ArenaLayout {
                    mode,
                    bank0_offset: 0,
                    payload_offset: bank0_aligned,
                    payload_bytes,
                    bank1_offset,
                    total_pinned_bytes,
                    total_arena_bytes: bank1_offset + bank0_aligned,
                }
            }
        }
        L2ArenaPackMode::SharedExpertOnly => {
            let payload_bytes = (shared_expert_bytes.min(effective_cap)) & !255;
            if payload_bytes == 0 {
                ContiguousL2ArenaLayout {
                    mode,
                    bank0_offset: 0,
                    payload_offset: 0,
                    payload_bytes: 0,
                    bank1_offset: bank0_aligned,
                    total_pinned_bytes: 0,
                    total_arena_bytes: bank0_aligned.saturating_mul(2),
                }
            } else {
                let bank0_offset = align_up_256(payload_bytes);
                ContiguousL2ArenaLayout {
                    mode,
                    bank0_offset,
                    payload_offset: 0,
                    payload_bytes,
                    bank1_offset: bank0_offset + bank0_aligned,
                    total_pinned_bytes: payload_bytes,
                    total_arena_bytes: bank0_offset + bank0_aligned.saturating_mul(2),
                }
            }
        }
        L2ArenaPackMode::Unpinned => ContiguousL2ArenaLayout {
            mode,
            bank0_offset: 0,
            payload_offset: 0,
            payload_bytes: 0,
            bank1_offset: bank0_aligned,
            total_pinned_bytes: 0,
            total_arena_bytes: bank0_aligned.saturating_mul(2),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedExpertPackEntry {
    pub slice_idx: usize,
    pub src_ptr: u64,
    pub dst_ptr: u64,
    pub bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedExpertPackPlan {
    pub entries: Vec<SharedExpertPackEntry>,
    pub packed_count: usize,
    pub used_bytes: usize,
}

pub fn plan_shared_expert_pack(
    arena_base: u64,
    payload_offset: usize,
    payload_bytes: usize,
    slices: &[(u64, usize)],
) -> SharedExpertPackPlan {
    let mut entries = Vec::with_capacity(slices.len());
    let mut cursor = 0usize;
    for (idx, &(src_ptr, bytes)) in slices.iter().enumerate() {
        let aligned_cursor = align_up_256(cursor);
        if aligned_cursor.saturating_add(bytes) > payload_bytes {
            break;
        }
        entries.push(SharedExpertPackEntry {
            slice_idx: idx,
            src_ptr,
            dst_ptr: arena_base + (payload_offset + aligned_cursor) as u64,
            bytes,
        });
        cursor = aligned_cursor + bytes;
    }
    let packed_count = entries.len();
    SharedExpertPackPlan {
        entries,
        packed_count,
        used_bytes: cursor,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotRoutedCopyOp {
    pub layer_idx: usize,
    pub slot_idx: usize,
    pub expert_id: u16,
    pub dst_ptr: u64,
    pub bytes: usize,
}

#[derive(Debug, Clone)]
pub struct HotRoutedArenaManager {
    pub(in crate::gpu_engine) num_layers: usize,
    pub(in crate::gpu_engine) num_experts: usize,
    pub(in crate::gpu_engine) top_k_per_layer: usize,
    pub(in crate::gpu_engine) window_steps: usize,
    pub(in crate::gpu_engine) repack_shift_threshold: f64,
    pub(in crate::gpu_engine) min_steps_between_repacks: u64,
    pub(in crate::gpu_engine) staging_base_ptr: u64,
    pub(in crate::gpu_engine) expert_slot_bytes: usize,
    pub(in crate::gpu_engine) counts: Vec<Vec<u32>>,
    pub(in crate::gpu_engine) history: std::collections::VecDeque<Vec<Vec<u16>>>,
    pub(in crate::gpu_engine) active_hot: Vec<Vec<u16>>,
    pub(in crate::gpu_engine) step: u64,
    pub(in crate::gpu_engine) last_repack_step: Option<u64>,
}

#[derive(Debug, Clone, Copy)]
pub struct HotRoutedArenaConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k_per_layer: usize,
    pub window_steps: usize,
    pub repack_shift_threshold: f64,
    pub min_steps_between_repacks: u64,
    pub staging_base_ptr: u64,
    pub expert_slot_bytes: usize,
}

impl HotRoutedArenaManager {
    pub fn new(cfg: HotRoutedArenaConfig) -> Self {
        let num_layers = cfg.num_layers.max(1);
        let num_experts = cfg.num_experts.max(1);
        let top_k_per_layer = cfg.top_k_per_layer.clamp(1, num_experts);
        let window_steps = cfg.window_steps.max(1);
        Self {
            num_layers,
            num_experts,
            top_k_per_layer,
            window_steps,
            repack_shift_threshold: cfg.repack_shift_threshold.clamp(0.0, 1.0),
            min_steps_between_repacks: cfg.min_steps_between_repacks,
            staging_base_ptr: cfg.staging_base_ptr,
            expert_slot_bytes: align_up_256(cfg.expert_slot_bytes.max(256)),
            counts: vec![vec![0u32; num_experts]; num_layers],
            history: std::collections::VecDeque::with_capacity(window_steps + 1),
            active_hot: Vec::new(),
            step: 0,
            last_repack_step: None,
        }
    }

    pub fn record_step(&mut self, layer_hits: &[&[u16]]) -> Option<Vec<HotRoutedCopyOp>> {
        self.step = self.step.saturating_add(1);
        let mut snap = Vec::with_capacity(self.num_layers);
        for (l, row) in self.counts.iter_mut().enumerate() {
            let hits = layer_hits.get(l).copied().unwrap_or(&[]);
            let mut valid = Vec::with_capacity(hits.len());
            for &e in hits {
                let idx = e as usize;
                if idx < self.num_experts {
                    row[idx] = row[idx].saturating_add(1);
                    valid.push(e);
                }
            }
            snap.push(valid);
        }
        self.history.push_back(snap);
        if self.history.len() > self.window_steps
            && let Some(old) = self.history.pop_front()
        {
            for (l, hits) in old.into_iter().enumerate() {
                for e in hits {
                    let c = &mut self.counts[l][e as usize];
                    *c = c.saturating_sub(1);
                }
            }
        }
        if self.history.len() < self.window_steps {
            return None;
        }
        let candidate: Vec<Vec<u16>> = self
            .counts
            .iter()
            .map(|row| {
                let mut pairs: Vec<(u32, u16)> =
                    row.iter().enumerate().map(|(i, &c)| (c, i as u16)).collect();
                pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                pairs
                    .into_iter()
                    .take(self.top_k_per_layer)
                    .map(|(_, id)| id)
                    .collect()
            })
            .collect();

        let should_pack = if self.active_hot.is_empty() {
            true
        } else if let Some(last) = self.last_repack_step
            && self.step.saturating_sub(last) < self.min_steps_between_repacks
        {
            false
        } else {
            let mut total = 0usize;
            let mut changed = 0usize;
            for (old_l, new_l) in self.active_hot.iter().zip(candidate.iter()) {
                for &e in new_l {
                    total += 1;
                    if !old_l.contains(&e) {
                        changed += 1;
                    }
                }
            }
            total > 0 && (changed as f64 / total as f64) >= self.repack_shift_threshold
        };

        if !should_pack {
            return None;
        }
        self.active_hot = candidate;
        self.last_repack_step = Some(self.step);
        let mut ops = Vec::with_capacity(self.num_layers * self.top_k_per_layer);
        for (l, experts) in self.active_hot.iter().enumerate() {
            for (slot_idx, &expert_id) in experts.iter().enumerate() {
                let linear_slot = l * self.top_k_per_layer + slot_idx;
                ops.push(HotRoutedCopyOp {
                    layer_idx: l,
                    slot_idx,
                    expert_id,
                    dst_ptr: self.staging_base_ptr
                        + (linear_slot * self.expert_slot_bytes) as u64,
                    bytes: self.expert_slot_bytes,
                });
            }
        }
        Some(ops)
    }
}

pub fn l2_persist_transition(active: bool, pinned_at_boot: bool, concurrent: bool) -> Option<bool> {
    match (concurrent, active) {
        (true, true) => Some(false),
        (false, false) if pinned_at_boot => Some(true),
        _ => None,
    }
}

#[cfg(feature = "cuda")]
mod cuda_part {
    use super::*;
    use super::super::LiveQwen4Engine;
    use super::super::config_and_types::cuda_reexports::*;
    use super::super::prefix_and_caches::cuda_reexports::session_prefix_for;

    use super::super::spec_and_grammar::cuda_reexports::*;

    use super::super::boot_and_vmm::*;

    use super::super::moe_and_layers::*;
    use std::collections::{HashMap, HashSet};

    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{Result, anyhow};

    use qwen4_kernels::backend::{
        CudaEvent,
        PinnedHostBuffer, PinnedMappedBuffer,
    };
    use qwen4_kernels::{
        DeviceBuffer,
        L2PersistenceWindow,
    };

    use tracing::warn;

    use crate::qwen4_sampler::TokenSampler;

    pub(in crate::gpu_engine) struct InFlightDualPrefill {
        checkpoint_owner: Option<(u64, Arc<std::sync::atomic::AtomicBool>)>,
        pub(in crate::gpu_engine) mode: super::DualStreamSmMode,
        pub(in crate::gpu_engine) target_prefill_sms: u32,
        decode_l2_bytes: usize,
        pub(in crate::gpu_engine) prefill_sms: u32,
        pub(in crate::gpu_engine) decode_sms: u32,
        pub(in crate::gpu_engine) chunk_start: usize,
        pub(in crate::gpu_engine) chunk_end: usize,
        pub(in crate::gpu_engine) chunk_tokens: usize,
        pub(in crate::gpu_engine) started_at: Instant,
        pub(in crate::gpu_engine) need_dflash2: bool,
    }

    pub(in crate::gpu_engine) struct GreenCtxDecodeGraphCache {
        l2_window: (u64, usize),
        pub(in crate::gpu_engine) decode_graphs: HashMap<(usize, usize), ConcurrentDecodeGraph>,
        pub(in crate::gpu_engine) decode_graph_lru: std::collections::VecDeque<(usize, usize)>,
        pub(in crate::gpu_engine) graph_failures: GraphCaptureFailureTracker<(usize, usize)>,
        pub(in crate::gpu_engine) warmed_buckets: HashSet<(usize, usize)>,
    }

    impl GreenCtxDecodeGraphCache {
        pub(in crate::gpu_engine) fn new() -> Self {
            Self {
                l2_window: (0, 0),
                decode_graphs: HashMap::new(),
                decode_graph_lru: std::collections::VecDeque::new(),
                graph_failures: GraphCaptureFailureTracker::new(2),
                warmed_buckets: HashSet::new(),
            }
        }
    }

    pub(in crate::gpu_engine) struct DualStreamGreenCtxRuntime {
        pub(in crate::gpu_engine) light_mixed: qwen4_kernels::backend::CudaGreenContextPair,
        pub(in crate::gpu_engine) heavy_mixed: qwen4_kernels::backend::CudaGreenContextPair,
        pub(in crate::gpu_engine) mega_prefill_mixed: Option<qwen4_kernels::backend::CudaGreenContextPair>,
        pub(in crate::gpu_engine) light_decode_graphs: GreenCtxDecodeGraphCache,
        pub(in crate::gpu_engine) heavy_decode_graphs: GreenCtxDecodeGraphCache,
        pub(in crate::gpu_engine) mega_decode_graphs: GreenCtxDecodeGraphCache,
        pub(in crate::gpu_engine) ladder: Vec<(
            u32,
            qwen4_kernels::backend::CudaGreenContextPair,
            GreenCtxDecodeGraphCache,
        )>,
        pub(in crate::gpu_engine) decode_scratch: ScratchGpu,
        pub(in crate::gpu_engine) decode_cublas: Option<CublasTensorCore>,
        pub(in crate::gpu_engine) decode_cublaslt_workspace: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) decode_expert_major_scratch: Option<ExpertMajorScratch>,
        pub(in crate::gpu_engine) decode_ctrl_mapped: Option<PinnedMappedBuffer>,
        pub(in crate::gpu_engine) decode_ctrl_packer: super::MappedSlicePacker,
        pub(in crate::gpu_engine) decode_ctrl_ring_slot: usize,
        pub(in crate::gpu_engine) decode_engram_fp8_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) prefill_done_event: CudaEvent,
        pub(in crate::gpu_engine) stream_fence_event: CudaEvent,
        pub(in crate::gpu_engine) in_flight: Option<InFlightDualPrefill>,
    }

    impl DualStreamGreenCtxRuntime {
        pub(in crate::gpu_engine) fn pair_for_mode(
            &self,
            mode: super::DualStreamSmMode,
        ) -> &qwen4_kernels::backend::CudaGreenContextPair {
            match mode {
                super::DualStreamSmMode::MegaPrefillMixed => {
                    self.mega_prefill_mixed.as_ref().unwrap_or(&self.heavy_mixed)
                }
                super::DualStreamSmMode::HeavyMixed => &self.heavy_mixed,
                super::DualStreamSmMode::LightMixed | super::DualStreamSmMode::FullGpu => {
                    &self.light_mixed
                }
            }
        }

        pub(in crate::gpu_engine) fn pair_for_target(
            &self,
            target_prefill_sms: u32,
            mode: super::DualStreamSmMode,
        ) -> &qwen4_kernels::backend::CudaGreenContextPair {
            if !self.ladder.is_empty()
                && target_prefill_sms > 0
                && let Some((_, pair, _)) = self
                    .ladder
                    .iter()
                    .min_by_key(|(req_pf, _, _)| req_pf.abs_diff(target_prefill_sms))
            {
                return pair;
            }
            self.pair_for_mode(mode)
        }

        pub(in crate::gpu_engine) fn graph_cache_mut_for_target(
            &mut self,
            target_prefill_sms: u32,
            mode: super::DualStreamSmMode,
        ) -> &mut GreenCtxDecodeGraphCache {
            if !self.ladder.is_empty()
                && target_prefill_sms > 0
                && let Some((idx, _)) = self
                    .ladder
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (req_pf, _, _))| req_pf.abs_diff(target_prefill_sms))
            {
                return &mut self.ladder[idx].2;
            }
            match mode {
                super::DualStreamSmMode::MegaPrefillMixed if self.mega_prefill_mixed.is_some() => {
                    &mut self.mega_decode_graphs
                }
                super::DualStreamSmMode::MegaPrefillMixed
                | super::DualStreamSmMode::HeavyMixed => &mut self.heavy_decode_graphs,
                super::DualStreamSmMode::LightMixed | super::DualStreamSmMode::FullGpu => {
                    &mut self.light_decode_graphs
                }
            }
        }
    }

    impl LiveQwen4Engine {

        pub fn recent_traces_json(&self) -> serde_json::Value {
            self.trace_ring.recent_json()
        }

        pub fn ecu_telemetry_reader(&self) -> crate::adaptive_ecu::EcuTelemetryReader {
            self.ecu_supervisor
                .telemetry_reader(std::sync::Arc::clone(&self.ecu_telemetry))
        }

        pub fn set_workload_regime(&self, regime: crate::adaptive_ecu::WorkloadRegime) {
            self.ecu_supervisor.set_workload_regime(regime);
        }

        pub fn power_policy(&self) -> crate::adaptive_ecu::PowerPolicy {
            self.ecu_supervisor.power_policy()
        }

        pub(in crate::gpu_engine) fn dual_stream_prefill_in_flight(&self) -> bool {
            self.dual_stream_green_ctx
                .as_ref()
                .is_some_and(|rt| rt.in_flight.is_some())
        }

        pub(in crate::gpu_engine) fn current_l2_pin_shm(&self) -> (u64, u32) {
            if let Some(in_flight) = self.dual_stream_green_ctx.as_ref().and_then(|rt| rt.in_flight.as_ref()) {
                let bytes = in_flight.decode_l2_bytes as u64;
                return (bytes, u32::from(bytes > 0));
            }
            match self.active_l2_pin {
                super::DynamicL2PinPlan::PinSsm { bytes } => (bytes as u64, 1),
                super::DynamicL2PinPlan::PinSharedPrefixKv { bytes } => (bytes as u64, 2),
                super::DynamicL2PinPlan::Unpin => (0, 0),
            }
        }

        pub(in crate::gpu_engine) fn sync_live_shm_l2_and_publish(&mut self) {
            let (l2_bytes, l2_owner) = self.current_l2_pin_shm();
            self.live_shm_state.l2_pinned_bytes = l2_bytes;
            self.live_shm_state.l2_owner_code = l2_owner;
            if let Some(in_flight) = self
                .dual_stream_green_ctx
                .as_ref()
                .and_then(|rt| rt.in_flight.as_ref())
            {
                self.live_shm_state.decode_sms = in_flight.decode_sms;
                self.live_shm_state.prefill_sms = in_flight.prefill_sms;
                self.live_shm_state.prefill_tokens_in_flight = in_flight.chunk_tokens as u32;
                self.live_shm_state.active_kernel_code = 3;
            } else {
                self.live_shm_state.decode_sms = self.hardware_profile.sm_count as u32;
                self.live_shm_state.prefill_sms = 0;
                self.live_shm_state.prefill_tokens_in_flight = 0;
            }
            super::publish_live_engine_shm_snapshot(self.live_shm_state);
        }

        pub(in crate::gpu_engine) fn publish_live_shm_loop_counts(
            &self,
            active_decode: usize,
            kv_used_pages: usize,
            kv_total_pages: usize,
        ) {
            let mut snap = self.live_shm_state;
            let (l2_bytes, l2_owner) = self.current_l2_pin_shm();
            snap.l2_pinned_bytes = l2_bytes;
            snap.l2_owner_code = l2_owner;
            snap.active_batch = active_decode as u32;
            snap.kv_used_pages = kv_used_pages as u32;
            snap.kv_total_pages = kv_total_pages as u32;
            if let Some(in_flight) = self
                .dual_stream_green_ctx
                .as_ref()
                .and_then(|rt| rt.in_flight.as_ref())
            {
                snap.decode_sms = in_flight.decode_sms;
                snap.prefill_sms = in_flight.prefill_sms;
                snap.prefill_tokens_in_flight = in_flight.chunk_tokens as u32;
                snap.active_kernel_code = 3;
            } else {
                snap.decode_sms = self.hardware_profile.sm_count as u32;
                snap.prefill_sms = 0;
                snap.prefill_tokens_in_flight = 0;
                snap.active_kernel_code = match active_decode {
                    0 => 0,
                    1 => 1,
                    _ => 2,
                };
            }
            super::publish_live_engine_shm_snapshot(snap);
            let pending_del = super::lock_run_scoped(&self.run_scoped.run_deletions).pending_len();
            qwen4_kernels::global_kernel_coverage().set_idle_hygiene(
                kv_used_pages as u64,
                active_decode as u64,
                pending_del as u64,
            );
        }

        pub(in crate::gpu_engine) fn record_live_shm_decode(
            &mut self,
            active_decode: usize,
            emitted_tokens: usize,
            step_ms: f32,
        ) {
            self.live_shm_state.active_batch = active_decode as u32;
            self.live_shm_state.decode_step_ms = step_ms;
            if step_ms > 0.01 && emitted_tokens > 0 {
                self.live_shm_state.decode_tok_per_s =
                    (emitted_tokens as f32) / (step_ms / 1000.0);
            }
            self.sync_live_shm_l2_and_publish();
        }

        fn rollback_checkpoint_tail(&mut self, target: u32, mode: DualStreamSmMode) {
            if let Some(rt) = self.dual_stream_green_ctx.as_mut() {
                let stream = rt.pair_for_target(target, mode).compute_stream_raw();
                let _ = self.backend.synchronize_raw_stream(stream);
                rt.in_flight = None;
            }
            self.bg_prefill = None;
            self.live_single_prefix = None;
            self.vram_state_clean_key = None;
            qwen4_kernels::global_kernel_coverage().set_dual_stream_active(false);
        }

        pub(in crate::gpu_engine) fn try_launch_dual_stream_bg_prefill_cuda(
            &mut self,
            slot: usize,
            job: &ConcurrentJob,
            expected_cursor: usize,
            active_decode: usize,
            force_dflash2_prefill: bool,
        ) -> Option<Result<usize>> {
            if self.dual_stream_green_ctx.is_none() || self.dual_stream_prefill_in_flight() {
                return None;
            }
            let input = &job.input;
            let prompt_len = input.prompt_tokens.len();
            let remaining_est = prompt_len.saturating_sub(expected_cursor);
            let plan = super::plan_green_ctx_chunk(
                self.hardware_profile.sm_count,
                self.hardware_profile.unified_memory,
                active_decode,
                prompt_len,
                remaining_est,
                self.max_prefill_chunk,
            );
            let is_pro6000 =
                !self.hardware_profile.unified_memory && self.hardware_profile.sm_count >= 180;
            let tail = if !plan.use_dual_stream {
                let cur = self.bg_prefill.as_ref()?;
                if !self.use_cuda_graphs || !self.concurrent_graphs_env
                    || (cur.slot, cur.start, cur.prompt_len) != (slot, expected_cursor, prompt_len)
                {
                    return None;
                }
                let bucket = super::concurrent_decode_graph_bucket(
                    active_decode,
                    self.wave3c.w4a4_prefill_min_b.saturating_sub(1),
                    qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS,
                )?;
                let rt = self.dual_stream_green_ctx.as_mut()?;
                Some(super::checkpoint_tail_plan(
                    &self.hardware_profile, job, active_decode, cur.start,
                    cur.checkpoint_split, cur.static_prefix_split,
                    |target, mode| {
                        let cache = rt.graph_cache_mut_for_target(target, mode);
                        cache.decode_graphs.keys().any(|key| key.0 == bucket && !cache.graph_failures.is_disabled(key))
                    },
                ).filter(|p| p.prefill_chunk_tokens <= self.max_prefill_chunk)?)
            } else if !is_pro6000 && remaining_est <= plan.prefill_chunk_tokens {
                return None;
            } else {
                None
            };

            let res: Result<Option<usize>> = (|| {
                self.backend.make_current()?;
                if needs_bg_prefill_init(
                    self.bg_prefill.as_ref().map(|c| (c.slot, c.prompt_len, c.start)),
                    slot,
                    prompt_len,
                    expected_cursor,
                )? {
                    self.with_prefill_stop(&job.stop_flag, |engine| {
                        engine.step_bg_prefill_chunk(slot, input, &job.ext, 0, 0, force_dflash2_prefill)
                    })?;
                }
                if job.is_cancelled() {
                    return Ok(None);
                }
                let cur_ref = self
                    .bg_prefill
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing background prefill cursor after init"))?;
                let remaining = cur_ref.prompt_len.saturating_sub(cur_ref.start);
                let plan = tail.unwrap_or_else(|| super::plan_green_ctx_chunk(
                    self.hardware_profile.sm_count,
                    self.hardware_profile.unified_memory,
                    active_decode,
                    cur_ref.prompt_len,
                    remaining,
                    self.max_prefill_chunk,
                ));
                if !plan.use_dual_stream {
                    return Ok(None);
                }
                let non_final_cap = if is_pro6000
                    && !super::pro6000_resumed_prompt(
                        self.hardware_profile.sm_count, active_decode, cur_ref.prompt_len, remaining,
                    )
                    && remaining > super::DUAL_STREAM_COMPUTE_BW_MIN_TOKENS + super::PRO6000_HANDOFF_ROWS
                {
                    cur_ref.prompt_len.saturating_sub(super::PRO6000_HANDOFF_ROWS)
                } else {
                    cur_ref.prompt_len
                };
                let mut limit = plan.prefill_chunk_tokens;
                if self.hardware_profile.sm_count >= qwen4_core::RTX5090_SM_COUNT
                    && !self.hardware_profile.unified_memory
                    && self.use_cuda_graphs && self.concurrent_graphs_env
                    && let Some(rt) = self.dual_stream_green_ctx.as_mut()
                {
                    let cache = rt.graph_cache_mut_for_target(plan.prefill_sms, plan.mode);
                    limit = super::prefill_limit_for_decode_graph(
                        limit,
                        remaining,
                        active_decode,
                        self.wave3c.w4a4_prefill_min_b.saturating_sub(1),
                        cache.decode_graphs.keys().map(|&(bucket, _)| bucket),
                    );
                }
                let end = (cur_ref.start + limit)
                    .min(non_final_cap)
                    .min(cur_ref.checkpoint_split.unwrap_or(usize::MAX))
                    .min(cur_ref.static_prefix_split.unwrap_or(usize::MAX));
                let b = end.saturating_sub(cur_ref.start);
                if end >= cur_ref.prompt_len
                    || (tail.is_none() && b < super::DUAL_STREAM_COMPUTE_BW_MIN_TOKENS
                        && (limit == plan.prefill_chunk_tokens || b < limit))
                    || (cur_ref.checkpoint_split == Some(end)) != tail.is_some()
                    || cur_ref.static_prefix_split == Some(end)
                {
                    return Ok(None);
                }

                let cur_start = cur_ref.start;
                let mm_embeds_ptr = cur_ref.mm_embeds_ptr;
                let has_mm_slots = !cur_ref.mm_slots_all.is_empty();
                let need_dflash2 = cur_ref.need_dflash2_prefill;
                let chunk_mm_slots_owned: Option<Vec<i32>> =
                    has_mm_slots.then(|| cur_ref.mm_slots_all[cur_start..end].to_vec());

                if self.hardware_profile.sm_count >= qwen4_core::RTX5090_SM_COUNT
                    && !self.hardware_profile.unified_memory
                    && !self.l2_persist_active
                {
                    self.restore_single_stream_l2_persist();
                }
                let (compute_stream, prefill_sms, decode_sms) = {
                    let rt = self
                        .dual_stream_green_ctx
                        .as_ref()
                        .ok_or_else(|| anyhow!("dual_stream_green_ctx missing"))?;
                    let pair = rt.pair_for_target(plan.prefill_sms, plan.mode);
                    unsafe {
                        rt.stream_fence_event
                            .record_on_raw(self.backend.primary_raw_stream())?;
                        rt.stream_fence_event
                            .wait_on_raw_stream(pair.compute_stream_raw())?;
                    }
                    (pair.compute_stream_raw(), pair.compute_sms(), pair.decode_sms())
                };

                struct CublasStreamGuard {
                    cublas_handle: *mut std::ffi::c_void,
                    set_stream_fn: Option<
                        unsafe extern "C" fn(
                            *mut std::ffi::c_void,
                            *mut std::ffi::c_void,
                        ) -> std::ffi::c_int,
                    >,
                    restore_stream: *mut std::ffi::c_void,
                }
                impl Drop for CublasStreamGuard {
                    fn drop(&mut self) {
                        if let Some(set_stream_fn) = self.set_stream_fn {
                            unsafe {
                                let _ = set_stream_fn(self.cublas_handle, self.restore_stream);
                            }
                        }
                    }
                }

                let t_launch = Instant::now();
                let _stream_guard =
                    StreamOverrideGuard::new(Arc::clone(&self.backend), compute_stream);
                let _cublas_guard = CublasStreamGuard {
                    cublas_handle: self
                        .cublas
                        .as_ref()
                        .map_or(std::ptr::null_mut(), CublasTensorCore::raw_handle),
                    set_stream_fn: self.cublas.as_ref().map(|c| c.set_stream_fn),
                    restore_stream: self.backend.primary_raw_stream(),
                };
                if let Some(ref cublas) = self.cublas {
                    cublas.set_stream(compute_stream)?;
                }
                self.dispatch_40_layers(&ForwardStep {
                    tokens: &input.prompt_tokens[cur_start..end],
                    pos_t: &input.pos_t[cur_start..end],
                    pos_h: &input.pos_h[cur_start..end],
                    pos_w: &input.pos_w[cur_start..end],
                    mm_embeds_ptr,
                    mm_slots: chunk_mm_slots_owned.as_deref(),
                    engram_history: &input.prompt_tokens[..end],
                    engram_prefix_len: cur_start,
                    start_pos: cur_start as i32,
                    lm_head_mode: LmHeadMode::Skip,
                    record_ckpts: false,
                })?;

                if let Some(rt) = self.dual_stream_green_ctx.as_mut() {
                    unsafe {
                        rt.prefill_done_event.record_on_raw(compute_stream)?;
                    }
                    rt.in_flight = Some(InFlightDualPrefill {
                        checkpoint_owner: tail.map(|_| (job.job_id, Arc::clone(&job.stop_flag))),
                        mode: plan.mode,
                        target_prefill_sms: plan.prefill_sms,
                        decode_l2_bytes: 0,
                        prefill_sms,
                        decode_sms,
                        chunk_start: cur_start,
                        chunk_end: end,
                        chunk_tokens: b,
                        started_at: t_launch,
                        need_dflash2,
                    });
                    qwen4_kernels::global_kernel_coverage().set_dual_stream_active(true);
                }
                drop(_cublas_guard);
                drop(_stream_guard);
                self.sync_live_shm_l2_and_publish();
                Ok(Some(b))
            })();

            match res {
                Ok(Some(b)) => Some(Ok(b)),
                Ok(None) => None,
                Err(err) => {
                    if let Some(plan) = tail {
                        self.rollback_checkpoint_tail(plan.prefill_sms, plan.mode);
                    }
                    Some(Err(err))
                }
            }
        }

        pub(in crate::gpu_engine) fn poll_dual_stream_bg_prefill_cuda(
            &mut self, force_wait: bool, pending: Option<&PendingBgPrefill>,
        ) -> Result<Option<usize>> {
            let ready = {
                let Some(rt) = self.dual_stream_green_ctx.as_ref() else {
                    return Ok(None);
                };
                let Some(flight) = rt.in_flight.as_ref() else {
                    return Ok(None);
                };
                let status = if force_wait {
                    rt.prefill_done_event.synchronize().map(|()| true)
                } else {
                    rt.prefill_done_event.is_ready()
                };
                match status {
                    Ok(ready) => ready,
                    Err(err) => {
                        if flight.checkpoint_owner.is_some() {
                            self.rollback_checkpoint_tail(flight.target_prefill_sms, flight.mode);
                        }
                        return Err(err.into());
                    }
                }
            };
            if !ready {
                return Ok(None);
            }

            let in_flight = self
                .dual_stream_green_ctx
                .as_mut()
                .and_then(|rt| rt.in_flight.take())
                .ok_or_else(|| anyhow!("dual-stream in_flight disappeared"))?;
            qwen4_kernels::global_kernel_coverage().set_dual_stream_active(false);

            let primary_stream = self.backend.primary_raw_stream();
            if let Some(rt) = self.dual_stream_green_ctx.as_ref() {
                unsafe {
                    rt.prefill_done_event.wait_on_raw_stream(primary_stream)?;
                }
            }
            if let Some(ref cublas) = self.cublas {
                let _ = cublas.set_stream(primary_stream);
            }
            let mut cur = self.bg_prefill.take().ok_or_else(|| anyhow!("background prefill cursor missing"))?;
            let checkpoint_job = if let Some(ref owner) = in_flight.checkpoint_owner {
                let job = super::checkpoint_tail_owner(
                    pending, owner, (cur.slot, cur.start, cur.prompt_len, cur.checkpoint_split),
                    in_flight.chunk_start, in_flight.chunk_end,
                )?;
                cur.checkpoint_split = None;
                job
            } else {
                None
            };
            if in_flight.need_dflash2 {
                self.dflash2_ingest_forward(
                    in_flight.chunk_start,
                    in_flight.chunk_tokens,
                    cur.prompt_len,
                )?;
            }
            if let Some(job) = checkpoint_job {
                anyhow::ensure!(self.backend.raw_stream() == primary_stream, "wrong checkpoint stream");
                let sp = session_prefix_for(&job.input, &job.ext).filter(|sp| sp.save)
                    .ok_or_else(|| anyhow!("lost background session checkpoint policy"))?;
                if !job.is_cancelled() {
                    self.with_prefill_stop(&job.stop_flag, |engine| {
                        engine.save_bg_session_checkpoint(&job.input, &sp, in_flight.chunk_end, cur.next_rope_pos);
                    });
                }
            }

            let elapsed_ms = in_flight.started_at.elapsed().as_secs_f32() * 1000.0;
            cur.t_prefill_us = cur.t_prefill_us.saturating_add((elapsed_ms * 1000.0) as u64);
            cur.start = in_flight.chunk_end;
            self.cur_pos = in_flight.chunk_end as i32;
            self.next_rope_pos = cur.next_rope_pos;
            self.bg_prefill = Some(cur);
            self.live_shm_state.prefill_step_ms = elapsed_ms;
            if elapsed_ms > 0.05 {
                self.live_shm_state.prefill_tok_per_s =
                    (in_flight.chunk_tokens as f32) / (elapsed_ms / 1000.0);
            }
            self.sync_live_shm_l2_and_publish();
            Ok(Some(in_flight.chunk_end))
        }

        pub(in crate::gpu_engine) fn decode_concurrent_step_on_green_ctx(
            &mut self,
            pool: &mut ConcurrentGpuPool,
            rows: &[DecodeRow<'_>],
            samplers: &mut [Option<TokenSampler>],
            slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
        ) -> Result<Vec<i32>> {
            let mut rt = self
                .dual_stream_green_ctx
                .take()
                .ok_or_else(|| anyhow!("dual_stream_green_ctx not initialized"))?;
            let (mode, target_prefill_sms) = rt
                .in_flight
                .as_ref()
                .map_or((super::DualStreamSmMode::LightMixed, 0), |f| {
                    (f.mode, f.target_prefill_sms)
                });
            let decode_stream = rt.pair_for_target(target_prefill_sms, mode).decode_stream_raw();
            let cap = self.hardware_profile.max_persisting_l2_bytes;
            let (base, bytes) = if self.hardware_profile.sm_count >= qwen4_core::RTX5090_SM_COUNT
                && !self.hardware_profile.unified_memory
            {
                let state = &*pool;
                let live_slots = |bank| rows.iter().map(|r| r.slot).filter(move |&slot| state.slot_ssm_bank(slot) == bank);
                let primary = super::mixed_slot_window(live_slots(0), CONCURRENT_SLOT_STATE_BYTES, cap);
                let alternate = super::mixed_slot_window(
                    live_slots(1), CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES, cap,
                );
                if alternate.1 > primary.1 && let Some(spec) = pool.spec.as_ref() {
                    (spec.slot_state_alt.device_ptr() + alternate.0 as u64, alternate.1)
                } else {
                    (pool.slot_state.device_ptr() + primary.0 as u64, primary.1)
                }
            } else {
                (pool.slot_state.device_ptr(), pool.slot_state.bytes().min(cap))
            };
            let cache = rt.graph_cache_mut_for_target(target_prefill_sms, mode);
            if bytes > 0 && cache.l2_window != (base, bytes) {
                match self.backend.set_raw_stream_l2_persist_only(decode_stream, base, bytes) {
                    Ok(applied) => cache.l2_window = (base, applied),
                    Err(err) => warn!(error = %err, "failed to set mixed decode L2 window"),
                }
            }
            let saved_l2_active = self.l2_persist_active;
            let saved_l2_pin = self.active_l2_pin;
            let applied = if self.hardware_profile.sm_count == 170 && !saved_l2_active {
                0
            } else {
                cache.l2_window.1
            };
            if let Some(in_flight) = &mut rt.in_flight {
                in_flight.decode_l2_bytes = applied;
            }
            self.l2_persist_active = applied > 0;
            self.active_l2_pin = if applied > 0 {
                super::DynamicL2PinPlan::PinSsm { bytes: applied }
            } else {
                super::DynamicL2PinPlan::Unpin
            };

            std::mem::swap(&mut self.scratch, &mut rt.decode_scratch);
            std::mem::swap(&mut self.cublas, &mut rt.decode_cublas);
            if let (Some(lt), Some(alt_ws)) = (
                self.cublaslt_nvfp4.as_mut(),
                rt.decode_cublaslt_workspace.as_mut(),
            ) {
                std::mem::swap(&mut lt.workspace, alt_ws);
            }
            std::mem::swap(
                &mut self.expert_major_scratch,
                &mut rt.decode_expert_major_scratch,
            );
            std::mem::swap(&mut self.ctrl_mapped, &mut rt.decode_ctrl_mapped);
            std::mem::swap(&mut self.ctrl_packer, &mut rt.decode_ctrl_packer);
            std::mem::swap(&mut self.ctrl_ring_slot, &mut rt.decode_ctrl_ring_slot);
            std::mem::swap(
                &mut self.host_engram_fp8_pinned,
                &mut rt.decode_engram_fp8_pinned,
            );
            {
                let gcache = rt.graph_cache_mut_for_target(target_prefill_sms, mode);
                std::mem::swap(&mut pool.decode_graphs, &mut gcache.decode_graphs);
                std::mem::swap(&mut pool.decode_graph_lru, &mut gcache.decode_graph_lru);
                std::mem::swap(&mut pool.graph_failures, &mut gcache.graph_failures);
                std::mem::swap(&mut pool.warmed_buckets, &mut gcache.warmed_buckets);
            }

            let res = (|| {
                let _stream_guard =
                    StreamOverrideGuard::new(Arc::clone(&self.backend), decode_stream);
                if let Some(ref cublas) = self.cublas {
                    cublas.set_stream(decode_stream)?;
                }
                self.decode_concurrent_step(pool, rows, samplers, slot_grammars, true)
            })();

            self.l2_persist_active = saved_l2_active;
            self.active_l2_pin = saved_l2_pin;
            {
                let gcache = rt.graph_cache_mut_for_target(target_prefill_sms, mode);
                std::mem::swap(&mut pool.decode_graphs, &mut gcache.decode_graphs);
                std::mem::swap(&mut pool.decode_graph_lru, &mut gcache.decode_graph_lru);
                std::mem::swap(&mut pool.graph_failures, &mut gcache.graph_failures);
                std::mem::swap(&mut pool.warmed_buckets, &mut gcache.warmed_buckets);
            }
            std::mem::swap(&mut self.scratch, &mut rt.decode_scratch);
            std::mem::swap(&mut self.cublas, &mut rt.decode_cublas);
            if let (Some(lt), Some(alt_ws)) = (
                self.cublaslt_nvfp4.as_mut(),
                rt.decode_cublaslt_workspace.as_mut(),
            ) {
                std::mem::swap(&mut lt.workspace, alt_ws);
            }
            std::mem::swap(
                &mut self.expert_major_scratch,
                &mut rt.decode_expert_major_scratch,
            );
            std::mem::swap(&mut self.ctrl_mapped, &mut rt.decode_ctrl_mapped);
            std::mem::swap(&mut self.ctrl_packer, &mut rt.decode_ctrl_packer);
            std::mem::swap(&mut self.ctrl_ring_slot, &mut rt.decode_ctrl_ring_slot);
            std::mem::swap(
                &mut self.host_engram_fp8_pinned,
                &mut rt.decode_engram_fp8_pinned,
            );
            self.dual_stream_green_ctx = Some(rt);
            res
        }

        pub(in crate::gpu_engine) fn apply_boot_l2_pin(&mut self) {
            let pin_bytes = match self.l2_arena_layout.mode {
                L2ArenaPackMode::Unpinned => 0,
                L2ArenaPackMode::SharedExpertOnly => self.l2_arena_layout.payload_bytes,
                _ if self.l2_arena_layout.payload_bytes > 0 => {
                    self.l2_arena_layout.total_pinned_bytes
                }
                _ => self.ssm_bank_bytes * 2,
            };
            let plan = super::plan_single_stream_l2_pin_for_batch(
                &self.hardware_profile,
                1,
                pin_bytes,
            );
            if let super::DynamicL2PinPlan::PinSsm { bytes } = plan {
                let win = L2PersistenceWindow::for_profile(
                    &self.hardware_profile,
                    self.ssm_pool_dual.device_ptr(),
                    bytes,
                    1.0,
                );
                match self.backend.set_stream_l2_window(win) {
                    Ok(applied) => {
                        self.ssm_l2_pinned_at_boot = applied.num_bytes > 0;
                        self.l2_persist_active = applied.num_bytes > 0;
                        self.active_l2_pin = super::DynamicL2PinPlan::PinSsm {
                            bytes: applied.num_bytes,
                        };
                        self.boot_stats.pin_ssm_l2_mb = applied.num_bytes as f64 / (1024.0 * 1024.0);
                        self.ecu_telemetry.set_l2_persist_active(self.l2_persist_active);
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to pin SSM pool in L2 persisting window");
                        self.boot_stats.l2_pin_error = Some(err.to_string());
                    }
                }
            }
        }

        pub(in crate::gpu_engine) fn update_concurrent_l2_pin(
            &mut self,
            pool: &ConcurrentGpuPool,
            active_slots: usize,
            shared_prefix: Option<(u32, usize)>,
        ) {
            let page_stride =
                qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS * qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
            let (win_base, shared_plane_bytes) = pool.kv_layers.first().map_or((0, 0), |l| {
                let (first_page, page_count) = shared_prefix.unwrap_or((0, 0));
                let off = (first_page as usize).saturating_mul(page_stride).min(l.k_pages.bytes());
                let max_rem = l.k_pages.bytes().saturating_sub(off);
                let prefix_bytes = page_count.saturating_mul(page_stride).min(max_rem);
                (l.k_pages.device_ptr() + off as u64, prefix_bytes)
            });
            let shared_prefix_pages = shared_prefix.map_or(0, |(_, n)| n);
            let desired = match self.l2_arena_layout.mode {
                L2ArenaPackMode::Unpinned => super::DynamicL2PinPlan::Unpin,
                L2ArenaPackMode::SharedExpertOnly => {
                    if self.l2_arena_layout.payload_bytes > 0 {
                        super::DynamicL2PinPlan::PinSsm {
                            bytes: self.l2_arena_layout.payload_bytes,
                        }
                    } else {
                        super::DynamicL2PinPlan::Unpin
                    }
                }
                _ if shared_prefix_pages > 0 && shared_plane_bytes > 0 => {
                    super::plan_concurrent_l2_pin_for_arena(
                        &self.hardware_profile,
                        active_slots,
                        self.ssm_pool_dual.bytes(),
                        shared_prefix_pages,
                        shared_plane_bytes,
                        pool.kv_arena_contiguous,
                        pool.kv_arena_plane_stride_bytes,
                    )
                }
                _ => super::plan_concurrent_l2_pin_safe(
                    &self.hardware_profile,
                    active_slots,
                    self.ssm_pool_dual.bytes(),
                    false,
                    0,
                ),
            };
            if desired == self.active_l2_pin {
                return;
            }
            match desired {
                super::DynamicL2PinPlan::PinSharedPrefixKv { bytes } => {
                    if win_base != 0 {
                        let win = L2PersistenceWindow::for_profile(
                            &self.hardware_profile,
                            win_base,
                            bytes,
                            1.0,
                        );
                        match self.backend.set_stream_l2_window(win) {
                            Ok(applied) => {
                                let was_active = self.l2_persist_active;
                                self.l2_persist_active = applied.num_bytes > 0;
                                self.active_l2_pin = desired;
                                self.ecu_telemetry.set_l2_persist_active(self.l2_persist_active);
                                if self.l2_persist_active && !was_active {
                                    qwen4_kernels::global_kernel_coverage()
                                        .record_l2_persist_restore();
                                }
                            }
                            Err(err) => {
                                warn!(error = %err, "failed to pin shared prefix KV in L2");
                            }
                        }
                    }
                }
                super::DynamicL2PinPlan::Unpin => {
                    self.release_single_stream_l2_persist();
                }
                super::DynamicL2PinPlan::PinSsm { .. } => {
                    self.restore_single_stream_l2_persist();
                }
            }
        }

        pub(in crate::gpu_engine) fn release_single_stream_l2_persist(&mut self) {
            let any_pinned = self.ssm_l2_pinned_at_boot || self.l2_persist_active;
            if l2_persist_transition(self.l2_persist_active, any_pinned, true) == Some(false) {
                match self.backend.reset_stream_l2_persist_window() {
                    Ok(()) => {
                        self.l2_persist_active = false;
                        self.active_l2_pin = super::DynamicL2PinPlan::Unpin;
                        self.ecu_telemetry.record_l2_release();
                        qwen4_kernels::global_kernel_coverage().record_l2_persist_release();
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to release the single-stream L2 persisting window");
                    }
                }
            }
        }

        pub(in crate::gpu_engine) fn restore_single_stream_l2_persist(&mut self) {
            let pin_bytes = match self.l2_arena_layout.mode {
                L2ArenaPackMode::Unpinned => 0,
                L2ArenaPackMode::SharedExpertOnly => self.l2_arena_layout.payload_bytes,
                _ if self.l2_arena_layout.payload_bytes > 0 => {
                    self.l2_arena_layout.total_pinned_bytes
                }
                _ => self.ssm_bank_bytes * 2,
            };
            let desired = super::plan_single_stream_l2_pin_for_batch(
                &self.hardware_profile,
                1,
                pin_bytes,
            );
            if desired == super::DynamicL2PinPlan::Unpin {
                if self.l2_persist_active || self.active_l2_pin != super::DynamicL2PinPlan::Unpin {
                    self.release_single_stream_l2_persist();
                }
                return;
            }
            if self.hardware_profile.unified_memory
                && self.sched_mode == crate::adaptive_ecu::SchedMode::EcuAdaptive
                && !self.ecu_timers.should_repin_single_stream_l2(1)
            {
                return;
            }
            if desired == self.active_l2_pin && self.l2_persist_active {
                return;
            }
            if let super::DynamicL2PinPlan::PinSsm { bytes } = desired {
                let win = L2PersistenceWindow::for_profile(
                    &self.hardware_profile,
                    self.ssm_pool_dual.device_ptr(),
                    bytes,
                    1.0,
                );
                match self.backend.set_stream_l2_window(win) {
                    Ok(applied) => {
                        self.l2_persist_active = applied.num_bytes > 0;
                        self.active_l2_pin = super::DynamicL2PinPlan::PinSsm {
                            bytes: applied.num_bytes,
                        };
                        self.ecu_telemetry.record_l2_restore();
                        qwen4_kernels::global_kernel_coverage().record_l2_persist_restore();
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to re-pin the single-stream L2 persisting window");
                    }
                }
            }
        }
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {
    pub(in crate::gpu_engine) use super::cuda_part::*;
}
