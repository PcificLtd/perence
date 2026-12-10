
use qwen4_core::HardwareProfile;

use super::config_and_types::*;
#[cfg(feature = "cuda")]
use super::scheduler::*;
#[cfg(feature = "cuda")]
use super::prefix_and_caches::*;
#[cfg(feature = "cuda")]
use super::spec_and_grammar::*;


/// L2 persisting-window size actually pinned: the requested size on success, `0.0` on failure
/// (so `/debug/profile` never claims a pin the driver refused).
pub fn l2_pin_mb_after_attempt<E>(attempt: &Result<(), E>, bytes: usize) -> f64 {
    if attempt.is_ok() {
        bytes as f64 / (1024.0 * 1024.0)
    } else {
        0.0
    }
}

/// Dynamic L2 persisting window selection (Item B):
/// - `C <= 1` (single-stream): on discrete Blackwell GPUs (`pin_ssm_in_l2 == true`, 96-128 MiB L2),
///   pin `ssm_pool_dual` with `miss_prop = Normal`. On GB10 (24 MiB total L2, `pin_ssm_in_l2 == false`),
///   stay `Unpin` so all 24 MiB serve prefill GEMMs and decode weights (never unused `hc_streams`,
///   never `EvictFirst`).
/// - `C >= 4` with active shared prefix KV pages: pin up to 16 MiB of shared prefix KV with
///   `miss_prop = Normal`.
/// - `2 <= C < 4` (or no shared prefix KV): `Unpin`.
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
            // Discrete Blackwell (RTX 5090 96 MiB L2 / 60 MiB persisting, RTX PRO 6000 128 MiB L2):
            // full 30-60 MiB SSM fits with >= 36 MiB L2 remaining for GEMMs/weights.
            let bytes = ssm_pool_bytes.min(profile.max_persisting_l2_bytes);
            if bytes > 0 {
                DynamicL2PinPlan::PinSsm { bytes }
            } else {
                DynamicL2PinPlan::Unpin
            }
        } else {
            // GB10 (24 MiB total L2): locking 18 MiB (75% of L2) to a 30 MiB SSM pool starves
            // prefill GEMMs and C=1 decode. Keep full 24 MiB L2 unpinned at C<=1 (never pin
            // unused hc_streams, never use EvictFirst).
            DynamicL2PinPlan::Unpin
        }
    } else if active_slots >= 4 && has_shared_prefix_kv && shared_prefix_kv_bytes > 0 {
        // GB10 C>=4: cap at 16 MiB. Discrete wide-L2 Blackwell (>= 64 MiB L2): pin contiguous
        // shared prefix KV up to the hardware persisting ceiling (e.g., 48-60 MiB on RTX 5090).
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

/// Concurrent L2 persistence planner that guards against Layer-0-only `PinSharedPrefixKv`
/// starvation: `kv_layers[0..10]` are 20 separate allocations, so pinning 16-60 MiB at
/// `kv_layers[0].k_pages` locks L2 to Layer 0 K alone and starves Layers 1..39. Disable
/// `PinSharedPrefixKv` until all 10 full-attention layers share one contiguous KV arena.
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

/// Single-stream L2 persistence planner conditioned on forward batch size `batch_b`:
/// - Prefill (`batch_b >= 64`): unpins SSM (`0 MiB`) so 40K prefill gets the FULL `96 MiB` L2
///   (fitting the `40.5 MiB` GDN workspace + `32 MiB` MoE `block_out` inside L2).
/// - Decode / verify (`batch_b < 64`): pins ONLY Bank 0 (`bank0_ssm_bytes`, `30 MiB` on RTX 5090)
///   when `profile.pin_ssm_in_l2` is enabled, freeing `66 MiB` of L2 for the `36 MiB` shortlist
///   weights, `10 MiB` DFlash2 ring KV, and active KV tail.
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

/// Dynamic Green Context SM partition mode for simultaneous dual-stream prefill + decode
/// on discrete wide-SM Blackwell GPUs (RTX 5090 `170` SMs & RTX PRO 6000 `188` SMs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualStreamSmMode {
    /// Solo workload (`170/0` or `188/0` SMs): full GPU assigned to whichever lane is active.
    FullGpu,
    /// Light mixed (`1..=4` active decode slots): `40/130` (5090) or `56/132` (188-SM PRO 6000).
    LightMixed,
    /// Heavy mixed (`>= 5` active decode slots or `>= 4K` prefill on PRO 6000): `72/98` (5090) or `80/108` (PRO 6000).
    HeavyMixed,
    /// Mega prefill mixed (`>= 32K` long-context prefill on 188-SM PRO 6000): `96/92` SMs with `4096` chunk.
    MegaPrefillMixed,
}

/// Pure dispatch decision returned by [`plan_dual_stream_green_ctx_dispatch`].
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

/// Minimum prefill chunk size required to stay in the Tensor Core Compute+BW regime on RTX 5090.
pub const DUAL_STREAM_COMPUTE_BW_MIN_TOKENS: usize = 512;

/// Minimum remaining prefill tokens required to engage simultaneous Dual-Stream Green Context SM
/// partitioning (`40/130` or `72/98` SMs) on RTX 5090. On 188-SM RTX PRO 6000, this lowers to
/// `1024` tokens so `< 3K` tail chunks stay asynchronous instead of causing `70-86 ms` stalls.
pub const DUAL_STREAM_ACTIVATION_MIN_REMAINING: usize = 3072;

/// Minimum remaining prefill tokens to engage Dual-Stream Green Context on 188-SM RTX PRO 6000.
pub const PRO6000_DUAL_STREAM_ACTIVATION_MIN_REMAINING: usize = 1024;

/// Decides whether to run simultaneous dual-stream Green Context overlap with L2 cache isolation
/// (`persisting L2` on decode vs `CU_ACCESS_PROPERTY_STREAMING` evict-first on prefill) and
/// Compute+BW chunk sizing. On 48-SM GB10 UMA it returns `32/16` for short prompts and `40/8`
/// for long prompts; decode is bandwidth-bound and 8 SMs already saturate LPDDR5X.
pub fn plan_dual_stream_green_ctx_dispatch(
    sm_count: usize,
    unified_memory: bool,
    active_decode: usize,
    prefill_remaining: usize,
    max_chunk: usize,
) -> DualStreamDispatchPlan {
    let total_sms = sm_count as u32;
    let is_pro6000 = !unified_memory && sm_count >= 180;
    let is_gb10 = unified_memory && sm_count == 48;
    let activation_min = if is_pro6000 {
        PRO6000_DUAL_STREAM_ACTIVATION_MIN_REMAINING
    } else if is_gb10 {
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
        // 48-SM GB10: 32/16 for one to four short streams and 4-8K prompts, 40/8 for long
        // prompts where decode bandwidth is already saturated by 8 SMs.
        if prefill_remaining >= 8192 {
            (DualStreamSmMode::HeavyMixed, 40, 1024, 2048)
        } else {
            // Decode runs on its own 16-SM partition, so a 2,048-token prefill chunk no longer
            // stalls it. Halving the number of chunks cuts a 4K prompt to two dispatches.
            (DualStreamSmMode::LightMixed, 32, 512, 2048)
        }
    } else if is_pro6000 {
        // Full 8-SM Green Context ladder (`16/172` .. `128/60`) on 188-SM RTX PRO 6000:
        // live 4-point silicon sweep proved 60..64 decode SMs already saturate the measured
        // 1,459 GB/s ECC GDDR7 bus, freeing up to 128 SMs for compute-bound prefill!
        let rung_prefill: (DualStreamSmMode, u32, usize, usize) = match active_decode {
            1..=4 => {
                if prefill_remaining >= 32_768 {
                    (DualStreamSmMode::MegaPrefillMixed, 168, 1024, 4096)
                } else if prefill_remaining >= 4096 {
                    (DualStreamSmMode::HeavyMixed, 168, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 4096)
                } else if prefill_remaining >= 2048 {
                    (DualStreamSmMode::LightMixed, 152, DUAL_STREAM_COMPUTE_BW_MIN_TOKENS, 2800)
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
            rung_prefill.1.min(total_sms.saturating_sub(20)),
            rung_prefill.2,
            rung_prefill.3,
        )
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
    let chunk = prefill_remaining.min(max_chunk).min(max_dual);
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

/// Estimates the VRAM footprint of the dedicated second decode activation scratch lane
/// (`ScratchGpu(max_b)` + 32 MiB cuBLASLt workspace + ~16 MiB MoE expert-major scratch) so it is
/// verified to fit comfortably inside the ~1.69 GiB freed by `ElasticVmmKvPool` on RTX 5090.
pub fn dual_stream_decode_scratch_budget_bytes(max_b: usize) -> usize {
    let b = max_b.max(32);
    // Core activation + HC + QKV + MoE buffers per row (~185 KiB/row) + fixed 32 MiB cuBLASLt
    // workspace + 16 MiB expert-major scratch + 18 MiB logits/GDN workspaces.
    let per_row_bytes = (3 * 8192 + 8192 + 4 * 4096 + 4096 + 8 * 512 + 8 * 1024) * 4;
    b.saturating_mul(per_row_bytes)
        .saturating_add(32 * 1024 * 1024)
        .saturating_add(16 * 1024 * 1024)
        .saturating_add(18 * 1024 * 1024)
}

/// Ground-truth live engine telemetry published by the GPU worker thread into lock-free atomics
/// for zero-contention 5 Hz SHM streaming to `perence-probe` and PerenceUI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveEngineShmSnapshot {
    pub decode_sms: u32,
    pub prefill_sms: u32,
    pub l2_pinned_bytes: u64,
    /// `0` = Unpinned, `1` = SSM State Persisting, `2` = Shared Prefix KV Persisting.
    pub l2_owner_code: u32,
    pub active_batch: u32,
    pub prefill_tokens_in_flight: u32,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub decode_step_ms: f32,
    pub prefill_step_ms: f32,
    pub decode_tok_per_s: f32,
    pub prefill_tok_per_s: f32,
    /// `0` = idle, `1` = solo decode, `2` = concurrent decode, `3` = dual-stream green ctx split,
    /// `4` = solo prefill wide-L2.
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

/// Publishes a live engine telemetry snapshot using relaxed/release atomics (zero locks, zero allocs).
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

/// Reads the latest ground-truth live engine telemetry snapshot if the engine has published one.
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

/// Minimum discrete VRAM (`80 GiB`) to auto-enable GPU-VRAM-resident PLE / Engram n-gram tables.
pub const PLE_VRAM_MIN_TOTAL_VRAM_BYTES: usize = 80 * 1024 * 1024 * 1024;
/// Minimum free VRAM headroom (`16 GiB`) kept beyond the ~20.5 GiB PLE table in `Auto` mode.
pub const PLE_VRAM_MIN_FREE_HEADROOM_BYTES: usize = 16 * 1024 * 1024 * 1024;
/// Minimum free VRAM headroom (`4 GiB`) required even under `QWEN4_PLE_VRAM=1` (`ForceOn`).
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

/// Returns `true` when the ~20.5 GiB FP8 PLE/Engram n-gram table should reside directly in GPU
/// VRAM (eliminating CPU gather + PCIe copies and dropping host RAM from ~21 GiB to ~1-2 GiB).
/// Never duplicates the table on unified-memory SoCs (GB10 already reads host page tables via ATS).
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

/// Physical contiguous 128 MiB L2 residency arena packing mode (`QWEN4_L2_ARENA_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2ArenaPackMode {
    SsmOnly,
    SsmPlusSharedExpert,
    SsmPlusHotRouted,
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
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("QWEN4_L2_ARENA_MODE")
            .ok()
            .and_then(|s| Self::parse_str(&s))
            .unwrap_or(Self::SsmOnly)
    }
}

/// Byte layout of the single contiguous VRAM allocation backing `[Bank 0 SSM | L2 Payload | Bank 1 SSM]`.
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

/// Plans the physical contiguous VRAM allocation for the persisting L2 residency arena, always
/// enforcing `>= 32 MiB` unpinned L2 GEMM headroom on wide-L2 GPUs and clamping to live
/// `max_persisting_l2_bytes`.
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
            // Keep BOTH ping-pong SSM banks (`60 MiB`) permanently inside the persisting L2 window
            // (`[Bank 0 SSM | Bank 1 SSM | Hot Payload]`) whenever `effective_cap >= 2 * bank0`,
            // packing the remaining persisting budget (e.g., `20 MiB` on 80 MiB PRO 6000) with hot
            // router / shared-gate / shared-expert weights.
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

/// Greedily packs 256-byte-aligned `(src_ptr, bytes)` slices into `[arena_base + payload_offset, +payload_bytes)`.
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

/// One device-to-device copy op emitted by [`HotRoutedArenaManager`] on a sustained hot-set shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotRoutedCopyOp {
    pub layer_idx: usize,
    pub slot_idx: usize,
    pub expert_id: u16,
    pub dst_ptr: u64,
    pub bytes: usize,
}

/// Rolling router-hit tracker with hysteresis managing the contiguous Hot Routed Expert L2 staging
/// arena and per-layer `[256]` expert pointer redirection tables.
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

/// Configuration for [`HotRoutedArenaManager`].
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

/// Persisting L2 window change when a step starts: `Some(false)` resets the SSM window
/// (a concurrent step while it is set: `ssm_pool_dual` is 60 MiB of the RTX 5090's 96 MiB L2
/// that the concurrent path never reads, leaving it 36 MiB), `Some(true)` re-pins it (a
/// single-stream step after a release, when boot pinned it), `None` leaves it as is.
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
    
    
    
    
    


    /// Runtime state for `L2ArenaPackMode::SsmPlusHotRouted` (per-layer `[256]` device pointer
    /// tables + rolling hit tracker for hysteresis-gated `cuMemcpyDtoDAsync` arena repacks).
    pub(in crate::gpu_engine) struct HotRoutedArenaRuntime {
        pub(in crate::gpu_engine) manager: HotRoutedArenaManager,
        pub(in crate::gpu_engine) layer_ptr_tables: Vec<DeviceBuffer>,
        pub(in crate::gpu_engine) expert_stride_bytes: usize,
    }

    pub(in crate::gpu_engine) struct InFlightDualPrefill {
        pub(in crate::gpu_engine) mode: super::DualStreamSmMode,
        pub(in crate::gpu_engine) target_prefill_sms: u32,
        pub(in crate::gpu_engine) prefill_sms: u32,
        pub(in crate::gpu_engine) decode_sms: u32,
        pub(in crate::gpu_engine) chunk_start: usize,
        pub(in crate::gpu_engine) chunk_end: usize,
        pub(in crate::gpu_engine) chunk_tokens: usize,
        pub(in crate::gpu_engine) started_at: Instant,
        pub(in crate::gpu_engine) need_dflash2: bool,
    }

    pub(in crate::gpu_engine) struct GreenCtxDecodeGraphCache {
        pub(in crate::gpu_engine) decode_graphs: HashMap<(usize, usize), ConcurrentDecodeGraph>,
        pub(in crate::gpu_engine) decode_graph_lru: std::collections::VecDeque<(usize, usize)>,
        pub(in crate::gpu_engine) graph_failures: GraphCaptureFailureTracker<(usize, usize)>,
        pub(in crate::gpu_engine) warmed_buckets: HashSet<(usize, usize)>,
    }

    impl GreenCtxDecodeGraphCache {
        pub(in crate::gpu_engine) fn new() -> Self {
            Self {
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
        /// Full 8-SM ladder (`16/172` .. `128/60`) pre-allocated once at boot on 188-SM PRO 6000.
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
        pub(in crate::gpu_engine) decode_l2_pinned_ptr: u64,
        pub(in crate::gpu_engine) decode_l2_pinned_bytes: usize,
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

        /// Recent turn summaries, oldest first, for `GET /debug/traces/recent` (ZDR turns are
        /// never recorded).
        pub fn recent_traces_json(&self) -> serde_json::Value {
            self.trace_ring.recent_json()
        }

        /// Lock-free ECU telemetry reader for `AppState` so `GET /debug/ecu` never touches `job_tx`.
        pub fn ecu_telemetry_reader(&self) -> crate::adaptive_ecu::EcuTelemetryReader {
            self.ecu_supervisor
                .telemetry_reader(std::sync::Arc::clone(&self.ecu_telemetry))
        }

        /// Publishes the active workload regime to the slow ECU power/clock supervisor (~2 ns).
        pub fn set_workload_regime(&self, regime: crate::adaptive_ecu::WorkloadRegime) {
            self.ecu_supervisor.set_workload_regime(regime);
        }

        /// Active hardware-parametric power policy (`Full`, `Auto`, or `Eco`).
        pub fn power_policy(&self) -> crate::adaptive_ecu::PowerPolicy {
            self.ecu_supervisor.power_policy()
        }

        /// Lock-free ECU scheduler transition, L2 window, V25 split, and pressure telemetry for
        /// `GET /debug/ecu` (zero GPU sync).
        pub fn ecu_telemetry_json(&self) -> serde_json::Value {
            serde_json::to_value(self.ecu_telemetry.snapshot(&self.ecu_supervisor))
                .unwrap_or_else(|_| serde_json::json!({}))
        }

        /// Latest NVML hardware sample (`None` without `libnvidia-ml.so.1`).
        pub fn latest_hw_sample(&self) -> Option<crate::telemetry::HwSample> {
            self.nvml.latest()
        }

        /// Returns `true` when an async Compute+BW prefill chunk is actively executing on a
        /// Prefill Green Context stream (`40` or `72` SMs on RTX 5090).
        pub(in crate::gpu_engine) fn dual_stream_prefill_in_flight(&self) -> bool {
            self.dual_stream_green_ctx
                .as_ref()
                .is_some_and(|rt| rt.in_flight.is_some())
        }

        pub(in crate::gpu_engine) fn current_l2_pin_shm(&self) -> (u64, u32) {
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

        /// Enqueues a non-blocking Compute+BW prefill chunk onto the Prefill Green Context stream
        /// (`40` SMs for `LightMixed` `C<=4` or `72` SMs for `HeavyMixed` `C>=5`) so active decode
        /// slots can execute simultaneously on the Decode Green Context stream (`130` or `98` SMs).
        pub(in crate::gpu_engine) fn try_launch_dual_stream_bg_prefill_cuda(
            &mut self,
            slot: usize,
            input: &GenerateInput,
            ext: &GenerateRequestExt,
            expected_cursor: usize,
            active_decode: usize,
            force_dflash2_prefill: bool,
        ) -> Option<Result<usize>> {
            if self.dual_stream_green_ctx.is_none() || self.dual_stream_prefill_in_flight() {
                return None;
            }
            let prompt_len = input.prompt_tokens.len();
            let remaining_est = prompt_len.saturating_sub(expected_cursor);
            let plan = super::plan_dual_stream_green_ctx_dispatch(
                self.hardware_profile.sm_count,
                self.hardware_profile.unified_memory,
                active_decode,
                remaining_est,
                self.max_prefill_chunk,
            );
            let is_pro6000 =
                !self.hardware_profile.unified_memory && self.hardware_profile.sm_count >= 180;
            if !plan.use_dual_stream
                || (!is_pro6000 && remaining_est <= plan.prefill_chunk_tokens)
                || (is_pro6000
                    && remaining_est < super::PRO6000_DUAL_STREAM_ACTIVATION_MIN_REMAINING)
            {
                // Keep tiny final tail / `< 512` BW-bound prompts on single-stream for zero-copy handoff.
                return None;
            }

            let res: Result<Option<usize>> = (|| {
                self.backend.make_current()?;
                // Initialize cursor on chunk 0 using existing `chunk_limit == 0` path on primary stream.
                if expected_cursor == 0 || self.bg_prefill.as_ref().is_none_or(|c| c.slot != slot) {
                    let _ = self.step_bg_prefill_chunk(
                        slot,
                        input,
                        ext,
                        0,
                        0,
                        force_dflash2_prefill,
                    )?;
                }
                let cur_ref = self
                    .bg_prefill
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing background prefill cursor after init"))?;
                let remaining = cur_ref.prompt_len.saturating_sub(cur_ref.start);
                let plan = super::plan_dual_stream_green_ctx_dispatch(
                    self.hardware_profile.sm_count,
                    self.hardware_profile.unified_memory,
                    active_decode,
                    remaining,
                    self.max_prefill_chunk,
                );
                if !plan.use_dual_stream {
                    return Ok(None);
                }
                // On 188-SM PRO 6000, cap non-final chunk so `< 3K` tails split off all but a
                // tiny ~256-token final tail onto the Green Context compute stream instead of
                // serializing into 70-86 ms primary-stream stalls!
                let non_final_cap = if is_pro6000 && remaining > super::DUAL_STREAM_COMPUTE_BW_MIN_TOKENS + 256 {
                    cur_ref.prompt_len.saturating_sub(256)
                } else {
                    cur_ref.prompt_len
                };
                let end = (cur_ref.start + plan.prefill_chunk_tokens)
                    .min(non_final_cap)
                    .min(cur_ref.checkpoint_split.unwrap_or(usize::MAX))
                    .min(cur_ref.static_prefix_split.unwrap_or(usize::MAX));
                let b = end.saturating_sub(cur_ref.start);
                // Only run async when strictly non-final, >= 512 Compute+BW tokens, and not hitting
                // a checkpoint/prefix save boundary.
                if end >= cur_ref.prompt_len
                    || b < super::DUAL_STREAM_COMPUTE_BW_MIN_TOKENS
                    || cur_ref.checkpoint_split == Some(end)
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

                let (compute_stream, prefill_sms, decode_sms) = {
                    let rt = self
                        .dual_stream_green_ctx
                        .as_ref()
                        .ok_or_else(|| anyhow!("dual_stream_green_ctx missing"))?;
                    let pair = rt.pair_for_target(plan.prefill_sms, plan.mode);
                    // GPU-side dependency: ensure any prior primary-stream init (reset/restore)
                    // finishes before `compute_stream` starts, with ZERO host CPU stall!
                    // SAFETY: Both streams belong to `self.backend`'s primary CUDA context.
                    unsafe {
                        rt.stream_fence_event
                            .record_on_raw(self.backend.primary_raw_stream())?;
                        rt.stream_fence_event
                            .wait_on_raw_stream(pair.compute_stream_raw())?;
                    }
                    (pair.compute_stream_raw(), pair.compute_sms(), pair.decode_sms())
                };

                let t_launch = Instant::now();
                let _stream_guard =
                    StreamOverrideGuard::new(Arc::clone(&self.backend), compute_stream);
                if let Some(ref cublas) = self.cublas {
                    cublas.set_stream(compute_stream)?;
                }
                let dispatch_res = self.dispatch_40_layers(&ForwardStep {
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
                });
                if let Err(err) = dispatch_res {
                    if let Some(ref cublas) = self.cublas {
                        let _ = cublas.set_stream(self.backend.primary_raw_stream());
                    }
                    return Err(err);
                }

                if let Some(rt) = self.dual_stream_green_ctx.as_mut() {
                    // SAFETY: `compute_stream` is a live Green Context stream owned by `rt`.
                    unsafe {
                        rt.prefill_done_event.record_on_raw(compute_stream)?;
                    }
                    rt.in_flight = Some(InFlightDualPrefill {
                        mode: plan.mode,
                        target_prefill_sms: plan.prefill_sms,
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
                drop(_stream_guard);
                self.sync_live_shm_l2_and_publish();
                Ok(Some(b))
            })();

            match res {
                Ok(Some(b)) => Some(Ok(b)),
                Ok(None) => None,
                Err(err) => Some(Err(err)),
            }
        }

        /// Polls (`cuEventQuery`) or blocks (`force_wait`) on the in-flight Prefill Green Context
        /// chunk. When complete, runs deferred `dflash2_ingest_forward`, advances `bg_prefill.start`,
        /// records ground-truth prefill throughput in live SHM, and restores primary stream state.
        pub(in crate::gpu_engine) fn poll_dual_stream_bg_prefill_cuda(&mut self, force_wait: bool) -> Result<Option<usize>> {
            let ready = {
                let Some(rt) = self.dual_stream_green_ctx.as_ref() else {
                    return Ok(None);
                };
                if rt.in_flight.is_none() {
                    return Ok(None);
                }
                if force_wait {
                    rt.prefill_done_event.synchronize()?;
                    true
                } else {
                    rt.prefill_done_event.is_ready()?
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

            // Restore cuBLAS primary stream and optionally ingest DFlash2 ring on primary stream
            // after GPU-side event dependency (`cuStreamWaitEvent`).
            let primary_stream = self.backend.primary_raw_stream();
            if let Some(rt) = self.dual_stream_green_ctx.as_ref() {
                // SAFETY: `primary_stream` is `self.backend`'s retained primary stream.
                unsafe {
                    rt.prefill_done_event.wait_on_raw_stream(primary_stream)?;
                }
            }
            if let Some(ref cublas) = self.cublas {
                let _ = cublas.set_stream(primary_stream);
            }
            let prompt_len = self
                .bg_prefill
                .as_ref()
                .map_or(in_flight.chunk_end, |c| c.prompt_len);
            if in_flight.need_dflash2 {
                self.dflash2_ingest_forward(
                    in_flight.chunk_start,
                    in_flight.chunk_tokens,
                    prompt_len,
                )?;
            }

            let elapsed_ms = in_flight.started_at.elapsed().as_secs_f32() * 1000.0;
            if let Some(cur) = self.bg_prefill.as_mut() {
                cur.t_prefill_us = cur
                    .t_prefill_us
                    .saturating_add((elapsed_ms * 1000.0) as u64);
                cur.start = in_flight.chunk_end;
                self.cur_pos = in_flight.chunk_end as i32;
                self.next_rope_pos = cur.next_rope_pos;
            }
            self.live_shm_state.prefill_step_ms = elapsed_ms;
            if elapsed_ms > 0.05 {
                self.live_shm_state.prefill_tok_per_s =
                    (in_flight.chunk_tokens as f32) / (elapsed_ms / 1000.0);
            }
            self.sync_live_shm_l2_and_publish();
            Ok(Some(in_flight.chunk_end))
        }

        /// Executes `decode_concurrent_step` on the dedicated Decode Green Context stream
        /// (`130` or `98` SMs) using the isolated second decode scratch lane (`decode_scratch`,
        /// `decode_cublas`, `decode_cublaslt_workspace`, `decode_expert_major_scratch`,
        /// `decode_ctrl_mapped`, `decode_engram_fp8_pinned`) and `60.0 MiB` persisting L2 window,
        /// running simultaneously while the Prefill Green Context executes on the other `40`/`72` SMs.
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
            let slot_state_ptr = pool.slot_state.device_ptr();
            let pin_bytes = pool
                .slot_state
                .bytes()
                .min(self.hardware_profile.max_persisting_l2_bytes);
            if pin_bytes > 0 && rt.decode_l2_pinned_ptr != slot_state_ptr {
                // Set stream-only persisting L2 window ONCE per pool address on ALL decode Green
                // Context streams (including all 8 ladder rungs) without calling `cuCtxSetLimit`.
                let applied_light = self
                    .backend
                    .set_raw_stream_l2_persist_only(
                        rt.light_mixed.decode_stream_raw(),
                        slot_state_ptr,
                        pin_bytes,
                    )
                    .unwrap_or(0);
                let _ = self.backend.set_raw_stream_l2_persist_only(
                    rt.heavy_mixed.decode_stream_raw(),
                    slot_state_ptr,
                    pin_bytes,
                );
                if let Some(ref mega) = rt.mega_prefill_mixed {
                    let _ = self.backend.set_raw_stream_l2_persist_only(
                        mega.decode_stream_raw(),
                        slot_state_ptr,
                        pin_bytes,
                    );
                }
                for (_, pair, _) in &rt.ladder {
                    let _ = self.backend.set_raw_stream_l2_persist_only(
                        pair.decode_stream_raw(),
                        slot_state_ptr,
                        pin_bytes,
                    );
                }
                rt.decode_l2_pinned_ptr = slot_state_ptr;
                rt.decode_l2_pinned_bytes = applied_light;
            }
            // Save primary-stream L2 pin tracking so Green Context decode's isolated L2 window
            // never inflates primary-stream release counts after dual-stream exits.
            let saved_l2_active = self.l2_persist_active;
            let saved_l2_pin = self.active_l2_pin;
            if rt.decode_l2_pinned_bytes > 0 {
                self.l2_persist_active = true;
                self.active_l2_pin = super::DynamicL2PinPlan::PinSsm {
                    bytes: rt.decode_l2_pinned_bytes,
                };
            }

            // Swap every mutable scratch / cuBLAS / H2D staging resource AND per-tier Green Context
            // decode CUDA Graph cache onto the isolated decode lane.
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

            // Unconditionally restore every swapped field before returning.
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

        /// Evaluates rolling router hits for `SsmPlusHotRouted` and executes `cuMemcpyDtoDAsync`
        /// into the contiguous L2 staging arena only on a sustained domain shift.
        pub fn maybe_repack_hot_routed_arena(&mut self, layer_hits: &[&[u16]]) -> Result<usize> {
            let Some(ref mut rt) = self.hot_routed_arena else {
                return Ok(0);
            };
            let Some(ops) = rt.manager.record_step(layer_hits) else {
                return Ok(0);
            };
            let stream = self.backend.raw_stream();
            for op in &ops {
                if let Some(layer) = self.layers.get(op.layer_idx) {
                    let src_ptr =
                        layer.moe.gate_u8.ptr + (op.expert_id as usize * rt.expert_stride_bytes) as u64;
                    self.mem_ops
                        .memcpy_dtod_async(op.dst_ptr, src_ptr, op.bytes, stream)?;
                    if let Some(tbl) = rt.layer_ptr_tables.get(op.layer_idx) {
                        let dst_entry = tbl.device_ptr() + (op.expert_id as usize * 8) as u64;
                        self.mem_ops
                            .memcpy_htod_async(dst_entry, &op.dst_ptr.to_le_bytes(), stream)?;
                    }
                }
            }
            Ok(ops.len())
        }

        /// Applies the post-DFlash2-graph-capture boot L2 persisting policy (`PinSsm` with
        /// `miss_prop = Normal` — 18 MiB SSM on GB10, full 60 MiB dual-bank SSM on discrete).
        pub(in crate::gpu_engine) fn apply_boot_l2_pin(&mut self) {
            let pin_bytes = if self.l2_arena_layout.payload_bytes > 0 {
                self.l2_arena_layout.total_pinned_bytes
            } else {
                self.ssm_bank_bytes * 2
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

        /// Dynamically switches the persisting L2 window during concurrent batches:
        /// - `C >= 4` with shared prefix KV pages: pins up to 16 MiB of shared prefix KV with
        ///   `miss_prop = Normal` (2.91x faster KV reads on GB10).
        /// - Otherwise: releases any single-stream L2 window so concurrent batches get the full L2.
        pub(in crate::gpu_engine) fn update_concurrent_l2_pin(
            &mut self,
            pool: &ConcurrentGpuPool,
            active_slots: usize,
            shared_first_page: Option<u32>,
        ) {
            let page_stride =
                qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS * qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
            let (win_base, remaining_kv_bytes) = pool.kv_layers.first().map_or((0, 0), |l| {
                let off = shared_first_page.map_or(0, |p| (p as usize).saturating_mul(page_stride));
                let clamped_off = off.min(l.k_pages.bytes());
                (
                    l.k_pages.device_ptr() + clamped_off as u64,
                    l.k_pages.bytes().saturating_sub(clamped_off),
                )
            });
            let desired = super::plan_concurrent_l2_pin_safe(
                &self.hardware_profile,
                active_slots,
                self.ssm_pool_dual.bytes(),
                shared_first_page.is_some(),
                remaining_kv_bytes,
            );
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

        /// Drops the persisting L2 window on a single-stream -> concurrent transition.
        /// Only clears `l2_persist_active` when `reset_stream_l2_persist_window` succeeds so a
        /// failed reset never leaves the hardware pinned while software believes it is unpinned.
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

        /// Restores the single-stream L2 policy when work returns from concurrent batching:
        /// - On GB10 (`DynamicL2PinPlan::Unpin`), immediately releases any lingering `C >= 4`
        ///   shared-prefix KV window so full 24 MiB L2 serves `C = 1` prefill and decode.
        /// - On discrete Blackwell GPUs (`PinSsm`), re-pins `ssm_pool_dual` with `miss_prop = Normal`.
        pub(in crate::gpu_engine) fn restore_single_stream_l2_persist(&mut self) {
            let pin_bytes = if self.l2_arena_layout.payload_bytes > 0 {
                self.l2_arena_layout.total_pinned_bytes
            } else {
                self.ssm_bank_bytes * 2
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
