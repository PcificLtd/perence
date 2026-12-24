
use qwen4_core::KvCacheDType;

use crate::qwen4_sampler::SamplingParams;
use super::config_and_types::*;
use super::prefix_and_caches::*;
#[cfg(any(feature = "cuda", test))]
use super::spec_and_grammar::*;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn overlap_decode_capture(
    hardware: &qwen4_core::HardwareProfile,
    rows: usize,
) -> bool {
    !hardware.unified_memory && hardware.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT && rows >= 12
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn record_decode_stage<T, G>(
    launch: impl FnOnce() -> anyhow::Result<T>,
    begin: impl FnOnce() -> anyhow::Result<()>,
    end: impl FnOnce() -> anyhow::Result<G>,
) -> anyhow::Result<(T, G)> {
    begin()?;
    let recorded = launch();
    let graph = end();
    Ok((recorded?, graph?))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn capture_decode_stage<T, G>(
    overlap: bool,
    mut launch: impl FnMut() -> anyhow::Result<T>,
    begin: impl FnOnce() -> anyhow::Result<()>,
    end: impl FnOnce() -> anyhow::Result<G>,
    replay: impl FnOnce(&G) -> anyhow::Result<()>,
) -> anyhow::Result<(T, anyhow::Result<G>)> {
    let issued = if overlap { Some(launch()?) } else { None };
    let capture = record_decode_stage(&mut launch, begin, end);
    match (issued, capture) {
        (Some(next), result) => Ok((next, result.map(|(_, graph)| graph))),
        (None, Ok((next, graph))) => {
            replay(&graph)?;
            Ok((next, Ok(graph)))
        }
        (None, Err(error)) => Ok((launch()?, Err(error))),
    }
}

#[cfg(any(feature = "cuda", test))]
#[repr(C)]
pub(in crate::gpu_engine) struct DFlash2TapGather {
    pub(in crate::gpu_engine) src: u64,
    pub(in crate::gpu_engine) dst: u64,
    pub(in crate::gpu_engine) positions: u64,
    pub(in crate::gpu_engine) slots: u64,
    pub(in crate::gpu_engine) rows: [[i32; 3]; 256],
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn gather_dflash2_tap_tiles(
    rows: &[SpecIngestRow],
    (capacity, slots): (usize, usize),
    [src, dst, positions, slot_ptr]: [u64; 4],
    mut launch: impl FnMut(&mut DFlash2TapGather, u32) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    const ROW_BYTES: usize = DFLASH2_TAP_ROW_ELEMS * 2;
    const _: () = assert!(ROW_BYTES == 20_480 && std::mem::size_of::<DFlash2TapGather>() == 3104);
    if rows.len() > capacity
        || rows.iter().any(|r| {
            r.tap_row >= capacity
                || r.tap_row > i32::MAX as usize
                || r.ring_pos < 0
                || r.ring_slot < 0
                || r.ring_slot as usize >= slots
        })
    {
        anyhow::bail!("invalid DFlash2 tap or ring index");
    }
    let mut plan = DFlash2TapGather {
        src,
        dst,
        positions,
        slots: slot_ptr,
        rows: [[0; 3]; 256],
    };
    for tile in rows.chunks(plan.rows.len()) {
        for (packed, row) in plan.rows.iter_mut().zip(tile) {
            *packed = [row.tap_row as i32, row.ring_pos, row.ring_slot];
        }
        launch(&mut plan, tile.len() as u32)?;
        plan.dst += (tile.len() * ROW_BYTES) as u64;
        plan.positions += (tile.len() * 4) as u64;
        plan.slots += (tile.len() * 4) as u64;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn chunk_interactive_for_hw(
    hardware: &qwen4_core::HardwareProfile,
    dual_stream: bool,
) -> bool {
    hardware.unified_memory || dual_stream || hardware.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
}

pub fn resolve_active_prefill_chunk(
    active_decode_slots: usize,
    base_chunk: usize,
    unified_memory: bool,
    env_override: Option<usize>,
) -> usize {
    if active_decode_slots == 0 {
        return base_chunk.max(64);
    }
    let default_chunk = if unified_memory {
        if active_decode_slots <= 1 {
            2048
        } else {
            1024
        }
    } else {
        1024
    };
    let raw = env_override.unwrap_or(default_chunk);
    raw.clamp(64, base_chunk.max(256))
}

pub fn resolve_max_new_admits_per_tick(decoding: usize, unified_memory: bool) -> usize {
    if !unified_memory || decoding == 0 {
        usize::MAX
    } else if decoding < 4 {
        4
    } else {
        1
    }
}

pub fn resolve_chunked_prefill_cadence(
    decoding: usize,
    pending_long_count: usize,
    base_chunk: usize,
    unified_memory: bool,
    waited_ms: f64,
    env_override: Option<usize>,
) -> (usize, usize) {
    if decoding == 0 {
        return (base_chunk.max(64), 1);
    }
    if !unified_memory {
        return (resolve_active_prefill_chunk(decoding, base_chunk, false, env_override), 1);
    }
    if let Some(ov) = env_override {
        return (ov.clamp(64, base_chunk.max(256)), 1);
    }
    if pending_long_count >= 1 {
        (base_chunk.max(256), 1)
    } else if decoding >= 2 {
        if waited_ms >= 5_000.0 {
            (2048usize.min(base_chunk.max(64)), 1)
        } else {
            (1024usize.min(base_chunk.max(64)), 1)
        }
    } else {
        (2048.min(base_chunk.max(64)), 1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunk {
    pub slot: usize,
    pub start: usize,
    pub len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPlan {
    pub path: BatchPath,
    pub decode_slots: Vec<usize>,
    pub prefill: Option<PrefillChunk>,
    pub spec_mode: qwen4_cache::paged_slot_pool::SpecMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotJob {
    pub job_id: u64,
    pub priority: qwen4_cache::paged_slot_pool::SlotPriority,
    pub prompt_len: usize,
    pub prefilled: usize,
    pub generated: usize,
    pub max_tokens: usize,
    pub(in crate::gpu_engine) admitted_seq: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L1PrefixHint {
    pub key: u64,
    pub tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPrefixAdmission {
    pub slot: usize,
    pub shared_rows: usize,
    pub boundary_copy: Option<qwen4_cache::paged_slot_pool::BoundaryCopyPlan>,
}

pub const ADMISSION_OUTPUT_HEADROOM_MAX_PAGES: usize = 256;

pub fn admission_kv_pages_needed(private_prompt_pages: usize, max_tokens: usize) -> usize {
    private_prompt_pages
        + max_tokens
            .div_ceil(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS)
            .min(ADMISSION_OUTPUT_HEADROOM_MAX_PAGES)
}

pub const STALL_BUDGET_MAX_SHARE: f64 = 0.35;
pub const STALL_BUDGET_MAX_WAIT_MS: f64 = 1500.0;
pub(in crate::gpu_engine) const STALL_SHARE_DECAY: f64 = 0.9;

pub fn stall_budget_admits(
    priority: qwen4_cache::paged_slot_pool::SlotPriority,
    stall_share: f64,
    waited_ms: f64,
    background_admitted_this_tick: usize,
) -> bool {
    priority == qwen4_cache::paged_slot_pool::SlotPriority::Interactive
        || (background_admitted_this_tick == 0
            && (stall_share < STALL_BUDGET_MAX_SHARE || waited_ms >= STALL_BUDGET_MAX_WAIT_MS))
}

#[derive(Debug, Clone)]
pub(in crate::gpu_engine) struct PinnedPrefix {
    pub(in crate::gpu_engine) key: u64,
    pub(in crate::gpu_engine) last_used: u64,
    pub(in crate::gpu_engine) hit_count: u64,
    pub(in crate::gpu_engine) tokens: usize,
    pub(in crate::gpu_engine) auto: Option<AutoPinOwner>,
}

#[derive(Debug, Clone)]
pub(in crate::gpu_engine) struct AutoPinOwner {
    pub(in crate::gpu_engine) tenant: Option<String>,
    pub(in crate::gpu_engine) prefix: std::sync::Arc<[i32]>,
    pub(in crate::gpu_engine) claims: Vec<PrefixClaim>,
}

impl AutoPinOwner {
    pub(in crate::gpu_engine) fn matches(&self, hint: &AutoPrefixHint, now: std::time::Instant) -> bool {
        self.tenant == hint.tenant
            && *self.prefix == *hint.prefix
            && self.claims.iter().any(|c| c.expires_at > now)
    }

    pub(in crate::gpu_engine) fn claim(&mut self, hint: &AutoPrefixHint, now: std::time::Instant) {
        let expires_at = now + hint.ttl;
        match self.claims.iter_mut().find(|c| c.run_id == hint.run_id) {
            Some(c) => c.expires_at = expires_at,
            None => self.claims.push(PrefixClaim {
                run_id: hint.run_id.clone(),
                expires_at,
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub(in crate::gpu_engine) struct PrefixClaim {
    pub(in crate::gpu_engine) run_id: Option<String>,
    pub(in crate::gpu_engine) expires_at: std::time::Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoPrefixHint {
    pub key: u64,
    pub tokens: usize,
    pub tenant: Option<String>,
    pub run_id: Option<String>,
    pub prefix: std::sync::Arc<[i32]>,
    pub ttl: std::time::Duration,
    pub run_generation: qwen4_cache::RunGeneration,
    pub allow_pin: bool,
}

impl AutoPrefixHint {
    pub(in crate::gpu_engine) fn shared(&self) -> L1PrefixHint {
        L1PrefixHint {
            key: self.key,
            tokens: self.tokens,
        }
    }
}

pub const AUTO_PREFIX_MIN_PROMPT_TOKENS: usize = 512;
pub const AUTO_PREFIX_MIN_TOKENS: usize = 256;
pub const AUTO_PREFIX_PIN_MIN_FREE_PAGES: usize = 2048;

pub fn auto_system_prefix_tokens(prompt: &[i32], system_role: &[i32]) -> Option<usize> {
    use crate::qwen4_tokenizer::{IMAGE_PAD_ID, IM_END_ID, IM_START_ID};
    if system_role.is_empty() || prompt.len() < AUTO_PREFIX_MIN_PROMPT_TOKENS {
        return None;
    }
    let mut pos = 0usize;
    let mut last_block_end = 0usize;
    while pos < prompt.len() {
        if last_block_end > 0 && prompt[pos] != IM_START_ID {
            if pos + 1 < prompt.len() && prompt[pos + 1] == IM_START_ID {
                pos += 1;
            } else {
                break;
            }
        }
        let role_end = pos + 1 + system_role.len();
        if prompt.get(pos) != Some(&IM_START_ID) || prompt.get(pos + 1..role_end) != Some(system_role) {
            break;
        }
        let rel_end = prompt[role_end..].iter().position(|&t| t == IM_END_ID)?;
        last_block_end = role_end + rel_end + 1;
        pos = last_block_end;
    }
    if last_block_end == 0 {
        return None;
    }
    let tokens = last_block_end / qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
        * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    (last_block_end >= AUTO_PREFIX_MIN_TOKENS
        && tokens < prompt.len()
        && !prompt[..tokens].contains(&IMAGE_PAD_ID))
        .then_some(tokens)
}

pub fn auto_system_prefix_key(tenant: Option<&str>, prefix: &[i32]) -> u64 {
    let scope: Vec<u8> = match tenant {
        None => vec![0],
        Some(t) => [&[1u8][..], &(t.len() as u64).to_le_bytes(), t.as_bytes()].concat(),
    };
    scope
        .into_iter()
        .chain(prefix.iter().flat_map(|t| t.to_le_bytes()))
        .fold(0xcbf2_9ce4_8422_2325_u64 ^ 0x5359_5350_5245_4649, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

pub fn auto_prefix_read_allowed(ext: &GenerateRequestExt) -> bool {
    if ext.blind_cache_key.is_some() {
        return false;
    }
    if let Some(c) = ext.contract.as_ref() {
        return !c.zdr;
    }
    ext.generic_prefix_cache_ttl_secs.is_some_and(|t| t > 0)
}

pub fn auto_prefix_pin_allowed(ext: &GenerateRequestExt) -> bool {
    if ext.final_turn || ext.blind_cache_key.is_some() {
        return false;
    }
    if let Some(c) = ext.contract.as_ref() {
        return !c.zdr && c.cache_ttl_secs > 0;
    }
    ext.generic_prefix_cache_write && ext.generic_prefix_cache_ttl_secs.is_some_and(|t| t > 0)
}

pub fn resolve_static_prefix_policy(
    ext: &GenerateRequestExt,
) -> Option<(Option<&str>, u64, bool)> {
    if ext.blind_cache_key.is_some() {
        return None;
    }
    if let Some(c) = ext.contract.as_ref() {
        if !c.zdr {
            return Some((
                c.tenant_id.as_deref(),
                c.cache_ttl_secs,
                session_checkpoint_save_allowed(ext),
            ));
        }
        return None;
    }
    let ttl = ext.generic_prefix_cache_ttl_secs.filter(|&t| t > 0)?;
    Some((
        ext.generic_prefix_cache_tenant.as_deref(),
        ttl,
        ext.generic_prefix_cache_write && !ext.final_turn,
    ))
}

pub fn static_prefix_cache_capacity_for_hw(
    unified_memory: bool,
    total_mem_bytes: Option<u64>,
) -> usize {
    const MIN_UMA_BYTES: u64 = 64 * 1024 * 1024 * 1024;
    if unified_memory && total_mem_bytes.is_some_and(|b| b >= MIN_UMA_BYTES) {
        16
    } else {
        4
    }
}

pub fn static_prefix_cache_capacity_for_host_ram(
    unified_memory: bool,
    total_vram_bytes: Option<u64>,
    host_ram_bytes: Option<u64>,
) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    let base = static_prefix_cache_capacity_for_hw(unified_memory, total_vram_bytes);
    if unified_memory {
        return base;
    }
    match host_ram_bytes {
        Some(ram) if ram >= 64 * GIB => base.max(16),
        Some(ram) if ram >= 32 * GIB => base.max(8),
        _ => base,
    }
}

pub fn vision_vram_cache_limits(unified_memory: bool) -> (usize, usize) {
    if unified_memory {
        (256, 512 * 1024 * 1024)
    } else {
        (64, 192 * 1024 * 1024)
    }
}

pub fn choose_tick_spec_mode(
    spec_eligible: usize,
    low_acc: usize,
    last_tick_was_spec: bool,
) -> bool {
    let total = spec_eligible + low_acc;
    if total == 0 || spec_eligible == 0 {
        return false;
    }
    if last_tick_was_spec {
        spec_eligible * 10 >= total * 4
    } else {
        spec_eligible * 10 >= total * 6
    }
}

pub fn choose_tick_spec_mode_with_grammar(
    spec_eligible: usize,
    low_acc: usize,
    last_tick_was_spec: bool,
    has_active_json_spec: bool,
) -> bool {
    if has_active_json_spec && spec_eligible > 0 {
        return true;
    }
    choose_tick_spec_mode(spec_eligible, low_acc, last_tick_was_spec)
}

pub fn auto_system_prefix_hint(
    prompt: &[i32],
    ext: &GenerateRequestExt,
    system_role: &[i32],
) -> Option<AutoPrefixHint> {
    if !auto_prefix_read_allowed(ext) {
        return None;
    }
    let allow_pin = auto_prefix_pin_allowed(ext);
    let tokens = auto_system_prefix_tokens(prompt, system_role)?;
    let (tenant, run_id, ttl_secs, run_generation) = match ext.contract.as_ref() {
        Some(c) => (
            c.tenant_id.clone(),
            c.run_id.clone(),
            c.cache_ttl_secs,
            c.run_generation,
        ),
        None => (
            ext.generic_prefix_cache_tenant.clone(),
            ext.generic_run_id.clone(),
            ext.generic_prefix_cache_ttl_secs.unwrap_or(0),
            ext.run_generation,
        ),
    };
    let prefix = &prompt[..tokens];
    Some(AutoPrefixHint {
        key: auto_system_prefix_key(tenant.as_deref(), prefix),
        tokens,
        tenant,
        run_id,
        prefix: prefix.into(),
        ttl: std::time::Duration::from_secs(ttl_secs),
        run_generation,
        allow_pin,
    })
}

#[derive(Debug)]
pub struct ConcurrentScheduler {
    pub(in crate::gpu_engine) pool: qwen4_cache::paged_slot_pool::PagedSlotPool,
    pub(in crate::gpu_engine) jobs: [Option<SlotJob>; qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS],
    pub(in crate::gpu_engine) prefill_chunk: usize,
    pub(in crate::gpu_engine) next_seq: u64,
    pub(in crate::gpu_engine) pinned_prefixes: Vec<PinnedPrefix>,
    pub(in crate::gpu_engine) lru_clock: u64,
    pub(in crate::gpu_engine) interleaved_admissions: u64,
    pub(in crate::gpu_engine) shared_pages_saved_peak: u64,
    pub(in crate::gpu_engine) shared_pages_saved_total: u64,
    pub(in crate::gpu_engine) auto_prefix_pins: u64,
    pub(in crate::gpu_engine) kv_oom_truncations: u64,
    pub(in crate::gpu_engine) spec_fallback_ticks: u64,
    pub(in crate::gpu_engine) thinking_budget_closures: u64,
    pub(in crate::gpu_engine) decode_stall_count: u64,
    pub(in crate::gpu_engine) decode_stall_ms_total: f64,
    pub(in crate::gpu_engine) recent_stall_ms: f64,
    pub(in crate::gpu_engine) recent_decode_ms: f64,
    pub(in crate::gpu_engine) chunked_prefill_chunks: u64,
    pub(in crate::gpu_engine) chunked_prefill_yields: u64,
    pub(in crate::gpu_engine) chunked_prefill_preemptions: u64,
    pub(in crate::gpu_engine) last_tick_was_spec: bool,
}

impl ConcurrentScheduler {
    pub fn new(
        plan: &SlotCapacityPlan,
        kv_dtype: KvCacheDType,
        prefill_chunk: usize,
    ) -> Result<Self, qwen4_cache::paged_slot_pool::SlotPoolError> {
        Ok(Self {
            pool: qwen4_cache::paged_slot_pool::PagedSlotPool::new(
                kv_dtype,
                plan.kv_pages,
                plan.slots,
            )?,
            jobs: [None; qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS],
            prefill_chunk: prefill_chunk.max(1),
            next_seq: 0,
            pinned_prefixes: Vec::new(),
            lru_clock: 0,
            interleaved_admissions: 0,
            shared_pages_saved_peak: 0,
            shared_pages_saved_total: 0,
            auto_prefix_pins: 0,
            kv_oom_truncations: 0,
            spec_fallback_ticks: 0,
            thinking_budget_closures: 0,
            decode_stall_count: 0,
            decode_stall_ms_total: 0.0,
            recent_stall_ms: 0.0,
            recent_decode_ms: 0.0,
            chunked_prefill_chunks: 0,
            chunked_prefill_yields: 0,
            chunked_prefill_preemptions: 0,
            last_tick_was_spec: true,
        })
    }

    pub fn capacity_slots(&self) -> usize {
        self.pool
            .telemetry()
            .ssm_slots_total
            .min(qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS)
    }

    pub fn last_tick_was_spec(&self) -> bool {
        self.last_tick_was_spec
    }

    pub fn admit(
        &mut self,
        job_id: u64,
        priority: qwen4_cache::paged_slot_pool::SlotPriority,
        prompt_len: usize,
        max_tokens: usize,
    ) -> Result<usize, qwen4_cache::paged_slot_pool::SlotPoolError> {
        let slot = self.pool.admit(priority, prompt_len)?;
        self.insert_job(slot, job_id, priority, prompt_len, max_tokens);
        Ok(slot)
    }

    pub fn admit_with_shared_prefix(
        &mut self,
        job_id: u64,
        priority: qwen4_cache::paged_slot_pool::SlotPriority,
        prompt_len: usize,
        max_tokens: usize,
        prefix: Option<L1PrefixHint>,
    ) -> Result<SharedPrefixAdmission, qwen4_cache::paged_slot_pool::SlotPoolError> {
        let prefix = prefix.filter(|h| {
            !self.pinned_prefixes.iter().any(|p| p.key == h.key && p.auto.is_some())
        });
        self.admit_aliasing(job_id, priority, prompt_len, max_tokens, prefix)
    }

    pub fn has_shared_prefix(&self, key: u64) -> bool {
        self.pinned_prefixes.iter().any(|p| p.key == key)
    }

    pub fn admit_with_auto_prefix(
        &mut self,
        job_id: u64,
        priority: qwen4_cache::paged_slot_pool::SlotPriority,
        prompt_len: usize,
        max_tokens: usize,
        prefix: &AutoPrefixHint,
        now: std::time::Instant,
    ) -> Result<SharedPrefixAdmission, qwen4_cache::paged_slot_pool::SlotPoolError> {
        let owned = self.pinned_prefixes.iter().position(|p| {
            p.key == prefix.key && p.auto.as_ref().is_some_and(|o| o.matches(prefix, now))
        });
        let admission = self.admit_aliasing(
            job_id,
            priority,
            prompt_len,
            max_tokens,
            owned.map(|_| prefix.shared()),
        )?;
        if let Some(owner) = owned.and_then(|i| self.pinned_prefixes[i].auto.as_mut())
            && admission.shared_rows > 0
        {
            owner.claim(prefix, now);
        }
        Ok(admission)
    }

    pub(in crate::gpu_engine) fn admit_aliasing(
        &mut self,
        job_id: u64,
        priority: qwen4_cache::paged_slot_pool::SlotPriority,
        prompt_len: usize,
        max_tokens: usize,
        prefix: Option<L1PrefixHint>,
    ) -> Result<SharedPrefixAdmission, qwen4_cache::paged_slot_pool::SlotPoolError> {
        use qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
        let pinned = prefix.and_then(|h| {
            self.pool
                .shared_prefix(h.key)
                .filter(|pin| pin.tokens == h.tokens && h.tokens <= prompt_len)
                .map(|pin| pin.pages.clone())
        });
        let shared_pages = match (&pinned, prefix) {
            (Some(_), Some(h)) => h.tokens / KV_PAGE_TOKENS,
            _ => 0,
        };
        let needed = admission_kv_pages_needed(prompt_len.div_ceil(KV_PAGE_TOKENS) - shared_pages, max_tokens);
        let available = self.free_kv_pages();
        if needed > available {
            return Err(qwen4_cache::paged_slot_pool::SlotPoolError::OutOfKvPages {
                requested: needed,
                available,
            });
        }
        let admission = match (pinned, prefix) {
            (Some(pages), Some(h)) => {
                let sp = self.pool.acquire_with_shared_prefix(priority, &pages, h.tokens)?;
                if let Err(err) = self.pool.grow(sp.slot, prompt_len) {
                    self.pool.release(sp.slot)?;
                    return Err(err);
                }
                self.shared_pages_saved_total += (h.tokens / KV_PAGE_TOKENS) as u64;
                self.shared_pages_saved_peak = self
                    .shared_pages_saved_peak
                    .max(self.pool.shared_pages_saved() as u64);
                self.touch_prefix(h.key);
                SharedPrefixAdmission {
                    slot: sp.slot,
                    shared_rows: (h.tokens / KV_PAGE_TOKENS) * KV_PAGE_TOKENS,
                    boundary_copy: sp.boundary_copy,
                }
            }
            _ => SharedPrefixAdmission {
                slot: self.pool.admit(priority, prompt_len)?,
                shared_rows: 0,
                boundary_copy: None,
            },
        };
        self.insert_job(admission.slot, job_id, priority, prompt_len, max_tokens);
        Ok(admission)
    }

    pub fn pin_l1_prefix(
        &mut self,
        slot: usize,
        prefix: L1PrefixHint,
    ) -> Result<bool, qwen4_cache::paged_slot_pool::SlotPoolError> {
        self.pin_prefix(slot, prefix, None)
    }

    pub(in crate::gpu_engine) fn pin_prefix(
        &mut self,
        slot: usize,
        prefix: L1PrefixHint,
        auto: Option<AutoPinOwner>,
    ) -> Result<bool, qwen4_cache::paged_slot_pool::SlotPoolError> {
        use qwen4_cache::paged_slot_pool::{KV_PAGE_TOKENS, SlotPoolError};
        if self.pool.shared_prefix(prefix.key).is_some() {
            return Ok(false);
        }
        let state = self.pool.slot(slot).ok_or(SlotPoolError::SlotNotActive(slot))?;
        let pages = prefix.tokens.div_ceil(KV_PAGE_TOKENS);
        if prefix.tokens == 0 || prefix.tokens > state.seq_len || pages > state.page_table.len() {
            return Err(SlotPoolError::InvalidConfig(format!(
                "slot {slot} holds {} rows, cannot pin a {}-token prefix",
                state.seq_len, prefix.tokens
            )));
        }
        let pages = state.page_table[..pages].to_vec();
        self.pool.pin_shared_prefix(prefix.key, &pages, prefix.tokens)?;
        self.lru_clock += 1;
        self.pinned_prefixes.push(PinnedPrefix {
            key: prefix.key,
            last_used: self.lru_clock,
            hit_count: 1,
            tokens: prefix.tokens,
            auto,
        });
        Ok(true)
    }

    pub fn pin_auto_prefix(
        &mut self,
        slot: usize,
        prefix: &AutoPrefixHint,
        now: std::time::Instant,
    ) -> Result<bool, qwen4_cache::paged_slot_pool::SlotPoolError> {
        if !prefix.allow_pin || prefix.ttl.is_zero() {
            return Ok(false);
        }
        if let Some(owner) = self
            .pinned_prefixes
            .iter_mut()
            .find(|p| p.key == prefix.key)
            .and_then(|p| p.auto.as_mut())
        {
            if owner.tenant == prefix.tenant && *owner.prefix == *prefix.prefix {
                owner.claim(prefix, now);
            }
            return Ok(false);
        }
        let mut owner = AutoPinOwner {
            tenant: prefix.tenant.clone(),
            prefix: std::sync::Arc::clone(&prefix.prefix),
            claims: Vec::new(),
        };
        owner.claim(prefix, now);
        let pinned = self.pin_prefix(slot, prefix.shared(), Some(owner))?;
        self.auto_prefix_pins += u64::from(pinned);
        Ok(pinned)
    }

    pub fn expire_auto_prefixes(&mut self, now: std::time::Instant) -> usize {
        self.unpin_unclaimed(|_, c| c.expires_at > now)
    }

    pub fn release_run_prefixes(&mut self, tenant_id: &str, run_id: &str) -> usize {
        self.unpin_unclaimed(|owner, c| {
            !(owner.tenant.as_deref() == Some(tenant_id) && c.run_id.as_deref() == Some(run_id))
        })
    }

    pub fn release_stale_auto_prefixes(&mut self, deleted_runs: &[(String, String)], now: std::time::Instant) -> usize {
        deleted_runs
            .iter()
            .map(|(tenant_id, run_id)| self.release_run_prefixes(tenant_id, run_id))
            .sum::<usize>()
            + self.expire_auto_prefixes(now)
    }

    pub(in crate::gpu_engine) fn unpin_unclaimed(&mut self, mut keep: impl FnMut(&AutoPinOwner, &PrefixClaim) -> bool) -> usize {
        let mut unpinned = Vec::new();
        self.pinned_prefixes.retain_mut(|p| {
            let Some(owner) = p.auto.as_mut() else {
                return true;
            };
            let kept: Vec<PrefixClaim> =
                owner.claims.iter().filter(|c| keep(owner, c)).cloned().collect();
            owner.claims = kept;
            if owner.claims.is_empty() {
                unpinned.push(p.key);
                return false;
            }
            true
        });
        for key in &unpinned {
            let _ = self.pool.unpin_shared_prefix(*key);
        }
        unpinned.len()
    }

    pub fn page_refcount(&self, page: u32) -> u32 {
        self.pool.page_refcount(page)
    }

    pub(in crate::gpu_engine) fn touch_prefix(&mut self, key: u64) {
        self.lru_clock += 1;
        if let Some(pin) = self.pinned_prefixes.iter_mut().find(|p| p.key == key) {
            pin.last_used = self.lru_clock;
            pin.hit_count = pin.hit_count.saturating_add(1);
        }
    }

    pub fn evict_lru_shared_prefix(&mut self) -> bool {
        use qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
        let Some(idx) = self
            .pinned_prefixes
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let sa = crate::adaptive_ecu::prefix_eviction_value(
                    a.hit_count,
                    a.tokens,
                    a.tokens.div_ceil(KV_PAGE_TOKENS),
                    15.0,
                    0.05,
                    a.auto.is_none(),
                );
                let sb = crate::adaptive_ecu::prefix_eviction_value(
                    b.hit_count,
                    b.tokens,
                    b.tokens.div_ceil(KV_PAGE_TOKENS),
                    15.0,
                    0.05,
                    b.auto.is_none(),
                );
                sa.total_cmp(&sb).then_with(|| a.last_used.cmp(&b.last_used))
            })
            .map(|(i, _)| i)
        else {
            return false;
        };
        let pin = self.pinned_prefixes.swap_remove(idx);
        let _ = self.pool.unpin_shared_prefix(pin.key);
        true
    }

    pub fn free_kv_pages(&self) -> usize {
        let t = self.pool.telemetry();
        t.kv_pages_total - t.kv_pages_used
    }

    pub fn kv_page_usage(&self) -> (usize, usize) {
        let t = self.pool.telemetry();
        (t.kv_pages_used, t.kv_pages_total)
    }

    pub fn auto_prefix_pins(&self) -> u64 {
        self.auto_prefix_pins
    }

    pub fn kv_oom_truncations(&self) -> u64 {
        self.kv_oom_truncations
    }

    pub fn spec_fallback_ticks(&self) -> u64 {
        self.spec_fallback_ticks
    }

    pub fn record_spec_fallback_tick(&mut self) {
        self.spec_fallback_ticks += 1;
    }

    pub fn thinking_budget_closures(&self) -> u64 {
        self.thinking_budget_closures
    }

    pub fn record_thinking_closure(&mut self) {
        self.thinking_budget_closures += 1;
    }

    pub fn record_decode_stall(&mut self, ms: f64) {
        self.decode_stall_count += 1;
        self.decode_stall_ms_total += ms;
        self.recent_stall_ms += ms;
    }

    pub fn record_decode_tick(&mut self, ms: f64) {
        self.recent_stall_ms *= STALL_SHARE_DECAY;
        self.recent_decode_ms = self.recent_decode_ms * STALL_SHARE_DECAY + ms;
    }

    pub fn recent_stall_share(&self) -> f64 {
        let total = self.recent_stall_ms + self.recent_decode_ms;
        if total > 0.0 { self.recent_stall_ms / total } else { 0.0 }
    }

    pub fn decode_stall_count(&self) -> u64 {
        self.decode_stall_count
    }

    pub fn decode_stall_ms_total(&self) -> f64 {
        self.decode_stall_ms_total
    }

    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    pub fn record_chunked_prefill_chunk(&mut self, yielded: bool) {
        self.chunked_prefill_chunks += 1;
        if yielded {
            self.chunked_prefill_yields += 1;
        }
    }

    pub fn record_chunked_prefill_preemption(&mut self) {
        self.chunked_prefill_preemptions += 1;
    }

    pub fn chunked_prefill_chunks(&self) -> u64 {
        self.chunked_prefill_chunks
    }

    pub fn chunked_prefill_yields(&self) -> u64 {
        self.chunked_prefill_yields
    }

    pub fn chunked_prefill_preemptions(&self) -> u64 {
        self.chunked_prefill_preemptions
    }

    pub fn shared_prefix_pages_saved(&self) -> usize {
        self.pool.shared_pages_saved()
    }

    pub fn shared_prefix_pages_saved_peak(&self) -> u64 {
        self.shared_pages_saved_peak
    }

    pub fn shared_prefix_pages_saved_total(&self) -> u64 {
        self.shared_pages_saved_total
    }

    pub fn admit_chunked_prefill_budget(&self, decoding: usize, pending_prompt_lens: &[usize]) -> usize {
        self.admit_chunked_prefill_budget_with_limit(decoding, pending_prompt_lens, self.prefill_chunk)
    }

    pub fn admit_chunked_prefill_budget_with_limit(
        &self,
        decoding: usize,
        pending_prompt_lens: &[usize],
        chunk_limit: usize,
    ) -> usize {
        let free = self.capacity_slots().saturating_sub(self.active_slots());
        if decoding == 0 {
            return pending_prompt_lens.len().min(free);
        }
        let mut tokens = 0usize;
        pending_prompt_lens
            .iter()
            .take(free)
            .take_while(|&&len| {
                let first = tokens == 0;
                tokens = tokens.saturating_add(len.max(1));
                first || tokens <= chunk_limit
            })
            .count()
    }

    pub fn record_interleaved_admissions(&mut self, n: usize) {
        self.interleaved_admissions += n as u64;
    }

    pub fn interleaved_prefill_admissions(&self) -> u64 {
        self.interleaved_admissions
    }

    pub(in crate::gpu_engine) fn insert_job(
        &mut self,
        slot: usize,
        job_id: u64,
        priority: qwen4_cache::paged_slot_pool::SlotPriority,
        prompt_len: usize,
        max_tokens: usize,
    ) {
        self.jobs[slot] = Some(SlotJob {
            job_id,
            priority,
            prompt_len,
            prefilled: 0,
            generated: 0,
            max_tokens,
            admitted_seq: self.next_seq,
        });
        self.next_seq += 1;
    }

    pub fn active_slots(&self) -> usize {
        self.pool.active_slots()
    }

    pub fn has_active_slots(&self) -> bool {
        self.active_slots() > 0
    }

    pub(in crate::gpu_engine) fn job_mut(
        &mut self,
        slot: usize,
    ) -> Result<&mut SlotJob, qwen4_cache::paged_slot_pool::SlotPoolError> {
        self.jobs.get_mut(slot).and_then(Option::as_mut).ok_or(
            qwen4_cache::paged_slot_pool::SlotPoolError::SlotNotActive(slot),
        )
    }

    pub fn job(&self, slot: usize) -> Option<&SlotJob> {
        self.jobs.get(slot).and_then(Option::as_ref)
    }

    pub fn slot_state(&self, slot: usize) -> Option<&qwen4_cache::paged_slot_pool::SlotState> {
        self.pool.slot(slot)
    }

    pub fn slot_shared_rows(&self, slot: usize) -> usize {
        self.pool.slot(slot).map_or(0, |st| {
            st.page_table
                .iter()
                .take_while(|&&p| self.pool.page_refcount(p) > 1)
                .count()
                * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
        })
    }

    pub fn plan_step(&self) -> StepPlan {
        use qwen4_cache::paged_slot_pool::SlotPriority;
        let live = || {
            self.jobs
                .iter()
                .enumerate()
                .filter_map(|(slot, job)| job.as_ref().map(|j| (slot, j)))
        };
        let decode_slots = live()
            .filter(|(_, j)| j.prefilled == j.prompt_len && j.generated < j.max_tokens)
            .map(|(slot, _)| slot)
            .collect();
        let prefill = live()
            .filter(|(_, j)| j.prefilled < j.prompt_len)
            .min_by_key(|(_, j)| (j.priority != SlotPriority::Interactive, j.admitted_seq))
            .map(|(slot, j)| PrefillChunk {
                slot,
                start: j.prefilled,
                len: (j.prompt_len - j.prefilled).min(self.prefill_chunk),
            });
        StepPlan {
            path: if self.active_slots() >= 2 {
                BatchPath::MultiSlot
            } else {
                BatchPath::Single
            },
            decode_slots,
            prefill,
            spec_mode: self.pool.spec_mode(),
        }
    }

    pub fn complete_prefill(
        &mut self,
        slot: usize,
        len: usize,
    ) -> Result<(), qwen4_cache::paged_slot_pool::SlotPoolError> {
        let job = self.job_mut(slot)?;
        let done = job.prefilled + len;
        if done > job.prompt_len {
            return Err(qwen4_cache::paged_slot_pool::SlotPoolError::InvalidConfig(
                format!(
                    "slot {slot} prefill {done} exceeds prompt length {}",
                    job.prompt_len
                ),
            ));
        }
        job.prefilled = done;
        Ok(())
    }

    pub fn record_decoded(
        &mut self,
        slot: usize,
        n: usize,
    ) -> Result<bool, qwen4_cache::paged_slot_pool::SlotPoolError> {
        let job = *self.job_mut(slot)?;
        if job.prefilled < job.prompt_len {
            return Err(qwen4_cache::paged_slot_pool::SlotPoolError::InvalidConfig(
                format!("slot {slot} decoded before its prompt finished prefilling"),
            ));
        }
        let generated = job.generated + n;
        let rows = job.prompt_len + generated;
        if self.pool.slot(slot).is_some_and(|s| rows > s.seq_len) {
            loop {
                match self.pool.grow(slot, rows) {
                    Err(qwen4_cache::paged_slot_pool::SlotPoolError::OutOfKvPages { .. })
                        if self.evict_lru_shared_prefix() => {}
                    Err(err) => {
                        if matches!(err, qwen4_cache::paged_slot_pool::SlotPoolError::OutOfKvPages { .. }) {
                            self.kv_oom_truncations += 1;
                        }
                        return Err(err);
                    }
                    Ok(()) => break,
                }
            }
        }
        let job = self.job_mut(slot)?;
        job.generated = generated;
        Ok(generated >= job.max_tokens)
    }

    pub fn reserve_ahead(
        &mut self,
        slot: usize,
        kv_len: usize,
    ) -> Result<(), qwen4_cache::paged_slot_pool::SlotPoolError> {
        let reserved = self
            .pool
            .slot(slot)
            .ok_or(qwen4_cache::paged_slot_pool::SlotPoolError::SlotNotActive(slot))?
            .seq_len;
        if kv_len > reserved {
            self.pool.grow(slot, kv_len)?;
        }
        Ok(())
    }

    pub fn release(
        &mut self,
        slot: usize,
    ) -> Result<SlotJob, qwen4_cache::paged_slot_pool::SlotPoolError> {
        let job = *self.job_mut(slot)?;
        self.pool.release(slot)?;
        self.jobs[slot] = None;
        Ok(job)
    }

    pub fn telemetry(&self) -> qwen4_cache::paged_slot_pool::PoolTelemetry {
        self.pool.telemetry()
    }
}

pub(in crate::gpu_engine) const CONCURRENT_GDN_LAYERS: usize =
    qwen4_core::NUM_LAYERS - qwen4_core::NUM_FULL_ATTENTION_LAYERS;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn stage_decode_page_tables<'a>(
    shadow: &mut Vec<Vec<u32>>,
    tables: impl ExactSizeIterator<Item = &'a [u32]>,
    run: usize,
    dummy: u32,
    mut upload: impl FnMut(usize, usize, &[u32]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        tables.len() <= run && run <= qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS,
        "invalid padded decode width"
    );
    shadow.resize_with(run, Vec::new);
    let dummy = [dummy];
    let mut tables = tables;
    for (row, prior) in shadow.iter_mut().enumerate() {
        let table = tables.next().unwrap_or(&dummy);
        if prior == table {
            continue;
        }
        let offset = if table.starts_with(prior) { prior.len() } else { 0 };
        if let Err(err) = upload(row, offset, &table[offset..]) {
            shadow.clear();
            return Err(err);
        }
        prior.truncate(offset);
        prior.extend_from_slice(&table[offset..]);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) struct ConcurrentPointerTables<const N: usize>(Vec<u64>);

#[cfg(any(feature = "cuda", test))]
impl<const N: usize> ConcurrentPointerTables<N> {
    pub(in crate::gpu_engine) fn new(
        capacity: usize,
        active: usize,
        ptrs: impl Fn(usize, usize) -> [u64; N],
    ) -> Self {
        assert!(active <= capacity);
        let stride = CONCURRENT_GDN_LAYERS * capacity;
        let mut words = vec![0; N * stride];
        for layer in 0..CONCURRENT_GDN_LAYERS {
            for row in 0..active {
                for (table, ptr) in ptrs(layer, row).into_iter().enumerate() {
                    words[table * stride + layer * capacity + row] = ptr.to_le();
                }
            }
        }
        Self(words)
    }

    pub(in crate::gpu_engine) fn bytes(&self) -> [&[u8]; N] {
        let stride = self.0.len() / N;
        std::array::from_fn(|table| {
            bytemuck::cast_slice(&self.0[table * stride..(table + 1) * stride])
        })
    }
}

pub fn concurrent_decode_unavailable_reason(
    kv_cache_dtype: KvCacheDType,
    has_v13_multi_slot_kernels: bool,
    has_fused_nvfp4_lmhead_topk: bool,
    max_prefill_chunk: usize,
    linear_layer_count: usize,
) -> Option<String> {
    if kv_cache_dtype != KvCacheDType::FP8E4M3 {
        return Some(format!(
            "KV cache dtype is {kv_cache_dtype:?}; continuous batching requires FP8 KV (omit --kv-dtype bf16 or pass --kv-dtype fp8 / --profile gb10)"
        ));
    }
    if !has_fused_nvfp4_lmhead_topk {
        return Some(
            "fused NVFP4 lm_head + GPU Top-K is inactive; pass --nvfp4-lm-head (or --profile gb10)"
                .to_string(),
        );
    }
    if !has_v13_multi_slot_kernels {
        return Some(
            "cubin is missing V13 multi-slot decode kernels; compile crates/qwen4-kernels/kernels/qwen4_sm120.cu"
                .to_string(),
        );
    }
    if max_prefill_chunk < qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS {
        return Some(format!(
            "max_prefill_chunk ({max_prefill_chunk}) is smaller than {} concurrent slots",
            qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS
        ));
    }
    if linear_layer_count != CONCURRENT_GDN_LAYERS {
        return Some(format!(
            "expected {CONCURRENT_GDN_LAYERS} linear GDN layers, found {linear_layer_count}"
        ));
    }
    None
}
pub const CONCURRENT_SSM_LAYER_BYTES: usize = 32 * 128 * 128 * 2;
pub const CONCURRENT_CONV_LAYER_BYTES: usize = 8192 * 3 * 4;
pub const CONCURRENT_PLE_CONV_BYTES: usize = 8192 * 9 * 4;
pub const CONCURRENT_SLOT_STATE_BYTES: usize = CONCURRENT_GDN_LAYERS
    * (CONCURRENT_SSM_LAYER_BYTES + CONCURRENT_CONV_LAYER_BYTES)
    + CONCURRENT_PLE_CONV_BYTES;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn idle_slot_reserve(
    sm_count: usize,
    unified: bool,
    max_seq_len: usize,
    chunk: usize,
    scrub: bool,
) -> usize {
    if sm_count >= qwen4_core::RTX5090_SM_COUNT && !unified && max_seq_len <= 262_144
        && chunk <= 6144 && !scrub
    {
        16
    } else {
        0
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn release_burst_reserve(prompt: usize, output: usize, idle: bool) -> bool {
    idle && prompt.saturating_add(output) >= 131_072
}

pub const CONCURRENT_KV_LAYER_PAGE_BYTES: usize = 2
    * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
    * qwen4_core::NUM_KV_HEADS
    * qwen4_core::FULL_HEAD_DIM
    + 2 * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS * qwen4_core::NUM_KV_HEADS * 4;

pub fn concurrent_kv_page_bytes(kv_dtype: KvCacheDType) -> usize {
    let layers = qwen4_core::NUM_FULL_ATTENTION_LAYERS;
    match kv_dtype {
        KvCacheDType::FP8E4M3 => layers * CONCURRENT_KV_LAYER_PAGE_BYTES,
        KvCacheDType::BF16 => {
            layers
                * 2
                * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
                * qwen4_core::NUM_KV_HEADS
                * qwen4_core::FULL_HEAD_DIM
                * 2
        }
    }
}

pub fn concurrent_pool_device_bytes(plan: &SlotCapacityPlan, max_pages_per_seq: usize) -> usize {
    plan.kv_pages * qwen4_core::NUM_FULL_ATTENTION_LAYERS * CONCURRENT_KV_LAYER_PAGE_BYTES
        + plan.slots * CONCURRENT_SLOT_STATE_BYTES
        + concurrent_pool_table_bytes(max_pages_per_seq)
}

pub fn concurrent_pool_table_bytes(max_pages_per_seq: usize) -> usize {
    let slots_max = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
    2 * CONCURRENT_GDN_LAYERS * slots_max * 8
        + slots_max * max_pages_per_seq * 4
        + slots_max * 4
        + slots_max * 16 * 4
}

pub const CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN: usize = 524_288;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageCopy {
    pub src_row: usize,
    pub dst_row: usize,
    pub rows: usize,
}

pub fn kv_page_copy_plan(page_table: &[u32], len: usize) -> Vec<KvPageCopy> {
    let page = qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    page_table
        .iter()
        .take(len.div_ceil(page))
        .enumerate()
        .map(|(i, &id)| KvPageCopy {
            src_row: i * page,
            dst_row: id as usize * page,
            rows: (len - i * page).min(page),
        })
        .collect()
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const SHORT_PREFILL_DESC_BYTES: usize = 32 * 16;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn short_prefill_scatter_frame(
    frame: &mut [u8],
    base: u64,
    mut layers: impl Iterator<Item = [u64; 8]>,
    slots: &[(usize, Vec<u32>)],
    lengths: &[usize],
) -> Option<(u64, u64)> {
    use qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    const TBL: usize = qwen4_core::NUM_FULL_ATTENTION_LAYERS * 64;
    const _: () = assert!(KV_PAGE_TOKENS == 16 && MAX_BATCHED_SHORT_PROMPT_LEN == 512);
    if base == 0 || !base.is_multiple_of(16) || slots.is_empty()
        || slots.len() != lengths.len() || slots.len() > MAX_BATCHED_SHORT_PREFILL
    {
        return None;
    }
    let frame = frame.get_mut(..TBL + slots.len() * SHORT_PREFILL_DESC_BYTES)?;
    base.checked_add(frame.len() as u64)?;
    let (pointers, descs) = frame.split_at_mut(TBL);
    for dst in pointers.as_chunks_mut::<64>().0 {
        let ptrs = layers.next()?;
        if ptrs.contains(&0) {
            return None;
        }
        dst.copy_from_slice(bytemuck::bytes_of(&ptrs));
    }
    let (descs, _) = descs.as_chunks_mut::<SHORT_PREFILL_DESC_BYTES>();
    for (((_, pages), &len), dst) in slots.iter().zip(lengths).zip(descs) {
        if !(1..=MAX_BATCHED_SHORT_PROMPT_LEN).contains(&len) {
            return None;
        }
        for (page, &id) in pages.get(..len.div_ceil(KV_PAGE_TOKENS))?.iter().enumerate() {
            let src = page * KV_PAGE_TOKENS;
            let count = (len - src).min(KV_PAGE_TOKENS);
            let row = id.checked_mul(KV_PAGE_TOKENS as u32)?;
            let fields = [src as u32, row, count as u32, 0];
            dst[page * 16..page * 16 + 16].copy_from_slice(bytemuck::bytes_of(&fields));
        }
    }
    Some((base, base + TBL as u64))
}

pub fn kv_page_copy_plan_after_shared(
    page_table: &[u32],
    len: usize,
    shared_rows: usize,
) -> Vec<KvPageCopy> {
    let mut copies = kv_page_copy_plan(page_table, len);
    copies.retain(|c| c.src_row >= shared_rows);
    copies
}

pub fn merge_lmhead_topk_partials(vals: &[f32], ids: &[i32], k: usize) -> Vec<(i32, f32)> {
    let mut all: Vec<(i32, f32)> = ids
        .iter()
        .zip(vals)
        .filter(|(id, v)| **id >= 0 && !v.is_nan())
        .map(|(&id, &v)| (id, v))
        .collect();
    all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

pub fn sample_from_topk_candidates_masked(
    sampler: &mut crate::qwen4_sampler::TokenSampler,
    cands: &[(i32, f32)],
    params: &SamplingParams,
    generated: &[i32],
    allowed_mask: Option<&[u32]>,
) -> i32 {
    let Some(mask) = allowed_mask else {
        return sample_from_topk_candidates(sampler, cands, params, generated);
    };
    let filtered: Vec<(i32, f32)> = cands
        .iter()
        .copied()
        .filter(|&(id, _)| id >= 0 && crate::json_grammar::mask_is_allowed(mask, id as usize))
        .collect();
    if !filtered.is_empty() {
        return sample_from_topk_candidates(sampler, &filtered, params, generated);
    }
    for (word_idx, &w) in mask.iter().enumerate() {
        if w != 0 {
            return (word_idx * 32 + w.trailing_zeros() as usize) as i32;
        }
    }
    sample_from_topk_candidates(sampler, cands, params, generated)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn sample_from_topk_candidates_forbid_ids(
    sampler: &mut crate::qwen4_sampler::TokenSampler,
    cands: &[(i32, f32)],
    params: &SamplingParams,
    generated: &[i32],
    forbidden: &[usize],
) -> Option<i32> {
    let filtered: Vec<(i32, f32)> = cands
        .iter()
        .copied()
        .filter(|&(id, _)| id >= 0 && !forbidden.contains(&(id as usize)))
        .collect();
    if filtered.is_empty() {
        return None;
    }
    Some(sample_from_topk_candidates(sampler, &filtered, params, generated))
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn sample_thinking_non_eos_logits(
    sampler: &mut crate::qwen4_sampler::TokenSampler,
    logits: &mut [f32],
    params: &SamplingParams,
    generated: &[i32],
    eos_ids: &[usize],
    think_close_id: Option<i32>,
) -> i32 {
    for &id in eos_ids {
        if let Some(l) = logits.get_mut(id) {
            *l = f32::NEG_INFINITY;
        }
    }
    let tok = sampler.sample(logits, params, generated);
    if tok >= 0
        && eos_ids.contains(&(tok as usize))
        && let Some(close) = think_close_id
    {
        return close;
    }
    tok
}

pub fn sample_from_topk_candidates(
    sampler: &mut crate::qwen4_sampler::TokenSampler,
    cands: &[(i32, f32)],
    params: &SamplingParams,
    generated: &[i32],
) -> i32 {
    if cands.is_empty() {
        return 0;
    }
    let logits: Vec<f32> = cands.iter().map(|c| c.1).collect();
    let compact_generated: Vec<i32> = generated
        .iter()
        .filter_map(|t| cands.iter().position(|c| c.0 == *t).map(|i| i as i32))
        .collect();
    let mut p = params.clone();
    if p.top_k == 0 || p.top_k > cands.len() {
        p.top_k = cands.len();
    }
    let idx = sampler.sample(&logits, &p, &compact_generated) as usize;
    cands[idx.min(cands.len() - 1)].0
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn concurrent_full_logits_rows(rows: &[DecodeRow<'_>]) -> Vec<usize> {
    rows.iter()
        .enumerate()
        .filter(|(_, r)| crate::qwen4_sampler::penalties_active(r.sampling, r.generated))
        .map(|(i, _)| i)
        .collect()
}

pub fn full_logits_row_spans(rows: &[usize]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for &r in rows {
        match spans.last_mut() {
            Some((first, n)) if *first / MAX_DECODE_BATCH == r / MAX_DECODE_BATCH => {
                *n = r - *first + 1;
            }
            _ => spans.push((r, 1)),
        }
    }
    spans
}

pub fn sample_full_logits_row(
    sampler: &mut crate::qwen4_sampler::TokenSampler,
    logits: &mut [f32],
    params: &SamplingParams,
    generated: &[i32],
    allowed_mask: Option<&[u32]>,
) -> i32 {
    if let Some(mask) = allowed_mask {
        for (id, logit) in logits.iter_mut().enumerate() {
            if !crate::json_grammar::mask_is_allowed(mask, id) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
    sampler.sample(logits, params, generated)
}

pub const CONCURRENT_FUSED_LMHEAD_ROWS: usize = 16;

pub fn concurrent_fused_lmhead_chunks(c: usize, wide: bool) -> Vec<(usize, usize)> {
    let width = if wide { CONCURRENT_FUSED_LMHEAD_ROWS } else { MAX_DECODE_BATCH };
    (0..c).step_by(width).map(|r0| (r0, (c - r0).min(width))).collect()
}

pub const CONCURRENT_TOPK_ROWS: usize = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;

pub const CONCURRENT_TOPK_READBACK_BYTES: usize = CONCURRENT_TOPK_ROWS * (32 * 8 + 4);

pub fn concurrent_sampled_readback_bytes(rows: usize) -> usize {
    rows * std::mem::size_of::<i32>()
}

#[cfg(any(feature = "cuda", test))]
pub fn concurrent_can_read_sampled_id(sampling: &SamplingParams, has_grammar: bool) -> bool {
    !has_grammar && can_use_gpu_greedy_argmax(sampling, true)
}

pub fn concurrent_topk_readback_spans(rows: usize) -> [(usize, usize); 3] {
    const PROBS_OFF: usize = CONCURRENT_TOPK_ROWS * 32 * 4;
    [(0, rows * 32 * 4), (PROBS_OFF, rows * 32 * 4), (2 * PROBS_OFF, rows * 4)]
}

pub fn concurrent_topk_readback_row(rb: &[u8], row: usize) -> Vec<(i32, f32)> {
    const K: usize = 32;
    let [(ids_off, _), (probs_off, _), (lens_off, _)] = concurrent_topk_readback_spans(0);
    let word = |off: usize| [rb[off], rb[off + 1], rb[off + 2], rb[off + 3]];
    let ids: Vec<i32> = (0..K).map(|j| i32::from_le_bytes(word(ids_off + (row * K + j) * 4))).collect();
    let probs: Vec<f32> = (0..K).map(|j| f32::from_le_bytes(word(probs_off + (row * K + j) * 4))).collect();
    let len = i32::from_le_bytes(word(lens_off + row * 4)).max(0) as usize;
    gpu_topk_probs_to_candidates(&ids, &probs, len)
}

pub fn concurrent_topk_reduce_sampling() -> SamplingParams {
    SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        logit_bias: Vec::new(),
        seed: 0,
    }
}

pub fn gpu_topk_probs_to_candidates(ids: &[i32], probs: &[f32], len: usize) -> Vec<(i32, f32)> {
    ids.iter()
        .zip(probs)
        .take(len.min(ids.len()))
        .filter(|(id, p)| **id >= 0 && p.is_finite() && **p > 0.0)
        .map(|(&id, &p)| (id, p.ln()))
        .collect()
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn concurrent_turn_trace(
    prefill: Option<&crate::telemetry::TurnTrace>,
    completion_tokens: usize,
    reasoning_tokens: usize,
    token_emit_ns: Vec<u64>,
) -> crate::telemetry::TurnTrace {
    crate::telemetry::TurnTrace {
        completion_tokens,
        reasoning_tokens,
        token_emit_ns,
        ..prefill.cloned().unwrap_or_default()
    }
}

pub type ConcurrentTokenFn = Box<dyn FnMut(i32, &str) -> bool + Send>;

pub struct ConcurrentJob {
    pub job_id: u64,
    pub input: GenerateInput,
    pub ext: GenerateRequestExt,
    pub on_token: ConcurrentTokenFn,
    pub on_done: Box<dyn FnOnce(anyhow::Result<GenerateSummary>) + Send>,
    pub stop_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub enqueued_at: std::time::Instant,
    pub needs_worker_detok: bool,
}

impl ConcurrentJob {
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.stop_flag.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub fn queue_wait_us(&self) -> u64 {
        self.enqueued_at.elapsed().as_micros() as u64
    }

    #[cfg(any(feature = "cuda", test))]
    fn zdr(&self) -> bool {
        self.ext.contract.as_ref().is_some_and(|c| c.zdr)
    }

    #[cfg(any(feature = "cuda", test))]
    pub(in crate::gpu_engine) fn private_short_text(&self) -> bool {
        self.ext.contract.as_ref().is_some_and(|c| c.zdr && c.cache_ttl_secs == 0)
            && self.can_yield_prefill()
    }

    #[cfg(any(feature = "cuda", test))]
    pub(in crate::gpu_engine) fn can_yield_prefill(&self) -> bool {
        self.input.max_tokens > 0
            && self.ext.contract.as_ref().is_none_or(|c| {
                c.tool.as_tool_id() == "generic" && c.schema_hints.is_none()
            })
            && resolve_static_prefix_policy(&self.ext).is_none_or(|(_, _, save)| !save)
            && self.ext.blind_cache_key.is_none()
            && self.ext.cache_turn.is_none()
            && !self.ext.final_turn
            && self.ext.tools_json.is_none()
            && self.input.tool_hint.is_none()
            && self.input.json_schema.is_none()
            && self.input.json_lookahead.is_none()
            && self.input.images.is_empty()
    }

    #[cfg(any(feature = "cuda", test))]
    fn finish_cancelled(self) {
        let summary = GenerateSummary {
            prompt_tokens: self.input.prompt_tokens.len(),
            finish_reason: "stop",
            queue_wait_us: self.queue_wait_us(),
            ..GenerateSummary::default()
        };
        (self.on_done)(Ok(summary));
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct SlotPrefillOutcome {
    pub tok0: Option<i32>,
    pub summary: GenerateSummary,
    pub rope_pos: i32,
}

#[cfg(any(feature = "cuda", test))]
impl SlotPrefillOutcome {
    pub(in crate::gpu_engine) fn can_handoff(&self, job: &ConcurrentJob) -> bool {
        self.tok0.is_some() && !job.is_cancelled()
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy)]
pub(crate) struct DecodeRow<'a> {
    pub slot: usize,
    pub token: i32,
    pub rope_pos: i32,
    pub kv_len: usize,
    pub page_table: &'a [u32],
    pub history: &'a [i32],
    pub generated: &'a [i32],
    pub sampling: &'a SamplingParams,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) const LONE_STRAGGLER_MIN_REMAINING: usize = 8;

#[cfg(any(feature = "cuda", test))]
pub(crate) fn should_promote_lone_straggler(
    live_len: usize,
    pending_len: usize,
    remaining_tokens: usize,
) -> bool {
    live_len == 1 && pending_len == 0 && remaining_tokens >= LONE_STRAGGLER_MIN_REMAINING
}

#[cfg(any(feature = "cuda", test))]
pub(crate) enum LoneSlotPromotion {
    Skipped(LiveConcurrentSlot),
    Finished {
        ls: LiveConcurrentSlot,
        reason: &'static str,
    },
    Preempted {
        ls: LiveConcurrentSlot,
        arriving: Box<ConcurrentJob>,
    },
    Failed {
        ls: LiveConcurrentSlot,
        err: String,
    },
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct SingleYieldSlot {
    pub slot: usize,
    pub page_table: Vec<u32>,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) enum SingleServeOutcome {
    Finished,
    Prefilling(Box<PendingBgPrefill>),
    Yielded { slot: usize, ls: Box<LiveConcurrentSlot> },
    YieldFailed { slot: usize },
}

#[cfg(any(feature = "cuda", test))]
pub(crate) enum BgPrefillStep {
    InProgress { next_cursor: usize },
    Finished(Box<SlotPrefillOutcome>),
}

#[cfg(any(feature = "cuda", test))]
pub(crate) trait ConcurrentSlotBackend {
    fn max_seq_len(&self) -> usize;
    fn service_control(&mut self) {}
    fn serve_single(&mut self, job: ConcurrentJob);
    fn serve_single_preemptible(
        &mut self,
        job: ConcurrentJob,
        _yield_gate: &mut dyn FnMut(usize) -> Option<SingleYieldSlot>,
    ) -> SingleServeOutcome {
        self.serve_single(job);
        SingleServeOutcome::Finished
    }
    fn prefill_slot(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome>;
    fn supports_batched_short_prefill(&self) -> bool {
        false
    }
    fn supports_private_short_prefill(&self) -> bool {
        false
    }
    fn supports_mixed_prefill_decode(&self) -> bool {
        false
    }
    fn is_unified_memory(&self) -> bool {
        true
    }
    fn prefill_slots_batched(
        &mut self,
        _slots: &[(usize, Vec<u32>)],
        _jobs: &mut [ConcurrentJob],
    ) -> Option<anyhow::Result<Vec<SlotPrefillOutcome>>> {
        None
    }
    fn supports_chunked_bg_prefill(&self, _job: &ConcurrentJob) -> bool {
        false
    }
    fn active_prefill_chunk(&self, decoding: usize, base_chunk: usize) -> usize {
        resolve_bg_prefill_chunk(decoding, base_chunk, None)
    }
    fn max_new_admits_per_tick(&self, _decoding: usize) -> usize {
        usize::MAX
    }
    fn chunked_prefill_cadence(
        &self,
        decoding: usize,
        _pending_long_count: usize,
        base_chunk: usize,
        _waited_ms: f64,
    ) -> (usize, usize) {
        (self.active_prefill_chunk(decoding, base_chunk), 1)
    }
    fn chunk_interactive_prompts(&self) -> bool {
        false
    }
    fn begin_bg_prefill(&mut self) {}
    fn step_bg_prefill_chunk(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
        _cursor: usize,
        _chunk_limit: usize,
    ) -> anyhow::Result<BgPrefillStep> {
        self.prefill_slot(slot, page_table, shared_prefix_rows, job)
            .map(|out| BgPrefillStep::Finished(Box::new(out)))
    }
    fn dual_stream_prefill_in_flight(&self) -> bool {
        false
    }
    fn try_launch_dual_stream_bg_prefill(
        &mut self,
        _slot: usize,
        _page_table: &[u32],
        _shared_prefix_rows: usize,
        _job: &mut ConcurrentJob,
        _cursor: usize,
        _active_decode: usize,
    ) -> Option<anyhow::Result<usize>> {
        None
    }
    fn poll_dual_stream_bg_prefill(&mut self, _force_wait: bool, _pending: Option<&PendingBgPrefill>) -> anyhow::Result<Option<usize>> {
        Ok(None)
    }
    fn publish_loop_shm_state(
        &self,
        _active_decode: usize,
        _kv_used_pages: usize,
        _kv_total_pages: usize,
    ) {
    }
    fn park_bg_prefill_to_slot(
        &mut self,
        _slot: usize,
        _page_table: &[u32],
        _prefilled_rows: usize,
        _shared_prefix_rows: usize,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn resume_bg_prefill_from_slot(
        &mut self,
        _slot: usize,
        _page_table: &[u32],
        _prefilled_rows: usize,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn estimated_cached_prefix_tokens(
        &mut self,
        sched: &ConcurrentScheduler,
        job: &ConcurrentJob,
    ) -> usize {
        if let Some(hint) = self.l1_prefix_hint(job)
            && sched.has_shared_prefix(hint.key)
        {
            return hint.tokens.min(job.input.prompt_tokens.len());
        }
        0
    }
    fn step_mixed_prefill_decode(
        &mut self,
        _bg: MixedPrefillArgs<'_>,
        _bg_job: &mut ConcurrentJob,
        _decode_rows: &[DecodeRow<'_>],
    ) -> Option<anyhow::Result<(Vec<i32>, BgPrefillStep)>> {
        None
    }
    fn step_mixed_short_prefill_decode(
        &mut self,
        _slots: &[(usize, Vec<u32>)],
        _jobs: &mut [ConcurrentJob],
        _decode_rows: &[DecodeRow<'_>],
    ) -> Option<anyhow::Result<(Vec<i32>, Vec<SlotPrefillOutcome>)>> {
        None
    }
    fn l1_prefix_hint(&mut self, _job: &ConcurrentJob) -> Option<L1PrefixHint> {
        None
    }
    fn auto_prefix_hint(&mut self, _job: &ConcurrentJob) -> Option<AutoPrefixHint> {
        None
    }
    fn take_deleted_prefix_runs(&mut self) -> Vec<(String, String)> {
        Vec::new()
    }
    fn auto_prefix_admitted(&self, _hint: &AutoPrefixHint) -> bool {
        true
    }
    fn now_ms(&mut self) -> f64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
    }
    fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>>;
    fn spec_lookahead(&self) -> usize {
        0
    }
    fn partition_spec_rows(&mut self, rows: &[DecodeRow<'_>], _k: usize) -> ConcurrentSpecPartition {
        ConcurrentSpecPartition {
            spec_indices: (0..rows.len()).collect(),
            plain_vetoes: Vec::new(),
            has_active_json_spec: false,
        }
    }
    fn record_plain_decode_step(&mut self, _tokens: usize) {}
    fn record_split_spec_tick(&mut self) {}
    fn record_spec_kv_veto(&mut self) {}
    fn set_forced_plain_slots(&mut self, _slots: &[usize]) {}
    fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
        self.decode_step(rows)
            .map(|toks| toks.into_iter().map(|t| vec![t]).collect())
    }
    fn token_text(&mut self, slot: usize, token: i32) -> String;
    fn on_token_committed(&mut self, _slot: usize, _token: i32) {}
    fn release_slot(&mut self, slot: usize);
    fn scrub_released_slot(&mut self, _slot: usize, _private_pages: &[u32], _zdr: bool) {}
    fn scrub_vram_on_release(&self) -> bool {
        false
    }
    fn scrub_single_stream(&mut self) {}
    fn think_ids(&self) -> (Option<i32>, Option<i32>);
    fn record_turn_trace(&mut self, trace: std::sync::Arc<crate::telemetry::TurnTrace>, zdr: bool);
    fn try_promote_lone_slot(
        &mut self,
        _slot: usize,
        _sched: &mut ConcurrentScheduler,
        ls: LiveConcurrentSlot,
        _poll_new_jobs: &mut dyn FnMut() -> Option<ConcurrentJob>,
    ) -> LoneSlotPromotion {
        LoneSlotPromotion::Skipped(ls)
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn rows_need_grammar_masks(
    slots: impl IntoIterator<Item = usize>,
    slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
) -> bool {
    slots.into_iter().any(|slot| {
        slot_grammars
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|g| !g.is_in_thinking())
    })
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn spec_rows_need_grammar_masks(
    slots: &[usize],
    drafts: &[i32],
    k: usize,
    slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
    eos_ids: &[usize],
) -> bool {
    let d_stride = k.saturating_sub(1);
    slots.iter().enumerate().any(|(ci, &slot)| {
        let Some(g) = slot_grammars.get(slot).and_then(Option::as_ref) else {
            return false;
        };
        if !g.is_in_thinking() {
            return true;
        }
        let close = g.think_close_id();
        let row_drafts = drafts.get(ci * d_stride..(ci + 1) * d_stride).unwrap_or(&[]);
        row_drafts
            .iter()
            .any(|&dtok| close == Some(dtok) || (dtok >= 0 && eos_ids.contains(&(dtok as usize))))
    })
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn spec_thinking_eos_rows(
    slots: &[usize],
    accepted: &[Vec<i32>],
    k: usize,
    slot_grammars: &[Option<crate::json_grammar::JsonGrammarState>],
    eos_ids: &[usize],
) -> Vec<(usize, usize)> {
    slots
        .iter()
        .enumerate()
        .filter_map(|(ci, &slot)| {
            let g = slot_grammars.get(slot).and_then(Option::as_ref)?;
            if !g.is_in_thinking() {
                return None;
            }
            let block = accepted.get(ci)?;
            let &last = block.last()?;
            let is_eos = last >= 0 && eos_ids.contains(&(last as usize));
            is_eos.then_some((ci, ci * k + (block.len() - 1)))
        })
        .collect()
}

#[cfg(feature = "cuda")]
pub(in crate::gpu_engine) fn mask_host_logits(
    gram: &crate::json_grammar::JsonGrammarState,
    vocab: &crate::json_grammar::GrammarVocab,
    logits: &mut [f32],
) {
    if gram.is_in_thinking() {
        for &id in &vocab.eos_ids {
            if let Some(logit) = logits.get_mut(id) {
                *logit = f32::NEG_INFINITY;
            }
        }
        return;
    }
    let mask = gram.build_token_mask(vocab);
    for (id, logit) in logits.iter_mut().enumerate() {
        if !crate::json_grammar::mask_is_allowed(&mask, id) {
            *logit = f32::NEG_INFINITY;
        }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn concurrent_job_priority(job: &ConcurrentJob) -> qwen4_cache::paged_slot_pool::SlotPriority {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    match job.ext.contract.as_ref().map(|c| c.priority).or(job.ext.priority) {
        Some(crate::tool_routing::RequestPriority::Background) => SlotPriority::Background,
        _ => SlotPriority::Interactive,
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn concurrent_admission_order(pending: &std::collections::VecDeque<ConcurrentJob>) -> Vec<usize> {
    let interactive = |j: &ConcurrentJob| {
        concurrent_job_priority(j) == qwen4_cache::paged_slot_pool::SlotPriority::Interactive
    };
    pending
        .iter()
        .filter(|j| interactive(j))
        .chain(pending.iter().filter(|j| !interactive(j)))
        .map(|j| j.input.prompt_tokens.len())
        .collect()
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MixedPrefillArgs<'a> {
    pub slot: usize,
    pub cursor: usize,
    pub chunk_limit: usize,
    pub page_table: &'a [u32],
    pub shared_rows: usize,
}

pub const MAX_LPM_COALESCE_STREAK: usize = 8;

pub fn plan_piggyback_prefill_tokens(
    decode_c: usize,
    remaining_prefill: usize,
    chunk_limit: usize,
    t_max: usize,
) -> usize {
    remaining_prefill
        .min(chunk_limit)
        .min(t_max.saturating_sub(decode_c))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn prefill_progress_intervals(previous: usize, ready: bool) -> usize {
    if ready { 0 } else { previous.saturating_add(1) }
}

pub fn piecewise_prefill_graph_bucket(b: usize) -> Option<usize> {
    match b {
        128 | 256 | 512 | 1024 => Some(b),
        _ => None,
    }
}

pub fn prompt_lpm_prefix_signature(tokens: &[i32]) -> Option<u64> {
    const PREFIX_WINDOW: usize = 128;
    if tokens.len() < PREFIX_WINDOW {
        return None;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in &tokens[..PREFIX_WINDOW] {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Some(h)
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::gpu_engine) struct LpmCoalesceState {
    pub(in crate::gpu_engine) last_prefix_sig: Option<u64>,
    pub(in crate::gpu_engine) streak: usize,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn take_next_concurrent_job_srpt_lpm(
    pending: &mut std::collections::VecDeque<ConcurrentJob>,
    short_limit: usize,
    waiting_since: &std::collections::HashMap<u64, f64>,
    now_ms: f64,
    lpm: LpmCoalesceState,
    cached_prefix_len: impl Fn(&ConcurrentJob) -> usize,
    runnable: impl Fn(&ConcurrentJob) -> bool,
) -> Option<ConcurrentJob> {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    let can_coalesce = lpm.last_prefix_sig.is_some() && lpm.streak < MAX_LPM_COALESCE_STREAK;
    let last_prefix_sig = lpm.last_prefix_sig;
    let pick_in_lane = |lane: SlotPriority| -> Option<usize> {
        let mut first_idx: Option<usize> = None;
        let mut best_short: Option<(usize, usize)> = None;
        let mut best_short_lpm: Option<(usize, usize)> = None;
        let mut best_long: Option<(usize, usize)> = None;
        let mut best_long_lpm: Option<(usize, usize)> = None;
        for (i, j) in pending.iter().enumerate() {
            if concurrent_job_priority(j) != lane || !runnable(j) {
                continue;
            }
            if first_idx.is_none() {
                first_idx = Some(i);
            }
            let uncached = j
                .input
                .prompt_tokens
                .len()
                .saturating_sub(cached_prefix_len(j));
            let matches_lpm = can_coalesce
                && prompt_lpm_prefix_signature(&j.input.prompt_tokens) == last_prefix_sig;
            if uncached <= short_limit {
                if best_short.is_none() {
                    best_short = Some((uncached, i));
                }
                if matches_lpm && best_short_lpm.is_none() {
                    best_short_lpm = Some((uncached, i));
                }
            } else {
                if best_long.is_none_or(|(best_u, _)| uncached < best_u) {
                    best_long = Some((uncached, i));
                }
                if matches_lpm && best_long_lpm.is_none_or(|(best_u, _)| uncached < best_u) {
                    best_long_lpm = Some((uncached, i));
                }
            }
        }
        let first = first_idx?;
        let oldest_waited = waiting_since
            .get(&pending[first].job_id)
            .map_or(0.0, |&t| now_ms - t);
        if oldest_waited >= 1_500.0 {
            return Some(first);
        }
        if let Some((_, idx)) = best_short_lpm.or(best_short) {
            return Some(idx);
        }
        if let Some((_, idx)) = best_long_lpm {
            return Some(idx);
        }
        best_long.map(|(_, idx)| idx).or(Some(first))
    };
    let idx = pick_in_lane(SlotPriority::Interactive)
        .or_else(|| pick_in_lane(SlotPriority::Background))?;
    pending.remove(idx)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn waits_for_chunked_prefill<B: ConcurrentSlotBackend>(
    backend: &B,
    bg: Option<&PendingBgPrefill>,
    job: &ConcurrentJob,
    decoding: usize,
    chunk: usize,
) -> bool {
    bg.is_some_and(|bg| {
        concurrent_job_priority(job) == qwen4_cache::paged_slot_pool::SlotPriority::Background
            || (bg.is_interactive
                && backend.chunk_interactive_prompts()
                && decoding > 0
                && job.input.prompt_tokens.len() > chunk
                && backend.supports_chunked_bg_prefill(job))
    })
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn pending_long_prompt_count(pending: &std::collections::VecDeque<ConcurrentJob>) -> usize {
    pending.iter().filter(|j| j.input.prompt_tokens.len() > 256).count()
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn take_next_concurrent_job(
    pending: &mut std::collections::VecDeque<ConcurrentJob>,
) -> Option<ConcurrentJob> {
    let idx = pending
        .iter()
        .position(|j| {
            concurrent_job_priority(j) == qwen4_cache::paged_slot_pool::SlotPriority::Interactive
        })
        .unwrap_or(0);
    pending.remove(idx)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct LiveConcurrentSlot {
    pub(in crate::gpu_engine) job: ConcurrentJob,
    pub(in crate::gpu_engine) next_token: i32,
    pub(in crate::gpu_engine) rope_pos: i32,
    pub(in crate::gpu_engine) history: Vec<i32>,
    pub(in crate::gpu_engine) generated: Vec<i32>,
    pub(in crate::gpu_engine) prefill: GenerateSummary,
    pub(in crate::gpu_engine) t_decode: std::time::Instant,
    pub(in crate::gpu_engine) prior_decode_ms: f64,
    pub(in crate::gpu_engine) decode_rounds: usize,
    pub(in crate::gpu_engine) verify_us: u64,
    pub(in crate::gpu_engine) queue_wait_us: u64,
    pub(in crate::gpu_engine) emit_ns: Vec<u64>,
    pub(in crate::gpu_engine) think: Option<ThinkingBudgetTracker>,
    pub(in crate::gpu_engine) last_text_ends_sentence: bool,
}

#[cfg(any(feature = "cuda", test))]
impl LiveConcurrentSlot {
    fn take_history(input: &mut GenerateInput, generated: &[i32]) -> Vec<i32> {
        input.pos_t = Vec::new();
        input.pos_h = Vec::new();
        input.pos_w = Vec::new();
        input.images = Vec::new();
        let mut history = std::mem::take(&mut input.prompt_tokens);
        let remaining = input.max_tokens.saturating_sub(generated.len()).min(8192);
        history.reserve_exact(generated.len() + remaining);
        history.extend_from_slice(generated);
        history
    }

    fn prompt(&self) -> &[i32] {
        &self.history[..self.history.len() - self.generated.len()]
    }

    pub(crate) fn resumed(
        mut job: ConcurrentJob,
        generated: Vec<i32>,
        rope_pos: i32,
        prefill: GenerateSummary,
        think_ids: (Option<i32>, Option<i32>),
    ) -> Self {
        let mut think = ThinkingBudgetTracker::new(
            &job.input.prompt_tokens,
            think_ids.0,
            think_ids.1,
            job.ext.thinking_budget_soft,
            job.ext.thinking_budget_hard,
        );
        if let Some(t) = think.as_mut() {
            t.sync(&generated);
        }
        let history = Self::take_history(&mut job.input, &generated);
        let prior_decode_ms = prefill.decode_ms;
        let decode_rounds = prefill.decode_stats.decode_rounds;
        let verify_us = prefill.decode_stats.verify_us;
        let queue_wait_us = prefill.queue_wait_us;
        Self {
            next_token: generated.last().copied().unwrap_or(0),
            emit_ns: Vec::with_capacity(job.input.max_tokens.saturating_sub(generated.len()).min(8192)),
            job,
            rope_pos,
            history,
            generated,
            prefill,
            t_decode: std::time::Instant::now(),
            prior_decode_ms,
            decode_rounds,
            verify_us,
            queue_wait_us,
            think,
            last_text_ends_sentence: false,
        }
    }

    pub(in crate::gpu_engine) fn admitted(mut job: ConcurrentJob, rope_pos: i32, prefill: GenerateSummary, think_ids: (Option<i32>, Option<i32>)) -> Self {
        let think = ThinkingBudgetTracker::new(
            &job.input.prompt_tokens,
            think_ids.0,
            think_ids.1,
            job.ext.thinking_budget_soft,
            job.ext.thinking_budget_hard,
        );
        let queue_wait_us = prefill.queue_wait_us;
        Self {
            history: Self::take_history(&mut job.input, &[]),
            emit_ns: Vec::with_capacity(job.input.max_tokens.min(8192)),
            job,
            next_token: 0,
            rope_pos,
            generated: Vec::new(),
            prefill,
            t_decode: std::time::Instant::now(),
            prior_decode_ms: 0.0,
            decode_rounds: 0,
            verify_us: 0,
            queue_wait_us,
            think,
            last_text_ends_sentence: false,
        }
    }

    pub(in crate::gpu_engine) fn enforce_thinking_budget(&mut self, sched: &mut ConcurrentScheduler, tok: i32) -> i32 {
        match self.think.as_ref() {
            Some(t) if t.should_close_think(self.last_text_ends_sentence) => {
                sched.record_thinking_closure();
                t.think_close()
            }
            _ => tok,
        }
    }

    pub(in crate::gpu_engine) fn zdr(&self) -> bool {
        self.job.zdr()
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn release_concurrent_slot<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    slot: usize,
    zdr: bool,
) {
    let shared_pages = sched.slot_shared_rows(slot) / qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    let private = sched
        .slot_state(slot)
        .map(|st| &st.page_table[shared_pages.min(st.page_table.len())..])
        .unwrap_or_default();
    backend.scrub_released_slot(slot, private, zdr);
    let _ = sched.release(slot);
    backend.release_slot(slot);
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn retire_single_stream_copy<B: ConcurrentSlotBackend>(backend: &mut B, zdr: bool) {
    if should_scrub_slot_vram(zdr, backend.scrub_vram_on_release()) {
        backend.scrub_single_stream();
    }
}

#[cfg(any(feature = "cuda", test))]
fn cancel_pending_prefill<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    slot: usize,
    parked: bool,
    job: ConcurrentJob,
) {
    if !parked {
        retire_single_stream_copy(backend, job.zdr());
    }
    release_concurrent_slot(backend, sched, slot, job.zdr());
    job.finish_cancelled();
}

#[cfg(any(feature = "cuda", test))]
fn reserve_single_prefill_slot(
    sched: &mut ConcurrentScheduler,
    job: (u64, qwen4_cache::paged_slot_pool::SlotPriority, usize, usize),
    arrived: &ConcurrentJob,
    short_limit: usize,
) -> Option<SingleYieldSlot> {
    use qwen4_cache::paged_slot_pool::{KV_PAGE_TOKENS, SlotPriority};
    let (id, priority, prompt_len, max_tokens) = job;
    let short_len = arrived.input.prompt_tokens.len();
    if priority != SlotPriority::Interactive
        || concurrent_job_priority(arrived) != SlotPriority::Interactive
        || arrived.is_cancelled()
        || arrived.input.max_tokens == 0
        || !(1..=short_limit).contains(&short_len)
        || short_len >= prompt_len
        || sched.capacity_slots().saturating_sub(sched.active_slots()) < 2
    {
        return None;
    }
    let long_pages = admission_kv_pages_needed(prompt_len.div_ceil(KV_PAGE_TOKENS), max_tokens);
    let short_pages = admission_kv_pages_needed(
        short_len.div_ceil(KV_PAGE_TOKENS), arrived.input.max_tokens,
    );
    if sched.free_kv_pages() < long_pages.saturating_add(short_pages) {
        return None;
    }
    let slot = sched.admit(id, priority, prompt_len, max_tokens).ok()?;
    let page_table = sched.slot_state(slot).expect("admitted slot").page_table.clone();
    Some(SingleYieldSlot { slot, page_table })
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn reserve_single_yield_slot(
    sched: &mut ConcurrentScheduler,
    job: (u64, qwen4_cache::paged_slot_pool::SlotPriority, usize, usize),
    generated: usize,
) -> Option<SingleYieldSlot> {
    let (job_id, priority, prompt_len, max_tokens) = job;
    if generated == 0 || generated >= max_tokens {
        return None;
    }
    let slot = sched.admit(job_id, priority, prompt_len, max_tokens).ok()?;
    let ok = sched.complete_prefill(slot, prompt_len).is_ok()
        && matches!(sched.record_decoded(slot, generated), Ok(false));
    let page_table = sched.slot_state(slot).map(|st| st.page_table.clone());
    match page_table {
        Some(page_table) if ok => Some(SingleYieldSlot { slot, page_table }),
        _ => {
            let _ = sched.release(slot);
            None
        }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn finish_concurrent_slot<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    slot: usize,
    ls: LiveConcurrentSlot,
    finish_reason: &'static str,
) {
    let zdr = ls.zdr();
    release_concurrent_slot(backend, sched, slot, zdr);
    let decode_ms = ls.prior_decode_ms + ls.t_decode.elapsed().as_secs_f64() * 1000.0;
    let (think_open, think_close) = backend.think_ids();
    let reasoning_tokens = count_reasoning_tokens(ls.prompt(), &ls.generated, think_open, think_close);
    let mut summary = ls.prefill;
    let decoded = ls.generated.len().saturating_sub(1);
    summary.completion_tokens = ls.generated.len();
    summary.finish_reason = finish_reason;
    summary.decode_ms = decode_ms;
    summary.decode_tps = if decode_ms > 0.0 {
        decoded as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    summary.queue_wait_us = summary.queue_wait_us.max(ls.queue_wait_us);
    summary.decode_stats.decode_rounds = ls.decode_rounds.max(summary.decode_stats.decode_rounds);
    summary.decode_stats.total_emitted = ls.generated.len();
    summary.decode_stats.verify_us = ls.verify_us.max(summary.decode_stats.verify_us);
    summary.reasoning_tokens = reasoning_tokens;
    let mut trace_obj = concurrent_turn_trace(
        summary.turn_trace.as_deref(),
        summary.completion_tokens,
        summary.reasoning_tokens,
        ls.emit_ns,
    );
    if trace_obj.gpu_rounds.is_empty() && ls.verify_us > 0 {
        trace_obj.gpu_rounds.push(crate::telemetry::GpuRoundStamp {
            tvb: 1,
            tve: 1 + ls.verify_us.saturating_mul(1_000),
            tdb: 0,
            tde: 0,
            p1: 0.0,
            margin: 0.0,
            ent: 0.0,
            round: 0,
        });
    }
    let trace = std::sync::Arc::new(trace_obj);
    backend.record_turn_trace(std::sync::Arc::clone(&trace), zdr);
    summary.turn_trace = Some(trace);
    (ls.job.on_done)(Ok(summary));
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn accept_concurrent_token<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    slot: usize,
    ls: &mut LiveConcurrentSlot,
    tok: i32,
) -> Option<&'static str> {
    use crate::qwen4_tokenizer::{ENDOFTEXT_ID, IM_END_ID};
    if tok == ENDOFTEXT_ID || tok == IM_END_ID {
        return Some("stop");
    }
    if ls.job.is_cancelled() {
        return Some("stop");
    }
    let need_text = ls.job.needs_worker_detok
        || ls
            .think
            .as_ref()
            .is_some_and(ThinkingBudgetTracker::needs_sentence_check_next);
    let text = if need_text {
        backend.token_text(slot, tok)
    } else {
        backend.on_token_committed(slot, tok);
        String::new()
    };
    ls.emit_ns.push(ls.t_decode.elapsed().as_nanos() as u64);
    ls.generated.push(tok);
    ls.history.push(tok);
    ls.next_token = tok;
    if let Some(t) = ls.think.as_mut() {
        t.observe(tok);
        if need_text {
            ls.last_text_ends_sentence = text_ends_sentence(&text);
        }
    }
    if !(ls.job.on_token)(tok, &text) || ls.job.is_cancelled() {
        return Some("stop");
    }
    match sched.record_decoded(slot, 1) {
        Ok(false) if ls.history.len() < backend.max_seq_len() => None,
        _ => Some("length"),
    }
}

#[cfg(any(feature = "cuda", test))]
struct PrefillReservation {
    slot: usize,
    shared_rows: usize,
    l1_hint: Option<L1PrefixHint>,
    auto_hint: Option<AutoPrefixHint>,
}

#[cfg(any(feature = "cuda", test))]
fn reserve_prefill_slot<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    job: &ConcurrentJob,
) -> Result<Option<PrefillReservation>, qwen4_cache::paged_slot_pool::SlotPoolError> {
    use qwen4_cache::paged_slot_pool::SlotPoolError;
    let now = release_stale_auto_prefixes(backend, sched);
    let l1_hint = backend.l1_prefix_hint(job);
    let auto_hint = if l1_hint.is_none() { backend.auto_prefix_hint(job) } else { None };
    while !job.is_cancelled() {
        match admit_with_prefix_hints(sched, job, l1_hint, auto_hint.as_ref(), now) {
            Ok(admission) => return Ok(Some(PrefillReservation {
                slot: admission.slot,
                shared_rows: admission.shared_rows,
                l1_hint,
                auto_hint,
            })),
            Err(SlotPoolError::OutOfKvPages { .. }) if sched.evict_lru_shared_prefix() => {}
            Err(SlotPoolError::OutOfSlots | SlotPoolError::OutOfSsmSlots | SlotPoolError::OutOfKvPages { .. }) => break,
            Err(err) => return Err(err),
        }
    }
    Ok(None)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn admit_concurrent_job<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    mut job: ConcurrentJob,
) -> Option<ConcurrentJob> {
    if job.is_cancelled() {
        job.finish_cancelled();
        return None;
    }
    let admitted_queue_wait_us = job.queue_wait_us();
    if job.input.max_tokens == 0 {
        backend.serve_single(job);
        return None;
    }
    let PrefillReservation { slot, shared_rows, l1_hint, auto_hint } =
        match reserve_prefill_slot(backend, sched, &job) {
            Ok(Some(res)) => res,
            Ok(None) => return Some(job),
            Err(err) => {
                (job.on_done)(Err(anyhow::anyhow!("admit slot: {err}")));
                return None;
            }
        };
    let page_table = sched.slot_state(slot).expect("admitted slot").page_table.as_slice();
    let zdr = job.zdr();
    let prefilled = backend.prefill_slot(slot, page_table, shared_rows, &mut job);
    retire_single_stream_copy(backend, zdr);
    let mut out = match prefilled {
        Ok(out) => out,
        Err(err) => {
            release_concurrent_slot(backend, sched, slot, zdr);
            (job.on_done)(Err(err));
            return None;
        }
    };
    out.summary.queue_wait_us = out.summary.queue_wait_us.max(admitted_queue_wait_us);
    finalize_admitted_slot(
        backend,
        sched,
        live,
        (slot, l1_hint, auto_hint),
        job,
        out,
    );
    None
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn release_stale_auto_prefixes<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
) -> std::time::Instant {
    let now = std::time::Instant::now();
    sched.release_stale_auto_prefixes(&backend.take_deleted_prefix_runs(), now);
    now
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn admit_with_prefix_hints(
    sched: &mut ConcurrentScheduler,
    job: &ConcurrentJob,
    l1_hint: Option<L1PrefixHint>,
    auto_hint: Option<&AutoPrefixHint>,
    now: std::time::Instant,
) -> Result<SharedPrefixAdmission, qwen4_cache::paged_slot_pool::SlotPoolError> {
    let (priority, prompt_len, max_tokens) =
        (concurrent_job_priority(job), job.input.prompt_tokens.len(), job.input.max_tokens);
    match (l1_hint, auto_hint) {
        (None, Some(auto)) => sched.admit_with_auto_prefix(job.job_id, priority, prompt_len, max_tokens, auto, now),
        (l1, _) => sched.admit_with_shared_prefix(job.job_id, priority, prompt_len, max_tokens, l1),
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn finalize_admitted_slot<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    slot_hints: (usize, Option<L1PrefixHint>, Option<AutoPrefixHint>),
    job: ConcurrentJob,
    out: SlotPrefillOutcome,
) {
    let (slot, l1_hint, auto_hint) = slot_hints;
    let zdr = job.zdr();
    if job.is_cancelled() {
        release_concurrent_slot(backend, sched, slot, zdr);
        job.finish_cancelled();
        return;
    }
    if let Err(err) = sched.complete_prefill(slot, job.input.prompt_tokens.len()) {
        release_concurrent_slot(backend, sched, slot, zdr);
        (job.on_done)(Err(anyhow::anyhow!("complete prefill: {err}")));
        return;
    }
    let Some(tok0) = out.tok0 else {
        release_concurrent_slot(backend, sched, slot, zdr);
        if let Some(ref trace) = out.summary.turn_trace {
            backend.record_turn_trace(std::sync::Arc::clone(trace), zdr);
        }
        (job.on_done)(Ok(out.summary));
        return;
    };
    if let Some(h) = l1_hint
        && let Err(err) = sched.pin_l1_prefix(slot, h)
    {
        tracing::warn!(slot, error = %err, "failed to pin the L1 prefix pages");
    }
    if let Some(h) = auto_hint
        && h.allow_pin
        && backend.auto_prefix_admitted(&h)
        && sched.free_kv_pages() >= AUTO_PREFIX_PIN_MIN_FREE_PAGES
        && let Err(err) = sched.pin_auto_prefix(slot, &h, std::time::Instant::now())
    {
        tracing::warn!(slot, error = %err, "failed to pin the system prefix pages");
    }
    let mut ls = LiveConcurrentSlot::admitted(job, out.rope_pos, out.summary, backend.think_ids());
    let tok0 = ls.enforce_thinking_budget(sched, tok0);
    let finished = accept_concurrent_token(backend, sched, slot, &mut ls, tok0);
    match finished {
        Some(reason) => finish_concurrent_slot(backend, sched, slot, ls, reason),
        None => {
            live.insert(slot, ls);
        }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct PendingBgPrefill {
    pub(in crate::gpu_engine) slot: usize,
    pub(in crate::gpu_engine) page_table: Vec<u32>,
    pub(in crate::gpu_engine) shared_rows: usize,
    pub(in crate::gpu_engine) l1_hint: Option<L1PrefixHint>,
    pub(in crate::gpu_engine) auto_hint: Option<AutoPrefixHint>,
    pub(in crate::gpu_engine) job: ConcurrentJob,
    pub(in crate::gpu_engine) cursor: usize,
    pub(in crate::gpu_engine) parked_in_slot: bool,
    pub(in crate::gpu_engine) is_interactive: bool,
    pub(in crate::gpu_engine) started_ms: f64,
    pub(in crate::gpu_engine) burst_mode: bool,
}

#[cfg(any(feature = "cuda", test))]
impl PendingBgPrefill {
    pub(in crate::gpu_engine) fn from_single(
        res: SingleYieldSlot,
        job: ConcurrentJob,
        cursor: usize,
        started_ms: f64,
    ) -> Box<Self> {
        Box::new(Self {
            slot: res.slot,
            page_table: res.page_table,
            shared_rows: 0,
            l1_hint: None,
            auto_hint: None,
            job,
            cursor,
            parked_in_slot: false,
            is_interactive: true,
            started_ms,
            burst_mode: false,
        })
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn short_prefill_slot_runs(
    slots: &[(usize, Vec<u32>)],
) -> impl Iterator<Item = (usize, usize)> + '_ {
    slots
        .chunk_by(|prev, next| prev.0.checked_add(1) == Some(next.0))
        .map(|run| (run[0].0, run.len() * CONCURRENT_SLOT_STATE_BYTES))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn resident_prefill_kv_ranges(
    rows: usize,
) -> Option<impl Iterator<Item = [std::ops::Range<usize>; 4]>> {
    if !(1..=MAX_BATCHED_SHORT_PROMPT_LEN).contains(&rows) {
        return None;
    }
    let values = rows * qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
    let scales = rows * qwen4_core::NUM_KV_HEADS * size_of::<f32>();
    let stride = 2 * (values + scales);
    if stride * qwen4_core::NUM_FULL_ATTENTION_LAYERS > CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES {
        return None;
    }
    Some((0..qwen4_core::NUM_FULL_ATTENTION_LAYERS).map(move |layer| {
        let base = layer * stride;
        let scale_base = base + 2 * values;
        [
            base..base + values,
            base + values..scale_base,
            scale_base..scale_base + scales,
            scale_base + scales..base + stride,
        ]
    }))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn reset_short_prefill_ring(
    job: &ConcurrentJob,
    coverage: &mut Dflash2Coverage,
    wipe: impl FnOnce() -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    coverage.reset();
    if job.zdr() {
        wipe()?;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn prefill_spare_slot<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    job: &mut ConcurrentJob,
) -> Option<(usize, anyhow::Result<SlotPrefillOutcome>)> {
    let len = job.input.prompt_tokens.len();
    if !(1..=MAX_BATCHED_SHORT_PROMPT_LEN).contains(&len)
        || !job.can_yield_prefill()
        || job.is_cancelled()
        || resolve_static_prefix_policy(&job.ext).is_some_and(|(_, ttl, _)| ttl > 0)
    {
        return None;
    }
    let queue_wait_us = job.queue_wait_us();
    let slot = sched.admit_with_shared_prefix(
        job.job_id, concurrent_job_priority(job), len, job.input.max_tokens, None,
    ).ok()?.slot;
    let pages = sched.slot_state(slot).expect("admitted slot").page_table.clone();
    let Some(result) = backend.prefill_slots_batched(&[(slot, pages)], std::slice::from_mut(job)) else {
        release_concurrent_slot(backend, sched, slot, job.zdr());
        return None;
    };
    let result = result.and_then(|mut rows| {
        if rows.len() != 1 {
            anyhow::bail!("expected one prompt in a spare slot, got {}", rows.len());
        }
        let mut out = rows.pop().expect("one outcome");
        out.summary.queue_wait_us = out.summary.queue_wait_us.max(queue_wait_us);
        Ok(out)
    });
    Some((slot, result))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn needs_bg_prefill_init(
    resident: Option<(usize, usize, usize)>,
    slot: usize,
    prompt_len: usize,
    expected_cursor: usize,
) -> anyhow::Result<bool> {
    let Some((id, len, cursor)) = resident else {
        return Ok(true);
    };
    anyhow::ensure!(
        id == slot && len == prompt_len && (expected_cursor == 0 || expected_cursor == cursor),
        "background prefill cursor does not match the active prompt"
    );
    Ok(false)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn start_chunked_bg_prefill<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    mut job: ConcurrentJob,
    (chunk_limit, burst_mode): (usize, bool),
) -> Result<Option<Box<PendingBgPrefill>>, Box<ConcurrentJob>> {
    if job.is_cancelled() {
        job.finish_cancelled();
        return Ok(None);
    }
    let PrefillReservation { slot, shared_rows, l1_hint, auto_hint } =
        match reserve_prefill_slot(backend, sched, &job) {
            Ok(Some(res)) => res,
            Ok(None) => return Err(Box::new(job)),
            Err(err) => {
                (job.on_done)(Err(anyhow::anyhow!("admit bg chunked slot: {err}")));
                return Ok(None);
            }
        };
    let page_table = sched.slot_state(slot).expect("admitted slot").page_table.as_slice();
    backend.begin_bg_prefill();
    let step = if !live.is_empty()
        && let Some(async_res) = backend.try_launch_dual_stream_bg_prefill(
            slot,
            page_table,
            shared_rows,
            &mut job,
            0,
            live.len(),
        )
    {
        async_res.map(|_| BgPrefillStep::InProgress { next_cursor: 0 })
    } else if job.is_cancelled() {
        cancel_pending_prefill(backend, sched, slot, false, job);
        return Ok(None);
    } else {
        let step = backend.step_bg_prefill_chunk(slot, page_table, shared_rows, &mut job, 0, chunk_limit);
        if let Ok(ref progress) = step {
            sched.record_chunked_prefill_chunk(matches!(progress, BgPrefillStep::InProgress { .. }));
        }
        step
    };
    match step {
        Ok(BgPrefillStep::InProgress { next_cursor }) => {
            let is_interactive =
                concurrent_job_priority(&job) == qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
            let started_ms = backend.now_ms();
            Ok(Some(Box::new(PendingBgPrefill {
                slot,
                page_table: sched.slot_state(slot).expect("admitted slot").page_table.clone(),
                shared_rows,
                l1_hint,
                auto_hint,
                job,
                cursor: next_cursor,
                parked_in_slot: false,
                is_interactive,
                started_ms,
                burst_mode,
            })))
        }
        Ok(BgPrefillStep::Finished(out)) => {
            retire_single_stream_copy(backend, job.zdr());
            finalize_admitted_slot(backend, sched, live, (slot, l1_hint, auto_hint), job, *out);
            Ok(None)
        }
        Err(err) => {
            let zdr = job.zdr();
            retire_single_stream_copy(backend, zdr);
            release_concurrent_slot(backend, sched, slot, zdr);
            (job.on_done)(Err(err));
            Ok(None)
        }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn concurrent_decode_tick<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
) {
    let _nvtx = crate::nvtx::range(c"scheduler_tick");
    let k = backend.spec_lookahead();
    let max_seq_len = backend.max_seq_len();
    let (mut kv_ready_slots, mut plain_slots) = (Vec::new(), Vec::new());
    for (&slot, ls) in live.iter() {
        let rows = (ls.history.len() + k).min(max_seq_len);
        let reserved = if k > 0 {
            sched.reserve_ahead(slot, rows).is_ok()
        } else {
            false
        };
        if reserved {
            kv_ready_slots.push(slot);
        } else {
            if k > 0 {
                backend.record_spec_kv_veto();
            }
            plain_slots.push(slot);
        }
    }
    let has_kv_veto = k > 0 && !plain_slots.is_empty();
    let mut spec_slots = Vec::new();
    let mut forced_plain_slots = Vec::new();
    if k > 0 && !kv_ready_slots.is_empty() {
        let kv_rows = decode_rows(sched, live, &kv_ready_slots);
        let probe_k = widest_concurrent_spec_k(kv_ready_slots.len(), ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS)
            .clamp(2, CONCURRENT_SPEC_K);
        let part = backend.partition_spec_rows(&kv_rows, probe_k);
        let mut low_acc_slots = Vec::new();
        let mut per_slot_anchor_slots = Vec::new();
        let mut hard_plain_slots = Vec::new();
        for (idx, veto) in part.plain_vetoes {
            match veto {
                SpecRowVeto::LowAcceptance => low_acc_slots.push(kv_ready_slots[idx]),
                SpecRowVeto::Sampling | SpecRowVeto::RingCoverage => {
                    per_slot_anchor_slots.push(kv_ready_slots[idx]);
                }
                SpecRowVeto::NoPool
                | SpecRowVeto::BatchBounds
                | SpecRowVeto::RowCap
                | SpecRowVeto::SeqLimit
                | SpecRowVeto::KvPages => {
                    hard_plain_slots.push(kv_ready_slots[idx]);
                }
            }
        }
        if has_kv_veto || !hard_plain_slots.is_empty() {
            for idx in part.spec_indices {
                let slot = kv_ready_slots[idx];
                forced_plain_slots.push(slot);
                plain_slots.push(slot);
            }
            plain_slots.extend(low_acc_slots);
            plain_slots.extend(per_slot_anchor_slots);
            plain_slots.extend(hard_plain_slots);
            plain_slots.sort_unstable();
        } else if part.spec_indices.is_empty() {
            if !low_acc_slots.is_empty() {
                sched.last_tick_was_spec = false;
            }
            plain_slots.extend(low_acc_slots);
            plain_slots.extend(per_slot_anchor_slots);
            plain_slots.sort_unstable();
        } else {
            let spec_mode = if low_acc_slots.is_empty() {
                true
            } else {
                choose_tick_spec_mode_with_grammar(
                    part.spec_indices.len(),
                    low_acc_slots.len(),
                    sched.last_tick_was_spec,
                    part.has_active_json_spec,
                )
            };
            sched.last_tick_was_spec = spec_mode;
            if !spec_mode {
                for idx in part.spec_indices {
                    plain_slots.push(kv_ready_slots[idx]);
                }
                plain_slots.extend(low_acc_slots);
                plain_slots.extend(per_slot_anchor_slots);
                plain_slots.sort_unstable();
            } else {
                for idx in part.spec_indices {
                    spec_slots.push(kv_ready_slots[idx]);
                }
                spec_slots.extend(low_acc_slots);
                spec_slots.extend(per_slot_anchor_slots);
                spec_slots.sort_unstable();
            }
        }
    } else if !has_kv_veto {
        spec_slots = kv_ready_slots;
    }
    if k > 0 && !plain_slots.is_empty() {
        sched.record_spec_fallback_tick();
    }
    if !spec_slots.is_empty() && !plain_slots.is_empty() {
        backend.record_split_spec_tick();
    }
    if !spec_slots.is_empty() {
        concurrent_decode_group(backend, sched, live, &spec_slots, k);
    }
    if !plain_slots.is_empty() {
        backend.record_plain_decode_step(plain_slots.len());
        backend.set_forced_plain_slots(&forced_plain_slots);
        concurrent_decode_group(backend, sched, live, &plain_slots, 1);
        backend.set_forced_plain_slots(&[]);
    }
}

#[cfg(any(feature = "cuda", test))]
fn decode_rows<'a>(
    sched: &'a ConcurrentScheduler,
    live: &'a std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    slots: &[usize],
) -> Vec<DecodeRow<'a>> {
    let mut rows = Vec::with_capacity(slots.len());
    for &slot in slots {
        if let Some(ls) = live.get(&slot) {
            rows.push(DecodeRow {
                slot,
                token: ls.next_token,
                rope_pos: ls.rope_pos,
                kv_len: ls.history.len(),
                page_table: sched.slot_state(slot).map_or(&[], |s| s.page_table.as_slice()),
                history: &ls.history,
                generated: &ls.generated,
                sampling: &ls.job.input.sampling,
            });
        }
    }
    rows
}

#[cfg(any(feature = "cuda", test))]
fn commit_decode_block<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    slot: usize,
    block: &[i32],
    step_us: u64,
) {
    let Some(ls) = live.get_mut(&slot) else { return };
    ls.decode_rounds += 1;
    ls.verify_us = ls.verify_us.saturating_add(step_us);
    for (i, &token) in block.iter().enumerate() {
        let token = if i + 1 == block.len() {
            ls.enforce_thinking_budget(sched, token)
        } else {
            token
        };
        ls.rope_pos += 1;
        if let Some(reason) = accept_concurrent_token(backend, sched, slot, ls, token) {
            let ls = live.remove(&slot).expect("finished live slot");
            finish_concurrent_slot(backend, sched, slot, ls, reason);
            return;
        }
    }
}

#[cfg(any(feature = "cuda", test))]
fn commit_plain_rows<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    slots: &[usize],
    tokens: &[i32],
    step_us: u64,
) {
    for (&slot, token) in slots.iter().zip(tokens) {
        commit_decode_block(backend, sched, live, slot, std::slice::from_ref(token), step_us);
    }
}

#[cfg(any(feature = "cuda", test))]
fn fail_decode_slots<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    slots: &[usize],
    err: &anyhow::Error,
) {
    for &slot in slots {
        if let Some(ls) = live.remove(&slot) {
            release_concurrent_slot(backend, sched, slot, ls.zdr());
            (ls.job.on_done)(Err(anyhow::anyhow!("concurrent decode step: {err:#}")));
        }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn concurrent_decode_group<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    slots: &[usize],
    max_block: usize,
) {
    enum Output {
        Plain(Vec<i32>),
        Speculative(Vec<Vec<i32>>),
    }

    let rows = decode_rows(sched, live, slots);
    let t_step_ms = backend.now_ms();
    let result = if max_block > 1 {
        backend.decode_spec_step(&rows).map(Output::Speculative)
    } else {
        backend.decode_step(&rows).map(Output::Plain)
    };
    let step_us = ((backend.now_ms() - t_step_ms).max(0.0) * 1000.0) as u64;
    let result = result.and_then(|out| {
        let count = match &out {
            Output::Plain(tokens) => tokens.len(),
            Output::Speculative(blocks) => {
                if let Some(bad) = blocks.iter().find(|b| !(1..=max_block).contains(&b.len())) {
                    anyhow::bail!("decode step returned {} tokens for one slot (1..={max_block})", bad.len());
                }
                blocks.len()
            }
        };
        if count != slots.len() {
            anyhow::bail!("decode step returned {count} rows for {} slots", slots.len());
        }
        Ok(out)
    });
    match result {
        Ok(Output::Plain(tokens)) => commit_plain_rows(backend, sched, live, slots, &tokens, step_us),
        Ok(Output::Speculative(blocks)) => {
            for (&slot, block) in slots.iter().zip(blocks) {
                commit_decode_block(backend, sched, live, slot, &block, step_us);
            }
        }
        Err(err) => fail_decode_slots(backend, sched, live, slots, &err),
    }
}

#[cfg(any(feature = "cuda", test))]
fn retire_cancelled_streams<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
) -> bool {
    let before = live.len();
    for (slot, ls) in live.extract_if(.., |_, ls| ls.job.is_cancelled()) {
        finish_concurrent_slot(backend, sched, slot, ls, "stop");
    }
    before != live.len()
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn run_concurrent_batch_with<B, F>(
    backend: &mut B,
    scheduler: Option<&mut ConcurrentScheduler>,
    initial_jobs: Vec<ConcurrentJob>,
    mut poll_new_jobs: F,
) where
    B: ConcurrentSlotBackend,
    F: FnMut() -> Option<ConcurrentJob>,
{
    let mut pending: std::collections::VecDeque<ConcurrentJob> = initial_jobs.into();
    let mut scheduler = scheduler;
    let mut live = std::collections::BTreeMap::new();
    let mut bg_prefill = None;
    while pending.len() <= 1 {
        if let Some(job) = poll_new_jobs() {
            pending.push_back(job);
            break;
        }
        if let Some(sched) = scheduler.as_deref()
            && pending.front().is_some_and(|j| {
                concurrent_job_priority(j) == qwen4_cache::paged_slot_pool::SlotPriority::Background
                    && j.input.max_tokens > 0
                    && j.input.prompt_tokens.len()
                        > resolve_bg_prefill_chunk(0, sched.prefill_chunk(), None)
                    && backend.supports_chunked_bg_prefill(j)
            })
        {
            break;
        }
        let Some(job) = pending.pop_front() else {
            return;
        };
        let Some(sched) = scheduler.as_deref_mut() else {
            backend.serve_single(job);
            return;
        };
        let reservation = (
            job.job_id,
            concurrent_job_priority(&job),
            job.input.prompt_tokens.len(),
            job.input.max_tokens,
        );
        let zdr = job.zdr();
        let mut arrived: Option<ConcurrentJob> = None;
        let short_limit = backend.active_prefill_chunk(1, sched.prefill_chunk());
        let outcome = {
            let mut gate = |generated: usize| {
                loop {
                    if arrived.is_none() {
                        arrived = poll_new_jobs();
                    }
                    if !arrived.as_ref()?.is_cancelled() {
                        break;
                    }
                    arrived.take().expect("cancelled arrival").finish_cancelled();
                }
                let next = arrived.as_ref()?;
                if generated == 0 {
                    reserve_single_prefill_slot(sched, reservation, next, short_limit)
                } else {
                    reserve_single_yield_slot(sched, reservation, generated)
                }
            };
            backend.serve_single_preemptible(job, &mut gate)
        };
        match outcome {
            SingleServeOutcome::Finished if arrived.is_none() => return,
            SingleServeOutcome::Finished => {}
            SingleServeOutcome::Prefilling(bg) => {
                sched.record_chunked_prefill_chunk(true);
                bg_prefill = Some(bg);
            }
            SingleServeOutcome::Yielded { slot, ls } => {
                retire_single_stream_copy(backend, zdr);
                live.insert(slot, *ls);
            }
            SingleServeOutcome::YieldFailed { slot } => {
                retire_single_stream_copy(backend, zdr);
                release_concurrent_slot(backend, sched, slot, zdr);
            }
        }
        pending.extend(arrived);
        if !live.is_empty() || bg_prefill.is_some() {
            break;
        }
    }

    let Some(sched) = scheduler else {
        loop {
            match take_next_concurrent_job(&mut pending) {
                Some(job) => backend.serve_single(job),
                None => match poll_new_jobs() {
                    Some(job) => pending.push_back(job),
                    None => return,
                },
            }
        }
    };

    let mut waiting_since: std::collections::HashMap<u64, f64> = std::collections::HashMap::new();
    let mut cached_prefix_hints: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::new();
    let mut cached_auto_prefix_hints: std::collections::HashMap<u64, bool> =
        std::collections::HashMap::new();
    let mut last_admitted_prefix_sig: Option<u64> = None;
    let mut lpm_coalesce_streak: usize = 0;
    let mut bg_decode_cooldown: usize = 0;
    let mut prefill_burst_active = false;
    let mut interactive_blocked = false;
    loop {
        if bg_prefill.as_ref().is_none_or(|b| b.parked_in_slot) {
            backend.service_control();
        }
        release_stale_auto_prefixes(backend, sched);
        while live.len() + pending.len() + usize::from(bg_prefill.is_some()) < sched.capacity_slots()
            && let Some(job) = poll_new_jobs()
        {
            pending.push_back(job);
            interactive_blocked = false;
        }
        if retire_cancelled_streams(backend, sched, &mut live) {
            interactive_blocked = false;
        }
        let mut i = 0;
        while i < pending.len() {
            if pending[i].is_cancelled() {
                let job = pending.remove(i).expect("pending index in range");
                waiting_since.remove(&job.job_id);
                cached_prefix_hints.remove(&job.job_id);
                cached_auto_prefix_hints.remove(&job.job_id);
                job.finish_cancelled();
            } else {
                i += 1;
            }
        }
        if !backend.dual_stream_prefill_in_flight()
            && bg_prefill.as_ref().is_some_and(|bg| bg.job.is_cancelled())
            && let Some(bg) = bg_prefill.take()
        {
            cancel_pending_prefill(backend, sched, bg.slot, bg.parked_in_slot, bg.job);
            bg_decode_cooldown = 0;
            interactive_blocked = false;
        }
        let may_prefill = bg_prefill.is_some() || !pending.is_empty();
        let pending_long_now = pending_long_prompt_count(&pending);
        if pending_long_now >= 2 || (bg_prefill.is_some() && pending_long_now >= 1) {
            prefill_burst_active = true;
        } else if bg_prefill.is_none() && pending_long_now == 0 {
            prefill_burst_active = false;
        }
        if prefill_burst_active
            && let Some(ref mut bg) = bg_prefill
            && !bg.burst_mode
        {
            bg.burst_mode = true;
            bg_decode_cooldown = 0;
        }
        let now = backend.now_ms();
        for job in &pending {
            waiting_since.entry(job.job_id).or_insert(now);
        }
        let active_chunk_now = backend.active_prefill_chunk(live.len(), sched.prefill_chunk());
        let bg_is_interactive = bg_prefill.as_ref().is_some_and(|b| b.is_interactive);
        let has_interactive_waiting = pending.iter().any(|j| {
            concurrent_job_priority(j) == qwen4_cache::paged_slot_pool::SlotPriority::Interactive
                && (!bg_is_interactive
                    || j.input.prompt_tokens.len() <= active_chunk_now
                    || !backend.supports_chunked_bg_prefill(j))
        });
        let interactive_can_preempt = has_interactive_waiting && !interactive_blocked;
        let mut ran_bg_chunk_this_tick = false;
        if interactive_can_preempt
            && !backend.dual_stream_prefill_in_flight()
            && let Some(ref mut bg) = bg_prefill
            && !bg.parked_in_slot
        {
            if live.is_empty()
                && pending.len() == 1
                && bg.cursor > 0
                && bg.job.can_yield_prefill()
                && backend.supports_private_short_prefill()
                && let Some((slot, result)) = prefill_spare_slot(backend, sched, &mut pending[0])
            {
                let job = pending.pop_front().expect("short prompt");
                waiting_since.remove(&job.job_id);
                cached_prefix_hints.remove(&job.job_id);
                cached_auto_prefix_hints.remove(&job.job_id);
                match result {
                    Ok(out) => {
                        sched.record_chunked_prefill_preemption();
                        sched.record_interleaved_admissions(1);
                        finalize_admitted_slot(backend, sched, &mut live, (slot, None, None), job, out);
                    }
                    Err(err) => {
                        let bg = bg_prefill.take().expect("resident prompt");
                        let zdr = bg.job.zdr();
                        retire_single_stream_copy(backend, zdr || job.zdr());
                        release_concurrent_slot(backend, sched, slot, job.zdr());
                        release_concurrent_slot(backend, sched, bg.slot, zdr);
                        (job.on_done)(Err(anyhow::anyhow!("spare slot prefill: {err:#}")));
                        (bg.job.on_done)(Err(err));
                    }
                }
                ran_bg_chunk_this_tick = true;
            } else {
                let pages = bg.cursor.div_ceil(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS);
                let parked = backend.park_bg_prefill_to_slot(
                    bg.slot, &bg.page_table[..pages], bg.cursor, bg.shared_rows,
                );
                retire_single_stream_copy(backend, bg.job.zdr());
                match parked {
                    Ok(()) => {
                        bg.parked_in_slot = true;
                        sched.record_chunked_prefill_preemption();
                    }
                    Err(err) => {
                        let bg = bg_prefill.take().expect("bg present");
                        let zdr = bg.job.zdr();
                        release_concurrent_slot(backend, sched, bg.slot, zdr);
                        (bg.job.on_done)(Err(err));
                        interactive_blocked = false;
                        if pending_long_prompt_count(&pending) == 0 {
                            prefill_burst_active = false;
                        }
                    }
                }
            }
        }

        let mut decoded_via_mixed_this_tick = false;
        if backend.dual_stream_prefill_in_flight() {
            match backend.poll_dual_stream_bg_prefill(live.is_empty(), bg_prefill.as_deref()) {
                Ok(Some(next_cursor)) => {
                    if let Some(bg) = bg_prefill.as_mut() {
                        bg.cursor = next_cursor;
                    }
                    sched.record_chunked_prefill_chunk(true);
                    bg_decode_cooldown = 0;
                    if interactive_can_preempt
                        && bg_prefill.as_ref().is_some_and(|bg| !bg.parked_in_slot)
                    {
                        ran_bg_chunk_this_tick = true;
                    }
                }
                Ok(None) => {
                    ran_bg_chunk_this_tick = true;
                }
                Err(err) => {
                    if let Some(bg) = bg_prefill.take() {
                        bg_decode_cooldown = 0;
                        if pending_long_prompt_count(&pending) == 0 {
                            prefill_burst_active = false;
                        }
                        let zdr = bg.job.zdr();
                        retire_single_stream_copy(backend, zdr);
                        release_concurrent_slot(backend, sched, bg.slot, zdr);
                        (bg.job.on_done)(Err(err));
                        interactive_blocked = false;
                    }
                }
            }
        }
        let bg_ready_this_tick = if live.is_empty() || bg_decode_cooldown == 0 {
            true
        } else {
            bg_decode_cooldown -= 1;
            false
        };
        if !ran_bg_chunk_this_tick
            && !interactive_can_preempt
            && bg_ready_this_tick
            && let Some(mut bg) = bg_prefill.take()
        {
            if bg.job.is_cancelled() {
                bg_decode_cooldown = 0;
                if pending_long_prompt_count(&pending) == 0 {
                    prefill_burst_active = false;
                }
                cancel_pending_prefill(backend, sched, bg.slot, bg.parked_in_slot, bg.job);
                interactive_blocked = false;
            } else {
            let decoding = live.len();
            let effective_pending_long =
                pending_long_prompt_count(&pending).max(usize::from(bg.burst_mode));
            let (chunk_limit, decode_stride) = backend.chunked_prefill_cadence(
                decoding,
                effective_pending_long,
                sched.prefill_chunk(),
                (now - bg.started_ms).max(0.0),
            );
            let t0 = backend.now_ms();
            let resume_res = if bg.parked_in_slot {
                backend
                    .resume_bg_prefill_from_slot(bg.slot, &bg.page_table, bg.cursor)
                    .map(|()| {
                        bg.parked_in_slot = false;
                    })
            } else {
                Ok(())
            };
            if resume_res.is_ok()
                && decoding > 0
                && let Some(async_res) = backend.try_launch_dual_stream_bg_prefill(
                    bg.slot,
                    &bg.page_table,
                    bg.shared_rows,
                    &mut bg.job,
                    bg.cursor,
                    decoding,
                )
            {
                match async_res {
                    Ok(_) => {
                        ran_bg_chunk_this_tick = true;
                        bg_prefill = Some(bg);
                    }
                    Err(err) => {
                        bg_decode_cooldown = 0;
                        if pending_long_prompt_count(&pending) == 0 {
                            prefill_burst_active = false;
                        }
                        let zdr = bg.job.zdr();
                        retire_single_stream_copy(backend, zdr);
                        release_concurrent_slot(backend, sched, bg.slot, zdr);
                        (bg.job.on_done)(Err(err));
                        interactive_blocked = false;
                    }
                }
            } else if bg.job.is_cancelled() {
                bg_decode_cooldown = 0;
                interactive_blocked = false;
                cancel_pending_prefill(backend, sched, bg.slot, bg.parked_in_slot, bg.job);
            } else {
            let remaining_prefill = bg.job.input.prompt_tokens.len().saturating_sub(bg.cursor);
            let unified_mem = backend.is_unified_memory();
            let t_max = mixed_prefill_t_max_for_hw(
                sched.prefill_chunk(),
                bg.burst_mode,
                unified_mem,
            );
            let piggyback_p = plan_mixed_prefill_tokens_for_hw(
                decoding,
                remaining_prefill,
                chunk_limit,
                t_max,
                bg.burst_mode,
                unified_mem,
            );
            let mixed_attempt = if resume_res.is_ok() && piggyback_p > 0 {
                let decode_slots: Vec<usize> = live.keys().copied().collect();
                let decode_rows = decode_rows(sched, &live, &decode_slots);
                let mixed_args = MixedPrefillArgs {
                    slot: bg.slot,
                    cursor: bg.cursor,
                    chunk_limit: piggyback_p,
                    page_table: bg.page_table.as_slice(),
                    shared_rows: bg.shared_rows,
                };
                let mixed_res = backend.step_mixed_prefill_decode(mixed_args, &mut bg.job, &decode_rows);
                drop(decode_rows);
                mixed_res.map(|res| (decode_slots, res))
            } else {
                None
            };
            let step_res = match mixed_attempt {
                Some((decode_slots, Ok((decode_toks, bg_step)))) => {
                    if decode_toks.len() != decode_slots.len() {
                        let err = anyhow::anyhow!(
                            "mixed prefill/decode returned {} tokens for {} slots",
                            decode_toks.len(),
                            decode_slots.len()
                        );
                        fail_decode_slots(backend, sched, &mut live, &decode_slots, &err);
                        Err(err)
                    } else {
                        let step_ms = (backend.now_ms() - t0).max(0.0);
                        let step_us = (step_ms * 1000.0) as u64;
                        let before_live = live.len();
                        backend.record_plain_decode_step(decode_slots.len());
                        commit_plain_rows(backend, sched, &mut live, &decode_slots, &decode_toks, step_us);
                        if live.len() < before_live {
                            interactive_blocked = false;
                        }
                        sched.record_decode_tick(step_ms);
                        decoded_via_mixed_this_tick = true;
                        Ok(bg_step)
                    }
                }
                Some((decode_slots, Err(err))) => {
                    fail_decode_slots(backend, sched, &mut live, &decode_slots, &err);
                    Err(err)
                }
                None => resume_res.and_then(|()| {
                    let eff_chunk = if decoding > 0 && backend.supports_mixed_prefill_decode() {
                        chunk_limit.min(mixed_prefill_t_max_for_hw(
                            sched.prefill_chunk(),
                            bg.burst_mode,
                            backend.is_unified_memory(),
                        ))
                    } else {
                        chunk_limit
                    };
                    backend.step_bg_prefill_chunk(
                        bg.slot,
                        &bg.page_table,
                        bg.shared_rows,
                        &mut bg.job,
                        bg.cursor,
                        eff_chunk,
                    )
                }),
            };
            if decoding > 0 && !decoded_via_mixed_this_tick {
                let ms = backend.now_ms() - t0;
                sched.record_decode_stall(ms);
            }
            ran_bg_chunk_this_tick = true;
            match step_res {
                Ok(BgPrefillStep::InProgress { next_cursor }) => {
                    bg.cursor = next_cursor;
                    sched.record_chunked_prefill_chunk(true);
                    bg_decode_cooldown = if decoded_via_mixed_this_tick {
                        mixed_prefill_decode_cooldown(decoding)
                    } else {
                        decode_stride.saturating_sub(1)
                    };
                    bg_prefill = Some(bg);
                }
                Ok(BgPrefillStep::Finished(out)) => {
                    sched.record_chunked_prefill_chunk(false);
                    bg_decode_cooldown = 0;
                    interactive_blocked = false;
                    if pending_long_prompt_count(&pending) == 0 {
                        prefill_burst_active = false;
                    }
                    retire_single_stream_copy(backend, bg.job.zdr());
                    finalize_admitted_slot(
                        backend,
                        sched,
                        &mut live,
                        (bg.slot, bg.l1_hint, bg.auto_hint),
                        bg.job,
                        *out,
                    );
                }
                Err(err) => {
                    bg_decode_cooldown = 0;
                    if pending_long_prompt_count(&pending) == 0 {
                        prefill_burst_active = false;
                    }
                    let zdr = bg.job.zdr();
                    retire_single_stream_copy(backend, zdr);
                    release_concurrent_slot(backend, sched, bg.slot, zdr);
                    (bg.job.on_done)(Err(err));
                    interactive_blocked = false;
                }
            }
            }
            }
        }

        if !ran_bg_chunk_this_tick {
            let decoding_at_start = live.len();
            let mut batched_admitted_this_tick = false;
            let mixed = decoding_at_start > 0 && backend.supports_mixed_prefill_decode();
            let batched = pending.len() >= 2 && backend.supports_batched_short_prefill();
            if !pending.is_empty()
                && (mixed || batched)
                && bg_prefill.as_ref().is_none_or(|bg| bg.parked_in_slot)
            {
                let private = backend.supports_private_short_prefill()
                    && pending.front().is_some_and(ConcurrentJob::private_short_text);
                let pending_meta: Vec<_> = pending.iter().map(|j| {
                    let len = j.input.prompt_tokens.len();
                    let ok = !j.is_cancelled()
                        && j.input.max_tokens > 0
                        && j.input.images.is_empty()
                        && len <= MAX_BATCHED_SHORT_PROMPT_LEN
                        && if private {
                            j.private_short_text()
                        } else {
                            j.ext.contract.is_none()
                                && j.ext.blind_cache_key.is_none()
                                && backend.l1_prefix_hint(j).is_none()
                                && !*cached_auto_prefix_hints
                                    .entry(j.job_id)
                                    .or_insert_with(|| backend.auto_prefix_hint(j).is_some())
                                && *cached_prefix_hints
                                    .entry(j.job_id)
                                    .or_insert_with(|| backend.estimated_cached_prefix_tokens(sched, j))
                                    == 0
                        };
                    (len, ok)
                }).collect();
                let burst = prefill_burst_active || pending_long_prompt_count(&pending) > 0;
                let mut max_tot = batched_short_prefill_max_tot_for_ramp(
                    decoding_at_start,
                    sched.prefill_chunk(),
                    burst,
                    pending.len(),
                );
                if private && decoding_at_start > 0 {
                    max_tot = active_chunk_now.min(sched.prefill_chunk());
                }
                for with_decode in [true, false] {
                    let mut picked = if with_decode && mixed {
                        let cap = if private {
                            max_tot
                        } else {
                            max_tot.min(mixed_short_prefill_cap_for_ramp(
                                decoding_at_start, burst, pending.len(),
                            ))
                        };
                        select_mixed_short_prefill_indices(
                            &pending_meta, decoding_at_start, MAX_BATCHED_SHORT_PREFILL,
                            MAX_BATCHED_SHORT_PROMPT_LEN, cap,
                        )
                    } else if !with_decode && batched {
                        select_batched_short_prefill_indices(
                            &pending_meta, decoding_at_start, MAX_BATCHED_SHORT_PREFILL,
                            MAX_BATCHED_SHORT_PROMPT_LEN, max_tot,
                        )
                    } else {
                        continue;
                    };
                    picked.retain(|&idx| !pending[idx].is_cancelled());
                    if picked.is_empty() || (!with_decode && picked.len() < 2) {
                        continue;
                    }
                    let mut slots = Vec::with_capacity(picked.len());
                    for &idx in &picked {
                        let job = &pending[idx];
                        let Ok(admission) = sched.admit_with_shared_prefix(
                            job.job_id, concurrent_job_priority(job),
                            job.input.prompt_tokens.len(), job.input.max_tokens, None,
                        ) else { break };
                        let slot = admission.slot;
                        let pages = sched.slot_state(slot).expect("admitted slot").page_table.clone();
                        slots.push((slot, pages));
                    }
                    if slots.is_empty() || (!with_decode && slots.len() < 2) {
                        for (slot, _) in slots {
                            let _ = sched.release(slot);
                        }
                        continue;
                    }
                    let selected = &picked[..slots.len()];
                    let mut jobs: Vec<_> = selected.iter().rev()
                        .map(|&idx| pending.remove(idx).expect("selected pending request"))
                        .collect();
                    jobs.reverse();
                    let waits: Vec<_> = jobs.iter().map(ConcurrentJob::queue_wait_us).collect();
                    let mut decode_slots = Vec::new();
                    let t0 = backend.now_ms();
                    let result = if with_decode {
                        decode_slots.extend(live.keys().copied());
                        let rows = decode_rows(sched, &live, &decode_slots);
                        backend.step_mixed_short_prefill_decode(&slots, &mut jobs, &rows)
                    } else {
                        backend.prefill_slots_batched(&slots, &mut jobs)
                            .map(|result| result.map(|out| (Vec::new(), out)))
                    };
                    let Some(result) = result else {
                        for ((slot, _), (job, &idx)) in slots.into_iter().zip(jobs.into_iter().zip(selected)) {
                            release_concurrent_slot(backend, sched, slot, private);
                            pending.insert(idx, job);
                        }
                        continue;
                    };
                    let elapsed = (backend.now_ms() - t0).max(0.0);
                    let validated = result.and_then(|(tokens, outcomes)| {
                        if tokens.len() != decode_slots.len() || outcomes.len() != jobs.len() {
                            anyhow::bail!(
                                "batched prefill returned {} of {} decode rows and {} of {} prompt rows",
                                tokens.len(), decode_slots.len(), outcomes.len(), jobs.len()
                            );
                        }
                        Ok((tokens, outcomes))
                    });
                    batched_admitted_this_tick = true;
                    for job in &jobs {
                        waiting_since.remove(&job.job_id);
                        cached_prefix_hints.remove(&job.job_id);
                        cached_auto_prefix_hints.remove(&job.job_id);
                    }
                    match validated {
                        Ok((tokens, outcomes)) => {
                            if with_decode {
                                backend.record_plain_decode_step(decode_slots.len());
                                commit_plain_rows(
                                    backend, sched, &mut live, &decode_slots, &tokens,
                                    (elapsed * 1000.0) as u64,
                                );
                                if live.len() < decoding_at_start {
                                    interactive_blocked = false;
                                }
                                sched.record_decode_tick(elapsed);
                                decoded_via_mixed_this_tick = true;
                            } else if decoding_at_start > 0 {
                                sched.record_decode_stall(elapsed);
                            }
                            retire_single_stream_copy(backend, private);
                            sched.record_interleaved_admissions(jobs.len());
                            for (((slot, _), mut out), (job, wait)) in slots
                                .into_iter().zip(outcomes).zip(jobs.into_iter().zip(waits))
                            {
                                out.summary.queue_wait_us = out.summary.queue_wait_us.max(wait);
                                finalize_admitted_slot(
                                    backend, sched, &mut live, (slot, None, None), job, out,
                                );
                            }
                        }
                        Err(err) => {
                            retire_single_stream_copy(backend, private);
                            fail_decode_slots(backend, sched, &mut live, &decode_slots, &err);
                            for ((slot, _), job) in slots.into_iter().zip(jobs) {
                                release_concurrent_slot(backend, sched, slot, private);
                                (job.on_done)(Err(anyhow::anyhow!("batched short prefill: {err:#}")));
                            }
                            interactive_blocked = false;
                        }
                    }
                    break;
                }
            }
            if !batched_admitted_this_tick {
            let order = concurrent_admission_order(&pending);
            let admit_limit = if decoding_at_start >= 2 {
                backend.active_prefill_chunk(decoding_at_start, sched.prefill_chunk())
            } else {
                sched.prefill_chunk()
            };
            let budget = sched
                .admit_chunked_prefill_budget_with_limit(decoding_at_start, &order, admit_limit)
                .min(backend.max_new_admits_per_tick(decoding_at_start));
            let mut background_admitted = 0usize;
            for _ in 0..budget.max(1) {
                let decoding = live.len();
                if decoding_at_start == 0 && decoding > 0 {
                    break;
                }
                let bg_chunk = backend.active_prefill_chunk(decoding, sched.prefill_chunk());
                let short_limit = resolve_short_admission_limit(decoding, prefill_burst_active, sched.prefill_chunk(), bg_chunk, backend.supports_mixed_prefill_decode());
                for j in &pending {
                    cached_prefix_hints
                        .entry(j.job_id)
                        .or_insert_with(|| backend.estimated_cached_prefix_tokens(sched, j));
                }
                let Some(job) = take_next_concurrent_job_srpt_lpm(
                    &mut pending,
                    short_limit,
                    &waiting_since,
                    now,
                    LpmCoalesceState {
                        last_prefix_sig: last_admitted_prefix_sig,
                        streak: lpm_coalesce_streak,
                    },
                    |j| cached_prefix_hints.get(&j.job_id).copied().unwrap_or(0),
                    |j| !waits_for_chunked_prefill(&*backend, bg_prefill.as_deref(), j, decoding, bg_chunk),
                ) else {
                    break;
                };
                let picked_prefix_sig = prompt_lpm_prefix_signature(&job.input.prompt_tokens);
                let priority = concurrent_job_priority(&job);
                let chunk_interactive = backend.chunk_interactive_prompts();
                if decoding > 0 {
                    let waited = waiting_since.get(&job.job_id).map_or(0.0, |&t| now - t);
                    if !stall_budget_admits(priority, sched.recent_stall_share(), waited, background_admitted) {
                        pending.push_front(job);
                        break;
                    }
                    if priority == qwen4_cache::paged_slot_pool::SlotPriority::Background {
                        background_admitted += 1;
                    }
                }
                let job_id = job.job_id;
                let record_lpm_admit = |last_sig: &mut Option<u64>, streak: &mut usize| {
                    if picked_prefix_sig.is_some() && picked_prefix_sig == *last_sig {
                        *streak = streak.saturating_add(1);
                    } else {
                        *last_sig = picked_prefix_sig;
                        *streak = usize::from(picked_prefix_sig.is_some());
                    }
                };
                let needs_chunking = (chunk_interactive && decoding > 0)
                    || priority == qwen4_cache::paged_slot_pool::SlotPriority::Background;
                let rejected = if bg_prefill.is_none()
                    && needs_chunking
                    && job.input.max_tokens > 0
                    && job.input.prompt_tokens.len() > bg_chunk
                    && backend.supports_chunked_bg_prefill(&job)
                {
                    let pending_after_pop = pending_long_prompt_count(&pending);
                    let burst_mode = prefill_burst_active || pending_after_pop >= 1;
                    let effective_pending_long = pending_after_pop.max(usize::from(burst_mode));
                    let (cadence_chunk, decode_stride) = backend.chunked_prefill_cadence(
                        decoding,
                        effective_pending_long,
                        sched.prefill_chunk(),
                        0.0,
                    );
                    let first_chunk = resolve_bg_first_chunk(decoding, backend.supports_mixed_prefill_decode(), cadence_chunk);
                    let t0 = backend.now_ms();
                    let started = start_chunked_bg_prefill(
                        backend,
                        sched,
                        &mut live,
                        job,
                        (first_chunk, burst_mode),
                    );
                    let ms = backend.now_ms() - t0;
                    if first_chunk > 0 && decoding > 0 {
                        sched.record_decode_stall(ms);
                    }
                    match started {
                        Ok(Some(pending_bg)) => {
                            waiting_since.remove(&job_id);
                            cached_prefix_hints.remove(&job_id);
                            cached_auto_prefix_hints.remove(&job_id);
                            record_lpm_admit(&mut last_admitted_prefix_sig, &mut lpm_coalesce_streak);
                            sched.record_interleaved_admissions(1);
                            bg_decode_cooldown = if first_chunk == 0 {
                                0
                            } else {
                                decode_stride.saturating_sub(1)
                            };
                            bg_prefill = Some(pending_bg);
                            if first_chunk == 0 && !backend.dual_stream_prefill_in_flight() {
                                decoded_via_mixed_this_tick = true;
                            }
                            break;
                        }
                        Ok(None) => {
                            waiting_since.remove(&job_id);
                            cached_prefix_hints.remove(&job_id);
                            cached_auto_prefix_hints.remove(&job_id);
                            record_lpm_admit(&mut last_admitted_prefix_sig, &mut lpm_coalesce_streak);
                            sched.record_interleaved_admissions(1);
                            continue;
                        }
                        Err(job) => Some(*job),
                    }
                } else {
                    let t0 = backend.now_ms();
                    let rejected = admit_concurrent_job(backend, sched, &mut live, job);
                    if decoding > 0 {
                        let ms = backend.now_ms() - t0;
                        sched.record_decode_stall(ms);
                    }
                    rejected
                };
                match rejected {
                    None => {
                        waiting_since.remove(&job_id);
                        cached_prefix_hints.remove(&job_id);
                        cached_auto_prefix_hints.remove(&job_id);
                        record_lpm_admit(&mut last_admitted_prefix_sig, &mut lpm_coalesce_streak);
                        if decoding > 0 {
                            sched.record_interleaved_admissions(1);
                        }
                    }
                    Some(job) => {
                        if job.is_cancelled() {
                            waiting_since.remove(&job_id);
                            cached_prefix_hints.remove(&job_id);
                            cached_auto_prefix_hints.remove(&job_id);
                            job.finish_cancelled();
                            continue;
                        }
                        if live.is_empty() && bg_prefill.is_none() {
                            waiting_since.remove(&job_id);
                            cached_prefix_hints.remove(&job_id);
                            cached_auto_prefix_hints.remove(&job_id);
                            record_lpm_admit(&mut last_admitted_prefix_sig, &mut lpm_coalesce_streak);
                            let (kv_used, kv_total) = sched.kv_page_usage();
                            backend.publish_loop_shm_state(0, kv_used, kv_total);
                            backend.serve_single(job);
                        } else {
                            if priority
                                == qwen4_cache::paged_slot_pool::SlotPriority::Interactive
                                && bg_prefill.is_some()
                            {
                                interactive_blocked = true;
                            }
                            pending.push_front(job);
                        }
                        break;
                    }
                }
            }
            }
        }
        if may_prefill && retire_cancelled_streams(backend, sched, &mut live) {
            interactive_blocked = false;
        }
        if live.is_empty() {
            if bg_prefill.is_some() {
                continue;
            }
            if pending.is_empty() {
                match poll_new_jobs() {
                    Some(job) => pending.push_back(job),
                    None => {
                        let (kv_used, kv_total) = sched.kv_page_usage();
                        backend.publish_loop_shm_state(0, kv_used, kv_total);
                        return;
                    }
                }
            }
            continue;
        }
        if live.len() == 1 && pending.is_empty() && bg_prefill.is_none() {
            let (&slot, ls_ref) = live.iter().next().expect("live.len() == 1");
            let remaining = ls_ref
                .job
                .input
                .max_tokens
                .saturating_sub(ls_ref.generated.len());
            if should_promote_lone_straggler(live.len(), pending.len(), remaining) {
                let ls = live.remove(&slot).expect("lone slot present");
                match backend.try_promote_lone_slot(slot, sched, ls, &mut poll_new_jobs) {
                    LoneSlotPromotion::Skipped(ls) => {
                        live.insert(slot, ls);
                    }
                    LoneSlotPromotion::Finished { ls, reason } => {
                        retire_single_stream_copy(backend, ls.zdr());
                        finish_concurrent_slot(backend, sched, slot, ls, reason);
                        continue;
                    }
                    LoneSlotPromotion::Preempted { ls, arriving } => {
                        retire_single_stream_copy(backend, ls.zdr());
                        live.insert(slot, ls);
                        pending.push_back(*arriving);
                        continue;
                    }
                    LoneSlotPromotion::Failed { ls, err } => {
                        retire_single_stream_copy(backend, ls.zdr());
                        release_concurrent_slot(backend, sched, slot, ls.zdr());
                        (ls.job.on_done)(Err(anyhow::anyhow!("promoted straggler decode: {err}")));
                        continue;
                    }
                }
            }
        }
        let (kv_used, kv_total) = sched.kv_page_usage();
        backend.publish_loop_shm_state(live.len(), kv_used, kv_total);
        if decoded_via_mixed_this_tick {
            continue;
        }
        let t0 = backend.now_ms();
        let before_live = live.len();
        concurrent_decode_tick(backend, sched, &mut live);
        if live.len() < before_live {
            interactive_blocked = false;
        }
        let ms = backend.now_ms() - t0;
        sched.record_decode_tick(ms);
    }
}

pub struct SingleStreamGate<'a> {
    pub reserve: &'a mut dyn FnMut(usize) -> Option<usize>,
    pub allow_prefill: bool,
}

pub type YieldGate<'a> = Option<SingleStreamGate<'a>>;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn prefill_yield_slot(
    gate: &mut YieldGate<'_>,
    cursor: usize,
    prompt_len: usize,
    pending_split: bool,
    run_mtp_prefill: bool,
    stop: Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
    finish_chunk: impl FnOnce() -> anyhow::Result<()>,
) -> anyhow::Result<Option<usize>> {
    let Some(gate) = gate.as_mut().filter(|g| g.allow_prefill) else {
        return Ok(None);
    };
    if cursor == 0 || cursor >= prompt_len || pending_split || run_mtp_prefill || prefill_cancelled(stop) {
        return Ok(None);
    }
    finish_chunk()?;
    if prefill_cancelled(stop) {
        return Ok(None);
    }
    Ok((gate.reserve)(0))
}

#[derive(Debug, Clone, Default)]
pub struct GenerateRequestExt {
    pub contract: Option<crate::tool_routing::RequestContract>,
    pub priority: Option<crate::tool_routing::RequestPriority>,
    pub tools_json: Option<String>,
    pub vision_inputs: Option<Vec<crate::qwen4_vision::VisionImageInput>>,
    pub request_id: Option<String>,
    pub blind_cache_key: Option<crate::tool_routing::BlindCacheKey>,
    pub cache_turn: Option<u64>,
    pub final_turn: bool,
    pub thinking_budget_soft: Option<usize>,
    pub thinking_budget_hard: Option<usize>,
    pub generic_prefix_cache_ttl_secs: Option<u64>,
    pub generic_prefix_cache_write: bool,
    pub generic_prefix_cache_tenant: Option<String>,
    pub generic_run_id: Option<String>,
    pub run_generation: qwen4_cache::RunGeneration,
    pub vision_claims: Vec<Option<std::sync::Arc<qwen4_cache::ttl_session_cache::VisionEmbedding>>>,
}

pub const BURST_MIXED_PREFILL_T_MAX: usize = 384;

pub fn mixed_prefill_decode_cooldown(_decoding: usize) -> usize {
    0
}

pub fn mixed_prefill_t_max_for_hw(
    sched_chunk: usize,
    burst_mode: bool,
    unified_memory: bool,
) -> usize {
    if unified_memory {
        if burst_mode {
            sched_chunk.min(BURST_MIXED_PREFILL_T_MAX)
        } else {
            sched_chunk.min(2048)
        }
    } else if burst_mode {
        sched_chunk.min(1024)
    } else {
        sched_chunk.min(2048)
    }
}

pub fn plan_mixed_prefill_tokens(
    decoding: usize,
    remaining_prefill: usize,
    chunk_limit: usize,
    t_max: usize,
    burst_mode: bool,
) -> usize {
    plan_mixed_prefill_tokens_for_hw(decoding, remaining_prefill, chunk_limit, t_max, burst_mode, true)
}

pub fn plan_mixed_prefill_tokens_for_hw(
    decoding: usize,
    remaining_prefill: usize,
    chunk_limit: usize,
    t_max: usize,
    burst_mode: bool,
    unified_memory: bool,
) -> usize {
    if decoding == 0 || remaining_prefill == 0 {
        return 0;
    }
    let eff_t_max = if !unified_memory {
        if decoding >= 2 {
            t_max
        } else {
            t_max.min(1024)
        }
    } else if burst_mode {
        t_max.min(BURST_MIXED_PREFILL_T_MAX)
    } else if decoding >= 2 {
        t_max.min(1024)
    } else {
        t_max.min(2048)
    };
    let eff_chunk = chunk_limit.max(eff_t_max);
    plan_piggyback_prefill_tokens(decoding, remaining_prefill, eff_chunk, eff_t_max)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dflash2TreePlan {
    pub verify_tokens: [i32; 8],
    pub verify_pos: [i32; 8],
    pub alt_token: i32,
    pub primary_len: usize,
}

#[cfg(feature = "cuda")]
mod cuda_part {
    use super::*;
    use super::super::LiveQwen4Engine;
    use super::super::config_and_types::cuda_reexports::*;
    use super::super::prefix_and_caches::cuda_reexports::*;
    use super::super::spec_and_grammar::cuda_reexports::*;

    use super::super::boot_and_vmm::*;

    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{Result, anyhow};

    use qwen4_core::{
        KvCacheDType, VOCAB_SIZE,
    };

    use tracing::{info, warn};

    use crate::qwen4_sampler::TokenSampler;
    use crate::qwen4_tokenizer::{
        ENDOFTEXT_ID, IM_END_ID, IMAGE_PAD_ID, Qwen4Tokenizer, StreamingUtf8Decoder,
    };

    use crate::tool_routing::static_tool_json_boilerplate_with_ext;

    pub(in crate::gpu_engine) struct EngineSlotBackend<'a> {
        pub(in crate::gpu_engine) engine: &'a mut LiveQwen4Engine,
        pub(in crate::gpu_engine) pool: Option<&'a mut ConcurrentGpuPool>,
        pub(in crate::gpu_engine) decoders: Vec<Option<StreamingUtf8Decoder<Arc<Qwen4Tokenizer>>>>,
        pub(in crate::gpu_engine) samplers: Vec<Option<TokenSampler>>,
        pub(in crate::gpu_engine) slot_drafts: Vec<Option<SlotDraftState>>,
        pub(in crate::gpu_engine) slot_grammars: Vec<Option<crate::json_grammar::JsonGrammarState>>,
        pub(in crate::gpu_engine) forced_plain_slots: Vec<usize>,
        pub(in crate::gpu_engine) on_control: Option<&'a mut dyn FnMut(&mut LiveQwen4Engine)>,
        pub(in crate::gpu_engine) system_role_tokens: Option<Vec<i32>>,
    }

    impl EngineSlotBackend<'_> {
        fn burst_reserve(&self) -> usize {
            if self.engine.kv_cache_dtype != qwen4_core::KvCacheDType::FP8E4M3 {
                return 0;
            }
            super::idle_slot_reserve(
                self.engine.hardware_profile.sm_count,
                self.engine.hardware_profile.unified_memory,
                self.engine.config.max_seq_len,
                self.engine.max_prefill_chunk,
                self.engine.scrub_vram_on_release,
            )
        }

        fn make_room_for_single(&mut self, job: &ConcurrentJob) -> anyhow::Result<()> {
            if super::release_burst_reserve(
                job.input.prompt_tokens.len(),
                job.input.max_tokens,
                self.decoders.iter().all(Option::is_none),
            ) && self.burst_reserve() > 0
                && let Some(pool) = self.pool.as_deref_mut()
            {
                self.engine.backend.synchronize()?;
                pool.reclaim_idle_slot_states(0)?;
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn new_slot_draft_state(&mut self, slot: usize, job: &ConcurrentJob) -> Option<SlotDraftState> {
            self.pool
                .as_deref()
                .and_then(|p| p.spec.as_ref())
                .filter(|sp| slot < sp.spec_slots)?;
            let tok = Arc::clone(&self.engine.tokenizer);
            let boilerplate: &[&str] = job.input.tool_hint.as_ref().map_or(&[], |h| {
                static_tool_json_boilerplate_with_ext(&h.tool, &*self.engine.extension)
            });
            let mut st = SlotDraftState::new(
                build_tool_call_drafter(&job.ext),
                job.input
                    .json_lookahead
                    .clone()
                    .filter(|_| self.engine.config.enable_json_lookahead),
                boilerplate,
                |frag| tok.tokenize_segment(frag, false),
            );
            let contract = job.ext.contract.as_ref();
            let zdr = contract.is_some_and(|c| c.zdr)
                || job.ext.blind_cache_key.is_some();
            if !zdr
                && !job.ext.final_turn
                && let Some(c) = contract
                && let Some(run_id) = c.run_id.as_deref()
                && c.cache_ttl_secs > 0
                && self.engine.run_fence.admits(
                    c.tenant_id.as_deref().unwrap_or(""),
                    run_id,
                    c.run_generation,
                )
            {
                let now = Instant::now();
                let ttl = Some(std::time::Duration::from_secs(c.cache_ttl_secs.min(600)));
                let mut store = self
                    .engine
                    .session_patterns
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let key = store.derive_key(c.tenant_id.as_deref(), run_id);
                store.begin_turn(key, ttl, false, now);
                store.ingest(key, &job.input.prompt_tokens, now);
                st.attach_session_pattern(key, job.ext.final_turn);
            }
            Some(st)
        }

        pub(in crate::gpu_engine) fn clear_slot_draft_state(&mut self, slot: usize) {
            if let Some(mut st) = self.slot_drafts[slot].take() {
                if let Some((key, final_turn)) = st.session_pattern_binding() {
                    self.engine
                        .session_patterns
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .end_turn(key, final_turn);
                }
                st.wipe();
            }
        }

        pub(in crate::gpu_engine) fn install_slot_draft_state(&mut self, slot: usize, job: &ConcurrentJob) {
            self.clear_slot_draft_state(slot);
            self.slot_drafts[slot] = self.new_slot_draft_state(slot, job);
        }

        fn install_slot_decoder(&mut self, slot: usize, job: &ConcurrentJob) {
            self.slot_grammars[slot] = job.input.json_schema.as_ref().map(|schema| {
                self.engine
                    .new_grammar_state(schema, &job.ext, &job.input.prompt_tokens)
            });
            self.install_slot_draft_state(slot, job);
            self.decoders[slot] = Some(StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
        }

        fn prepare_short_slots(&mut self, slots: &[(usize, Vec<u32>)], jobs: &[ConcurrentJob]) {
            for (&(slot, _), job) in slots.iter().zip(jobs) {
                self.install_slot_decoder(slot, job);
                self.samplers[slot] = Some(TokenSampler::new(job.input.sampling.seed));
            }
        }

        fn copy_ready_prompt(
            &mut self,
            slot: usize,
            page_table: &[u32],
            shared_prefix_rows: usize,
            job: &ConcurrentJob,
        ) -> anyhow::Result<()> {
            let pool = self
                .pool
                .as_deref_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            self.engine.copy_prefill_state_to_slot(
                pool,
                slot,
                page_table,
                job.input.prompt_tokens.len(),
                shared_prefix_rows,
            )?;
            self.engine.handoff_prefill_to_spec(pool, slot, &job.input.prompt_tokens)
        }

        fn finish_slot_prefill(
            &mut self,
            slot: usize,
            page_table: &[u32],
            shared_prefix_rows: usize,
            job: &ConcurrentJob,
            tok0: Option<i32>,
            summary: GenerateSummary,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            let out = SlotPrefillOutcome { tok0, summary, rope_pos: self.engine.next_rope_pos };
            if out.can_handoff(job) {
                self.copy_ready_prompt(slot, page_table, shared_prefix_rows, job)?;
                if let Some(sp) = session_prefix_for(&job.input, &job.ext).filter(|sp| {
                    sp.save
                        && safe_session_checkpoint_depth(&job.input.prompt_tokens).is_none()
                        && (job.ext.contract.is_some() || job.input.prompt_tokens.len() >= 256)
                }) {
                    self.engine.save_session_state(&sp, &job.input.prompt_tokens);
                }
            }
            if !job.is_cancelled() {
                self.install_slot_decoder(slot, job);
                self.samplers[slot] = Some(TokenSampler::new(job.input.sampling.seed));
            }
            Ok(out)
        }
    }

    impl ConcurrentSlotBackend for EngineSlotBackend<'_> {
        fn max_seq_len(&self) -> usize {
            self.engine.config.max_seq_len
        }

        fn service_control(&mut self) {
            if let Some(cb) = self.on_control.as_deref_mut() {
                cb(self.engine);
            }
        }

        fn serve_single(&mut self, job: ConcurrentJob) {
            if job.is_cancelled() {
                job.finish_cancelled();
                return;
            }
            if let Err(err) = self.make_room_for_single(&job) {
                (job.on_done)(Err(err));
                return;
            }
            let queue_wait_us = job.queue_wait_us();
            let ConcurrentJob {
                input,
                ext,
                mut on_token,
                on_done,
                stop_flag,
                needs_worker_detok,
                ..
            } = job;
            let mut decoder = needs_worker_detok
                .then(|| StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
            self.engine.single_stop = Some(Arc::clone(&stop_flag));
            let result = self.engine.generate_stream_ext(&input, &ext, |tok| {
                if stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    return false;
                }
                if let Some(ref mut dec) = decoder {
                    let text = dec.push_token(tok);
                    on_token(tok, &text)
                } else {
                    on_token(tok, "")
                }
            }).map(|mut s| {
                s.queue_wait_us = s.queue_wait_us.max(queue_wait_us);
                s
            });
            self.engine.single_stop = None;
            on_done(result);
        }

        fn serve_single_preemptible(
            &mut self,
            mut job: ConcurrentJob,
            yield_gate: &mut dyn FnMut(usize) -> Option<SingleYieldSlot>,
        ) -> SingleServeOutcome {
            if job.is_cancelled() {
                job.finish_cancelled();
                return SingleServeOutcome::Finished;
            }
            if self.pool.is_none() {
                self.serve_single(job);
                return SingleServeOutcome::Finished;
            }
            if let Err(err) = self.make_room_for_single(&job) {
                (job.on_done)(Err(err));
                return SingleServeOutcome::Finished;
            }
            let queue_wait_us = job.queue_wait_us();
            let needs_detok = job.needs_worker_detok;
            let stop_flag = Arc::clone(&job.stop_flag);
            let mut decoder = needs_detok
                .then(|| StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
            let mut generated: Vec<i32> = Vec::with_capacity(job.input.max_tokens.min(8192));
            let mut reserved: Option<SingleYieldSlot> = None;
            let preemptible = job.input.prompt_tokens.len() > self.engine.max_prefill_chunk
                && self.supports_private_short_prefill()
                && self.engine.bg_prefill.is_none()
                && job.can_yield_prefill()
                && (self.engine.dflash2.is_none()
                    || self.pool.as_ref().and_then(|p| p.spec.as_ref()).is_some_and(|s| s.spec_slots > 0));
            let result = {
                let mut gate = |n: usize| {
                    let res = yield_gate(n)?;
                    let slot = res.slot;
                    reserved = Some(res);
                    Some(slot)
                };
                let on_token = &mut job.on_token;
                self.engine.restore_single_stream_l2_persist();
                self.engine.single_stop = Some(Arc::clone(&stop_flag));
                let traced = self.engine.generate_stream_traced(
                    &job.input,
                    &job.ext,
                    (true, false),
                    Some(SingleStreamGate { reserve: &mut gate, allow_prefill: preemptible }),
                    |tok| {
                        if stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                            return false;
                        }
                        generated.push(tok);
                        if let Some(ref mut dec) = decoder {
                            let text = dec.push_token(tok);
                            on_token(tok, &text)
                        } else {
                            on_token(tok, "")
                        }
                    },
                );
                self.engine.single_stop = None;
                traced
            }.map(|mut s| {
                s.queue_wait_us = s.queue_wait_us.max(queue_wait_us);
                s
            });
            let yielded = self.engine.single_yield.take();
            let Some(res) = reserved else {
                self.engine.scrub_single_stream_after_turn(&job.ext);
                (job.on_done)(result);
                return SingleServeOutcome::Finished;
            };
            let (summary, y) = match (result, yielded) {
                (Ok(summary), Some(y)) => (summary, y),
                (Ok(_), None) => {
                    (job.on_done)(Err(anyhow!("single-stream decode reserved a slot but did not yield")));
                    return SingleServeOutcome::YieldFailed { slot: res.slot };
                }
                (Err(err), _) => {
                    (job.on_done)(Err(err));
                    return SingleServeOutcome::YieldFailed { slot: res.slot };
                }
            };
            if generated.is_empty() {
                if self.engine.bg_prefill.as_ref().is_none_or(|cur| {
                    cur.slot != res.slot || cur.start != y.kv_rows || cur.prompt_len != job.input.prompt_tokens.len()
                }) {
                    (job.on_done)(Err(anyhow!("missing partial prompt state at handoff")));
                    return SingleServeOutcome::YieldFailed { slot: res.slot };
                }
                return SingleServeOutcome::Prefilling(PendingBgPrefill::from_single(
                    res, job, y.kv_rows, self.now_ms(),
                ));
            }
            let fed = &generated[..generated.len() - 1];
            let handoff = (|| -> Result<()> {
                let pool = self
                    .pool
                    .as_deref_mut()
                    .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
                self.engine.copy_prefill_state_to_slot(pool, res.slot, &res.page_table, y.kv_rows, 0)?;
                let mut fed_history = job.input.prompt_tokens.clone();
                fed_history.extend_from_slice(fed);
                self.engine.handoff_prefill_to_spec(pool, res.slot, &fed_history)?;
                Ok(())
            })();
            if let Err(err) = handoff {
                (job.on_done)(Err(err.context("move the yielding single-stream state into a slot")));
                return SingleServeOutcome::YieldFailed { slot: res.slot };
            }
            self.engine.vram_state_clean_key = None;
            self.engine.live_single_prefix = None;
            self.engine.vram_kv_prefix_sig = None;
            let mut g = job.input.json_schema.as_ref().map(|schema| {
                self.engine
                    .new_grammar_state(schema, &job.ext, &job.input.prompt_tokens)
            });
                if let Some(ref mut gram) = g {
                    for &tok in &generated {
                        let is_eos = tok == ENDOFTEXT_ID || tok == IM_END_ID;
                        let raw = self.engine.grammar_vocab.raw_piece(tok);
                        if !gram.advance_bytes(tok, raw, is_eos) {
                            warn!(slot = res.slot, token = tok, "grammar replay rejected yielded token");
                        }
                    }
                }
                self.slot_grammars[res.slot] = g;
                self.install_slot_draft_state(res.slot, &job);
            if let Some(st) = self.slot_drafts[res.slot].as_mut() {
                st.push_text(&self.engine.tokenizer.decode(&generated));
            }
            self.decoders[res.slot] = decoder
                .or_else(|| Some(StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer))));
            self.samplers[res.slot] = Some(TokenSampler::new(job.input.sampling.seed));
            info!(slot = res.slot, generated = generated.len(), "single-stream request yielded into a concurrent slot");
            let ls = Box::new(LiveConcurrentSlot::resumed(job, generated, y.rope_pos, summary, self.think_ids()));
            SingleServeOutcome::Yielded { slot: res.slot, ls }
        }

        fn prefill_slot(
            &mut self,
            slot: usize,
            page_table: &[u32],
            shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            let pool = self
                .pool
                .as_deref()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            let max_tokens = job.input.max_tokens;
            let force_dflash2_prefill = prefill_slot_forces_dflash2(pool.spec.is_some(), max_tokens);
            job.input.max_tokens = 1;
            let mut tok0 = None;
            let result = self.engine.with_prefill_stop(&job.stop_flag, |engine| {
                engine.generate_stream_traced(
                    &job.input,
                    &job.ext,
                    (false, force_dflash2_prefill),
                    None,
                    |tok| {
                        tok0 = Some(tok);
                        true
                    },
                )
            });
            job.input.max_tokens = max_tokens;
            let summary = result?;
            self.finish_slot_prefill(slot, page_table, shared_prefix_rows, job, tok0, summary)
        }

        fn supports_batched_short_prefill(&self) -> bool {
            self.pool.is_some()
        }

        fn supports_private_short_prefill(&self) -> bool {
            self.engine.hardware_profile.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
                && !self.engine.hardware_profile.unified_memory
                && self.supports_mixed_prefill_decode()
        }

        fn supports_mixed_prefill_decode(&self) -> bool {
            self.pool.is_some() && self.engine.kv_cache_dtype == KvCacheDType::FP8E4M3
        }

        fn is_unified_memory(&self) -> bool {
            self.engine.hardware_profile.unified_memory
        }

        fn prefill_slots_batched(
            &mut self,
            slots: &[(usize, Vec<u32>)],
            jobs: &mut [ConcurrentJob],
        ) -> Option<anyhow::Result<Vec<SlotPrefillOutcome>>> {
            self.pool.as_ref()?;
            let n = slots.len();
            if !(1..=MAX_BATCHED_SHORT_PREFILL).contains(&n) || n != jobs.len()
                || (n == 1 && (!self.supports_private_short_prefill() || self.engine.bg_prefill.is_none()))
            {
                return None;
            }
            self.prepare_short_slots(slots, jobs);
            let pool = self.pool.as_deref_mut()?;
            self.engine.prefill_slots_batched_cuda(
                pool,
                slots,
                jobs,
                &mut self.samplers,
                &self.slot_grammars,
            )
        }

        fn supports_chunked_bg_prefill(&self, job: &ConcurrentJob) -> bool {
            self.pool.is_some()
                && job.input.max_tokens > 0
                && !job.input.prompt_tokens.is_empty()
                && (job.input.images.is_empty() || self.engine.vision.is_some())
        }

        fn estimated_cached_prefix_tokens(
            &mut self,
            sched: &ConcurrentScheduler,
            job: &ConcurrentJob,
        ) -> usize {
            let mut best = 0usize;
            if let Some(hint) = self.l1_prefix_hint(job)
                && sched.has_shared_prefix(hint.key)
            {
                best = best.max(hint.tokens);
            }
            if let Some((tenant_id, _, _)) = super::resolve_static_prefix_policy(&job.ext) {
                let role = self.engine.tokenizer.tokenize_segment("system", false);
                if let Some(d) = auto_system_prefix_tokens(&job.input.prompt_tokens, &role)
                    && self.engine.static_prefix_cache.contains(
                        tenant_id,
                        &job.input.prompt_tokens[..d],
                        Instant::now(),
                    )
                {
                    best = best.max(d);
                }
            }
            best.min(job.input.prompt_tokens.len())
        }

        fn step_mixed_prefill_decode(
            &mut self,
            bg: MixedPrefillArgs<'_>,
            bg_job: &mut ConcurrentJob,
            decode_rows: &[DecodeRow<'_>],
        ) -> Option<anyhow::Result<(Vec<i32>, BgPrefillStep)>> {
            self.pool.as_ref()?;
            if self.samplers[bg.slot].is_none() {
                self.samplers[bg.slot] = Some(TokenSampler::new(bg_job.input.sampling.seed));
            }
            let pool = self.pool.as_deref_mut()?;
            let res = self.engine.step_mixed_prefill_decode_cuda(
                pool,
                bg,
                &bg_job.input,
                decode_rows,
                &mut self.samplers,
                &self.slot_grammars,
            )?;
            let Ok((decode_toks, step)) = res else {
                return Some(res);
            };
            if let BgPrefillStep::Finished(out) = &step {
                if out.can_handoff(bg_job)
                    && let Err(err) = self.copy_ready_prompt(bg.slot, bg.page_table, bg.shared_rows, bg_job)
                {
                    return Some(Err(err));
                }
                if !bg_job.is_cancelled() {
                    self.install_slot_decoder(bg.slot, bg_job);
                }
            }
            Some(Ok((decode_toks, step)))
        }

        fn step_mixed_short_prefill_decode(
            &mut self,
            slots: &[(usize, Vec<u32>)],
            jobs: &mut [ConcurrentJob],
            decode_rows: &[DecodeRow<'_>],
        ) -> Option<anyhow::Result<(Vec<i32>, Vec<SlotPrefillOutcome>)>> {
            self.pool.as_ref()?;
            let n = slots.len();
            if !(1..=MAX_BATCHED_SHORT_PREFILL).contains(&n)
                || n != jobs.len()
                || decode_rows.is_empty()
            {
                return None;
            }
            self.prepare_short_slots(slots, jobs);
            let pool = self.pool.as_deref_mut()?;
            self.engine.step_mixed_short_prefill_decode_cuda(
                pool,
                slots,
                jobs,
                decode_rows,
                &mut self.samplers,
                &self.slot_grammars,
            )
        }

        fn active_prefill_chunk(&self, decoding: usize, base_chunk: usize) -> usize {
            super::resolve_active_prefill_chunk(
                decoding,
                base_chunk,
                self.engine.hardware_profile.unified_memory,
                self.engine.bg_prefill_chunk_env,
            )
        }

        fn max_new_admits_per_tick(&self, decoding: usize) -> usize {
            super::resolve_max_new_admits_per_tick(
                decoding,
                self.engine.hardware_profile.unified_memory,
            )
        }

        fn chunked_prefill_cadence(
            &self,
            decoding: usize,
            pending_long_count: usize,
            base_chunk: usize,
            waited_ms: f64,
        ) -> (usize, usize) {
            super::resolve_chunked_prefill_cadence(
                decoding,
                pending_long_count,
                base_chunk,
                self.engine.hardware_profile.unified_memory,
                waited_ms,
                self.engine.bg_prefill_chunk_env,
            )
        }

        fn chunk_interactive_prompts(&self) -> bool {
            chunk_interactive_for_hw(
                &self.engine.hardware_profile,
                self.engine.dual_stream_green_ctx.is_some(),
            )
        }

        fn dual_stream_prefill_in_flight(&self) -> bool {
            self.engine.dual_stream_prefill_in_flight()
        }

        fn try_launch_dual_stream_bg_prefill(
            &mut self,
            slot: usize,
            _page_table: &[u32],
            _shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            active_decode: usize,
        ) -> Option<anyhow::Result<usize>> {
            let pool = self.pool.as_deref()?;
            let force_dflash2_prefill =
                prefill_slot_forces_dflash2(pool.spec.is_some(), job.input.max_tokens);
            self.engine.try_launch_dual_stream_bg_prefill_cuda(
                slot,
                job,
                cursor,
                active_decode,
                force_dflash2_prefill,
            )
        }

        fn poll_dual_stream_bg_prefill(&mut self, force_wait: bool, pending: Option<&PendingBgPrefill>) -> anyhow::Result<Option<usize>> {
            self.engine.poll_dual_stream_bg_prefill_cuda(force_wait, pending)
        }

        fn begin_bg_prefill(&mut self) {
            self.engine.bg_prefill = None;
        }

        fn publish_loop_shm_state(
            &self,
            active_decode: usize,
            kv_used_pages: usize,
            kv_total_pages: usize,
        ) {
            self.engine
                .publish_live_shm_loop_counts(active_decode, kv_used_pages, kv_total_pages);
        }

        fn step_bg_prefill_chunk(
            &mut self,
            slot: usize,
            page_table: &[u32],
            shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            chunk_limit: usize,
        ) -> anyhow::Result<BgPrefillStep> {
            let pool = self
                .pool
                .as_deref()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            let force_dflash2_prefill =
                prefill_slot_forces_dflash2(pool.spec.is_some(), job.input.max_tokens);
            let step = self.engine.with_prefill_stop(&job.stop_flag, |engine| {
                engine.step_bg_prefill_chunk(
                    slot,
                    &job.input,
                    &job.ext,
                    cursor,
                    chunk_limit,
                    force_dflash2_prefill,
                )
            })?;
            let Some((tok0, summary)) = step else {
                let next_cursor = self
                    .engine
                    .bg_prefill
                    .as_ref()
                    .map_or(job.input.prompt_tokens.len(), |c| c.start);
                return Ok(BgPrefillStep::InProgress { next_cursor });
            };
            let out = self.finish_slot_prefill(slot, page_table, shared_prefix_rows, job, tok0, summary)?;
            Ok(BgPrefillStep::Finished(Box::new(out)))
        }

        fn park_bg_prefill_to_slot(
            &mut self,
            slot: usize,
            page_table: &[u32],
            prefilled_rows: usize,
            shared_prefix_rows: usize,
        ) -> anyhow::Result<()> {
            let pool = self
                .pool
                .as_deref_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            self.engine.park_bg_prefill_to_slot(
                pool,
                slot,
                page_table,
                prefilled_rows,
                shared_prefix_rows,
            )
        }

        fn resume_bg_prefill_from_slot(
            &mut self,
            slot: usize,
            page_table: &[u32],
            prefilled_rows: usize,
        ) -> anyhow::Result<()> {
            let pool = self
                .pool
                .as_deref()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            self.engine
                .resume_bg_prefill_from_slot(pool, slot, page_table, prefilled_rows)
        }

        fn l1_prefix_hint(&mut self, job: &ConcurrentJob) -> Option<L1PrefixHint> {
            let input = &job.input;
            let engine = &mut *self.engine;
            let compat_ctx = SnapshotCompatCtx {
                prompt_len: input.prompt_tokens.len(),
                kv_dtype: engine.kv_cache_dtype,
                mtp_active: super::snapshot_requires_mtp_kv(
                    engine.mtp.is_some() && engine.config.mtp_steps > 0,
                    engine.dflash2.is_some(),
                    engine.dflash2_sync_mtp,
                ),
                ple_active: engine.ple_layer1.is_some(),
                mm_slots: &[],
                pos_t: &input.pos_t,
                pos_h: &input.pos_h,
                pos_w: &input.pos_w,
                weights_fingerprint: engine.weights_fingerprint,
            };
            let bank = engine.tool_state_bank.as_mut()?;
            let tool_id = input.tool_hint.as_ref().map(|h| h.tool.as_tool_id());
            let release = input.tool_hint.as_ref().map(|h| h.release.as_str());
            let state = bank
                .resolve_for_request(tool_id, release, &input.prompt_tokens)
                .filter(|st| snapshot_is_compatible(st.header(), &compat_ctx))
                .or_else(|| {
                    let tenant_id = job.ext.contract.as_ref().and_then(|c| c.tenant_id.as_deref());
                    let hib_tool = super::hibernate_tool_id_for_tenant(tenant_id);
                    bank.resolve_exact_tool(&hib_tool, None, &input.prompt_tokens)
                        .filter(|st| snapshot_is_compatible(st.header(), &compat_ctx))
                })?;
            let (key, l1_tokens) = (l1_prefix_key(state.header()), state.header().prompt_token_len);
            let l2_depth = session_prefix_for(input, &job.ext)
                .and_then(|sp| engine.session_checkpoint_depth(&sp, &input.prompt_tokens));
            let tokens = l1_cow_prefix_tokens(Some(l1_tokens), l2_depth, compat_ctx.prompt_len, false)?;
            l1_prefix_is_text_only(&input.prompt_tokens, tokens, IMAGE_PAD_ID)
                .then_some(L1PrefixHint { key, tokens })
        }

        fn auto_prefix_hint(&mut self, job: &ConcurrentJob) -> Option<AutoPrefixHint> {
            let role = self
                .system_role_tokens
                .get_or_insert_with(|| self.engine.tokenizer.tokenize_segment("system", false));
            auto_system_prefix_hint(&job.input.prompt_tokens, &job.ext, role)
        }

        fn take_deleted_prefix_runs(&mut self) -> Vec<(String, String)> {
            super::lock_run_scoped(&self.engine.run_scoped.run_deletions).take_prefix_pins()
        }

        fn auto_prefix_admitted(&self, hint: &AutoPrefixHint) -> bool {
            match (hint.tenant.as_deref(), hint.run_id.as_deref()) {
                (Some(t), Some(r)) => self.engine.run_fence.admits(t, r, hint.run_generation),
                _ => true,
            }
        }

        fn partition_spec_rows(&mut self, rows: &[DecodeRow<'_>], k: usize) -> ConcurrentSpecPartition {
            let Some(pool) = self.pool.as_deref() else {
                let mut part = ConcurrentSpecPartition::default();
                for i in 0..rows.len() {
                    self.engine.concurrent_spec_stats.record_veto(SpecRowVeto::NoPool);
                    part.plain_vetoes.push((i, SpecRowVeto::NoPool));
        }
                return part;
            };
            let part = self.engine.partition_concurrent_spec_rows(
                pool,
                rows,
                k,
                &self.slot_grammars,
                &self.slot_drafts,
            );
            for &(_, veto) in &part.plain_vetoes {
                self.engine.concurrent_spec_stats.record_veto(veto);
            }
            part
        }

        fn record_plain_decode_step(&mut self, tokens: usize) {
            self.engine.concurrent_spec_stats.record_plain_step(tokens);
        }

        fn record_split_spec_tick(&mut self) {
            self.engine.concurrent_spec_stats.record_split_tick();
            self.engine.ecu_telemetry.record_split_spec_tick();
        }

        fn record_spec_kv_veto(&mut self) {
            self.engine.concurrent_spec_stats.record_veto(SpecRowVeto::KvPages);
        }

        fn set_forced_plain_slots(&mut self, slots: &[usize]) {
            self.forced_plain_slots.clear();
            self.forced_plain_slots.extend_from_slice(slots);
        }

        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.engine
                .set_workload_regime(super::classify_decode_workload_regime(rows.len()));
            let forced_plain = std::mem::take(&mut self.forced_plain_slots);
            let pool = self
                .pool
                .as_deref_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            let unified = self.engine.hardware_profile.unified_memory;
            let all_low_acc = pool.spec.as_ref().is_some_and(|sp| {
                !rows.is_empty()
                    && rows.iter().all(|r| {
                        sp.slot_spec_trackers
                            .get(r.slot)
                            .is_some_and(|tr| tr.cooldown > 0)
                    })
            });
            if let Some(spec) = pool.spec.as_mut() {
                super::record_plain_tick_trackers(
                    &mut spec.slot_spec_trackers,
                    rows.iter().map(|r| r.slot),
                    &forced_plain,
                    unified,
                );
            }
            let any_grammar = rows.iter().any(|r| {
                self.slot_grammars
                    .get(r.slot)
                    .and_then(Option::as_ref)
                    .is_some()
            });
            let skip_ring = super::should_skip_plain_ring_ingest_for_ecu(
                unified,
                rows.len(),
                4,
                all_low_acc,
                any_grammar,
                &self.engine.ecu_timers,
                &self.engine.ecu_model,
            );
            let t_step = std::time::Instant::now();
            let shared_with_prefill = self.engine.dual_stream_prefill_in_flight();
            let res = if shared_with_prefill {
                self.engine.decode_concurrent_step_on_green_ctx(
                    pool,
                    rows,
                    &mut self.samplers,
                    &self.slot_grammars,
                )
            } else {
                self.engine.decode_concurrent_step(
                    pool,
                    rows,
                    &mut self.samplers,
                    &self.slot_grammars,
                    skip_ring,
                )
            };
            let step_ms = t_step.elapsed().as_secs_f32() * 1000.0;
            self.engine.record_live_shm_decode(rows.len(), rows.len(), step_ms);
            if super::should_time_plain_step(res.is_ok(), shared_with_prefill, any_grammar) {
                self.engine.ecu_timers.record_plain_step(rows.len(), step_ms);
            }
            self.engine.maybe_trim_concurrent_engram(rows.len());
            res
        }

        fn spec_lookahead(&self) -> usize {
            let active = self.pool.as_deref().is_some_and(|p| p.spec.is_some())
                && self.engine.dflash2.is_some();
            if active { CONCURRENT_SPEC_MAX_K } else { 0 }
        }

        fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
            let pool = self
                .pool
                .as_deref_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            if self.engine.dual_stream_prefill_in_flight() {
                let t_step = std::time::Instant::now();
                let res = self
                    .engine
                    .decode_concurrent_step_on_green_ctx(
                        pool,
                        rows,
                        &mut self.samplers,
                        &self.slot_grammars,
                    )
                    .map(|toks| toks.into_iter().map(|t| vec![t]).collect());
                let step_ms = t_step.elapsed().as_secs_f32() * 1000.0;
                self.engine.record_live_shm_decode(rows.len(), rows.len(), step_ms);
                let any_grammar = rows.iter().any(|r| {
                    self.slot_grammars.get(r.slot).and_then(Option::as_ref).is_some()
                });
                if super::should_time_plain_step(res.is_ok(), false, any_grammar) {
                    self.engine.ecu_timers.record_plain_step(rows.len(), step_ms);
                }
                self.engine.maybe_trim_concurrent_engram(rows.len());
                return res;
            }
            if self.engine.can_run_concurrent_spec_memory_bounds_rows(pool, rows, 2) {
                let t_step = std::time::Instant::now();
                let res = self.engine.decode_concurrent_spec_step(
                    pool,
                    rows,
                    &mut self.slot_drafts,
                    &self.slot_grammars,
                    &mut self.samplers,
                );
                let step_ms = t_step.elapsed().as_secs_f32() * 1000.0;
                if let Ok(ref emitted) = res {
                    let tot: usize = emitted.iter().map(Vec::len).sum();
                    self.engine.record_live_shm_decode(rows.len(), tot, step_ms);
                    self.engine.maybe_trim_concurrent_engram(tot);
                }
                return res;
            }
            let t_step = std::time::Instant::now();
            let res = self
                .engine
                .decode_concurrent_step(pool, rows, &mut self.samplers, &self.slot_grammars, false)
                .map(|toks| toks.into_iter().map(|t| vec![t]).collect());
            let step_ms = t_step.elapsed().as_secs_f32() * 1000.0;
            self.engine.record_live_shm_decode(rows.len(), rows.len(), step_ms);
            let any_grammar = rows.iter().any(|r| {
                self.slot_grammars.get(r.slot).and_then(Option::as_ref).is_some()
            });
            if super::should_time_plain_step(res.is_ok(), false, any_grammar) {
                self.engine.ecu_timers.record_plain_step(rows.len(), step_ms);
            }
            self.engine.maybe_trim_concurrent_engram(rows.len());
            res
        }

        fn token_text(&mut self, slot: usize, token: i32) -> String {
            let text = self.decoders[slot]
                .as_mut()
                .map(|d| d.push_token(token))
                .unwrap_or_default();
            if let Some(st) = self.slot_drafts[slot].as_mut() {
                st.push_text(&text);
                if let Some((key, _)) = st.session_pattern_binding() {
                    self.engine
                        .session_patterns
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .ingest(key, &[token], Instant::now());
                }
            }
            let mut exited_thinking = false;
            if let Some(gram) = self.slot_grammars[slot].as_mut() {
                let was_thinking = gram.is_in_thinking();
                let is_eos = token == ENDOFTEXT_ID || token == IM_END_ID;
                let raw = self.engine.grammar_vocab.raw_piece(token);
                let bytes = if raw.is_empty() { text.as_bytes() } else { raw };
                if !gram.advance_bytes(token, bytes, is_eos) {
                    warn!(slot, token, "grammar rejected committed concurrent token");
                }
                exited_thinking = was_thinking && !gram.is_in_thinking();
            }
            let think_end_hit = self.think_ids().1 == Some(token);
            if (exited_thinking || think_end_hit)
                && let Some(tr) = self
                    .pool
                    .as_deref_mut()
                    .and_then(|p| p.spec.as_mut())
                    .and_then(|sp| sp.slot_spec_trackers.get_mut(slot))
            {
                reset_spec_cooldown_on_json_entry(tr, true, false);
            }
            text
        }

        fn on_token_committed(&mut self, slot: usize, token: i32) {
            let need_draft_text = self.slot_drafts[slot]
                .as_ref()
                .is_some_and(|st| st.tool_grammar.is_some() || st.json_lookahead.is_some());
            let decoded_text = if need_draft_text {
                self.decoders[slot]
                    .as_mut()
                    .map(|d| d.push_token(token))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            if let Some(st) = self.slot_drafts[slot].as_mut() {
                if need_draft_text {
                    st.push_text(&decoded_text);
                }
                if let Some((key, _)) = st.session_pattern_binding() {
                    self.engine
                        .session_patterns
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .ingest(key, &[token], Instant::now());
                }
            }
            let mut exited_thinking = false;
            if let Some(gram) = self.slot_grammars[slot].as_mut() {
                let was_thinking = gram.is_in_thinking();
                let is_eos = token == ENDOFTEXT_ID || token == IM_END_ID;
                let raw = self.engine.grammar_vocab.raw_piece(token);
                let bytes = if !raw.is_empty() {
                    raw
                } else if need_draft_text {
                    decoded_text.as_bytes()
                } else {
                    b""
                };
                if !gram.advance_bytes(token, bytes, is_eos) {
                    warn!(slot, token, "grammar rejected committed concurrent token");
                }
                exited_thinking = was_thinking && !gram.is_in_thinking();
            }
            let think_end_hit = self.think_ids().1 == Some(token);
            if (exited_thinking || think_end_hit)
                && let Some(tr) = self
                    .pool
                    .as_deref_mut()
                    .and_then(|p| p.spec.as_mut())
                    .and_then(|sp| sp.slot_spec_trackers.get_mut(slot))
            {
                reset_spec_cooldown_on_json_entry(tr, true, false);
            }
        }

        fn release_slot(&mut self, slot: usize) {
            if self.engine.bg_prefill.as_ref().is_some_and(|bg| bg.slot == slot)
                && !self.engine.dual_stream_prefill_in_flight()
            {
                self.engine.bg_prefill = None;
            }
            self.decoders[slot] = None;
            self.samplers[slot] = None;
            self.slot_grammars[slot] = None;
            self.clear_slot_draft_state(slot);
            if let Some(spec) = self.pool.as_deref_mut().and_then(|p| p.spec.as_mut()) {
                if let Some(tr) = spec.slot_spec_trackers.get_mut(slot) {
                    tr.reset();
                }
                if let Err(err) = spec.release_slot(
                    slot,
                    &self.engine.mem_ops,
                    self.engine.backend.raw_stream(),
                ) {
                    warn!(slot, error = %err, "failed to wipe the slot's DFlash2 shortlist appendix");
                }
            }
            let keep = self.burst_reserve();
            if super::should_reclaim_idle_vmm(
                self.engine.hardware_profile.unified_memory,
                self.engine.total_vram_bytes,
            ) && self.decoders.iter().all(Option::is_none)
                && self.engine.bg_prefill.is_none()
                && let Some(pool) = self.pool.as_deref_mut()
            {
                let _ = self.engine.backend.synchronize();
                let _ = pool.reclaim_idle_kv_pages(0);
                let _ = pool.reclaim_idle_slot_states(keep);
            }
        }

        fn scrub_vram_on_release(&self) -> bool {
            self.engine.scrub_vram_on_release
        }

        fn scrub_single_stream(&mut self) {
            if let Err(err) = self.engine.scrub_single_stream_state() {
                warn!(error = %err, "failed to scrub the single-stream copy of a slot's state");
            }
        }

        fn scrub_released_slot(&mut self, slot: usize, private_pages: &[u32], zdr: bool) {
            if !should_scrub_slot_vram(zdr, self.engine.scrub_vram_on_release) {
                return;
            }
            let Some(pool) = self.pool.as_deref() else {
                return;
            };
            if let Err(err) = self.engine.scrub_concurrent_slot(pool, slot, private_pages) {
                warn!(slot, error = %err, "failed to scrub the released slot's VRAM");
                if zdr {
                    qwen4_kernels::global_kernel_coverage().record_zdr_unscrubbed_exit();
                }
            }
        }

        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (
                self.engine.tokenizer.think_open_id(),
                self.engine.tokenizer.think_close_id(),
            )
        }

        fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
            if !zdr {
                self.engine.trace_ring.push(trace);
            }
        }

        fn try_promote_lone_slot(
            &mut self,
            slot: usize,
            sched: &mut ConcurrentScheduler,
            mut ls: LiveConcurrentSlot,
            poll_new_jobs: &mut dyn FnMut() -> Option<ConcurrentJob>,
        ) -> LoneSlotPromotion {
            if self.slot_grammars.get(slot).and_then(Option::as_ref).is_some()
                || ls.job.input.json_schema.is_some()
            {
                return LoneSlotPromotion::Skipped(ls);
            }
            let page_table = match sched.slot_state(slot) {
                Some(st) => st.page_table.clone(),
                None => return LoneSlotPromotion::Skipped(ls),
            };
            let written_kv = ls.history.len().saturating_sub(1);
            {
                let Some(pool) = self.pool.as_deref_mut() else {
                    return LoneSlotPromotion::Skipped(ls);
                };
                if let Err(err) = self.engine.flush_deferred_gdn_replay_slots(pool, &[slot]) {
                    tracing::warn!(slot, error = %err, "deferred GDN flush failed before single-stream promotion");
                    return LoneSlotPromotion::Skipped(ls);
                }
                if let Err(err) = self.engine.copy_slot_state_to_single_stream(
                    pool,
                    slot,
                    &page_table,
                    written_kv,
                ) {
                    return LoneSlotPromotion::Failed {
                        ls,
                        err: format!("{err:#}"),
                    };
                }
                if let (Some(spec), Some(d)) = (
                    pool.spec.as_ref().filter(|s| slot < s.spec_slots),
                    self.engine.dflash2.as_mut(),
                ) && d.ring.bytes() == CONCURRENT_SPEC_RING_BYTES
                {
                    if let Err(err) = self.engine.mem_ops.memcpy_dtod_async(
                        d.ring.device_ptr(),
                        spec.ring_ptr(slot),
                        CONCURRENT_SPEC_RING_BYTES,
                        self.engine.backend.raw_stream(),
                    ) {
                        return LoneSlotPromotion::Failed {
                            ls,
                            err: format!("{err:#}"),
                        };
                    }
                    d.coverage = spec.dflash2_coverage[slot];
                } else if let Some(d) = self.engine.dflash2.as_mut() {
                    d.coverage.reset();
                }
            }
            self.engine.cur_pos = written_kv as i32;
            self.engine.invalidate_qsa();
            self.engine.next_rope_pos = ls.rope_pos;
            self.engine.active_ssm_bank = 0;
            self.engine.vram_state_clean_key = None;
            self.engine.live_single_prefix = None;
            self.engine.vram_kv_prefix_sig = None;

            let use_fused_topk = self.engine.can_use_fused_nvfp4_lmhead_topk();
            let decode_out_mode = select_decode_output_mode(
                &ls.job.input.sampling,
                self.engine.kernels.supports_gpu_argmax(),
                use_fused_topk,
            );
            let use_gpu_fast_sampling = decode_out_mode != DecodeOutputMode::LogitsOnly;
            let use_solo_dflash2 = use_gpu_fast_sampling
                && use_fused_topk
                && self.engine.dflash2.is_some()
                && self.engine.supports_zero_rollback_ckpts();
            let use_shortlist = self.engine.dflash2_use_shortlist(
                self.engine.lm_head_shortlist_ids.is_some()
                    && super::shortlist_prompt_in_domain(ls.prompt())
                    && self
                        .engine
                        .tokenizer
                        .prompt_in_shortlist_ratio(
                            ls.prompt(),
                            &self.engine.shortlist_ids_host,
                        )
                        >= 0.85,
            );
            let req_seed = if ls.job.input.sampling.seed != 0 {
                ls.job.input.sampling.seed
            } else {
                fresh_entropy_seed()
            };
            let mut gpu_rng_step: u32 = 0;

            loop {
                if ls.job.is_cancelled() {
                    return LoneSlotPromotion::Finished { ls, reason: "stop" };
                }
                if let Some(arriving) = poll_new_jobs() {
                    let cur_pt = sched
                        .slot_state(slot)
                        .map(|s| s.page_table.clone())
                        .unwrap_or_default();
                    let cur_kv = ls.history.len().saturating_sub(1);
                    let shared_rows = sched.slot_shared_rows(slot);
                    if let Some(pool) = self.pool.as_deref_mut() {
                        if let Err(err) = self.engine.copy_prefill_state_to_slot(
                            pool,
                            slot,
                            &cur_pt,
                            cur_kv,
                            shared_rows,
                        ) {
                            return LoneSlotPromotion::Failed {
                                ls,
                                err: format!("{err:#}"),
                            };
                        }
                        if let Some(spec) = pool.spec.as_mut().filter(|s| slot < s.spec_slots) {
                            spec.ssm_bank[slot] = 0;
                            if let Some(d) = self.engine.dflash2.as_ref()
                                && d.ring.bytes() == CONCURRENT_SPEC_RING_BYTES
                            {
                                if let Err(err) = self.engine.mem_ops.memcpy_dtod_async(
                                    spec.ring_ptr(slot),
                                    d.ring.device_ptr(),
                                    CONCURRENT_SPEC_RING_BYTES,
                                    self.engine.backend.raw_stream(),
                                ) {
                                    return LoneSlotPromotion::Failed {
                                        ls,
                                        err: format!("{err:#}"),
                                    };
                                }
                                spec.dflash2_coverage[slot] = d.coverage;
                            }
                        }
                    }
                    return LoneSlotPromotion::Preempted {
                        ls,
                        arriving: Box::new(arriving),
                    };
                }

                let rem_tokens = ls.job.input.max_tokens.saturating_sub(ls.generated.len());
                let rem_seq = self
                    .engine
                    .config
                    .max_seq_len
                    .saturating_sub(self.engine.cur_pos as usize);
                let think_cap = ls
                    .think
                    .as_ref()
                    .and_then(ThinkingBudgetTracker::remaining_before_limit)
                    .unwrap_or(MAX_VERIFY_DRAFTS);
                let spec_budget = MAX_VERIFY_DRAFTS
                    .min(rem_tokens.saturating_sub(1))
                    .min(rem_seq.saturating_sub(1))
                    .min(think_cap);
                let dflash2_ready = use_solo_dflash2
                    && spec_budget >= 1
                    && self
                        .engine
                        .dflash2
                        .as_ref()
                        .is_some_and(|d| dflash2_ring_ready(d, self.engine.cur_pos));

                if dflash2_ready {
                    let draft_len = self.engine.dflash2.as_ref().map_or(0, |d| d.draft_len);
                    if let Err(err) = self.engine.upload_gpu_sample_ctrl(
                        1,
                        &ls.job.input.sampling,
                        req_seed,
                        gpu_rng_step,
                    ) {
                        return LoneSlotPromotion::Failed {
                            ls,
                            err: format!("{err:#}"),
                        };
                    }
                    gpu_rng_step = gpu_rng_step.wrapping_add(1);
                    let drafts = match self.engine.dflash2_draft(
                        ls.next_token,
                        spec_budget,
                        draft_len,
                        use_shortlist,
                    ) {
                        Ok(d) => d,
                        Err(err) => {
                            return LoneSlotPromotion::Failed {
                                ls,
                                err: format!("{err:#}"),
                            };
                        }
                    };
                    let k = drafts.len().min(spec_budget);
                    if k > 0 {
                        let verify_b = k + 1;
                        let stream = self.engine.backend.raw_stream();
                        if let Some(ref bank) = self.engine.ckpt_bank
                            && let Err(err) = bank.save_ple_pre(
                                &self.engine.mem_ops,
                                stream,
                                self.engine.ple_layer1.as_ref(),
                            )
                        {
                            return LoneSlotPromotion::Failed {
                                ls,
                                err: format!("{err:#}"),
                            };
                        }
                        let mut verify_tokens = [0i32; MAX_DECODE_BATCH];
                        let mut verify_pos = [0i32; MAX_DECODE_BATCH];
                        verify_tokens[0] = ls.next_token;
                        verify_pos[0] = ls.rope_pos;
                        for j in 0..k {
                            verify_tokens[j + 1] = drafts[j];
                            verify_pos[j + 1] = ls.rope_pos + 1 + j as i32;
                        }
                        let hist_len = ls.history.len();
                        let prefix_take = hist_len.saturating_sub(1).min(3);
                        let mut engram_window = [0i32; MAX_DECODE_BATCH + 4];
                        let src_start = hist_len.saturating_sub(1 + prefix_take);
                        engram_window[..prefix_take]
                            .copy_from_slice(&ls.history[src_start..src_start + prefix_take]);
                        engram_window[prefix_take..prefix_take + verify_b]
                            .copy_from_slice(&verify_tokens[..verify_b]);

                        if let Err(err) = self.engine.upload_gpu_sample_ctrl(
                            0,
                            &ls.job.input.sampling,
                            req_seed,
                            gpu_rng_step,
                        ) {
                            return LoneSlotPromotion::Failed {
                                ls,
                                err: format!("{err:#}"),
                            };
                        }
                        gpu_rng_step = gpu_rng_step.wrapping_add(1);
                        let old_pos = self.engine.cur_pos;
                        if let Err(err) = self.engine.dispatch_decode_batch_graph(
                            &verify_tokens[..verify_b],
                            &verify_pos[..verify_b],
                            old_pos,
                            &engram_window[..prefix_take + verify_b],
                            prefix_take,
                            decode_out_mode,
                        ) {
                            return LoneSlotPromotion::Failed {
                                ls,
                                err: format!("{err:#}"),
                            };
                        }
                        let (accepted_ids, num_accepted) =
                            match self.engine.sync_and_read_mtp_verify(k) {
                                Ok(v) => v,
                                Err(err) => {
                                    return LoneSlotPromotion::Failed {
                                        ls,
                                        err: format!("{err:#}"),
                                    };
                                }
                            };
                        let all_accepted = num_accepted == k + 1;
                        let drafts_matched = if all_accepted {
                            k
                        } else {
                            num_accepted.saturating_sub(1)
                        };
                        let adv = drafts_matched + 1;
                        let trans =
                            decide_ssm_bank_transition(self.engine.active_ssm_bank, adv, verify_b);
                        if !all_accepted
                            && let (Some(bank), Some(replay_fn)) = (
                                self.engine.ckpt_bank.as_ref(),
                                self.engine.kernels.gdn_replay_all30_sm120.as_ref(),
                            )
                            && let Err(err) = bank.replay_and_restore_slot(
                                &self.engine.mem_ops,
                                stream,
                                (drafts_matched, verify_b),
                                (
                                    self.engine.active_ssm_pool_ptr(),
                                    self.engine.alt_ssm_pool_ptr(),
                                    &self.engine.conv_state_pool,
                                ),
                                replay_fn,
                                (
                                    self.engine.ple_layer1.as_ref(),
                                    self.engine
                                        .kernels
                                        .splice_ple_conv_state_after_reject_gpu
                                        .as_ref(),
                                    self.engine.use_pdl,
                                ),
                            )
                        {
                            return LoneSlotPromotion::Failed {
                                ls,
                                err: format!("{err:#}"),
                            };
                        }
                        self.engine.active_ssm_bank = trans.next_bank;
                        self.engine.cur_pos = old_pos + adv as i32;
                        self.engine.next_rope_pos = ls.rope_pos + adv as i32;
                        if let Err(err) = self.engine.dflash2_ingest_forward(
                            old_pos as usize,
                            adv,
                            self.engine.cur_pos as usize,
                        ) {
                            return LoneSlotPromotion::Failed {
                                ls,
                                err: format!("{err:#}"),
                            };
                        }
                        for &d_tok in &accepted_ids[..drafts_matched] {
                            ls.rope_pos += 1;
                            if let Some(reason) =
                                accept_concurrent_token(self, sched, slot, &mut ls, d_tok)
                            {
                                return LoneSlotPromotion::Finished { ls, reason };
                            }
                        }
                        let raw_final = accepted_ids[drafts_matched];
                        let final_tok = ls.enforce_thinking_budget(sched, raw_final);
                        ls.rope_pos += 1;
                        if let Some(reason) =
                            accept_concurrent_token(self, sched, slot, &mut ls, final_tok)
                        {
                            return LoneSlotPromotion::Finished { ls, reason };
                        }
                        continue;
                    }
                }

                let tok_arr = [ls.next_token];
                let pos_arr = [ls.rope_pos];
                let prefix_len = ls.history.len().saturating_sub(1);
                if use_gpu_fast_sampling
                    && use_fused_topk
                    && let Err(err) = self.engine.upload_gpu_sample_ctrl(
                        0,
                        &ls.job.input.sampling,
                        req_seed,
                        gpu_rng_step,
                    )
                {
                    return LoneSlotPromotion::Failed {
                        ls,
                        err: format!("{err:#}"),
                    };
                }
                if use_gpu_fast_sampling && use_fused_topk {
                    gpu_rng_step = gpu_rng_step.wrapping_add(1);
                }
                let old_pos = self.engine.cur_pos;
                if let Err(err) = self.engine.dispatch_decode_batch_graph(
                    &tok_arr,
                    &pos_arr,
                    old_pos,
                    &ls.history,
                    prefix_len,
                    decode_out_mode,
                ) {
                    return LoneSlotPromotion::Failed {
                        ls,
                        err: format!("{err:#}"),
                    };
                }
                self.engine.cur_pos += 1;
                self.engine.next_rope_pos += 1;
                if self.engine.dflash2.is_some()
                    && let Err(err) = self.engine.dflash2_ingest_forward(
                        old_pos as usize,
                        1,
                        self.engine.cur_pos as usize,
                    )
                {
                    return LoneSlotPromotion::Failed {
                        ls,
                        err: format!("{err:#}"),
                    };
                }
                let next_tok_res = if use_gpu_fast_sampling {
                    let out_ptr = self.engine.scratch.argmax_out_ids.device_ptr();
                    self.engine.sync_and_read_i32_ids(out_ptr, 1).map(|v| v[0])
                } else {
                    self.engine.sync_and_read_logits(1).map(|()| {
                        let sampler = self.samplers[slot]
                            .get_or_insert_with(|| TokenSampler::new(ls.job.input.sampling.seed));
                        sampler.sample(
                            &self.engine.host_logits[..VOCAB_SIZE],
                            &ls.job.input.sampling,
                            &ls.generated,
                        )
                    })
                };
                let raw_tok = match next_tok_res {
                    Ok(tok) => tok,
                    Err(err) => {
                        return LoneSlotPromotion::Failed {
                            ls,
                            err: format!("{err:#}"),
                        };
                    }
                };
                let tok = ls.enforce_thinking_budget(sched, raw_tok);
                ls.rope_pos += 1;
                if let Some(reason) = accept_concurrent_token(self, sched, slot, &mut ls, tok) {
                    return LoneSlotPromotion::Finished { ls, reason };
                }
            }
        }
    }

    impl LiveQwen4Engine {
        pub(crate) fn with_prefill_stop<R>(
            &mut self,
            stop_flag: &Arc<std::sync::atomic::AtomicBool>,
            run: impl FnOnce(&mut Self) -> R,
        ) -> R {
            let previous = self.single_stop.replace(Arc::clone(stop_flag));
            let result = run(self);
            self.single_stop = previous;
            result
        }


        pub fn concurrent_decode_unavailable_reason(&self) -> Option<String> {
            let has_v13_multi_slot_kernels = self.kernels.gdn_decode_multi_slot_v13_sm120.is_some()
                && self
                    .kernels
                    .full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120
                    .is_some()
                && self
                    .kernels
                    .full_attn_paged_fp8_decode_multi_slot_v13_sm120
                    .is_some();
            concurrent_decode_unavailable_reason(
                self.kv_cache_dtype,
                has_v13_multi_slot_kernels,
                self.can_use_fused_nvfp4_lmhead_topk(),
                self.max_prefill_chunk,
                self.linear_layer_indices.iter().flatten().count(),
            )
        }

        pub(in crate::gpu_engine) fn concurrent_decode_supported(&self) -> bool {
            self.concurrent_decode_unavailable_reason().is_none()
        }

        pub fn enable_concurrent_batching(&mut self) -> Result<Option<SlotCapacityPlan>> {
            self.enable_concurrent_batching_with_max_slots(None)
        }

        pub fn enable_concurrent_batching_with_max_slots(
            &mut self,
            max_slots_override: Option<usize>,
        ) -> Result<Option<SlotCapacityPlan>> {
            if let Some(ref cb) = self.concurrent {
                return Ok(Some(cb.plan));
            }
            if !self.concurrent_decode_supported() {
                return Ok(None);
            }
            self.backend.make_current()?;
            let (cuda_free, _) = self.mem_ops.mem_get_info()?;
            let proc_mem_avail = if self.hardware_profile.unified_memory {
                read_proc_mem_available_bytes()
            } else {
                None
            };
            let cgroup_avail = if self.hardware_profile.unified_memory {
                read_cgroup_v2_available_bytes()
            } else {
                None
            };
            let free = uma_effective_free_vram_bytes(
                self.hardware_profile.unified_memory,
                cuda_free,
                proc_mem_avail,
                cgroup_avail,
            );
            if self.hardware_profile.unified_memory && free > cuda_free {
                info!(
                    cuda_free_mib = cuda_free / (1024 * 1024),
                    effective_free_mib = free / (1024 * 1024),
                    "recovered reclaimable Linux page cache into unified-memory pool budget"
                );
            }
            let defaults = vram_capacity_defaults(self.total_vram_bytes);
            let max_slots = max_slots_override
                .map_or(defaults.max_concurrent_slots, |n| {
                    n.min(qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS)
                });
            let want_spec =
                parse_default_on_env(std::env::var("QWEN4_CONCURRENT_SPEC").ok().as_deref())
                    && self.dflash2.as_ref().is_some_and(|d| d.fp8.is_some())
                    && self.kernels.v25_loaded().iter().all(|&ok| ok);
            let target_kv_pages =
                target_concurrent_kv_pages_for_ctx(self.total_vram_bytes, self.config.max_seq_len);
            let Some((plan, spec_plan)) = plan_concurrent_pool_with_spec_for_ctx(
                free,
                self.kv_cache_dtype,
                CONCURRENT_SLOT_STATE_BYTES,
                max_slots,
                target_kv_pages,
                self.config.max_seq_len,
                want_spec.then_some(SpecLmHead {
                    vocab_size: VOCAB_SIZE,
                    fused: self.wave3c.v27_fused_lmhead,
                }),
            ) else {
                return Ok(None);
            };
            let mut pool = ConcurrentGpuPool::alloc(&self.backend, &plan, self.config.max_seq_len)?;
            if let Some(sp) = spec_plan {
                let conc_shortlist =
                    &self.shortlist_ids_host[..self.shortlist_ids_host.len().min(super::V10_SHORTLIST_MAX_TOKENS)];
                let max_verify_rows = super::adaptive_spec_k_max_verify_rows_for_hw(
                    self.hardware_profile.sm_count,
                    self.hardware_profile.unified_memory,
                );
                let spec = ConcurrentSpecPool::new(
                    &self.backend,
                    sp.spec_slots,
                    SpecLmHead {
                        vocab_size: VOCAB_SIZE,
                        fused: self.wave3c.v27_fused_lmhead,
                    },
                    conc_shortlist,
                    max_verify_rows,
                )?;
                info!(
                    spec_slots = spec.spec_slots,
                    spec_mib = spec.device_bytes() / (1024 * 1024),
                    "allocated concurrent speculative pool"
                );
                pool.spec = Some(spec);
            }
            let scheduler =
                ConcurrentScheduler::new(&plan, self.kv_cache_dtype, self.max_prefill_chunk)
                    .map_err(|err| anyhow!("create concurrent scheduler: {err}"))?;
            info!(
                slots = plan.slots,
                kv_pages = plan.kv_pages,
                kv_mib = plan.kv_pages
                    * qwen4_core::NUM_FULL_ATTENTION_LAYERS
                    * CONCURRENT_KV_LAYER_PAGE_BYTES
                    / (1024 * 1024),
                state_mib = plan.ssm_bytes / (1024 * 1024),
                "allocated continuous-batching slot pool"
            );
            self.concurrent = Some(ConcurrentBatching {
                scheduler,
                plan,
                pool,
            });
            Ok(Some(plan))
        }

        pub fn run_concurrent_batch<F>(&mut self, initial_jobs: Vec<ConcurrentJob>, poll_new_jobs: F)
        where
            F: FnMut() -> Option<ConcurrentJob>,
        {
            self.run_concurrent_batch_with_control(initial_jobs, poll_new_jobs, |_| {});
        }

        pub fn run_concurrent_batch_with_control<F, C>(
            &mut self,
            initial_jobs: Vec<ConcurrentJob>,
            poll_new_jobs: F,
            mut on_control: C,
        ) where
            F: FnMut() -> Option<ConcurrentJob>,
            C: FnMut(&mut LiveQwen4Engine),
        {
            self.concurrent_telemetry_snapshot = self.concurrent_telemetry();
            let mut cb = self.concurrent.take();
            let (scheduler, pool) = match cb.as_mut() {
                Some(cb) => (Some(&mut cb.scheduler), Some(&mut cb.pool)),
                None => (None, None),
            };
            let slots = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
            let mut backend = EngineSlotBackend {
                engine: self,
                pool,
                decoders: (0..slots).map(|_| None).collect(),
                samplers: (0..slots).map(|_| None).collect(),
                slot_drafts: (0..slots).map(|_| None).collect(),
                slot_grammars: (0..slots).map(|_| None).collect(),
                forced_plain_slots: Vec::new(),
                on_control: Some(&mut on_control),
                system_role_tokens: None,
            };
            run_concurrent_batch_with(&mut backend, scheduler, initial_jobs, poll_new_jobs);
            self.concurrent = cb;
            self.concurrent_telemetry_snapshot = None;
        }

        pub fn admit_slot(
            &mut self,
            job_id: u64,
            priority: crate::tool_routing::RequestPriority,
            prompt_len: usize,
            max_tokens: usize,
        ) -> Result<usize> {
            let cb = self
                .concurrent
                .as_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            let priority = match priority {
                crate::tool_routing::RequestPriority::Interactive => {
                    qwen4_cache::paged_slot_pool::SlotPriority::Interactive
                }
                crate::tool_routing::RequestPriority::Background => {
                    qwen4_cache::paged_slot_pool::SlotPriority::Background
                }
            };
            cb.scheduler
                .admit(job_id, priority, prompt_len, max_tokens)
                .map_err(|err| anyhow!("admit slot: {err}"))
        }

        pub fn plan_concurrent_step(&self) -> Option<StepPlan> {
            self.concurrent.as_ref().map(|cb| cb.scheduler.plan_step())
        }

        pub fn has_active_slots(&self) -> bool {
            self.concurrent
                .as_ref()
                .is_some_and(|cb| cb.scheduler.has_active_slots())
        }

        pub fn release_slot(&mut self, slot: usize) -> Result<()> {
            let cb = self
                .concurrent
                .as_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            cb.scheduler
                .release(slot)
                .map(|_| ())
                .map_err(|err| anyhow!("release slot {slot}: {err}"))
        }

        pub fn concurrent_telemetry(&self) -> Option<qwen4_cache::paged_slot_pool::PoolTelemetry> {
            concurrent_pool_view(
                self.concurrent.as_ref().map(|cb| cb.scheduler.telemetry()),
                self.concurrent_telemetry_snapshot,
            )
        }
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {

}
