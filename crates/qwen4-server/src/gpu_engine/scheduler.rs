
use qwen4_core::KvCacheDType;

use crate::qwen4_sampler::SamplingParams;
use super::config_and_types::*;
use super::prefix_and_caches::*;
#[cfg(any(feature = "cuda", test))]
use super::spec_and_grammar::*;


/// Hardware-aware active prefill chunk width while `active_decode_slots` streams are decoding:
/// - Idle (`0` decoding): full `base_chunk` (`2048` on GB10, `1024` on RTX 5090).
/// - Decoding (`1`): one full-GPU `2,048`-token slice on unified-memory GB10, then decode.
///   Decode already consumes most of the 252 GB/s bus, so a concurrent prefill only reaches
///   ~2.8K tok/s; a full-GPU slice reaches ~6.7K tok/s and a lone 4K prompt finishes in ~1.1 s.
/// - Decoding (`>= 2`): `1,024` tokens on unified-memory GB10 (about 200 ms per slice).
/// - Discrete high-bandwidth GPUs (`1.8 TB/s`): `1,024` tokens throughout.
pub fn resolve_active_prefill_chunk(
    active_decode_slots: usize,
    base_chunk: usize,
    unified_memory: bool,
    env_override: Option<usize>,
) -> usize {
    if active_decode_slots == 0 {
        return base_chunk.max(64);
    }
    // GB10 unified memory: one short stream tolerates a 1,024-token prefill chunk (about 200 ms)
    // and the 4K TTFT falls from ~2.5 s to ~1.1 s. With two or more streams decoding, 512 keeps
    // the per-tick pause near 100 ms while still moving a long prompt four times faster than the
    // old 256-token chunk.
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

/// Maximum number of newly arriving short requests to prefill in a single scheduler tick while
/// `decoding` slots are already live. On unified-memory GB10 (`237 GB/s`), every separate prefill
/// call streams `~40-55 ms` of model weights, so admitting 5-8 short prompts in one tick causes a
/// `~440 ms` p99 ITL spike during burst ramps; ramping up to 4 for `decoding < 4` and capping to
/// `1` once `decoding >= 4` keeps ramp ITL bounded while discrete high-bandwidth GPUs keep the
/// full token budget.
pub fn resolve_max_new_admits_per_tick(decoding: usize, unified_memory: bool) -> usize {
    if !unified_memory || decoding == 0 {
        usize::MAX
    } else if decoding < 4 {
        4
    } else {
        1
    }
}

/// Adaptive `(chunk_tokens, decode_ticks_per_chunk)` cadence for an in-flight chunked prefill:
/// - Idle (`decoding == 0`): full `base_chunk` every tick.
/// - Discrete GPUs (`!unified_memory`): full `resolve_active_prefill_chunk` every tick (`1024`).
/// - Unified-memory GB10 with multiple long prompts queued (`pending_long_count >= 1`, e.g.
///   concurrent multi-tool workflows or burst waves): full `base_chunk` (`2048`-token) chunks `1:1`
///   to halve weight-streaming overhead and slash TTFT while still interleaving decode between chunks.
/// - Unified-memory GB10 with a lone long prompt arriving into `decoding == 1`: 1,024-token
///   chunks every tick (about 1.2 s for 4K instead of 2.5 s at 256).
/// - Unified-memory GB10 with a long prompt arriving into `decoding >= 2` active short streams:
///   `512`-token chunks every tick for the first `5,000 ms` (about 100 ms pause per tick), then
///   `1,024`-token chunks. This keeps multi-turn/agent waves moving instead of throttling a lone
///   long prompt to 128 tokens every 20 decode ticks.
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
        // Throughput workloads (multi-turn sessions, agent waves) keep one long prompt moving
        // every tick. 512-token first chunks cost a short stream about 100 ms per tick; after
        // 5 s the chunk widens to 1,024. The old 128-token / 20-tick throttle let a single 4K
        // prompt take more than 10 s while eight slots decoded, which lost H3 C=8/C=16 waves.
        if waited_ms >= 5_000.0 {
            (2048usize.min(base_chunk.max(64)), 1)
        } else {
            (1024usize.min(base_chunk.max(64)), 1)
        }
    } else {
        // decoding == 1: give the prefill the whole GPU for one 2,048-token slice, then decode
        // between slices. On GB10 a concurrent prefill only reaches ~2.8K tok/s because decode
        // already consumes most of the 252 GB/s bus; a full-GPU slice reaches ~6.7K tok/s and the
        // lone 4K TTFT falls to ~1.1 s while the short stream pauses ~300 ms per slice.
        (2048.min(base_chunk.max(64)), 1)
    }
}

/// One chunk of prompt tokens to prefill this iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunk {
    pub slot: usize,
    pub start: usize,
    pub len: usize,
}

/// What one iteration runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPlan {
    pub path: BatchPath,
    pub decode_slots: Vec<usize>,
    pub prefill: Option<PrefillChunk>,
    pub spec_mode: qwen4_cache::paged_slot_pool::SpecMode,
}

/// Per-slot request progress.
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

/// L1 `.q4state` prefix a request restores: `key` identifies the snapshot, `tokens` its length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L1PrefixHint {
    pub key: u64,
    pub tokens: usize,
}

/// A slot admitted by [`ConcurrentScheduler::admit_with_shared_prefix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPrefixAdmission {
    pub slot: usize,
    /// Leading KV rows the slot maps read-only from a pinned L1 prefix (whole pages, `0` when
    /// nothing is shared). The prefill copy must not write them.
    pub shared_rows: usize,
    /// Private tail page of an unaligned prefix; its leading `copy_tokens` rows are the prefix
    /// rows the prefill copy writes from the contiguous cache (`None` when 16-token aligned).
    pub boundary_copy: Option<qwen4_cache::paged_slot_pool::BoundaryCopyPlan>,
}

/// Most output pages an admission must find free beyond its prompt pages: a request may only
/// start when the pool can also hold `min(256, ceil(max_tokens / 16))` pages of its answer, so a
/// burst of admissions cannot fill the pool and cut answers off mid-JSON. The pages are checked,
/// not reserved.
pub const ADMISSION_OUTPUT_HEADROOM_MAX_PAGES: usize = 256;

/// Free KV pages an admission needs: its `private_prompt_pages` plus the output headroom of
/// [`ADMISSION_OUTPUT_HEADROOM_MAX_PAGES`].
pub fn admission_kv_pages_needed(private_prompt_pages: usize, max_tokens: usize) -> usize {
    private_prompt_pages
        + max_tokens
            .div_ceil(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS)
            .min(ADMISSION_OUTPUT_HEADROOM_MAX_PAGES)
}

/// Background admissions while slots decode wait until prefill stalls are below this share of
/// recent decode time.
pub const STALL_BUDGET_MAX_SHARE: f64 = 0.35;
/// A background job that waited this long is admitted whatever the stall share (no starvation).
pub const STALL_BUDGET_MAX_WAIT_MS: f64 = 1500.0;
/// Per-tick decay of the rolling stall / decode times: an event 10 ticks old weighs `0.35`.
pub(in crate::gpu_engine) const STALL_SHARE_DECAY: f64 = 0.9;

/// Whether a job may be admitted (prefilled) while other slots decode. `Interactive` jobs
/// always are. A `Background` job is admitted at most once per decode tick, and only while
/// prefill stalls take under [`STALL_BUDGET_MAX_SHARE`] of recent decode time or once it has
/// waited [`STALL_BUDGET_MAX_WAIT_MS`]: a burst of 32 background prefills would otherwise
/// freeze every live stream for the whole burst.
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

/// A pinned shared prefix and the scheduler clock of its last pin or hit.
#[derive(Debug, Clone)]
pub(in crate::gpu_engine) struct PinnedPrefix {
    pub(in crate::gpu_engine) key: u64,
    pub(in crate::gpu_engine) last_used: u64,
    pub(in crate::gpu_engine) hit_count: u64,
    pub(in crate::gpu_engine) tokens: usize,
    /// Who an automatic system-prefix pin belongs to (`None` for an L1 `.q4state` prefix).
    pub(in crate::gpu_engine) auto: Option<AutoPinOwner>,
}

/// The owner of an automatically pinned system prefix: only a request of the same tenant scope
/// with exactly these tokens may alias its pages, and only while some claim on it is live.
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

    /// Adds the claim of `hint`'s run until `now + hint.ttl`, replacing that run's earlier one
    /// (a run's claim lasts until its latest request's deadline).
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

/// One request's hold on an automatic pin: its run (`None` when it names none) and deadline.
#[derive(Debug, Clone)]
pub(in crate::gpu_engine) struct PrefixClaim {
    pub(in crate::gpu_engine) run_id: Option<String>,
    pub(in crate::gpu_engine) expires_at: std::time::Instant,
}

/// The leading system prompt a request may share (see [`auto_system_prefix_hint`]), with the
/// owner, exact tokens and lifetime its pin is bound to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoPrefixHint {
    /// [`auto_system_prefix_key`] of `tenant` and `prefix`.
    pub key: u64,
    /// `prefix.len()`: whole 16-token pages.
    pub tokens: usize,
    /// Tenant scope; requests of another scope (or the anonymous one) never share the pin.
    pub tenant: Option<String>,
    /// Run whose claim the pin carries, so deleting the run releases it.
    pub run_id: Option<String>,
    /// The exact prefix tokens; a lookup compares them, so a key collision never aliases.
    pub prefix: std::sync::Arc<[i32]>,
    /// How long this request may keep the pin alive.
    pub ttl: std::time::Duration,
    /// Deletion generation stamped at admission, so a run deleted mid-prefill never pins.
    pub run_generation: qwen4_cache::RunGeneration,
    /// Whether this request may create or extend a pin (`false` on read-only / `final_turn`
    /// requests, which still CoW-share existing pins without writing new ones).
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

/// Shortest prompt whose leading system block is pinned automatically.
pub const AUTO_PREFIX_MIN_PROMPT_TOKENS: usize = 512;
/// Shortest leading system block (through its `<|im_end|>`) pinned automatically.
pub const AUTO_PREFIX_MIN_TOKENS: usize = 256;
/// Free KV pages the pool must still hold for a request to pin its system prefix.
pub const AUTO_PREFIX_PIN_MIN_FREE_PAGES: usize = 2048;

/// Rows of `prompt`'s leading `system` block(s) worth pinning: the prompt holds at least
/// [`AUTO_PREFIX_MIN_PROMPT_TOKENS`], opens with one or more consecutive `<|im_start|>` +
/// `system_role` turns (including Qwen4's prepended reasoning-effort system block), and their
/// combined closing `<|im_end|>` covers at least [`AUTO_PREFIX_MIN_TOKENS`] rows; rounded down
/// to whole 16-token pages so later requests alias it without a boundary copy. Image tokens
/// inside it rule it out. `None` otherwise.
pub fn auto_system_prefix_tokens(prompt: &[i32], system_role: &[i32]) -> Option<usize> {
    use crate::qwen4_tokenizer::{IMAGE_PAD_ID, IM_END_ID, IM_START_ID};
    if system_role.is_empty() || prompt.len() < AUTO_PREFIX_MIN_PROMPT_TOKENS {
        return None;
    }
    let mut pos = 0usize;
    let mut last_block_end = 0usize;
    while pos < prompt.len() {
        // Allow up to 1 separator token (typically `\n`) between consecutive leading system turns.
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

/// Shared-prefix key of an automatically pinned prefix: FNV-1a over its tenant scope and then
/// its tokens, in a domain of its own so it never equals an L1 snapshot key of the same tokens.
/// The scope is length-prefixed and tagged, so the same system prompt gets a different key in
/// every tenant and in the anonymous scope. The pin still verifies owner and exact tokens.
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

/// Whether a request may read/CoW-share an existing system prefix pin (separate from write/pin
/// permission): not ZDR and not blind-key encrypted. Read-only (`cache-write: false`) and
/// `final_turn: true` requests still read existing Auto-L1 and CoW pins.
pub fn auto_prefix_read_allowed(ext: &GenerateRequestExt) -> bool {
    if ext.blind_cache_key.is_some() {
        return false;
    }
    if let Some(c) = ext.contract.as_ref() {
        return !c.zdr;
    }
    ext.generic_prefix_cache_ttl_secs.is_some_and(|t| t > 0)
}

/// Whether a request may leave its system prefix pinned for others: it is not ZDR, not blind-key
/// encrypted, has a positive cache lifetime with cache writes enabled, and is not the final turn.
pub fn auto_prefix_pin_allowed(ext: &GenerateRequestExt) -> bool {
    if ext.final_turn || ext.blind_cache_key.is_some() {
        return false;
    }
    if let Some(c) = ext.contract.as_ref() {
        return !c.zdr && c.cache_ttl_secs > 0;
    }
    ext.generic_prefix_cache_write && ext.generic_prefix_cache_ttl_secs.is_some_and(|t| t > 0)
}

/// Resolves `(tenant_id, ttl_secs, save_allowed)` for the compute-skipping static system-prefix
/// state cache. Separates `cache_read` (`!zdr`) from `cache_write` (`cache_ttl_secs > 0 &&
/// !final_turn`), so `x-perence-cache-write: false` and `final_turn: true` keep read-only
/// Auto-L1 hits while never writing new entries.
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

/// Static system-prefix state cache capacity: 16 entries on >= 64 GiB unified memory (holds all
/// active generic/tool system prompts concurrently at ~1.8 GiB total), 4 on discrete GPUs.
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

/// Host-RAM-aware static system-prefix cache capacity. `StaticPrefixStateCache` lives in host RAM,
/// so discrete GPU hosts (such as RTX 5090 with 64 GiB+ host RAM) scale up to 16 entries instead
/// of thrashing at 4 when serving multiple tenants or listing templates.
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

/// VRAM vision embedding cache limits `(max_entries, max_bytes)`: larger on unified memory so
/// high-concurrency multimodal waves (`C = 32`) do not evict queued jobs' cached images.
pub fn vision_vram_cache_limits(unified_memory: bool) -> (usize, usize) {
    if unified_memory {
        (256, 512 * 1024 * 1024)
    } else {
        (64, 192 * 1024 * 1024)
    }
}

/// Tick-level hysteresis for choosing speculative vs plain decode across the non-hard-vetoed
/// cohort: enters speculation at >= 60% eligible and stays until < 40% eligible, eliminating
/// single-slot 50%-boundary flapping when per-slot probes expire independently.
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

/// Tick-level speculation selector with structured-JSON priority: when any active JSON-grammar
/// slot is spec-eligible, immediately enable speculation so grammar bitmask construction hides
/// behind the 40-layer forward pass instead of trapping early JSON slots in masked `K=1` decode
/// while sibling thinking slots finish `</think>`.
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

/// The shared-prefix hint of `prompt`'s leading system block (see [`auto_system_prefix_tokens`])
/// when [`auto_prefix_pin_allowed`], owned by the request's tenant and run (the contract's, or
/// the generic request's) for the request's cache lifetime.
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

/// Iteration-level scheduler over [`qwen4_cache::paged_slot_pool::PagedSlotPool`].
#[derive(Debug)]
pub struct ConcurrentScheduler {
    pub(in crate::gpu_engine) pool: qwen4_cache::paged_slot_pool::PagedSlotPool,
    pub(in crate::gpu_engine) jobs: [Option<SlotJob>; qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS],
    pub(in crate::gpu_engine) prefill_chunk: usize,
    pub(in crate::gpu_engine) next_seq: u64,
    /// The L1 / auto prefixes pinned in `pool`, with their LRU clock.
    pub(in crate::gpu_engine) pinned_prefixes: Vec<PinnedPrefix>,
    /// Ticks on every pin and shared-prefix hit (the LRU order of `pinned_prefixes`).
    pub(in crate::gpu_engine) lru_clock: u64,
    /// Requests admitted while other slots were decoding.
    pub(in crate::gpu_engine) interleaved_admissions: u64,
    /// Highest live [`Self::shared_prefix_pages_saved`] observed at any admission.
    pub(in crate::gpu_engine) shared_pages_saved_peak: u64,
    /// Whole prefix pages aliased instead of copied, summed over every admission.
    pub(in crate::gpu_engine) shared_pages_saved_total: u64,
    /// Leading system prompts pinned automatically on their first request.
    pub(in crate::gpu_engine) auto_prefix_pins: u64,
    /// Decode growth that failed even after evicting every pinned prefix.
    pub(in crate::gpu_engine) kv_oom_truncations: u64,
    /// Decode ticks where at least one slot ran without speculation for lack of KV pages.
    pub(in crate::gpu_engine) spec_fallback_ticks: u64,
    /// Thinking blocks closed by a request's thinking budget.
    pub(in crate::gpu_engine) thinking_budget_closures: u64,
    /// Admissions (prefills) that ran while other slots were decoding, and their total time.
    pub(in crate::gpu_engine) decode_stall_count: u64,
    pub(in crate::gpu_engine) decode_stall_ms_total: f64,
    /// Decayed recent prefill stall and decode tick time (see [`Self::recent_stall_share`]).
    pub(in crate::gpu_engine) recent_stall_ms: f64,
    pub(in crate::gpu_engine) recent_decode_ms: f64,
    /// Resumable chunked background prefill telemetry (Lever 3).
    pub(in crate::gpu_engine) chunked_prefill_chunks: u64,
    pub(in crate::gpu_engine) chunked_prefill_yields: u64,
    pub(in crate::gpu_engine) chunked_prefill_preemptions: u64,
    /// Last tick's cohort mode for 60%/40% tick-level speculation hysteresis.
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

    /// Slots the pool was sized with (the most requests that can be live at once).
    pub fn capacity_slots(&self) -> usize {
        self.pool
            .telemetry()
            .ssm_slots_total
            .min(qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS)
    }

    /// Whether the most recent cohort-eligible concurrent decode tick ran in speculative mode.
    pub fn last_tick_was_spec(&self) -> bool {
        self.last_tick_was_spec
    }

    /// Admits a request, reserving KV pages for its prompt. Nothing is reserved on failure.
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

    /// [`Self::admit`] for a request restoring the L1 prefix `prefix`: when that prefix is pinned
    /// (and fits the prompt), the slot aliases its whole pages read-only, gets one private page
    /// for an unaligned tail, and private pages for the rest of the prompt. Fails with
    /// `OutOfKvPages` unless the free pages also cover [`admission_kv_pages_needed`]'s output
    /// headroom. Nothing is reserved on failure.
    /// An automatic pin under the same key is never aliased through an L1 hint.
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

    /// `true` when `key` currently has pinned shared prefix pages in the pool.
    pub fn has_shared_prefix(&self, key: u64) -> bool {
        self.pinned_prefixes.iter().any(|p| p.key == key)
    }

    /// [`Self::admit`] for a request whose leading system prompt is `prefix`: it aliases the
    /// automatic pin under `prefix.key` only when that pin belongs to the same tenant scope,
    /// holds exactly the same tokens and is still claimed at `now`; the admission then adds the
    /// request's own claim (its run, until `now + prefix.ttl`). Otherwise it gets private pages.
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

    /// Pins the first `prefix.tokens` rows of `slot`'s pages as the shared L1 prefix
    /// `prefix.key` once the slot holds them. `Ok(false)` when that key is already pinned.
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

    /// [`Self::pin_l1_prefix`] for a leading system prompt found by [`auto_system_prefix_hint`],
    /// owned by its tenant scope and exact tokens and claimed by its run until
    /// `now + prefix.ttl`; counted in [`Self::auto_prefix_pins`]. When the same owner already
    /// pinned it, the request's claim joins that pin instead (`Ok(false)`).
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

    /// Drops lapsed claims on automatic pins and unpins every pin left without one; returns
    /// how many were unpinned. Slots that alias an unpinned prefix keep its pages (each page
    /// holds one reference per mapping slot) until they release them.
    pub fn expire_auto_prefixes(&mut self, now: std::time::Instant) -> usize {
        self.unpin_unclaimed(|_, c| c.expires_at > now)
    }

    /// Drops the claims `run_id` of `tenant_id` holds on automatic pins and unpins every pin
    /// left without one; returns how many were unpinned. Pages stay mapped by live slots.
    pub fn release_run_prefixes(&mut self, tenant_id: &str, run_id: &str) -> usize {
        self.unpin_unclaimed(|owner, c| {
            !(owner.tenant.as_deref() == Some(tenant_id) && c.run_id.as_deref() == Some(run_id))
        })
    }

    /// [`Self::release_run_prefixes`] for every deleted `(tenant, run)`, then
    /// [`Self::expire_auto_prefixes`]; returns how many pins went.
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
            // The pool holds every key of `pinned_prefixes`, so the unpin cannot fail.
            let _ = self.pool.unpin_shared_prefix(*key);
        }
        unpinned.len()
    }

    /// References to KV `page` (one per slot mapping it, plus one while a prefix pins it).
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

    /// Unpins the lowest-value shared prefix scored by `adaptive_ecu::prefix_eviction_value`
    /// (hit frequency x recompute cost per KV page, tie-broken by LRU); `false` when nothing is
    /// pinned. Callers loop only until they have the pages they need, so one KV shortage no longer
    /// drops every warm prefix at once.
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
        // The pool holds every key of `pinned_prefixes`, so the unpin cannot fail.
        let _ = self.pool.unpin_shared_prefix(pin.key);
        true
    }

    /// KV pages on the free list.
    pub fn free_kv_pages(&self) -> usize {
        let t = self.pool.telemetry();
        t.kv_pages_total - t.kv_pages_used
    }

    /// `(used, total)` KV page counts from the paged slot pool.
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

    /// Records one admission (prefill) of `ms` that ran while other slots were decoding.
    pub fn record_decode_stall(&mut self, ms: f64) {
        self.decode_stall_count += 1;
        self.decode_stall_ms_total += ms;
        self.recent_stall_ms += ms;
    }

    /// Records one decode tick of `ms`; older stall and decode time decay by
    /// [`STALL_SHARE_DECAY`].
    pub fn record_decode_tick(&mut self, ms: f64) {
        self.recent_stall_ms *= STALL_SHARE_DECAY;
        self.recent_decode_ms = self.recent_decode_ms * STALL_SHARE_DECAY + ms;
    }

    /// Share of recent wall time live streams spent waiting on prefills (`0` before any).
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

    /// KV pages saved by slots aliasing pinned prefix pages (live gauge: drops as slots release).
    pub fn shared_prefix_pages_saved(&self) -> usize {
        self.pool.shared_pages_saved()
    }

    /// Highest live [`Self::shared_prefix_pages_saved`] seen since boot.
    pub fn shared_prefix_pages_saved_peak(&self) -> u64 {
        self.shared_pages_saved_peak
    }

    /// Prefix pages aliased instead of copied, summed over every admission since boot.
    pub fn shared_prefix_pages_saved_total(&self) -> u64 {
        self.shared_pages_saved_total
    }

    /// Pending requests (prompt lengths, admission order) to admit this tick. With no slot
    /// decoding, every one a free slot takes. Otherwise admissions are interleaved with decode:
    /// oldest first while their prompts sum to at most one prefill chunk (always at least one, so
    /// a long prompt still progresses), so live streams wait for at most about one chunk of
    /// prefill per decode round.
    pub fn admit_chunked_prefill_budget(&self, decoding: usize, pending_prompt_lens: &[usize]) -> usize {
        self.admit_chunked_prefill_budget_with_limit(decoding, pending_prompt_lens, self.prefill_chunk)
    }

    /// Like [`Self::admit_chunked_prefill_budget`], using `chunk_limit` (e.g. hardware-aware
    /// tail-safe `256` tokens on GB10 while decoding) to bound inter-token latency spikes.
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

    /// Counts `n` requests admitted while other slots were decoding.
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

    /// Page table and KV length of an active slot.
    pub fn slot_state(&self, slot: usize) -> Option<&qwen4_cache::paged_slot_pool::SlotState> {
        self.pool.slot(slot)
    }

    /// Rows at the start of `slot` that sit on shared pages (refcount above one, so a pin or
    /// another slot also holds them). Copies into the slot must skip them.
    pub fn slot_shared_rows(&self, slot: usize) -> usize {
        self.pool.slot(slot).map_or(0, |st| {
            st.page_table
                .iter()
                .take_while(|&&p| self.pool.page_refcount(p) > 1)
                .count()
                * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
        })
    }

    /// Plans one iteration: every prefilled, unfinished slot decodes; at most one prompt chunk
    /// is prefilled, `Interactive` before `Background`, oldest admission first.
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

    /// Marks `len` more prompt tokens of `slot` as prefilled.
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

    /// Records `n` decoded tokens, growing the slot's page table (evicting LRU pinned prefixes
    /// when the pool is short; [`Self::kv_oom_truncations`] counts growth that still failed).
    /// Returns `true` once the slot reached `max_tokens`.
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
        // Pages reserved ahead by `reserve_ahead` already cover `rows`.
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

    /// Reserves KV pages so `slot` can hold `kv_len` rows before a speculative step writes up
    /// to `K` rows past its fed token. Never shrinks; all-or-nothing.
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

    /// Frees the slot's pages and SSM state.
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

// ============================================================================================
// Wave 2C: 16-slot iteration-level continuous batching. The driver below owns admission,
// priorities, page growth and retirement; the GPU work sits behind `ConcurrentSlotBackend` so the
// whole policy is unit-tested with a mock backend.
// ============================================================================================

/// GDN (linear-attention) layers holding per-slot recurrent state.
pub(in crate::gpu_engine) const CONCURRENT_GDN_LAYERS: usize =
    qwen4_core::NUM_LAYERS - qwen4_core::NUM_FULL_ATTENTION_LAYERS;

/// Returns a human-readable diagnostic explaining why continuous batching cannot be enabled,
/// or `None` when every prerequisite is satisfied.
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
/// `[32, 128, 128]` BF16 GDN recurrent state of one layer (1 MiB).
pub const CONCURRENT_SSM_LAYER_BYTES: usize = 32 * 128 * 128 * 2;
/// `[8192, 3]` F32 GDN conv shift register of one layer (96 KiB), same layout as single-stream.
pub const CONCURRENT_CONV_LAYER_BYTES: usize = 8192 * 3 * 4;
/// `[8192, 9]` F32 layer-1 PLE conv state (288 KiB).
pub const CONCURRENT_PLE_CONV_BYTES: usize = 8192 * 9 * 4;
/// Recurrent state of one slot: 30 x (SSM + conv) + PLE conv (~33.2 MiB).
pub const CONCURRENT_SLOT_STATE_BYTES: usize = CONCURRENT_GDN_LAYERS
    * (CONCURRENT_SSM_LAYER_BYTES + CONCURRENT_CONV_LAYER_BYTES)
    + CONCURRENT_PLE_CONV_BYTES;
/// One 16-token FP8 page of one full-attention layer across its 4 buffers: K + V bytes
/// (`[16, 2, 256]` each) and K + V per-token-head F32 scales (`[16, 2]` each).
pub const CONCURRENT_KV_LAYER_PAGE_BYTES: usize = 2
    * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS
    * qwen4_core::NUM_KV_HEADS
    * qwen4_core::FULL_HEAD_DIM
    + 2 * qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS * qwen4_core::NUM_KV_HEADS * 4;

/// Device bytes of one 16-token page of the GPU slot pool across the 10 full-attention layers
/// (the MTP layer has no pages): FP8 = `10 x` [`CONCURRENT_KV_LAYER_PAGE_BYTES`] = 166,400 B,
/// BF16 = K + V at 2 bytes per element with no scales.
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

/// Device bytes the GPU slot pool allocates for `plan`: 10 layers x 4 paged KV buffers, per-slot
/// recurrent state, `[30, 16]` SSM / conv pointer tables, `[16, max_pages_per_seq]` page tables,
/// `[16]` sequence lengths and the `[16, 16]` conv tickets.
pub fn concurrent_pool_device_bytes(plan: &SlotCapacityPlan, max_pages_per_seq: usize) -> usize {
    plan.kv_pages * qwen4_core::NUM_FULL_ATTENTION_LAYERS * CONCURRENT_KV_LAYER_PAGE_BYTES
        + plan.slots * CONCURRENT_SLOT_STATE_BYTES
        + concurrent_pool_table_bytes(max_pages_per_seq)
}

/// Fixed-size buffers of the GPU slot pool: the `[30, 64]` SSM / conv pointer tables,
/// `[64, max_pages_per_seq]` page tables, `[64]` sequence lengths and `[64, 16]` conv tickets.
pub fn concurrent_pool_table_bytes(max_pages_per_seq: usize) -> usize {
    let slots_max = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
    2 * CONCURRENT_GDN_LAYERS * slots_max * 8
        + slots_max * max_pages_per_seq * 4
        + slots_max * 4
        + slots_max * 16 * 4
}

/// Context the planner reserves page tables for (8.1 MiB at 524,288 tokens), so the exact
/// 10-layer page size leaves room for them at any configured `max_seq_len` up to 512K.
pub const CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN: usize = 524_288;

/// One contiguous-to-paged KV row copy: `rows` token rows starting at contiguous row `src_row`
/// land at paged-pool row `dst_row` (`page_id * 16 + offset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageCopy {
    pub src_row: usize,
    pub dst_row: usize,
    pub rows: usize,
}

/// Copies that move a freshly prefilled slot's first `len` contiguous KV rows into its pages.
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

/// [`kv_page_copy_plan`] without the pages below `shared_rows`, which are whole pinned shared
/// L1 prefix pages that already hold those rows (copying into them would write a shared page).
pub fn kv_page_copy_plan_after_shared(
    page_table: &[u32],
    len: usize,
    shared_rows: usize,
) -> Vec<KvPageCopy> {
    let mut copies = kv_page_copy_plan(page_table, len);
    copies.retain(|c| c.src_row >= shared_rows);
    copies
}

/// Merges per-block `lm_head` top-k partials (`[blocks, top_k]` raw logits + token ids) into the
/// global top `k`, highest logit first, ties to the lower id.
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

/// Samples one token from the top candidates with the slot's own sampler and parameters, using
/// [`crate::qwen4_sampler::TokenSampler::sample`] on the compact candidate logits. For
/// `top_k <= candidates` this equals sampling the full vocabulary; `top_k = 0` keeps every
/// candidate (the same top-32 truncation as the single-stream GPU sampler). Penalties only see
/// generated tokens that are among the candidates, so rows with active penalties sample from
/// full logits instead ([`concurrent_full_logits_rows`]).
/// Samples from top-k candidates after filtering out any token forbidden by `allowed_mask`.
/// If all top-k candidates are masked out (fallback when the GPU kernel was unmasked), returns the
/// first allowed token ID in `allowed_mask` (typically EOS or a structural token) so invalid tokens
/// are never emitted.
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

/// Samples from top-k candidates after dropping any token ID listed in `forbidden`. Returns `None`
/// in the degenerate case where every candidate is forbidden so the caller can fall back to full
/// vocabulary logits.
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

/// Samples one row from full `[VOCAB_SIZE]` logits while forbidding every EOS token ID in
/// `eos_ids` (used for thinking-phase structured JSON rows when GPU bitmasks are skipped). If
/// every non-EOS logit is non-finite and the sampler still produces an EOS ID, falls back to
/// `think_close_id` so a thinking structured request can never terminate before its JSON answer.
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

/// Indices (ascending) of the rows of a concurrent plain step that must sample from
/// full-vocabulary logits instead of the raw top-32 candidates: rows whose history penalties are
/// active ([`crate::qwen4_sampler::penalties_active`]). A penalty can lift a token from outside
/// the raw top-32 or push every one of them below the 33rd, and a token dropped by truncation
/// cannot be restored afterwards. Every other row keeps the top-32 path, which is exact for it.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn concurrent_full_logits_rows(rows: &[DecodeRow<'_>]) -> Vec<usize> {
    rows.iter()
        .enumerate()
        .filter(|(_, r)| crate::qwen4_sampler::penalties_active(r.sampling, r.generated))
        .map(|(i, _)| i)
        .collect()
}

/// `(first_row, rows)` full-logits `lm_head` launches covering the ascending row indices `rows`:
/// one per [`MAX_DECODE_BATCH`]-row chunk that holds any of them, from its first such row to its
/// last, so a step sweeps the 286 MB head at most once per chunk and reads back only that span.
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

/// Samples one row from its full `[VOCAB_SIZE]` logits exactly like single-stream decode
/// ([`crate::qwen4_sampler::TokenSampler::sample`] over every token, penalties included), after
/// forbidding every token outside `allowed_mask`.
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

/// Rows one fused FP16-activation `lm_head` top-32 sweep covers in a concurrent plain step:
/// `lmhead_nvfp4_topk_b16_v30_sm120` feeds each decoded weight fragment to two 8-row slabs.
pub const CONCURRENT_FUSED_LMHEAD_ROWS: usize = 16;

/// `(first_row, rows)` fused `lm_head` top-32 sweeps of a `c`-row concurrent plain step. With the
/// 16-row kernel (`wide`) every sweep covers up to [`CONCURRENT_FUSED_LMHEAD_ROWS`] rows, so
/// `C = 9..=16` reads the 286 MB vocabulary head once instead of twice (and `C = 32` twice instead
/// of four times); without it the 8-row kernels sweep [`MAX_DECODE_BATCH`] rows each.
pub fn concurrent_fused_lmhead_chunks(c: usize, wide: bool) -> Vec<(usize, usize)> {
    let width = if wide { CONCURRENT_FUSED_LMHEAD_ROWS } else { MAX_DECODE_BATCH };
    (0..c).step_by(width).map(|r0| (r0, (c - r0).min(width))).collect()
}

/// Rows one GPU-reduced concurrent `lm_head` readback holds: every row of the largest plain step,
/// which the batched path reduces in one launch.
pub const CONCURRENT_TOPK_ROWS: usize = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;

/// Pinned readback of the GPU-reduced concurrent `lm_head`: `[64, 32]` i32 ids, then `[64, 32]`
/// f32 probs, then `[64]` i32 lens (16.25 KiB, allocated once per pool).
pub const CONCURRENT_TOPK_READBACK_BYTES: usize = CONCURRENT_TOPK_ROWS * (32 * 8 + 4);

/// `(readback offset, bytes)` of the ids, probs and lens of the first `rows` reduced rows: what a
/// step copies device-to-host (`rows * 260` bytes, 8,320 at `C = 32` instead of 786,432 bytes of
/// raw 96-split partials).
pub fn concurrent_topk_readback_spans(rows: usize) -> [(usize, usize); 3] {
    const PROBS_OFF: usize = CONCURRENT_TOPK_ROWS * 32 * 4;
    [(0, rows * 32 * 4), (PROBS_OFF, rows * 32 * 4), (2 * PROBS_OFF, rows * 4)]
}

/// `(id, ln p)` candidates of reduced row `row` in a [`CONCURRENT_TOPK_READBACK_BYTES`] readback.
pub fn concurrent_topk_readback_row(rb: &[u8], row: usize) -> Vec<(i32, f32)> {
    const K: usize = 32;
    let [(ids_off, _), (probs_off, _), (lens_off, _)] = concurrent_topk_readback_spans(0);
    let word = |off: usize| [rb[off], rb[off + 1], rb[off + 2], rb[off + 3]];
    let ids: Vec<i32> = (0..K).map(|j| i32::from_le_bytes(word(ids_off + (row * K + j) * 4))).collect();
    let probs: Vec<f32> = (0..K).map(|j| f32::from_le_bytes(word(probs_off + (row * K + j) * 4))).collect();
    let len = i32::from_le_bytes(word(lens_off + row * 4)).max(0) as usize;
    gpu_topk_probs_to_candidates(&ids, &probs, len)
}

/// Neutral params for the concurrent GPU top-k reduce (`T = 1`, no top-p / min-p, all 32
/// candidates), so its probabilities are a plain softmax of the raw top-32 logits and every
/// row's own sampling params still apply on the host.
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

/// `(id, ln p)` candidates from one GPU-reduced row (`len` valid entries): logits up to a constant.
pub fn gpu_topk_probs_to_candidates(ids: &[i32], probs: &[f32], len: usize) -> Vec<(i32, f32)> {
    ids.iter()
        .zip(probs)
        .take(len.min(ids.len()))
        .filter(|(id, p)| **id >= 0 && p.is_finite() && **p > 0.0)
        .map(|(&id, &p)| (id, p.ln()))
        .collect()
}

/// End-of-turn trace of a continuous-batching slot: the prefill trace (prompt, cache, prefill
/// phases) with the slot's real completion count and per-token emit times.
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

/// Per-token callback of a [`ConcurrentJob`].
pub type ConcurrentTokenFn = Box<dyn FnMut(i32, &str) -> bool + Send>;

/// One request for [`LiveQwen4Engine::run_concurrent_batch`]. `on_token` receives each emitted
/// token and its decoded text (empty when `needs_worker_detok` is `false`; return `false` to stop);
/// `on_done` fires exactly once.
pub struct ConcurrentJob {
    pub job_id: u64,
    pub input: GenerateInput,
    pub ext: GenerateRequestExt,
    pub on_token: ConcurrentTokenFn,
    pub on_done: Box<dyn FnOnce(anyhow::Result<GenerateSummary>) + Send>,
    /// Client disconnect / cancellation flag checked while queued, between prefill chunks, and
    /// during decode so disconnected clients never waste GPU prefill or decode work.
    pub stop_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Timestamp when the HTTP handler enqueued this job so `queue_wait_us` includes time spent
    /// waiting in `pending`.
    pub enqueued_at: std::time::Instant,
    /// When `false` (HTTP live server), the GPU worker skips UTF-8 detokenization unless a
    /// thinking-budget sentence boundary check needs token text, avoiding double detokenization.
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
}

/// Result of prefilling one slot.
#[cfg(any(feature = "cuda", test))]
pub(crate) struct SlotPrefillOutcome {
    /// First sampled token, `None` when it ended the turn (EOS).
    pub tok0: Option<i32>,
    /// Prefill summary (TTFT, cache reuse, restore time, turn trace).
    pub summary: GenerateSummary,
    /// mRoPE position `tok0` is fed at.
    pub rope_pos: i32,
}

/// One slot's row of a batched decode step.
#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy)]
pub(crate) struct DecodeRow<'a> {
    pub slot: usize,
    /// Token fed this step (the slot's last generated token).
    pub token: i32,
    pub rope_pos: i32,
    /// KV rows including `token`.
    pub kv_len: usize,
    pub page_table: &'a [u32],
    /// Prompt + generated tokens (ends with `token`), for the Engram n-gram lookup.
    pub history: &'a [i32],
    pub generated: &'a [i32],
    pub sampling: &'a SamplingParams,
}

/// Minimum remaining tokens on a lone concurrent slot before promoting it back to the fast
/// single-stream CUDA-graph decode path (`~475 tok/s` vs `~100 tok/s`).
#[cfg(any(feature = "cuda", test))]
pub(crate) const LONE_STRAGGLER_MIN_REMAINING: usize = 8;

/// `true` when the continuous batcher has drained down to one lone straggler with no queued
/// arrivals and enough remaining tokens to justify a `~0.15 ms` state copy back to single-stream.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn should_promote_lone_straggler(
    live_len: usize,
    pending_len: usize,
    remaining_tokens: usize,
) -> bool {
    live_len == 1 && pending_len == 0 && remaining_tokens >= LONE_STRAGGLER_MIN_REMAINING
}

/// Outcome of promoting the sole live concurrent slot onto the fast single-stream path.
#[cfg(any(feature = "cuda", test))]
pub(crate) enum LoneSlotPromotion {
    /// Promotion was skipped (e.g. backend without single-stream promotion); keep decoding in pool.
    Skipped(LiveConcurrentSlot),
    /// The lone slot finished cleanly on the fast path.
    Finished {
        ls: LiveConcurrentSlot,
        reason: &'static str,
    },
    /// A new concurrent job arrived mid-promotion; `ls` has been copied back to its slot.
    Preempted {
        ls: LiveConcurrentSlot,
        arriving: Box<ConcurrentJob>,
    },
    /// A GPU error occurred during promoted decode; release and fail the slot.
    Failed {
        ls: LiveConcurrentSlot,
        err: String,
    },
}

/// A concurrent slot the driver reserved for a yielding single-stream job: admitted with the
/// job's prompt and generated rows already counted, so its page table covers the next feed.
#[cfg(any(feature = "cuda", test))]
pub(crate) struct SingleYieldSlot {
    pub slot: usize,
    pub page_table: Vec<u32>,
}

/// How [`ConcurrentSlotBackend::serve_single_preemptible`] ended.
#[cfg(any(feature = "cuda", test))]
pub(crate) enum SingleServeOutcome {
    /// The job ran to completion (or failed) and its `on_done` was called.
    Finished,
    /// The job's live state now sits in `slot`; it keeps decoding there.
    Yielded { slot: usize, ls: Box<LiveConcurrentSlot> },
    /// A slot was reserved but the handoff failed; `on_done` reported the error and the driver
    /// releases `slot`.
    YieldFailed { slot: usize },
}

/// GPU side of continuous batching.
/// Progress of one resumable chunk of a long background prompt's prefill (Lever 3).
#[cfg(any(feature = "cuda", test))]
pub(crate) enum BgPrefillStep {
    /// More prompt tokens remain; decode ticks may interleave before the next chunk.
    InProgress { next_cursor: usize },
    /// Final chunk completed, `tok0` sampled, and prompt state handed off to the slot.
    Finished(Box<SlotPrefillOutcome>),
}

#[cfg(any(feature = "cuda", test))]
pub(crate) trait ConcurrentSlotBackend {
    fn max_seq_len(&self) -> usize;
    /// Services one non-blocking control step (e.g. a queued `/v1/prewarm` image encode) between
    /// concurrent decode ticks without draining active slots. Default: no-op.
    fn service_control(&mut self) {}
    /// Serves a job alone on the single-stream path, calling its `on_token` / `on_done`.
    fn serve_single(&mut self, job: ConcurrentJob);
    /// [`Self::serve_single`] that may hand the job to a concurrent slot mid-decode: at every
    /// committed decode round boundary it calls `yield_gate(generated)`. When the gate returns a
    /// reserved slot (a new job arrived and the scheduler holds pages for this one), the backend
    /// moves the live single-stream state into that slot without recomputing anything and
    /// returns [`SingleServeOutcome::Yielded`]. Default: never yields.
    fn serve_single_preemptible(
        &mut self,
        job: ConcurrentJob,
        _yield_gate: &mut dyn FnMut(usize) -> Option<SingleYieldSlot>,
    ) -> SingleServeOutcome {
        self.serve_single(job);
        SingleServeOutcome::Finished
    }
    /// Prefills `job` into `slot` (pages already reserved) and samples `tok0` without emitting
    /// it. The first `shared_prefix_rows` KV rows alias a pinned L1 prefix and are not written.
    /// Every `Ok` is later paired with one [`Self::release_slot`].
    fn prefill_slot(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome>;
    /// Optional batched front-door prefill for `2..=8` short text-only prompts (`<= 512` tokens
    /// each, no prefix restore): runs all dense/HC/QKV/MoE projections ONCE over all `B_tot`
    /// tokens while isolating GDN, PLE, causal attention, KV pages, grammar, and DFlash2 rings.
    /// Returns whether this backend supports batched front-door prefill via
    /// [`Self::prefill_slots_batched`].
    fn supports_batched_short_prefill(&self) -> bool {
        false
    }
    /// Returns whether this backend supports unified mixed prefill + decode passes via
    /// [`Self::step_mixed_prefill_decode`].
    fn supports_mixed_prefill_decode(&self) -> bool {
        false
    }
    /// Returns whether this backend runs on unified memory (GB10 UMA) vs discrete VRAM.
    fn is_unified_memory(&self) -> bool {
        true
    }
    /// Returns `None` to fall back to per-slot [`Self::prefill_slot`].
    fn prefill_slots_batched(
        &mut self,
        _slots: &[(usize, Vec<u32>)],
        _jobs: &mut [ConcurrentJob],
    ) -> Option<anyhow::Result<Vec<SlotPrefillOutcome>>> {
        None
    }
    /// Whether `job` can prefill incrementally in chunks so active decode slots interleave
    /// between chunks and short Interactive arrivals can preempt mid-prefill.
    fn supports_chunked_bg_prefill(&self, _job: &ConcurrentJob) -> bool {
        false
    }
    /// Hardware-aware active prefill chunk size while `decoding` slots are live.
    fn active_prefill_chunk(&self, decoding: usize, base_chunk: usize) -> usize {
        resolve_bg_prefill_chunk(decoding, base_chunk, None)
    }
    /// Maximum number of newly arriving short requests to admit in one tick while `decoding`
    /// slots are live.
    fn max_new_admits_per_tick(&self, _decoding: usize) -> usize {
        usize::MAX
    }
    /// Adaptive `(chunk_tokens, decode_ticks_per_chunk)` cadence for an in-flight chunked prefill.
    fn chunked_prefill_cadence(
        &self,
        decoding: usize,
        _pending_long_count: usize,
        base_chunk: usize,
        _waited_ms: f64,
    ) -> (usize, usize) {
        (self.active_prefill_chunk(decoding, base_chunk), 1)
    }
    /// Whether long Interactive prompts (`> active_prefill_chunk`) should also be chunked while
    /// active decode slots are running (`true` on bandwidth-bound unified memory, `false` on
    /// high-bandwidth discrete GPUs to preserve Wave 9 behavior).
    fn chunk_interactive_prompts(&self) -> bool {
        false
    }
    /// Runs at most `chunk_limit` prompt tokens starting at `cursor` for a background job.
    /// Defaults to single-shot [`Self::prefill_slot`].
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
    /// Whether an asynchronous dual-stream Green Context prefill chunk is currently executing on
    /// the dedicated compute SM partition while decode runs concurrently on the decode partition.
    fn dual_stream_prefill_in_flight(&self) -> bool {
        false
    }
    /// Attempts to enqueue a non-blocking Compute+BW prefill chunk onto the Prefill Green Context
    /// stream (`40` or `72` SMs on RTX 5090) so active decode can proceed simultaneously on the
    /// Decode Green Context stream (`130` or `98` SMs). Returns `None` when dual-stream overlap
    /// is disabled, unsupported (GB10), or gated (solo / `< 512` token BW+BW gate / final chunk).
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
    /// Polls (`cuEventQuery`) or drains (`force_wait`) the in-flight dual-stream Green Context
    /// prefill chunk, returning `Ok(Some(next_cursor))` once completed or `Ok(None)` while still
    /// running asynchronously on the GPU.
    fn poll_dual_stream_bg_prefill(&mut self, _force_wait: bool) -> anyhow::Result<Option<usize>> {
        Ok(None)
    }
    /// Publishes live ground-truth scheduler state (`active_decode`, `kv_used`, `kv_total`) into
    /// the lock-free SHM telemetry snapshot for 5 Hz PerenceUI streaming.
    fn publish_loop_shm_state(
        &self,
        _active_decode: usize,
        _kv_used_pages: usize,
        _kv_total_pages: usize,
    ) {
    }
    /// Parks an in-flight background prefill's `0..prefilled_rows` single-stream state into its
    /// reserved slot so an arriving Interactive request can use the single-stream prefill path
    /// immediately without waiting for the rest of the background prompt.
    fn park_bg_prefill_to_slot(
        &mut self,
        _slot: usize,
        _page_table: &[u32],
        _prefilled_rows: usize,
        _shared_prefix_rows: usize,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    /// Restores a parked background prefill's `0..prefilled_rows` state from its slot back to
    /// the single-stream prefill buffers so chunked prefill can resume seamlessly.
    fn resume_bg_prefill_from_slot(
        &mut self,
        _slot: usize,
        _page_table: &[u32],
        _prefilled_rows: usize,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    /// O(1) estimate of already-cached prefix tokens for suffix-aware SRPT admission ranking.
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
    /// Optional unified ragged mixed prefill + decode pass: advances `decode_rows` (`0..C`) AND
    /// up to `prefill_chunk` tokens of `bg_job` (`C..C+P`) inside ONE 40-layer forward pass,
    /// reading all 35B weights ONCE. Returns `None` when not supported (caller falls back to
    /// interleaved standalone prefill chunk + decode).
    fn step_mixed_prefill_decode(
        &mut self,
        _bg: MixedPrefillArgs<'_>,
        _bg_job: &mut ConcurrentJob,
        _decode_rows: &[DecodeRow<'_>],
    ) -> Option<anyhow::Result<(Vec<i32>, BgPrefillStep)>> {
        None
    }
    /// Wave 9B: Fuses `1..=MAX_BATCHED_SHORT_PREFILL` arriving short prompts directly onto
    /// `decode_rows` active decode slots in ONE unified 40-layer forward pass, returning
    /// `(decode_toks, slot_prefill_outcomes)` with zero standalone decode-free stall.
    fn step_mixed_short_prefill_decode(
        &mut self,
        _slots: &[(usize, Vec<u32>)],
        _jobs: &mut [ConcurrentJob],
        _decode_rows: &[DecodeRow<'_>],
    ) -> Option<anyhow::Result<(Vec<i32>, Vec<SlotPrefillOutcome>)>> {
        None
    }
    /// The L1 `.q4state` prefix `job`'s prefill will restore, when it is certain to (the KV pages
    /// of that prefix can then be shared across slots). Default: none.
    fn l1_prefix_hint(&mut self, _job: &ConcurrentJob) -> Option<L1PrefixHint> {
        None
    }
    /// The leading system prompt of `job` to share when it has no L1 prefix (see
    /// [`auto_system_prefix_hint`]): the first request pins it, later ones of the same owner
    /// alias its pages. Default: none.
    fn auto_prefix_hint(&mut self, _job: &ConcurrentJob) -> Option<AutoPrefixHint> {
        None
    }
    /// `(tenant, run)` pairs deleted since the last call whose automatic prefix pin claims the
    /// scheduler must drop before its next admission. Default: none.
    fn take_deleted_prefix_runs(&mut self) -> Vec<(String, String)> {
        Vec::new()
    }
    /// `false` when `hint`'s run was deleted after this request was admitted, so a mid-prefill
    /// `DELETE /v1/cache/run/{id}` cannot be resurrected by pinning its system prefix.
    fn auto_prefix_admitted(&self, _hint: &AutoPrefixHint) -> bool {
        true
    }
    /// Milliseconds on a monotonic clock, for prefill stall accounting and job wait times.
    fn now_ms(&mut self) -> f64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
    }
    /// One batched forward pass over `rows`; returns the next token of every row.
    fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>>;
    /// Tokens a speculative step may emit per row (`0` = no speculative decode). The driver
    /// reserves that many KV rows past each fed token before [`Self::decode_spec_step`].
    fn spec_lookahead(&self) -> usize {
        0
    }
    /// Partition `rows` into speculative-eligible indices and plain-only `(index, veto)` pairs so
    /// one ineligible slot never forces the rest of the concurrent batch onto plain decode.
    /// Default: all rows eligible when `rows.len() >= 2` (or lone row when `rows.len() == 1`,
    /// preserving mock-backend behavior).
    fn partition_spec_rows(&mut self, rows: &[DecodeRow<'_>], _k: usize) -> ConcurrentSpecPartition {
        ConcurrentSpecPartition {
            spec_indices: (0..rows.len()).collect(),
            plain_vetoes: Vec::new(),
            has_active_json_spec: false,
        }
    }
    /// Telemetry hook called when a plain one-token concurrent step executes.
    fn record_plain_decode_step(&mut self, _tokens: usize) {}
    /// Telemetry hook called when a tick splits slots across speculative and plain groups.
    fn record_split_spec_tick(&mut self) {}
    /// Telemetry hook called when a slot fails KV page reservation for speculation.
    fn record_spec_kv_veto(&mut self) {}
    /// Marks spec-eligible slots that are forced into the upcoming unified plain pass only
    /// because another slot had a hard or KV-page veto. Backends with per-slot speculative
    /// trackers skip `record_plain_tick_for_hw` for these slots on that plain pass so their
    /// Schmitt stay-band state and unprobed-tick counters are not corrupted. Default: no-op.
    fn set_forced_plain_slots(&mut self, _slots: &[usize]) {}
    /// One speculative step over `rows`: `1..=spec_lookahead()` accepted tokens per row, in
    /// order. Defaults to [`Self::decode_step`] (one token per row).
    fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
        self.decode_step(rows)
            .map(|toks| toks.into_iter().map(|t| vec![t]).collect())
    }
    /// Incremental UTF-8 text of `token` for `slot` (also advances per-slot grammar / draft state).
    fn token_text(&mut self, slot: usize, token: i32) -> String;
    /// Advances per-slot committed-token state (JSON grammar, draft lookahead / session patterns)
    /// without running worker UTF-8 detokenization when the caller does not need decoded text.
    fn on_token_committed(&mut self, _slot: usize, _token: i32) {}
    fn release_slot(&mut self, slot: usize);
    /// Called right before `slot` is released, while `private_pages` (its KV pages that no
    /// pinned prefix or other slot shares) still belong to it. The GPU backend zeroes the slot's
    /// private VRAM when [`should_scrub_slot_vram`] says so. Default: nothing.
    fn scrub_released_slot(&mut self, _slot: usize, _private_pages: &[u32], _zdr: bool) {}
    /// The administrator's `QWEN4_SCRUB_VRAM_ON_RELEASE` setting: zero every request's VRAM on
    /// release, not only ZDR ones. Default: off.
    fn scrub_vram_on_release(&self) -> bool {
        false
    }
    /// Zeroes the global single-stream buffers, which hold a copy of a slot-bound request's
    /// state while it prefills, prefills in chunks, yields into a slot or decodes as a promoted
    /// lone slot. The driver calls it after the last use of that copy, on every exit (success,
    /// preemption back to the slot, or error), whenever [`should_scrub_slot_vram`] says so.
    /// Default: nothing.
    fn scrub_single_stream(&mut self) {}
    fn think_ids(&self) -> (Option<i32>, Option<i32>);
    /// Publishes a finished slot's turn trace (`/debug/traces/recent`; never for ZDR).
    fn record_turn_trace(&mut self, trace: std::sync::Arc<crate::telemetry::TurnTrace>, zdr: bool);
    /// Optional fast handoff when only one straggler remains with no pending jobs. Default skips.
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

/// Whether a plain concurrent decode step must build per-row GPU grammar bitmasks. Only rows
/// whose grammar has already left `<think>` require GPU bitmasks; thinking-only grammar rows
/// forbid only the two EOS IDs on the host and stay on the fast unmasked `lm_head` path.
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

/// Whether a speculative verify round must build per-row GPU grammar bitmasks: true when any slot
/// has a grammar that has already left `<think>`, OR is still inside `<think>` and at least one
/// of its `k - 1` drafted tokens is `</think>` (crossing into JSON inside the block) or an EOS ID.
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

/// Returns `(row_index, verify_row_in_x_in)` for every thinking-grammar slot whose unmasked
/// speculative verify emitted an EOS token as its final (not-yet-consumed) token. Because
/// `spec_rows_need_grammar_masks` guarantees no draft of a thinking slot is EOS or `</think>`,
/// only the final bonus or rejected-draft correction token can be EOS and it has not entered
/// KV/SSM/PLE state yet. Resampling from full logits with EOS forbidden (`p(x | x != EOS)`) is
/// exact conditional sampling on a bonus token; on the negligible edge case where a rejected
/// draft's residual correction (`norm(max(0, p - q))`) drew EOS (near-zero probability inside
/// `<think>`), it resamples that single unconsumed token from `p(x | x != EOS)` without
/// subtracting `q`, preventing premature termination before `</think>` + JSON while keeping
/// KV/SSM/grammar state aligned.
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

/// Applies a JSON grammar to host logits: while it is still thinking only the end-of-response
/// tokens are removed (the thinking mask, without building it); afterwards every token the
/// schema forbids.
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

/// Prompt lengths of `pending` in the order [`take_next_concurrent_job`] hands them out
/// (`Interactive` oldest first, then the rest oldest first).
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

/// Parameters describing the background prefill chunk piggybacked onto a live decode batch.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MixedPrefillArgs<'a> {
    pub slot: usize,
    pub cursor: usize,
    pub chunk_limit: usize,
    pub page_table: &'a [u32],
    pub shared_rows: usize,
}

/// Maximum consecutive LPM (Longest-Prefix-Match) coalesced admissions before yielding to an
/// unrelated prefix so cold prompts are never starved while hot prefixes are batched together.
pub const MAX_LPM_COALESCE_STREAK: usize = 8;

/// Token-budgeted piggyback prefill planner: given `decode_c` active decode rows, `remaining_prefill`
/// tokens left in the in-flight chunked prefill, the cadence `chunk_limit`, and the unified
/// forward-pass token budget `t_max`, returns how many prefill tokens `P` can ride inside the
/// same 40-layer forward pass (`decode_c + P <= t_max`).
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

/// Fixed prefill chunk sizes eligible for piecewise CUDA graph capture (linear GDN layers +
/// full-attention pre/post GEMM+MoE captured across 11 pieces, with only the dynamic-`start_pos`
/// full-attention cores executed eagerly).
pub fn piecewise_prefill_graph_bucket(b: usize) -> Option<usize> {
    match b {
        128 | 256 | 512 | 1024 => Some(b),
        _ => None,
    }
}

/// Fast O(1) FNV-1a signature over the leading 128 tokens of a prompt for bounded LPM
/// prefix-coalescing admission (`None` for prompts shorter than 128 tokens).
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

/// Bounded LPM prefix-coalescing state passed into [`take_next_concurrent_job_srpt_lpm`].
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::gpu_engine) struct LpmCoalesceState {
    pub(in crate::gpu_engine) last_prefix_sig: Option<u64>,
    pub(in crate::gpu_engine) streak: usize,
}

/// Suffix-aware SRPT + bounded LPM prefix-coalescing admission picker:
/// - Within each priority lane (`Interactive`, then `Background`), honors anti-starvation aging
///   (`>= 1,500 ms` -> oldest runnable job in that lane wins immediately).
/// - Ranks candidates by **uncached suffix tokens** (`prompt_len - cached_prefix_len`) instead of
///   raw prompt length, so a 12K multi-turn prompt with 11.8K cached tokens (200 uncached) beats
///   a 400-token cold prompt.
/// - Coalesces jobs sharing `last_prefix_sig` (up to `MAX_LPM_COALESCE_STREAK` consecutive
///   admissions) so a cold shared prefix is computed once and immediately reused while hot.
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
        let mut best_short: Option<(usize, usize)> = None; // (uncached, idx)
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
                // Within the short-suffix bucket (`<= short_limit`), preserve FIFO fairness (so
                // short prompts never starve each other or reorder page allocations), while still
                // allowing bounded LPM coalescing across short shared prefixes.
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

/// Whether the in-flight chunked prefill `bg` keeps `job` from being admitted now: only one
/// chunked prefill runs at a time, so Background jobs wait for it, and so do long Interactive
/// prompts that would themselves be chunked beside an Interactive prompt mid-prefill.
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

/// Waiting prompts longer than 256 tokens, the `pending_long_count` input of
/// [`ConcurrentSlotBackend::chunked_prefill_cadence`].
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn pending_long_prompt_count(pending: &std::collections::VecDeque<ConcurrentJob>) -> usize {
    pending.iter().filter(|j| j.input.prompt_tokens.len() > 256).count()
}

/// Oldest `Interactive` job, else the oldest job.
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
    /// Prior decode wall time (ms) accumulated before a solo-yield handoff so `decode_tps` never
    /// divides total completion tokens by post-yield elapsed time only.
    pub(in crate::gpu_engine) prior_decode_ms: f64,
    /// Per-slot decode rounds accumulated across continuous-batching ticks.
    pub(in crate::gpu_engine) decode_rounds: usize,
    /// Per-slot GPU verify/decode wall time (us) accumulated across continuous-batching ticks.
    pub(in crate::gpu_engine) verify_us: u64,
    /// Queue wait measured at actual GPU admission (including `pending` wait).
    pub(in crate::gpu_engine) queue_wait_us: u64,
    /// ns since `t_decode` at which each completion token was emitted.
    pub(in crate::gpu_engine) emit_ns: Vec<u64>,
    /// The request's thinking budget, `None` without one.
    pub(in crate::gpu_engine) think: Option<ThinkingBudgetTracker>,
    /// Whether the last emitted token's text ended a sentence (the soft thinking budget waits
    /// for one).
    pub(in crate::gpu_engine) last_text_ends_sentence: bool,
}

#[cfg(any(feature = "cuda", test))]
impl LiveConcurrentSlot {
    /// A slot resuming a job the single-stream path already decoded `generated` tokens of: the
    /// last one is the next feed, at mRoPE position `rope_pos`.
    pub(crate) fn resumed(
        job: ConcurrentJob,
        generated: Vec<i32>,
        rope_pos: i32,
        prefill: GenerateSummary,
        think_ids: (Option<i32>, Option<i32>),
    ) -> Self {
        let mut history = Vec::with_capacity(job.input.prompt_tokens.len() + generated.len());
        history.extend_from_slice(&job.input.prompt_tokens);
        history.extend_from_slice(&generated);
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

    /// A freshly prefilled slot (nothing generated yet).
    pub(in crate::gpu_engine) fn admitted(job: ConcurrentJob, rope_pos: i32, prefill: GenerateSummary, think_ids: (Option<i32>, Option<i32>)) -> Self {
        let think = ThinkingBudgetTracker::new(
            &job.input.prompt_tokens,
            think_ids.0,
            think_ids.1,
            job.ext.thinking_budget_soft,
            job.ext.thinking_budget_hard,
        );
        let queue_wait_us = prefill.queue_wait_us;
        Self {
            history: job.input.prompt_tokens.clone(),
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

    /// `tok`, or `</think>` when the thinking budget closes the block. Only for a token the
    /// model has not consumed yet (the last of a step's block, which becomes the next feed), so
    /// the forced `</think>` enters KV / SSM state exactly as the client sees it.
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
        self.job.ext.contract.as_ref().is_some_and(|c| c.zdr)
    }
}

/// Scrubs (see [`ConcurrentSlotBackend::scrub_released_slot`]) and releases `slot`: the
/// scheduler frees its pages and SSM state, then the backend drops its per-slot state.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn release_concurrent_slot<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    slot: usize,
    zdr: bool,
) {
    let shared_pages = sched.slot_shared_rows(slot) / qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    let private: Vec<u32> = sched
        .slot_state(slot)
        .map(|st| st.page_table[shared_pages.min(st.page_table.len())..].to_vec())
        .unwrap_or_default();
    backend.scrub_released_slot(slot, &private, zdr);
    let _ = sched.release(slot);
    backend.release_slot(slot);
}

/// Scrubs the backend's global single-stream copy of a slot-bound request after its last use
/// (see [`ConcurrentSlotBackend::scrub_single_stream`]) when the request is ZDR or the
/// administrator asked for every release to be scrubbed.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn retire_single_stream_copy<B: ConcurrentSlotBackend>(backend: &mut B, zdr: bool) {
    if should_scrub_slot_vram(zdr, backend.scrub_vram_on_release()) {
        backend.scrub_single_stream();
    }
}

/// Admits a yielding single-stream job (`prompt_len` prompt + `generated` tokens, the last not
/// yet fed) into a free slot: pages for every row, prefill marked complete, decoded count set.
/// `None` (nothing reserved) when no slot or pages are free.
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
    let mut summary = ls.prefill;
    let decode_ms = ls.prior_decode_ms + ls.t_decode.elapsed().as_secs_f64() * 1000.0;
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
    let (think_open, think_close) = backend.think_ids();
    summary.reasoning_tokens = count_reasoning_tokens(
        &ls.job.input.prompt_tokens,
        &ls.generated,
        think_open,
        think_close,
    );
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

/// Emits `tok` for a slot and grows its page table for the next step. Returns the finish reason
/// when the slot is done.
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
    if !(ls.job.on_token)(tok, &text) {
        return Some("stop");
    }
    // Reserves the KV row `tok` is written to on the next step (a new page every 16 tokens).
    match sched.record_decoded(slot, 1) {
        Ok(false) if ls.history.len() < backend.max_seq_len() => None,
        _ => Some("length"),
    }
}

/// Admits `job` into a free slot (prefill + tok0), or serves / fails it outright. Returns the job
/// back when no slot or KV pages are free right now.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn admit_concurrent_job<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    mut job: ConcurrentJob,
) -> Option<ConcurrentJob> {
    use qwen4_cache::paged_slot_pool::SlotPoolError;
    if job.is_cancelled() {
        let summary = GenerateSummary {
            prompt_tokens: job.input.prompt_tokens.len(),
            finish_reason: "stop",
            queue_wait_us: job.queue_wait_us(),
            ..GenerateSummary::default()
        };
        (job.on_done)(Ok(summary));
        return None;
    }
    let admitted_queue_wait_us = job.queue_wait_us();
    if job.input.max_tokens == 0 {
        backend.serve_single(job);
        return None;
    }
    let now = release_stale_auto_prefixes(backend, sched);
    let l1_hint = backend.l1_prefix_hint(&job);
    let auto_hint = if l1_hint.is_none() { backend.auto_prefix_hint(&job) } else { None };
    let admit = |sched: &mut ConcurrentScheduler| {
        admit_with_prefix_hints(sched, &job, l1_hint, auto_hint.as_ref(), now)
    };
    // Pinned prefixes hold pages: drop the least recently used one at a time until it fits.
    let admitted = loop {
        match admit(sched) {
            Err(SlotPoolError::OutOfKvPages { .. }) if sched.evict_lru_shared_prefix() => {}
            other => break other,
        }
    };
    let admission = match admitted {
        Ok(admission) => admission,
        Err(
            SlotPoolError::OutOfSlots
            | SlotPoolError::OutOfSsmSlots
            | SlotPoolError::OutOfKvPages { .. },
        ) => return Some(job),
        Err(err) => {
            (job.on_done)(Err(anyhow::anyhow!("admit slot: {err}")));
            return None;
        }
    };
    let slot = admission.slot;
    let page_table = sched
        .slot_state(slot)
        .map(|s| s.page_table.clone())
        .unwrap_or_default();
    let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
    let prefilled = backend.prefill_slot(slot, &page_table, admission.shared_rows, &mut job);
    // The prefill ran on the global single-stream buffers; the slot now holds the state.
    retire_single_stream_copy(backend, zdr);
    let mut out = match prefilled {
        Ok(out) => out,
        Err(err) => {
            // The prompt may be partly copied into the slot: retire it like any other slot.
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

/// Drops the automatic prefix pin claims of runs deleted since the last admission and of lapsed
/// deadlines, so no later admission aliases them; returns the time the sweep used.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn release_stale_auto_prefixes<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
) -> std::time::Instant {
    let now = std::time::Instant::now();
    sched.release_stale_auto_prefixes(&backend.take_deleted_prefix_runs(), now);
    now
}

/// Admits `job` aliasing its L1 prefix, or else its owner-verified automatic system prefix.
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

/// Finalizes a slot whose prompt prefill just completed (either single-shot or chunked).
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
    let prompt_len = job.input.prompt_tokens.len();
    if let Some(h) = l1_hint
        && let Err(err) = sched.pin_l1_prefix(slot, h)
    {
        tracing::warn!(slot, error = %err, "failed to pin the L1 prefix pages");
    }
    // The first request with this system prompt pins it while the pool has room to spare,
    // unless it is read-only / final_turn (`!allow_pin`) or its run was deleted after admission.
    if let Some(h) = auto_hint
        && h.allow_pin
        && backend.auto_prefix_admitted(&h)
        && sched.free_kv_pages() >= AUTO_PREFIX_PIN_MIN_FREE_PAGES
        && let Err(err) = sched.pin_auto_prefix(slot, &h, std::time::Instant::now())
    {
        tracing::warn!(slot, error = %err, "failed to pin the system prefix pages");
    }
    let mut ls = LiveConcurrentSlot::admitted(job, out.rope_pos, out.summary, backend.think_ids());
    let finished = match (sched.complete_prefill(slot, prompt_len), out.tok0) {
        (Err(err), _) => {
            release_concurrent_slot(backend, sched, slot, ls.zdr());
            (ls.job.on_done)(Err(anyhow::anyhow!("complete prefill: {err}")));
            return;
        }
        (Ok(()), None) => {
            // tok0 was EOS: the prefill summary (and its trace) is already final.
            release_concurrent_slot(backend, sched, slot, ls.zdr());
            if let Some(ref trace) = ls.prefill.turn_trace {
                backend.record_turn_trace(std::sync::Arc::clone(trace), ls.zdr());
            }
            (ls.job.on_done)(Ok(ls.prefill));
            return;
        }
        (Ok(()), Some(tok0)) => {
            let tok0 = ls.enforce_thinking_budget(sched, tok0);
            accept_concurrent_token(backend, sched, slot, &mut ls, tok0)
        }
    };
    match finished {
        Some(reason) => finish_concurrent_slot(backend, sched, slot, ls, reason),
        None => {
            live.insert(slot, ls);
        }
    }
}

/// One in-flight resumable background prefill whose prompt is being stepped in chunks between
/// decode ticks, and which can park into its reserved slot when an Interactive job arrives.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) struct PendingBgPrefill {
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

/// Reserves a slot for `job` and starts its chunked background prefill (running chunk 0).
/// Returns `Ok(Some(pending))` if more chunks remain, `Ok(None)` if it finished in one chunk or
/// failed cleanly, or `Err(job)` if no slot/pages are free right now.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn start_chunked_bg_prefill<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    mut job: ConcurrentJob,
    (chunk_limit, burst_mode): (usize, bool),
) -> Result<Option<Box<PendingBgPrefill>>, Box<ConcurrentJob>> {
    use qwen4_cache::paged_slot_pool::SlotPoolError;
    let now = release_stale_auto_prefixes(backend, sched);
    let l1_hint = backend.l1_prefix_hint(&job);
    let auto_hint = if l1_hint.is_none() { backend.auto_prefix_hint(&job) } else { None };
    let admit = |sched: &mut ConcurrentScheduler| {
        admit_with_prefix_hints(sched, &job, l1_hint, auto_hint.as_ref(), now)
    };
    let admitted = loop {
        match admit(sched) {
            Err(SlotPoolError::OutOfKvPages { .. }) if sched.evict_lru_shared_prefix() => {}
            other => break other,
        }
    };
    let admission = match admitted {
        Ok(admission) => admission,
        Err(
            SlotPoolError::OutOfSlots
            | SlotPoolError::OutOfSsmSlots
            | SlotPoolError::OutOfKvPages { .. },
        ) => return Err(Box::new(job)),
        Err(err) => {
            (job.on_done)(Err(anyhow::anyhow!("admit bg chunked slot: {err}")));
            return Ok(None);
        }
    };
    let slot = admission.slot;
    let page_table = sched
        .slot_state(slot)
        .map(|s| s.page_table.clone())
        .unwrap_or_default();
    if !live.is_empty()
        && let Some(async_res) = backend.try_launch_dual_stream_bg_prefill(
            slot,
            &page_table,
            admission.shared_rows,
            &mut job,
            0,
            live.len(),
        )
    {
        match async_res {
            Ok(_) => {
                let is_interactive = concurrent_job_priority(&job)
                    == qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
                let started_ms = backend.now_ms();
                return Ok(Some(Box::new(PendingBgPrefill {
                    slot,
                    page_table,
                    shared_rows: admission.shared_rows,
                    l1_hint,
                    auto_hint,
                    job,
                    cursor: 0,
                    parked_in_slot: false,
                    is_interactive,
                    started_ms,
                    burst_mode,
                })));
            }
            Err(err) => {
                let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                retire_single_stream_copy(backend, zdr);
                release_concurrent_slot(backend, sched, slot, zdr);
                (job.on_done)(Err(err));
                return Ok(None);
            }
        }
    }
    match backend.step_bg_prefill_chunk(
        slot,
        &page_table,
        admission.shared_rows,
        &mut job,
        0,
        chunk_limit,
    ) {
        Ok(BgPrefillStep::InProgress { next_cursor }) => {
            sched.record_chunked_prefill_chunk(true);
            let is_interactive =
                concurrent_job_priority(&job) == qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
            let started_ms = backend.now_ms();
            Ok(Some(Box::new(PendingBgPrefill {
                slot,
                page_table,
                shared_rows: admission.shared_rows,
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
            sched.record_chunked_prefill_chunk(false);
            retire_single_stream_copy(backend, job.ext.contract.as_ref().is_some_and(|c| c.zdr));
            finalize_admitted_slot(backend, sched, live, (slot, l1_hint, auto_hint), job, *out);
            Ok(None)
        }
        Err(err) => {
            let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
            retire_single_stream_copy(backend, zdr);
            release_concurrent_slot(backend, sched, slot, zdr);
            (job.on_done)(Err(err));
            Ok(None)
        }
    }
}

/// One iteration-level decode step over every live slot. With a speculative backend each slot
/// first reserves `K` KV rows ahead (evicting one LRU pinned prefix when the pool is short) and
/// emits `1..=K` tokens (stopping at the first EOS, `max_tokens` or the context limit). If any
/// slot fails `reserve_ahead` or hits a hard plain veto, every ready slot folds into one unified
/// plain pass (`split_spec_ticks == 0`) instead of paying for two 40-layer forward passes, while
/// spec-eligible slots are marked forced-plain so their per-slot hysteresis state is preserved.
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
            // Evict unpinned shared prefixes in a loop until `reserve_ahead` succeeds or no
            // evictable prefix remains (matching `record_decoded` and avoiding spurious spec KV vetoes).
            loop {
                if sched.reserve_ahead(slot, rows).is_ok() {
                    break true;
                }
                if !sched.evict_lru_shared_prefix() {
                    break false;
                }
            }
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
        let kv_rows: Vec<DecodeRow<'_>> = kv_ready_slots
            .iter()
            .filter_map(|slot| live.get(slot).map(|ls| (*slot, ls)))
            .map(|(slot, ls)| DecodeRow {
                slot,
                token: ls.next_token,
                rope_pos: ls.rope_pos,
                kv_len: ls.history.len(),
                page_table: sched
                    .slot_state(slot)
                    .map_or(&[][..], |s| s.page_table.as_slice()),
                history: &ls.history,
                generated: &ls.generated,
                sampling: &ls.job.input.sampling,
            })
            .collect();
        let probe_k = widest_concurrent_spec_k(kv_ready_slots.len(), ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS)
            .clamp(2, CONCURRENT_SPEC_K);
        let part = backend.partition_spec_rows(&kv_rows, probe_k);
        // Separate true memory-bounds vetoes (which cannot write K verify rows into KV/alt-SSM)
        // from per-slot draft vetoes (LowAcceptance, Sampling, RingCoverage). Soft-vetoed slots
        // ride inside the SAME unified 40-layer speculative pass with `slot_draft_lens[c] = 0`
        // (`k_i = 1`) instead of poisoning the rest of the batch onto plain decode or paying for
        // two 40-layer forward passes.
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
            // True memory-bounds veto: fold every ready slot into one unified plain pass without
            // flipping `sched.last_tick_was_spec`, and mark spec-eligible slots as forced-plain
            // so their per-slot trackers preserve Schmitt stay-band hysteresis.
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
            // No slot wants to draft (all penalized, missing-ring, or low-acceptance): run one
            // unified plain pass.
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

/// One batched step over `slots`: speculative (`max_block = K`) or plain (`max_block = 1`).
/// Emits each slot's block, the last token (the next feed, not yet consumed by the model) passing
/// through the thinking budget; on a GPU error every slot of the step fails and is released.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn concurrent_decode_group<B: ConcurrentSlotBackend>(
    backend: &mut B,
    sched: &mut ConcurrentScheduler,
    live: &mut std::collections::BTreeMap<usize, LiveConcurrentSlot>,
    slots: &[usize],
    max_block: usize,
) {
    let rows: Vec<DecodeRow<'_>> = slots
        .iter()
        .filter_map(|slot| live.get(slot).map(|ls| (*slot, ls)))
        .map(|(slot, ls)| DecodeRow {
            slot,
            token: ls.next_token,
            rope_pos: ls.rope_pos,
            kv_len: ls.history.len(),
            page_table: sched
                .slot_state(slot)
                .map_or(&[][..], |s| s.page_table.as_slice()),
            history: &ls.history,
            generated: &ls.generated,
            sampling: &ls.job.input.sampling,
        })
        .collect();
    let t_step_ms = backend.now_ms();
    let result = if max_block > 1 {
        backend.decode_spec_step(&rows)
    } else {
        backend
            .decode_step(&rows)
            .map(|toks| toks.into_iter().map(|t| vec![t]).collect())
    };
    let step_us = ((backend.now_ms() - t_step_ms).max(0.0) * 1000.0) as u64;
    let result = result.and_then(|blocks: Vec<Vec<i32>>| {
        if blocks.len() != slots.len() {
            anyhow::bail!(
                "decode step returned {} rows for {} slots",
                blocks.len(),
                slots.len()
            );
        }
        if let Some(bad) = blocks.iter().find(|b| !(1..=max_block).contains(&b.len())) {
            anyhow::bail!("decode step returned {} tokens for one slot (1..={max_block})", bad.len());
        }
        Ok(blocks)
    });
    drop(rows);
    match result {
        Ok(blocks) => {
            for (&slot, block) in slots.iter().zip(blocks) {
                let Some(mut ls) = live.remove(&slot) else {
                    continue;
                };
                ls.decode_rounds += 1;
                ls.verify_us = ls.verify_us.saturating_add(step_us);
                let last = block.len() - 1;
                let finished = block.into_iter().enumerate().find_map(|(i, tok)| {
                    let tok = if i == last { ls.enforce_thinking_budget(sched, tok) } else { tok };
                    ls.rope_pos += 1;
                    accept_concurrent_token(backend, sched, slot, &mut ls, tok)
                });
                match finished {
                    Some(reason) => finish_concurrent_slot(backend, sched, slot, ls, reason),
                    None => {
                        live.insert(slot, ls);
                    }
                }
            }
        }
        Err(err) => {
            for &slot in slots {
                if let Some(ls) = live.remove(&slot) {
                    release_concurrent_slot(backend, sched, slot, ls.zdr());
                    (ls.job.on_done)(Err(anyhow::anyhow!("concurrent decode step: {err:#}")));
                }
            }
        }
    }
}

/// Continuous-batching driver behind [`LiveQwen4Engine::run_concurrent_batch`]:
/// - one job and nothing else waiting: single-stream path (CUDA Graph, grammar, MTP, suffix),
///   preemptible: when a job arrives mid-decode the solo job moves into a slot at the next
///   round boundary and both decode together from the next tick;
/// - no slot pool (`scheduler == None`): jobs run one after another, `Interactive` first;
/// - otherwise up to 64 slots decode together; each step polls for newly arrived jobs up to pool
///   capacity, admits waiting jobs using suffix-aware SRPT + bounded LPM prefix coalescing, then
///   runs one batched decode (or unified mixed prefill+decode) step; finished or cancelled slots
///   are released right away.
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
    while pending.len() <= 1 {
        if let Some(job) = poll_new_jobs() {
            pending.push_back(job);
            break;
        }
        // Long Background prompts chunk through `PendingBgPrefill` even on an idle server so an
        // Interactive request arriving mid-prefill preempts within one chunk (~1,024 tokens).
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
        let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
        let mut arrived: Option<ConcurrentJob> = None;
        let outcome = {
            let mut gate = |generated: usize| {
                if arrived.is_none() {
                    arrived = poll_new_jobs();
                }
                arrived.as_ref()?;
                reserve_single_yield_slot(sched, reservation, generated)
            };
            backend.serve_single_preemptible(job, &mut gate)
        };
        match outcome {
            SingleServeOutcome::Finished if arrived.is_none() => return,
            SingleServeOutcome::Finished => {}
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
        if !live.is_empty() {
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

    // When each waiting job was first seen, for the stall budget's starvation guard.
    let mut waiting_since: std::collections::HashMap<u64, f64> = std::collections::HashMap::new();
    let mut cached_prefix_hints: std::collections::HashMap<u64, usize> =
        std::collections::HashMap::new();
    let mut last_admitted_prefix_sig: Option<u64> = None;
    let mut lpm_coalesce_streak: usize = 0;
    let mut bg_prefill: Option<Box<PendingBgPrefill>> = None;
    let mut bg_decode_cooldown: usize = 0;
    let mut prefill_burst_active = false;
    let mut interactive_blocked = false;
    loop {
        if bg_prefill.as_ref().is_none_or(|b| b.parked_in_slot) {
            backend.service_control();
        }
        // Idle pins of deleted runs or past their deadline release their pages every tick.
        release_stale_auto_prefixes(backend, sched);
        // Drain EVERY newly arrived job up to pool capacity before scheduling this tick so bursts
        // (e.g. C=32 simultaneous arrivals) do not suffer 1-job-per-tick queue starvation and
        // Interactive short prompts waiting behind Background jobs are seen immediately.
        while live.len() + pending.len() + usize::from(bg_prefill.is_some()) < sched.capacity_slots()
            && let Some(job) = poll_new_jobs()
        {
            pending.push_back(job);
            interactive_blocked = false;
        }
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
        // Interactive ALWAYS preempts an in-flight Background chunked prefill (zero priority
        // inversion on any GPU). When an Interactive prompt itself is mid-chunked-prefill, only a
        // short Interactive prompt (`<= active_chunk_now`) preempts it to avoid park/resume thrash.
        let bg_is_interactive = bg_prefill.as_ref().is_some_and(|b| b.is_interactive);
        let has_interactive_waiting = pending.iter().any(|j| {
            concurrent_job_priority(j) == qwen4_cache::paged_slot_pool::SlotPriority::Interactive
                && (!bg_is_interactive
                    || j.input.prompt_tokens.len() <= active_chunk_now
                    || !backend.supports_chunked_bg_prefill(j))
        });
        let interactive_can_preempt = has_interactive_waiting && !interactive_blocked;

        // If an Interactive request arrived while a Background prompt is mid-chunked-prefill,
        // park the partial background prefill into its already-reserved slot (~0.3 ms DtoD) so
        // Interactive gets immediate TTFT without waiting for the rest of the background prompt.
        if interactive_can_preempt
            && !backend.dual_stream_prefill_in_flight()
            && let Some(ref mut bg) = bg_prefill
            && !bg.parked_in_slot
        {
            let parked = backend.park_bg_prefill_to_slot(bg.slot, &bg.page_table, bg.cursor, bg.shared_rows);
            // The interactive job takes the global buffers next; resuming copies the slot back.
            retire_single_stream_copy(backend, bg.job.ext.contract.as_ref().is_some_and(|c| c.zdr));
            match parked {
                Ok(()) => {
                    bg.parked_in_slot = true;
                    sched.record_chunked_prefill_preemption();
                }
                Err(err) => {
                    let bg = bg_prefill.take().expect("bg present");
                    let zdr = bg.job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                    release_concurrent_slot(backend, sched, bg.slot, zdr);
                    (bg.job.on_done)(Err(err));
                    interactive_blocked = false;
                    if pending_long_prompt_count(&pending) == 0 {
                        prefill_burst_active = false;
                    }
                }
            }
        }

        // Advance one chunk of an in-flight background prefill when no unblocked Interactive job
        // is waiting (if Interactive is blocked on KV pages held by this bg prefill, let bg finish
        // and release its pages instead of livelocking!).
        let mut ran_bg_chunk_this_tick = false;
        let mut decoded_via_mixed_this_tick = false;
        // Poll any in-flight dual-stream Green Context prefill chunk executing asynchronously on
        // the Prefill SM partition (`40` or `72` SMs). If still running while decode slots are
        // active, skip standalone prefill/admission and proceed straight to `concurrent_decode_tick`
        // on the Decode SM partition (`130` or `98` SMs) for true simultaneous GPU execution.
        if backend.dual_stream_prefill_in_flight() {
            let must_wait = live.is_empty()
                || bg_prefill.as_ref().is_some_and(|b| b.job.is_cancelled());
            match backend.poll_dual_stream_bg_prefill(must_wait) {
                Ok(Some(next_cursor)) => {
                    if let Some(bg) = bg_prefill.as_mut() {
                        bg.cursor = next_cursor;
                    }
                    sched.record_chunked_prefill_chunk(true);
                    bg_decode_cooldown = 0;
                    if interactive_can_preempt
                        && bg_prefill.as_ref().is_some_and(|bg| !bg.parked_in_slot)
                    {
                        // Defer admission until the next tick can park the completed background
                        // chunk cleanly before reusing the single-stream KV/SSM buffers.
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
                        let zdr = bg.job.ext.contract.as_ref().is_some_and(|c| c.zdr);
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
                let zdr = bg.job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                retire_single_stream_copy(backend, zdr);
                release_concurrent_slot(backend, sched, bg.slot, zdr);
                let summary = GenerateSummary {
                    prompt_tokens: bg.job.input.prompt_tokens.len(),
                    finish_reason: "stop",
                    queue_wait_us: bg.job.queue_wait_us(),
                    ..GenerateSummary::default()
                };
                (bg.job.on_done)(Ok(summary));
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
            // Dual-stream Green Context overlap (RTX 5090 `40/130` or `72/98` SM split): launch
            // the Compute+BW prefill chunk asynchronously on the Prefill Green Context stream
            // and fall straight through to `concurrent_decode_tick` on the Decode Green Context
            // stream with zero host stall between lanes.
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
                        let zdr = bg.job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                        retire_single_stream_copy(backend, zdr);
                        release_concurrent_slot(backend, sched, bg.slot, zdr);
                        (bg.job.on_done)(Err(err));
                        interactive_blocked = false;
                    }
                }
            } else {
            // Token-budgeted `T_max` piggyback prefill on decode: when active decode slots exist,
            // try to fuse `[C decode rows + P chunked prefill rows]` into ONE unified 40-layer
            // forward pass so all 35B weights are read once and decode ITL never skips a beat!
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
                let decode_rows: Vec<DecodeRow<'_>> = decode_slots
                    .iter()
                    .filter_map(|slot| live.get(slot).map(|ls| (*slot, ls)))
                    .map(|(slot, ls)| DecodeRow {
                        slot,
                        token: ls.next_token,
                        rope_pos: ls.rope_pos,
                        kv_len: ls.history.len(),
                        page_table: sched
                            .slot_state(slot)
                            .map_or(&[][..], |s| s.page_table.as_slice()),
                        history: &ls.history,
                        generated: &ls.generated,
                        sampling: &ls.job.input.sampling,
                    })
                    .collect();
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
                        for &slot in &decode_slots {
                            if let Some(ls) = live.remove(&slot) {
                                release_concurrent_slot(backend, sched, slot, ls.zdr());
                                (ls.job.on_done)(Err(anyhow::anyhow!("{err}")));
                            }
                        }
                        Err(err)
                    } else {
                        let step_ms = (backend.now_ms() - t0).max(0.0);
                        let step_us = (step_ms * 1000.0) as u64;
                        let before_live = live.len();
                        backend.record_plain_decode_step(decode_slots.len());
                        for (&slot, tok) in decode_slots.iter().zip(decode_toks) {
                            let Some(mut ls) = live.remove(&slot) else {
                                continue;
                            };
                            ls.decode_rounds += 1;
                            ls.verify_us = ls.verify_us.saturating_add(step_us);
                            let tok = ls.enforce_thinking_budget(sched, tok);
                            ls.rope_pos += 1;
                            match accept_concurrent_token(backend, sched, slot, &mut ls, tok) {
                                Some(reason) => finish_concurrent_slot(backend, sched, slot, ls, reason),
                                None => {
                                    live.insert(slot, ls);
                                }
                            }
                        }
                        if live.len() < before_live {
                            interactive_blocked = false;
                        }
                        sched.record_decode_tick(step_ms);
                        decoded_via_mixed_this_tick = true;
                        Ok(bg_step)
                    }
                }
                Some((decode_slots, Err(err))) => {
                    for &slot in &decode_slots {
                        if let Some(ls) = live.remove(&slot) {
                            release_concurrent_slot(backend, sched, slot, ls.zdr());
                            (ls.job.on_done)(Err(anyhow::anyhow!("mixed prefill/decode step: {err:#}")));
                        }
                    }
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
                    retire_single_stream_copy(backend, bg.job.ext.contract.as_ref().is_some_and(|c| c.zdr));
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
                    let zdr = bg.job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                    retire_single_stream_copy(backend, zdr);
                    release_concurrent_slot(backend, sched, bg.slot, zdr);
                    (bg.job.on_done)(Err(err));
                    interactive_blocked = false;
                }
            }
            }
            }
        }

        // Drop any disconnected jobs waiting in `pending` before attempting admission so they
        // never consume KV pages or prefill compute.
        if !pending.is_empty() {
            let mut i = 0;
            while i < pending.len() {
                if pending[i].is_cancelled() {
                    if let Some(job) = pending.remove(i) {
                        waiting_since.remove(&job.job_id);
                        cached_prefix_hints.remove(&job.job_id);
                        let summary = GenerateSummary {
                            prompt_tokens: job.input.prompt_tokens.len(),
                            finish_reason: "stop",
                            queue_wait_us: job.queue_wait_us(),
                            ..GenerateSummary::default()
                        };
                        (job.on_done)(Ok(summary));
                    }
                } else {
                    i += 1;
                }
            }
        }

        // Interleaved admission: at most about one prefill chunk of prompts per decode round,
        // within the stall budget while slots decode. Skip new admissions when we already ran a
        // background chunk this tick so active decode slots always get a turn next.
        if !ran_bg_chunk_this_tick {
            let decoding_at_start = live.len();
            // Item 6C: When < 4 streams are decoding and >= 2 short text-only prompts without
            // prefix restores are waiting (e.g. C=8/16/32 burst arrival), pack up to 8 prompts
            // into ONE unified 40-layer forward pass so 18 GB of weights stream ONCE instead of N times.
            let mut batched_admitted_this_tick = false;
            // Wave 9B: When streams are actively decoding (`decoding_at_start > 0`) and >= 1
            // eligible short prompt is waiting, fuse `1..=16` arriving short prompts directly onto
            // all active decode streams in ONE ragged pass (zero decode-free stall in Soak & Bursty!).
            if decoding_at_start > 0
                && backend.supports_mixed_prefill_decode()
                && bg_prefill.as_ref().is_none_or(|bg| bg.parked_in_slot)
                && !pending.is_empty()
            {
                let pending_meta: Vec<(usize, bool)> = pending
                    .iter()
                    .map(|j| {
                        let ok = !j.is_cancelled()
                            && j.input.max_tokens > 0
                            && j.input.images.is_empty()
                            && j.input.prompt_tokens.len() <= MAX_BATCHED_SHORT_PROMPT_LEN
                            && backend.l1_prefix_hint(j).is_none()
                            && backend.auto_prefix_hint(j).is_none()
                            && j.ext.contract.is_none()
                            && backend.estimated_cached_prefix_tokens(sched, j) == 0;
                        (j.input.prompt_tokens.len(), ok)
                    })
                    .collect();
                let burst_now = prefill_burst_active || pending_long_prompt_count(&pending) > 0;
                let mixed_cap = mixed_short_prefill_cap_for_ramp(
                    decoding_at_start,
                    burst_now,
                    pending.len(),
                );
                let max_tot = batched_short_prefill_max_tot_for_ramp(
                    decoding_at_start,
                    sched.prefill_chunk(),
                    burst_now,
                    pending.len(),
                )
                .min(mixed_cap);
                let picked = select_mixed_short_prefill_indices(
                    &pending_meta,
                    decoding_at_start,
                    MAX_BATCHED_SHORT_PREFILL,
                    MAX_BATCHED_SHORT_PROMPT_LEN,
                    max_tot,
                );
                if !picked.is_empty() {
                    let mut batch_jobs = Vec::with_capacity(picked.len());
                    for &idx in picked.iter().rev() {
                        if let Some(j) = pending.remove(idx) {
                            batch_jobs.push(j);
                        }
                    }
                    batch_jobs.reverse();

                    let mut admitted_slots: Vec<(usize, Vec<u32>)> = Vec::with_capacity(batch_jobs.len());
                    let mut admitted_jobs: Vec<ConcurrentJob> = Vec::with_capacity(batch_jobs.len());
                    let mut leftover: Vec<ConcurrentJob> = Vec::new();
                    for job in batch_jobs {
                        if !leftover.is_empty() {
                            leftover.push(job);
                            continue;
                        }
                        let prio = concurrent_job_priority(&job);
                        let plen = job.input.prompt_tokens.len();
                        match sched.admit(job.job_id, prio, plen, job.input.max_tokens) {
                            Ok(slot) => {
                                let pt = sched
                                    .slot_state(slot)
                                    .map_or_else(Vec::new, |s| s.page_table.clone());
                                admitted_slots.push((slot, pt));
                                admitted_jobs.push(job);
                            }
                            Err(_) => {
                                leftover.push(job);
                            }
                        }
                    }
                    for job in leftover.into_iter().rev() {
                        pending.push_front(job);
                    }

                    if !admitted_jobs.is_empty() {
                        let wait_us: Vec<u64> =
                            admitted_jobs.iter().map(ConcurrentJob::queue_wait_us).collect();
                        let any_zdr = admitted_jobs
                            .iter()
                            .any(|j| j.ext.contract.as_ref().is_some_and(|c| c.zdr));
                        let decode_slots: Vec<usize> = live.keys().copied().collect();
                        let decode_rows: Vec<DecodeRow<'_>> = decode_slots
                            .iter()
                            .filter_map(|slot| live.get(slot).map(|ls| (*slot, ls)))
                            .map(|(slot, ls)| DecodeRow {
                                slot,
                                token: ls.next_token,
                                rope_pos: ls.rope_pos,
                                kv_len: ls.history.len(),
                                page_table: sched
                                    .slot_state(slot)
                                    .map_or(&[][..], |s| s.page_table.as_slice()),
                                history: &ls.history,
                                generated: &ls.generated,
                                sampling: &ls.job.input.sampling,
                            })
                            .collect();
                        let t0 = backend.now_ms();
                        let mixed_short_res = backend.step_mixed_short_prefill_decode(
                            &admitted_slots,
                            &mut admitted_jobs,
                            &decode_rows,
                        );
                        drop(decode_rows);
                        match mixed_short_res {
                            Some(Ok((decode_toks, outcomes)))
                                if decode_toks.len() == decode_slots.len()
                                    && outcomes.len() == admitted_jobs.len() =>
                            {
                                let step_ms = (backend.now_ms() - t0).max(0.0);
                                let step_us = (step_ms * 1000.0) as u64;
                                let before_live = live.len();
                                backend.record_plain_decode_step(decode_slots.len());
                                for (&slot, tok) in decode_slots.iter().zip(decode_toks) {
                                    let Some(mut ls) = live.remove(&slot) else {
                                        continue;
                                    };
                                    ls.decode_rounds += 1;
                                    ls.verify_us = ls.verify_us.saturating_add(step_us);
                                    let tok = ls.enforce_thinking_budget(sched, tok);
                                    ls.rope_pos += 1;
                                    match accept_concurrent_token(backend, sched, slot, &mut ls, tok) {
                                        Some(reason) => finish_concurrent_slot(
                                            backend,
                                            sched,
                                            slot,
                                            ls,
                                            reason,
                                        ),
                                        None => {
                                            live.insert(slot, ls);
                                        }
                                    }
                                }
                                if live.len() < before_live {
                                    interactive_blocked = false;
                                }
                                sched.record_decode_tick(step_ms);
                                retire_single_stream_copy(backend, any_zdr);
                                let n_done = admitted_jobs.len();
                                for (((slot, _), mut out), (job, w_us)) in admitted_slots
                                    .into_iter()
                                    .zip(outcomes)
                                    .zip(admitted_jobs.into_iter().zip(wait_us))
                                {
                                    waiting_since.remove(&job.job_id);
                                    cached_prefix_hints.remove(&job.job_id);
                                    out.summary.queue_wait_us = out.summary.queue_wait_us.max(w_us);
                                    finalize_admitted_slot(
                                        backend,
                                        sched,
                                        &mut live,
                                        (slot, None, None),
                                        job,
                                        out,
                                    );
                                }
                                sched.record_interleaved_admissions(n_done);
                                batched_admitted_this_tick = true;
                                decoded_via_mixed_this_tick = true;
                            }
                            Some(Ok(_)) | None => {
                                for ((slot, _), job) in
                                    admitted_slots.into_iter().zip(admitted_jobs).rev()
                                {
                                    let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                                    release_concurrent_slot(backend, sched, slot, zdr);
                                    pending.push_front(job);
                                }
                            }
                            Some(Err(err)) => {
                                retire_single_stream_copy(backend, any_zdr);
                                for ((slot, _), job) in admitted_slots.into_iter().zip(admitted_jobs)
                                {
                                    let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                                    release_concurrent_slot(backend, sched, slot, zdr);
                                    (job.on_done)(Err(anyhow::anyhow!("{err}")));
                                }
                            }
                        }
                    }
                }
            }
            if !batched_admitted_this_tick
                && backend.supports_batched_short_prefill()
                && bg_prefill.as_ref().is_none_or(|bg| bg.parked_in_slot)
                && pending.len() >= 2
            {
                let pending_meta: Vec<(usize, bool)> = pending
                    .iter()
                    .map(|j| {
                        let ok = !j.is_cancelled()
                            && j.input.max_tokens > 0
                            && j.input.images.is_empty()
                            && j.input.prompt_tokens.len() <= MAX_BATCHED_SHORT_PROMPT_LEN
                            && backend.l1_prefix_hint(j).is_none()
                            && backend.auto_prefix_hint(j).is_none()
                            && j.ext.contract.is_none()
                            && backend.estimated_cached_prefix_tokens(sched, j) == 0;
                        (j.input.prompt_tokens.len(), ok)
                    })
                    .collect();
                let max_tot = batched_short_prefill_max_tot_for_ramp(decoding_at_start, sched.prefill_chunk(), prefill_burst_active || pending_long_prompt_count(&pending) > 0, pending.len());
                let picked = select_batched_short_prefill_indices(
                    &pending_meta,
                    decoding_at_start,
                    MAX_BATCHED_SHORT_PREFILL,
                    MAX_BATCHED_SHORT_PROMPT_LEN,
                    max_tot,
                );
                if picked.len() >= 2 {
                    let mut batch_jobs = Vec::with_capacity(picked.len());
                    for &idx in picked.iter().rev() {
                        if let Some(j) = pending.remove(idx) {
                            batch_jobs.push(j);
                        }
                    }
                    batch_jobs.reverse();

                    let mut admitted_slots: Vec<(usize, Vec<u32>)> = Vec::with_capacity(batch_jobs.len());
                    let mut admitted_jobs: Vec<ConcurrentJob> = Vec::with_capacity(batch_jobs.len());
                    let mut leftover: Vec<ConcurrentJob> = Vec::new();
                    for job in batch_jobs {
                        if !leftover.is_empty() {
                            leftover.push(job);
                            continue;
                        }
                        let prio = concurrent_job_priority(&job);
                        let plen = job.input.prompt_tokens.len();
                        match sched.admit(job.job_id, prio, plen, job.input.max_tokens) {
                            Ok(slot) => {
                                let pt = sched
                                    .slot_state(slot)
                                    .map_or_else(Vec::new, |s| s.page_table.clone());
                                admitted_slots.push((slot, pt));
                                admitted_jobs.push(job);
                            }
                            Err(_) => {
                                leftover.push(job);
                            }
                        }
                    }
                    for job in leftover.into_iter().rev() {
                        pending.push_front(job);
                    }

                    if admitted_jobs.len() >= 2 {
                        let wait_us: Vec<u64> = admitted_jobs.iter().map(ConcurrentJob::queue_wait_us).collect();
                        let any_zdr = admitted_jobs
                            .iter()
                            .any(|j| j.ext.contract.as_ref().is_some_and(|c| c.zdr));
                        let t0 = backend.now_ms();
                        match backend.prefill_slots_batched(&admitted_slots, &mut admitted_jobs) {
                            Some(Ok(outcomes)) if outcomes.len() == admitted_jobs.len() => {
                                let ms = backend.now_ms() - t0;
                                if decoding_at_start > 0 {
                                    sched.record_decode_stall(ms);
                                }
                                retire_single_stream_copy(backend, any_zdr);
                                let n_done = admitted_jobs.len();
                                for (((slot, _), mut out), (job, w_us)) in admitted_slots
                                    .into_iter()
                                    .zip(outcomes)
                                    .zip(admitted_jobs.into_iter().zip(wait_us))
                                {
                                    waiting_since.remove(&job.job_id);
                                    cached_prefix_hints.remove(&job.job_id);
                                    out.summary.queue_wait_us = out.summary.queue_wait_us.max(w_us);
                                    finalize_admitted_slot(
                                        backend,
                                        sched,
                                        &mut live,
                                        (slot, None, None),
                                        job,
                                        out,
                                    );
                                }
                                sched.record_interleaved_admissions(n_done);
                                batched_admitted_this_tick = true;
                            }
                            Some(Ok(_)) => {
                                retire_single_stream_copy(backend, any_zdr);
                                for ((slot, _), job) in admitted_slots.into_iter().zip(admitted_jobs) {
                                    let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                                    release_concurrent_slot(backend, sched, slot, zdr);
                                    pending.push_front(job);
                                }
                            }
                            Some(Err(err)) => {
                                retire_single_stream_copy(backend, any_zdr);
                                for ((slot, _), job) in admitted_slots.into_iter().zip(admitted_jobs) {
                                    let zdr = job.ext.contract.as_ref().is_some_and(|c| c.zdr);
                                    release_concurrent_slot(backend, sched, slot, zdr);
                                    (job.on_done)(Err(anyhow::anyhow!("batched short prefill: {err:#}")));
                                }
                                batched_admitted_this_tick = true;
                            }
                            None => {
                                for ((slot, _), job) in admitted_slots.into_iter().zip(admitted_jobs).rev() {
                                    let _ = sched.release(slot);
                                    pending.push_front(job);
                                }
                            }
                        }
                    } else {
                        for ((slot, _), job) in admitted_slots.into_iter().zip(admitted_jobs).rev() {
                            let _ = sched.release(slot);
                            pending.push_front(job);
                        }
                    }
                }
            }
            if !batched_admitted_this_tick {
            let order = concurrent_admission_order(&pending);
            // When <= 1 slot is decoding (initial burst ramp), allow up to `prefill_chunk` to
            // fill the batch quickly; once >= 2 slots decode, bound per-tick admissions to
            // the active chunk and `max_new_admits_per_tick` so p99 ITL stays tight.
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
                // Streams an earlier admission of this tick made live are protected like the
                // ones that were already decoding.
                let decoding = live.len();
                // A tick that started with nothing decoding stops admitting once a stream is
                // live, so that stream gets its decode turn before more prompts are prefilled;
                // the rest of the burst is admitted under the live-decode policy below.
                if decoding_at_start == 0 && decoding > 0 {
                    break;
                }
                let bg_chunk = backend.active_prefill_chunk(decoding, sched.prefill_chunk());
                let short_limit = resolve_short_admission_limit(decoding, prefill_burst_active, sched.prefill_chunk(), bg_chunk, backend.supports_mixed_prefill_decode());
                // Suffix-aware SRPT + bounded LPM prefix-coalescing admission: ranks by uncached
                // suffix length (not total prompt length) and groups cold shared-prefix siblings
                // up to MAX_LPM_COALESCE_STREAK while respecting anti-starvation aging.
                // Cache the prefix-length estimate once per queued job so pending jobs never
                // re-probe disk checkpoints on every tick.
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
                // Tail-latency protection: on unified-memory GPUs while decode slots are active,
                // chunk long Interactive prompts too so one 4K-16K prompt never stalls short
                // streams; discrete GPUs chunk Background prompts only.
                let needs_chunking = (chunk_interactive && decoding > 0)
                    || priority == qwen4_cache::paged_slot_pool::SlotPriority::Background;
                if bg_prefill.is_none()
                    && needs_chunking
                    && job.input.max_tokens > 0
                    && job.input.prompt_tokens.len() > bg_chunk
                    && backend.supports_chunked_bg_prefill(&job)
                {
                    // The first chunk follows the same cadence as every later one: its width,
                    // and the decode ticks the live streams get before the second chunk.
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
                    if first_chunk > 0 {
                        sched.record_decode_stall(ms);
                    }
                    match started {
                        Ok(Some(pending_bg)) => {
                            waiting_since.remove(&job_id);
                            cached_prefix_hints.remove(&job_id);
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
                            record_lpm_admit(&mut last_admitted_prefix_sig, &mut lpm_coalesce_streak);
                            sched.record_interleaved_admissions(1);
                            continue;
                        }
                        Err(job) => {
                            pending.push_front(*job);
                            break;
                        }
                    }
                }
                let t0 = backend.now_ms();
                let rejected = admit_concurrent_job(backend, sched, &mut live, job);
                if decoding > 0 {
                    let ms = backend.now_ms() - t0;
                    sched.record_decode_stall(ms);
                }
                match rejected {
                    None => {
                        waiting_since.remove(&job_id);
                        cached_prefix_hints.remove(&job_id);
                        record_lpm_admit(&mut last_admitted_prefix_sig, &mut lpm_coalesce_streak);
                        if decoding > 0 {
                            sched.record_interleaved_admissions(1);
                        }
                    }
                    Some(job) => {
                        if live.is_empty() && bg_prefill.is_none() {
                            // Larger than the whole page pool: the contiguous single-stream cache
                            // serves it.
                            waiting_since.remove(&job_id);
                            cached_prefix_hints.remove(&job_id);
                            record_lpm_admit(&mut last_admitted_prefix_sig, &mut lpm_coalesce_streak);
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
                // Every exit but `Skipped` is past the last use of the global copy the
                // promotion made: completion, preemption back to the slot, or an error.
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

/// Request context that rides alongside [`GenerateInput`] (kept separate so existing
/// `GenerateInput { .. }` literals keep compiling).
/// Callback invoked between prefill chunks to check whether a higher-priority request arrived.
pub type YieldGate<'a> = Option<&'a mut dyn FnMut(usize) -> bool>;

#[derive(Debug, Clone, Default)]
pub struct GenerateRequestExt {
    pub contract: Option<crate::tool_routing::RequestContract>,
    /// `x-perence-priority` the request named. The slot scheduler uses it when there is no
    /// `contract` (a contract carries its own priority); with neither it schedules Interactive.
    pub priority: Option<crate::tool_routing::RequestPriority>,
    /// OpenAI `tools` array as JSON text.
    pub tools_json: Option<String>,
    /// Hashed images in prompt order (index `i` matches `GenerateInput::images[i]`).
    pub vision_inputs: Option<Vec<crate::qwen4_vision::VisionImageInput>>,
    pub request_id: Option<String>,
    /// `x-perence-cache-key`: when set, L2 checkpoints of this run live only sealed in the
    /// [`EngineBlindCache`] under this client key, never in the plaintext checkpoint store.
    pub blind_cache_key: Option<crate::tool_routing::BlindCacheKey>,
    /// `x-perence-cache-turn`: rejects reads or seals older than the run's latest turn.
    pub cache_turn: Option<u64>,
    /// `x-perence-final-turn: true`: may read a checkpoint but saves none, and the blind run is
    /// closed once the request finishes.
    pub final_turn: bool,
    /// Reasoning tokens after which `</think>` is forced at the next sentence end.
    pub thinking_budget_soft: Option<usize>,
    /// Reasoning tokens after which `</think>` is forced outright.
    pub thinking_budget_hard: Option<usize>,
    /// Positive cache TTL for non-contract, non-ZDR generic OpenAI requests (enables automatic
    /// system-prompt prefix reuse without demoting priority to Background).
    pub generic_prefix_cache_ttl_secs: Option<u64>,
    /// Whether a non-contract, non-ZDR generic OpenAI request may write/pin its system prefix.
    pub generic_prefix_cache_write: bool,
    /// `x-perence-tenant-id` of a request without a contract: the tenant scope of its static
    /// prefixes, automatic prefix pins and image embeddings.
    pub generic_prefix_cache_tenant: Option<String>,
    /// `x-perence-run-id` of a request without a contract: the run whose claims its cached
    /// prefixes and image embeddings carry, so `DELETE /v1/cache/run/{id}` releases them.
    pub generic_run_id: Option<String>,
    /// Deletion generation stamped at admission for contract-less generic runs (contracted runs
    /// also carry it on `RequestContract::run_generation`).
    pub run_generation: qwen4_cache::RunGeneration,
    /// Host embeddings the HTTP task claimed for images it sends as zero-pixel placeholders
    /// (index `i` matches `GenerateInput::images[i]`), so an eviction between admission and
    /// execution cannot leave a placeholder without its embedding.
    pub vision_claims: Vec<Option<std::sync::Arc<qwen4_cache::ttl_session_cache::VisionEmbedding>>>,
}

/// Token budget for mixed prefill + decode passes during burst mode (`384` total tokens =
/// ~90-115 ms per unified pass on GB10 so active decode streams advance on every pass without
/// 496 ms stalls while still draining multi-long bursts at high aggregate throughput).
pub const BURST_MIXED_PREFILL_T_MAX: usize = 384;

/// Fast decode ticks yielded between burst background prefill chunks (`1` tick when `decoding >= 4`
/// so active decoders advance every ~105-130 ms while V15 BF16 prefill drains at ~4,800 tok/s).
pub fn mixed_prefill_decode_cooldown(_decoding: usize) -> usize {
    0
}

/// Plans how many background prefill tokens to fuse with `decoding` active decode tokens in one
/// unified mixed forward pass (`step_mixed_prefill_decode`).
///
/// During multi-long bursts (`burst_mode == true`) or high concurrency (`decoding >= 4`), returns
/// `0` so the scheduler runs our 2x-faster V15 BF16/NVFP4 standalone `<= 512`-token chunk (~105 ms)
/// interleaved with fast decode ticks (`ITL p95 ~ 125-140 ms` AND `agg_tps >= 190 tok/s`).
/// For single-long mixed traffic (`mixed_short_plus_4k`, `decoding < 4 && !burst_mode`), fuses
/// prefill + decode continuously in one pass.
/// Hardware-aware mixed prefill+decode token cap `t_max`: GB10 UMA keeps `512` (so chunks stay
/// under its LPDDR5X stall budget), whereas 170-SM discrete Blackwell GPUs (`RTX 5090`, 1.73 TB/s)
/// run `2048` (`1024` in burst) so `1K-2K` soak prompts finish in ONE ~38 ms pass instead of four
/// 26 ms weight sweeps.
pub fn mixed_prefill_t_max_for_hw(
    sched_chunk: usize,
    burst_mode: bool,
    unified_memory: bool,
) -> usize {
    if unified_memory {
        if burst_mode {
            sched_chunk.min(BURST_MIXED_PREFILL_T_MAX)
        } else {
            // A fused prefill+decode pass reads the weights once for both. Capping the prefill
            // side to 512 made a lone 4K prompt take 14 passes and ~2.5 s on GB10. The scheduler
            // chunk (up to 2,048) is the right cap; the fused pass amortizes the weight read.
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
        // One decode stream plus a fused 2,048-token prefill row block reads the 35B weights
        // once. The 256-token cap turned a lone 4K prompt into 16 fused passes and ~2.5 s on
        // GB10; a 2,048-token block finishes it in one to four passes.
        t_max.min(2048)
    };
    // Because mixed prefill+decode advances ALL active decode streams in the same pass,
    // lift the legacy standalone-stall cadence floor to match `eff_t_max` so C=4 Soak and
    // multi-long bursts amortize weight streaming cleanly.
    let eff_chunk = chunk_limit.max(eff_t_max);
    plan_piggyback_prefill_tokens(decoding, remaining_prefill, eff_chunk, eff_t_max)
}


/// Lossless 6+1 top-2 tree speculation plan packed inside the existing `B = 8` single-stream
/// DFlash2 verify pass:
/// - Row `0`: `anchor` (`rope_pos`)
/// - Rows `1..=6`: primary branch `d0_a .. d5_a` (`rope_pos + 1 .. +6`)
/// - Row `7`: alternate branch `alt_d0` forked directly from Row `0` (`rope_pos + 1`)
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
    
    


    /// [`ConcurrentSlotBackend`] over the live engine: prefill on the single-stream path, then
    /// state moves into the slot pool and decode runs batched across slots.
    pub(in crate::gpu_engine) struct EngineSlotBackend<'a> {
        pub(in crate::gpu_engine) engine: &'a mut LiveQwen4Engine,
        pub(in crate::gpu_engine) pool: Option<&'a mut ConcurrentGpuPool>,
        pub(in crate::gpu_engine) decoders: Vec<Option<StreamingUtf8Decoder<Arc<Qwen4Tokenizer>>>>,
        pub(in crate::gpu_engine) samplers: Vec<Option<TokenSampler>>,
        /// Hybrid grammar / JSON / suffix drafter state per slot (speculative slots only).
        pub(in crate::gpu_engine) slot_drafts: Vec<Option<SlotDraftState>>,
        /// Per-slot hard-constrained JSON Schema grammar state (all concurrent slots).
        pub(in crate::gpu_engine) slot_grammars: Vec<Option<crate::json_grammar::JsonGrammarState>>,
        /// Spec-eligible slots forced into the upcoming unified plain pass by another slot's hard
        /// or KV-page veto; drained at the start of `decode_step`.
        pub(in crate::gpu_engine) forced_plain_slots: Vec<usize>,
        /// Optional inter-tick control callback (services `/v1/prewarm` without draining active slots).
        pub(in crate::gpu_engine) on_control: Option<&'a mut dyn FnMut(&mut LiveQwen4Engine)>,
    }

    impl EngineSlotBackend<'_> {
        /// Hybrid drafter state of a speculative slot (`None` outside the speculative pool):
        /// the request's tool-call grammar and JSON Schema lookahead, with the suffix matcher
        /// seeded by the tool's static boilerplate and both drafters' seed fragments.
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
            // Only non-ZDR multi-turn sessions with an explicit `run_id` and positive TTL bind to
            // the shared RAM-only `SessionPatternStore`. ZDR and anonymous single-turn requests
            // rely strictly on per-slot `SuffixDrafter` + `SuffixDraftMatcher` (wiped on release),
            // avoiding any cross-request key collision and paying zero lock/index cost.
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

        /// Wipes any prior drafter state on `slot` (releasing its session pattern reference if
        /// bound) so overwriting a slot can never leak an `active_refs` count.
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
                let mut summary = GenerateSummary::default();
                summary.prompt_tokens = job.input.prompt_tokens.len();
                summary.finish_reason = "stop";
                summary.queue_wait_us = job.queue_wait_us();
                (job.on_done)(Ok(summary));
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

        /// The single-stream decode with a yield gate at every committed round boundary. On a
        /// yield the live KV (every written row), SSM bank, GDN conv, PLE conv and DFlash2 ring
        /// move into the reserved slot (`copy_prefill_state_to_slot` +
        /// `handoff_prefill_to_spec`, zero recomputation) and the job resumes there on the next
        /// tick, its UTF-8 decoder carried over.
        fn serve_single_preemptible(
            &mut self,
            mut job: ConcurrentJob,
            yield_gate: &mut dyn FnMut(usize) -> Option<SingleYieldSlot>,
        ) -> SingleServeOutcome {
            if job.is_cancelled() {
                let summary = GenerateSummary {
                    prompt_tokens: job.input.prompt_tokens.len(),
                    finish_reason: "stop",
                    queue_wait_us: job.queue_wait_us(),
                    ..GenerateSummary::default()
                };
                (job.on_done)(Ok(summary));
                return SingleServeOutcome::Finished;
            }
            if self.pool.is_none() {
                self.serve_single(job);
                return SingleServeOutcome::Finished;
            }
            let queue_wait_us = job.queue_wait_us();
            let needs_detok = job.needs_worker_detok;
            let stop_flag = Arc::clone(&job.stop_flag);
            let mut decoder = needs_detok
                .then(|| StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
            let mut generated: Vec<i32> = Vec::with_capacity(job.input.max_tokens.min(8192));
            let mut reserved: Option<SingleYieldSlot> = None;
            let result = {
                let mut gate = |n: usize| match yield_gate(n) {
                    Some(res) => {
                        reserved = Some(res);
                        true
                    }
                    None => false,
                };
                let on_token = &mut job.on_token;
                self.engine.restore_single_stream_l2_persist();
                self.engine.single_stop = Some(Arc::clone(&stop_flag));
                let traced = self.engine.generate_stream_traced(
                    &job.input,
                    &job.ext,
                    (true, false),
                    Some(&mut gate),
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
            // The driver scrubs the single-stream copy after this handoff, whatever its outcome.
            let fed = &generated[..generated.len().saturating_sub(1)];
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
                .as_deref_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            // Prefill + tok0 on the single-stream path (L1 / L2 restore, vision, GPU sampling);
            // `max_tokens = 1` stops right after tok0 without feeding it.
            let max_tokens = job.input.max_tokens;
            let force_dflash2_prefill = prefill_slot_forces_dflash2(pool.spec.is_some(), max_tokens);
            job.input.max_tokens = 1;
            let mut tok0 = None;
            // The slot's trace is published once at finish, with its real completion count.
            let result = self.engine.generate_stream_traced(
                &job.input,
                &job.ext,
                (false, force_dflash2_prefill),
                None,
                |tok| {
                    tok0 = Some(tok);
                    true
                },
            );
            job.input.max_tokens = max_tokens;
            let summary = result?;
            if tok0.is_some() {
                // Copy prompt KV/SSM state into the paged slot first so async DtoD pipelines
                // directly ahead of `save_session_state`'s DtoH capture on the same stream.
                self.engine.copy_prefill_state_to_slot(
                    pool,
                    slot,
                    page_table,
                    job.input.prompt_tokens.len(),
                    shared_prefix_rows,
                )?;
                self.engine
                    .handoff_prefill_to_spec(pool, slot, &job.input.prompt_tokens)?;
                // L2 TTL checkpoint of the prompt state (never for ZDR or zero TTL), unless the
                // prefill already sealed one at the prompt's last turn boundary.
                if let Some(sp) = session_prefix_for(&job.input, &job.ext).filter(|sp| {
                    sp.save
                        && safe_session_checkpoint_depth(&job.input.prompt_tokens).is_none()
                        && (job.ext.contract.is_some() || job.input.prompt_tokens.len() >= 256)
                }) {
                    self.engine.save_session_state(&sp, &job.input.prompt_tokens);
                }
            }
            // The prompt state now lives in the slot; the driver scrubs the single-stream copy
            // (see `retire_single_stream_copy`).
            self.slot_grammars[slot] = job.input.json_schema.as_ref().map(|schema| {
                self.engine
                    .new_grammar_state(schema, &job.ext, &job.input.prompt_tokens)
            });
            self.install_slot_draft_state(slot, job);
            self.decoders[slot] = Some(StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
            self.samplers[slot] = Some(TokenSampler::new(job.input.sampling.seed));
            Ok(SlotPrefillOutcome {
                tok0,
                summary,
                rope_pos: self.engine.next_rope_pos,
            })
        }

        fn supports_batched_short_prefill(&self) -> bool {
            self.pool.is_some()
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
            if !(2..=MAX_BATCHED_SHORT_PREFILL).contains(&n) || n != jobs.len() {
                return None;
            }
            for (&(slot, _), job) in slots.iter().zip(jobs.iter()) {
                self.slot_grammars[slot] = job.input.json_schema.as_ref().map(|schema| {
                    self.engine
                        .new_grammar_state(schema, &job.ext, &job.input.prompt_tokens)
                });
                self.install_slot_draft_state(slot, job);
                self.decoders[slot] = Some(StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
                self.samplers[slot] = Some(TokenSampler::new(job.input.sampling.seed));
            }
            let pool = self.pool.as_deref_mut()?;
            let res = self.engine.prefill_slots_batched_cuda(
                pool,
                slots,
                jobs,
                &mut self.samplers,
                &self.slot_grammars,
            )?;
            Some(res)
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
            if let BgPrefillStep::Finished(out) = step {
                if out.tok0.is_some() {
                    if let Err(err) = self.engine.copy_prefill_state_to_slot(
                        pool,
                        bg.slot,
                        bg.page_table,
                        bg_job.input.prompt_tokens.len(),
                        bg.shared_rows,
                    ) {
                        return Some(Err(err));
                    }
                    if let Err(err) = self.engine.handoff_prefill_to_spec(
                        pool,
                        bg.slot,
                        &bg_job.input.prompt_tokens,
                    ) {
                        return Some(Err(err));
                    }
                }
                self.slot_grammars[bg.slot] = bg_job.input.json_schema.as_ref().map(|schema| {
                    self.engine.new_grammar_state(
                        schema,
                        &bg_job.ext,
                        &bg_job.input.prompt_tokens,
                    )
                });
                self.install_slot_draft_state(bg.slot, bg_job);
                self.decoders[bg.slot] =
                    Some(StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
                return Some(Ok((decode_toks, BgPrefillStep::Finished(out))));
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
            for (&(slot, _), job) in slots.iter().zip(jobs.iter()) {
                self.slot_grammars[slot] = job.input.json_schema.as_ref().map(|schema| {
                    self.engine
                        .new_grammar_state(schema, &job.ext, &job.input.prompt_tokens)
                });
                self.install_slot_draft_state(slot, job);
                self.decoders[slot] =
                    Some(StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
                self.samplers[slot] = Some(TokenSampler::new(job.input.sampling.seed));
            }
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
            self.engine.hardware_profile.unified_memory
                || self.engine.dual_stream_green_ctx.is_some()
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
                &job.input,
                &job.ext,
                cursor,
                active_decode,
                force_dflash2_prefill,
            )
        }

        fn poll_dual_stream_bg_prefill(&mut self, force_wait: bool) -> anyhow::Result<Option<usize>> {
            self.engine.poll_dual_stream_bg_prefill_cuda(force_wait)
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
                .as_deref_mut()
                .ok_or_else(|| anyhow!("continuous batching is not enabled"))?;
            let force_dflash2_prefill =
                prefill_slot_forces_dflash2(pool.spec.is_some(), job.input.max_tokens);
            // On an error or the final chunk the driver scrubs the single-stream copy.
            let step = self.engine.step_bg_prefill_chunk(
                slot,
                &job.input,
                &job.ext,
                cursor,
                chunk_limit,
                force_dflash2_prefill,
            )?;
            let Some((tok0, summary)) = step else {
                let next_cursor = self
                    .engine
                    .bg_prefill
                    .as_ref()
                    .map_or(job.input.prompt_tokens.len(), |c| c.start);
                return Ok(BgPrefillStep::InProgress { next_cursor });
            };
            if tok0.is_some() {
                self.engine.copy_prefill_state_to_slot(
                    pool,
                    slot,
                    page_table,
                    job.input.prompt_tokens.len(),
                    shared_prefix_rows,
                )?;
                self.engine
                    .handoff_prefill_to_spec(pool, slot, &job.input.prompt_tokens)?;
                if let Some(sp) = session_prefix_for(&job.input, &job.ext).filter(|sp| {
                    sp.save
                        && safe_session_checkpoint_depth(&job.input.prompt_tokens).is_none()
                        && (job.ext.contract.is_some() || job.input.prompt_tokens.len() >= 256)
                }) {
                    self.engine.save_session_state(&sp, &job.input.prompt_tokens);
                }
            }
            self.slot_grammars[slot] = job.input.json_schema.as_ref().map(|schema| {
                self.engine
                    .new_grammar_state(schema, &job.ext, &job.input.prompt_tokens)
            });
            self.install_slot_draft_state(slot, job);
            self.decoders[slot] = Some(StreamingUtf8Decoder::new(Arc::clone(&self.engine.tokenizer)));
            self.samplers[slot] = Some(TokenSampler::new(job.input.sampling.seed));
            Ok(BgPrefillStep::Finished(Box::new(SlotPrefillOutcome {
                tok0,
                summary,
                rope_pos: self.engine.next_rope_pos,
            })))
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

        /// The L1 `.q4state` prefix this job's prefill will restore: a compatible ToolBank
        /// match that beats the request's actual L2 checkpoint (a run ID with no checkpoint yet
        /// still shares), and no image tokens inside the shared prefix (images after it, as in
        /// every Planner / Reviewer multimodal request, never touch the shared rows). `None`
        /// otherwise, so the slot gets private pages.
        /// Should a checkpoint for the same run land between this lookup and the prefill, the
        /// shared rows still hold this prompt's exact prefix tokens, and the prefill copy never
        /// writes them, so the slot stays correct.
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
                .filter(|st| snapshot_is_compatible(st.header(), &compat_ctx))?;
            let (key, l1_tokens) = (l1_prefix_key(state.header()), state.header().prompt_token_len);
            let l2_depth = session_prefix_for(input, &job.ext)
                .and_then(|sp| engine.session_checkpoint_depth(&sp, &input.prompt_tokens));
            let tokens = l1_cow_prefix_tokens(Some(l1_tokens), l2_depth, compat_ctx.prompt_len, false)?;
            l1_prefix_is_text_only(&input.prompt_tokens, tokens, IMAGE_PAD_ID)
                .then_some(L1PrefixHint { key, tokens })
        }

        /// The prompt's leading `system` block (see [`auto_system_prefix_hint`]). Its KV rows
        /// depend only on its own tokens at positions `0..tokens`, so a later request with the
        /// same block computes identical rows, and its prefill copy skips the aliased ones.
        fn auto_prefix_hint(&mut self, job: &ConcurrentJob) -> Option<AutoPrefixHint> {
            let role = self.engine.tokenizer.tokenize_segment("system", false);
            auto_system_prefix_hint(&job.input.prompt_tokens, &job.ext, &role)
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
            let res = if self.engine.dual_stream_prefill_in_flight() {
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
            self.engine.ecu_timers.record_plain_step(rows.len(), step_ms);
            self.engine.maybe_trim_concurrent_engram(rows.len());
            res
        }

        fn spec_lookahead(&self) -> usize {
            let active = self.pool.as_deref().is_some_and(|p| p.spec.is_some())
                && self.engine.dflash2.is_some();
            // Pages for 16 verify rows, so a slot with a long hybrid draft can run `K = 16`
            // rounds (see `select_hybrid_spec_k`).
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
            self.engine.ecu_timers.record_plain_step(rows.len(), step_ms);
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
            // Reclaim idle 2 MiB VMM KV and slot-state chunks only on UMA / <= 32 GiB cards;
            // discrete >= 48 GiB cards (RTX PRO 6000 96 GB) keep pools mapped to avoid 437 ms stalls!
            if super::should_reclaim_idle_vmm(
                self.engine.hardware_profile.unified_memory,
                self.engine.total_vram_bytes,
            ) && self.decoders.iter().all(Option::is_none)
                && let Some(pool) = self.pool.as_deref_mut()
            {
                let _ = self.engine.backend.synchronize();
                let _ = pool.reclaim_idle_kv_pages(0);
                let _ = pool.reclaim_idle_slot_states();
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
            // Never bypass active JSON grammar constraints on solo promotion; keep grammar slots
            // on the masked concurrent path (where grammar verification and masking are enforced).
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
                // Preserve the slot's DFlash2 sliding-window KV ring into the single-stream
                // engine instead of resetting coverage so solo speculative decode runs at full
                // speed (~115+ tok/s) on tail stragglers.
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
                    && self
                        .engine
                        .tokenizer
                        .prompt_in_shortlist_ratio(
                            &ls.job.input.prompt_tokens,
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

                // Solo DFlash2 speculative verify when the preserved ring is valid and we have
                // headroom before both max_tokens and any active thinking-budget limit.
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
                        if !all_accepted {
                            if let (Some(bank), Some(replay_fn)) = (
                                self.engine.ckpt_bank.as_ref(),
                                self.engine.kernels.gdn_replay_all30_sm120.as_ref(),
                            ) && let Err(err) = bank.replay_and_restore_slot(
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
                            ) {
                                return LoneSlotPromotion::Failed {
                                    ls,
                                    err: format!("{err:#}"),
                                };
                            }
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

        /// Returns a human-readable diagnostic explaining why this engine cannot enable
        /// continuous batching, or `None` when every prerequisite is met.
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

        /// `true` when this engine can decode slots together: FP8 KV, the V13 multi-slot GDN /
        /// paged attention kernels, the fused NVFP4 `lm_head` top-k and a `>= 64` row scratch.
        pub(in crate::gpu_engine) fn concurrent_decode_supported(&self) -> bool {
            self.concurrent_decode_unavailable_reason().is_none()
        }

        /// [`Self::enable_concurrent_batching_with_max_slots`] with the VRAM-derived slot count.
        pub fn enable_concurrent_batching(&mut self) -> Result<Option<SlotCapacityPlan>> {
            self.enable_concurrent_batching_with_max_slots(None)
        }

        /// Sizes and allocates the paged KV pool (10 layers x K / V pages + scales) and per-slot
        /// SSM / conv / PLE state from free VRAM (see [`plan_concurrent_pool_with_spec`]; with
        /// `QWEN4_CONCURRENT_SPEC` on, DFlash2 FP8 and all 18 V25 kernels loaded, the concurrent
        /// speculative pool is reserved first):
        /// up to 16 slots / 20,000 pages below 28 GiB total VRAM, 32 slots / 20,000 pages below
        /// 48 GiB, 64 slots / 49,152 pages at or above it (see [`vram_capacity_defaults`]). `max_slots_override` replaces the slot cap
        /// (capped to `MAX_CONCURRENT_SLOTS`). Returns `None`, allocating nothing, when fewer than
        /// two slots fit or the engine cannot decode slots together (see
        /// `concurrent_decode_supported`). Idempotent.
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
            // The speculative pool's bytes leave `free` before the KV pages are sized.
            let want_spec =
                parse_default_on_env(std::env::var("QWEN4_CONCURRENT_SPEC").ok().as_deref())
                    && self
                        .dflash2
                        .as_ref()
                        .is_some_and(|d| {
                            d.fp8.is_some()
                                || (d.nvfp4.is_some()
                                    && self.kernels.v34[V34_DFLASH2_GEMM_NVFP4_TC].is_some())
                        })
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
                // ConcurrentSpecPool keeps a compact 32K base shortlist (+ 1,024 dynamic appendix)
                // so C=16 concurrent spec stays inside L2 and maintains peak throughput.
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

        /// Serves `initial_jobs` plus whatever `poll_new_jobs` returns until both run dry. One
        /// job with nothing else waiting takes the single-stream path (CUDA Graph, tool grammar,
        /// MTP, suffix drafting); otherwise up to the pool's slot count of jobs decode together, one batched forward
        /// pass per step, with new arrivals admitted between steps (see
        /// [`Self::enable_concurrent_batching`]; without it jobs run one after another).
        pub fn run_concurrent_batch<F>(&mut self, initial_jobs: Vec<ConcurrentJob>, poll_new_jobs: F)
        where
            F: FnMut() -> Option<ConcurrentJob>,
        {
            self.run_concurrent_batch_with_control(initial_jobs, poll_new_jobs, |_| {});
        }

        /// Like [`Self::run_concurrent_batch`], plus `on_control` invoked once per decode tick
        /// so short control work (`/v1/prewarm`, cache eviction) executes without draining active
        /// `C = 16..32` decoding slots.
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
            };
            run_concurrent_batch_with(&mut backend, scheduler, initial_jobs, poll_new_jobs);
            self.concurrent = cb;
            self.concurrent_telemetry_snapshot = None;
        }

        /// Admits a request into a free slot (requires [`Self::enable_concurrent_batching`]).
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

        /// Next iteration's plan (`Single` path for one active slot, `MultiSlot` otherwise).
        pub fn plan_concurrent_step(&self) -> Option<StepPlan> {
            self.concurrent.as_ref().map(|cb| cb.scheduler.plan_step())
        }

        pub fn has_active_slots(&self) -> bool {
            self.concurrent
                .as_ref()
                .is_some_and(|cb| cb.scheduler.has_active_slots())
        }

        /// Frees a finished or cancelled slot's KV pages and SSM state.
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

        /// Slot pool occupancy for `/debug/profile`.
        /// While `run_concurrent_batch` holds the pool, this is the snapshot taken when it started.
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
