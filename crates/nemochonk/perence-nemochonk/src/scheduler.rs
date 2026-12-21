use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

use anyhow::Result;
use serde::Serialize;
use tokio::sync::{mpsc, oneshot};
#[cfg(feature = "cuda")]
use tracing::{error, warn};

use nemochonk_core::config::EOS_TOKEN_ID;
use nemochonk_core::{Gb10GreenCtxLadder, PromptImageEmbeds, plan_gb10_split};

#[cfg(feature = "cuda")]
use nemochonk_model::gpu_engine::{GpuSampleReq, NemoChonkGpuEngine};
#[cfg(feature = "cuda")]
use nemochonk_model::prefix_cache::MAX_CACHED_PREFIX_TOKENS;
#[cfg(feature = "cuda")]
use crate::tp::{EngineRunner, TpMirror, is_slot_busy_err};

pub fn plan_scheduler_green_ladder(
    queued_remaining: &[usize],
    active_kv_bytes: usize,
    has_concurrent_decode: bool,
) -> Gb10GreenCtxLadder {
    let head_rem = queued_remaining.first().copied().unwrap_or(0);
    plan_gb10_split(head_rem, active_kv_bytes, has_concurrent_decode)
}

pub fn plan_ragged_prefill_batch(queued_remaining: &[usize], max_chunk: usize) -> Vec<(usize, usize)> {
    let mut plan = Vec::new();
    let mut budget = max_chunk.max(1);
    for (idx, &rem) in queued_remaining.iter().enumerate() {
        if rem == 0 || budget == 0 {
            continue;
        }
        if rem <= budget {
            plan.push((idx, rem));
            budget -= rem;
        } else if plan.is_empty() {
            plan.push((idx, budget));
            break;
        } else {
            break;
        }
    }
    plan
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpPolicy {
    pub enabled: bool,
    pub max_concurrency: usize,
}

impl MtpPolicy {
    pub const fn should_use_mtp_c1(self, decode_batch_len: usize) -> bool {
        self.enabled && self.max_concurrency >= 1 && decode_batch_len == 1
    }

    pub const fn should_use_mtp_for_batch(self, decode_batch_len: usize) -> bool {
        self.enabled && decode_batch_len >= 1 && decode_batch_len <= self.max_concurrency
    }
}

pub const fn should_checkpoint_chunk(chunks_run: usize, cadence: usize) -> bool {
    cadence > 0 && chunks_run > 0 && chunks_run.is_multiple_of(cadence)
}

pub const fn should_checkpoint_prefill(
    chunks_run: usize,
    cadence: usize,
    is_aligned_stop: bool,
) -> bool {
    cadence > 0 && (is_aligned_stop || should_checkpoint_chunk(chunks_run, cadence))
}

pub const fn should_use_split_green_ctx(green_ctx_enabled: bool, tp_size: u32) -> bool {
    green_ctx_enabled && tp_size <= 1
}

pub const fn should_checkpoint_prefill_bounded(
    end: usize,
    prompt_len: usize,
    chunks_run: usize,
    chunk_size: usize,
    cadence: usize,
    is_aligned_stop: bool,
    max_cached_prefix_tokens: usize,
) -> bool {
    if cadence == 0 || end == 0 || end >= prompt_len || end > max_cached_prefix_tokens {
        return false;
    }
    if is_aligned_stop {
        return true;
    }
    let effective_cadence = if prompt_len <= 32_768 {
        cadence
    } else {
        let step = if chunk_size == 0 { 1 } else { chunk_size };
        let total_chunks = prompt_len.div_ceil(step);
        let coarse = total_chunks.div_ceil(4);
        if coarse > cadence { coarse } else { cadence }
    };
    chunks_run > 0 && chunks_run.is_multiple_of(effective_cadence)
}

pub const fn should_align_prefill_stop(
    plan_len: usize,
    take_idx: usize,
    prompt_len: usize,
    prefill_offset: usize,
    raw_end: usize,
    max_cached_prefix_tokens: usize,
) -> bool {
    if plan_len != 1 || take_idx != 0 || prompt_len > max_cached_prefix_tokens || raw_end != prompt_len {
        return false;
    }
    let aligned_stop = (prompt_len.saturating_sub(1) / 64) * 64;
    aligned_stop > prefill_offset && aligned_stop < raw_end
}

pub const fn should_skip_mtp_prefill(
    active_decode_len: usize,
    prefill_batch_len: usize,
    mtp_max_concurrency: usize,
) -> bool {
    active_decode_len + prefill_batch_len > mtp_max_concurrency
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub gpu_cpu: Option<usize>,
    pub mtp_max_concurrency: usize,
    pub batch_coalesce_us: u64,
    pub prefix_checkpoint_chunks: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            gpu_cpu: Some(15),
            mtp_max_concurrency: 1,
            batch_coalesce_us: 0,
            prefix_checkpoint_chunks: 4,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CancelHandle {
    cancelled: Arc<AtomicBool>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub max_tokens: usize,
    pub seed: u64,
    pub stop_token_ids: Vec<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.005,
            max_tokens: 256,
            seed: 42,
            stop_token_ids: vec![EOS_TOKEN_ID],
        }
    }
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    Started {
        cached_tokens: usize,
        state_restore_ms: f64,
    },
    Token { id: u32 },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        finish_reason: String,
        state_restore_ms: f64,
    },
    Error(String),
}

pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub image_embeds: Option<Arc<PromptImageEmbeds>>,
    pub sampling: SamplingParams,
    pub cancel: CancelHandle,
    pub tx: mpsc::UnboundedSender<GenEvent>,
}

impl GenerationRequest {
    pub fn first_image_pos(&self) -> Option<usize> {
        self.image_embeds.as_deref().and_then(PromptImageEmbeds::first_pos)
    }
}

pub const DEFAULT_WARM_MAX_TOKENS: usize = 32_768;
pub const WARM_CHUNK_DEFAULT_TOKENS: usize = 256;

pub fn warm_max_tokens(max_seq_len: usize) -> usize {
    let env_cap = std::env::var("PERENCE_WARM_MAX_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let cap = env_cap.unwrap_or(DEFAULT_WARM_MAX_TOKENS).clamp(512, 1_048_576);
    cap.min(max_seq_len.saturating_sub(1).max(1))
}

pub fn warm_chunk_tokens(max_prefill_chunk: usize) -> usize {
    let env_chunk = std::env::var("PERENCE_WARM_CHUNK_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let chunk = env_chunk.unwrap_or(WARM_CHUNK_DEFAULT_TOKENS);
    chunk.clamp(64, max_prefill_chunk.max(64))
}

pub fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmStage {
    System,
    Draft,
}

impl WarmStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Draft => "draft",
        }
    }
}

#[derive(Debug, Clone)]
pub struct WarmPrefillResult {
    pub stage: WarmStage,
    pub session_id: Option<String>,
    pub seq: Option<u64>,
    pub total_tokens: usize,
    pub reused_tokens: usize,
    pub prefilled_tokens: usize,
    pub prefill_ms: f64,
    pub restore_ms: f64,
    pub cached_snapshot: bool,
    pub used_live_vram: bool,
    pub fallback: bool,
}

impl WarmPrefillResult {
    pub fn fallback(job: &WarmPrefillRequest) -> Self {
        Self {
            stage: job.stage,
            session_id: job.session_id.clone(),
            seq: job.seq,
            total_tokens: job.tokens.len(),
            reused_tokens: 0,
            prefilled_tokens: 0,
            prefill_ms: 0.0,
            restore_ms: 0.0,
            cached_snapshot: false,
            used_live_vram: false,
            fallback: true,
        }
    }
}

pub struct WarmPrefillRequest {
    pub client_id: u64,
    pub stage: WarmStage,
    pub session_id: Option<String>,
    pub seq: Option<u64>,
    pub tokens: Vec<u32>,
    pub ack: oneshot::Sender<WarmPrefillResult>,
}

enum SchedulerMsg {
    Gen(GenerationRequest),
    Warm(WarmPrefillRequest),
    WarmReset { client_id: u64 },
    WarmRelease { client_id: u64 },
}

#[cfg(feature = "cuda")]
struct WarmSlotState {
    slot: usize,
    tokens: Vec<u32>,
    last_used: u64,
}

#[cfg(feature = "cuda")]
struct ActiveWarm {
    job: WarmPrefillRequest,
    slot: usize,
    reused_tokens: usize,
    done_tokens: usize,
    restore_ms: f64,
    prefill_ms: f64,
}

#[derive(Debug, Default)]
pub struct LiveStats {
    pub requests_completed: AtomicU64,
    pub requests_cancelled: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_decode_tokens: AtomicU64,
    pub mtp_proposed: AtomicU64,
    pub mtp_accepted_drafts: AtomicU64,
    pub mtp_steps: AtomicU64,
    pub green_mixed_steps: AtomicU64,
    pub green_transitions: AtomicU64,
    pub active_decode_slots: AtomicU64,
    pub active_kv_bytes: AtomicU64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileSnapshot {
    pub requests_completed: u64,
    pub requests_cancelled: u64,
    pub total_prompt_tokens: u64,
    pub total_decode_tokens: u64,
    pub mtp_enabled: bool,
    pub mtp_proposed: u64,
    pub mtp_accepted_drafts: u64,
    pub mtp_steps: u64,
    pub mtp_avg_tokens_per_step: f64,
    pub green_ctx_enabled: bool,
    pub green_mixed_steps: u64,
    pub green_transitions: u64,
    pub active_decode_slots: u64,
    pub active_kv_mib: f64,
}

impl LiveStats {
    pub fn snapshot(&self, mtp_enabled: bool, green_ctx_enabled: bool) -> ProfileSnapshot {
        let steps = self.mtp_steps.load(Ordering::Relaxed);
        let acc = self.mtp_accepted_drafts.load(Ordering::Relaxed);
        let avg = if steps > 0 {
            1.0 + (acc as f64 / steps as f64)
        } else {
            1.0
        };
        ProfileSnapshot {
            requests_completed: self.requests_completed.load(Ordering::Relaxed),
            requests_cancelled: self.requests_cancelled.load(Ordering::Relaxed),
            total_prompt_tokens: self.total_prompt_tokens.load(Ordering::Relaxed),
            total_decode_tokens: self.total_decode_tokens.load(Ordering::Relaxed),
            mtp_enabled,
            mtp_proposed: self.mtp_proposed.load(Ordering::Relaxed),
            mtp_accepted_drafts: acc,
            mtp_steps: steps,
            mtp_avg_tokens_per_step: avg,
            green_ctx_enabled,
            green_mixed_steps: self.green_mixed_steps.load(Ordering::Relaxed),
            green_transitions: self.green_transitions.load(Ordering::Relaxed),
            active_decode_slots: self.active_decode_slots.load(Ordering::Relaxed),
            active_kv_mib: self.active_kv_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        }
    }
}

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

pub fn sample_logits(logits: &[f32], params: &SamplingParams, rng_state: &mut u64) -> u32 {
    if params.temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0 / params.temperature;
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_l {
            max_l = v;
        }
    }
    let cutoff = max_l - 18.0 * params.temperature;
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            let p = ((v - max_l) * inv_t).exp();
            cands.push((i as u32, p));
            sum += p;
        }
    }
    if cands.is_empty() || sum <= 0.0 {
        return 0;
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_p = cands[0].1;
    let min_thresh = if params.min_p > 0.0 {
        max_p * params.min_p
    } else {
        0.0
    };

    let mut kept_sum = 0.0f32;
    let mut keep_n = 0usize;
    let top_p_lim = params.top_p.clamp(0.0, 1.0) * sum;
    for &(_, p) in &cands {
        if keep_n > 0 && p < min_thresh {
            break;
        }
        kept_sum += p;
        keep_n += 1;
        if kept_sum >= top_p_lim {
            break;
        }
    }

    let mut rng = Rng64::new(*rng_state);
    let target = rng.next_f32() * kept_sum;
    *rng_state = rng.0;
    let mut acc = 0.0f32;
    for &(id, p) in &cands[..keep_n] {
        acc += p;
        if acc >= target {
            return id;
        }
    }
    cands[0].0
}

#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::UnboundedSender<SchedulerMsg>,
    pub stats: Arc<LiveStats>,
    pub mtp_enabled: bool,
    pub green_ctx_enabled: bool,
    pub max_seq_len: usize,
}

impl SchedulerHandle {
    pub fn submit(&self, req: GenerationRequest) -> Result<()> {
        self.tx
            .send(SchedulerMsg::Gen(req))
            .map_err(|_| anyhow::anyhow!("scheduler worker stopped"))
    }

    pub fn submit_warm(&self, req: WarmPrefillRequest) -> Result<()> {
        self.tx
            .send(SchedulerMsg::Warm(req))
            .map_err(|_| anyhow::anyhow!("scheduler worker stopped"))
    }

    pub fn reset_warm(&self, client_id: u64) -> Result<()> {
        self.tx
            .send(SchedulerMsg::WarmReset { client_id })
            .map_err(|_| anyhow::anyhow!("scheduler worker stopped"))
    }

    pub fn release_warm(&self, client_id: u64) -> Result<()> {
        self.tx
            .send(SchedulerMsg::WarmRelease { client_id })
            .map_err(|_| anyhow::anyhow!("scheduler worker stopped"))
    }

    pub fn warm_max_tokens(&self) -> usize {
        warm_max_tokens(self.max_seq_len)
    }

    pub fn profile_snapshot(&self) -> ProfileSnapshot {
        self.stats.snapshot(self.mtp_enabled, self.green_ctx_enabled)
    }

    pub fn spawn_mock() -> Self {
        Self::spawn_mock_with_warm_fallback(false)
    }

    /// Mock scheduler used by unit tests. When `force_warm_fallback` is true,
    /// warm prefill requests mimic a busy GPU and immediately acknowledge with
    /// `prefilled_tokens: 0`.
    pub fn spawn_mock_with_warm_fallback(force_warm_fallback: bool) -> Self {
        let (tx, mut rx) = mpsc::unbounded_channel::<SchedulerMsg>();
        let stats = Arc::new(LiveStats::default());
        let st = Arc::clone(&stats);
        std::thread::spawn(move || {
            let mut warm_tokens: HashMap<u64, (Vec<u32>, Vec<u32>)> = HashMap::new();
            while let Some(msg) = rx.blocking_recv() {
                match msg {
                    SchedulerMsg::Gen(req) => {
                        let p_len = req.prompt_tokens.len();
                        let n = req.sampling.max_tokens.min(16);
                        let mut emitted = 0usize;
                        let _ = req.tx.send(GenEvent::Started {
                            cached_tokens: 0,
                            state_restore_ms: 0.0,
                        });
                        for i in 0..n {
                            if req.cancel.is_cancelled() {
                                st.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            let tok = 1065 + (i as u32 % 26);
                            if req.tx.send(GenEvent::Token { id: tok }).is_err() {
                                break;
                            }
                            emitted += 1;
                        }
                        let _ = req.tx.send(GenEvent::Done {
                            prompt_tokens: p_len,
                            cached_tokens: 0,
                            completion_tokens: emitted,
                            finish_reason: "length".to_string(),
                            state_restore_ms: 0.0,
                        });
                        st.requests_completed.fetch_add(1, Ordering::Relaxed);
                        st.total_prompt_tokens
                            .fetch_add(p_len as u64, Ordering::Relaxed);
                        st.total_decode_tokens
                            .fetch_add(emitted as u64, Ordering::Relaxed);
                    }
                    SchedulerMsg::Warm(job) => {
                        let total = job.tokens.len();
                        if force_warm_fallback {
                            let res = WarmPrefillResult::fallback(&job);
                            let _ = job.ack.send(res);
                            continue;
                        }
                        let (prev, prev_system) = warm_tokens
                            .get(&job.client_id)
                            .cloned()
                            .unwrap_or_default();
                        let lcp = longest_common_prefix(&prev, &job.tokens);
                        let reused = if lcp == prev.len() {
                            lcp
                        } else {
                            longest_common_prefix(&prev_system, &job.tokens)
                        };
                        let system_tokens = if job.stage == WarmStage::System {
                            job.tokens.clone()
                        } else {
                            prev_system
                        };
                        warm_tokens
                            .insert(job.client_id, (job.tokens.clone(), system_tokens));
                        let cached_snapshot = job.stage == WarmStage::System;
                        let _ = job.ack.send(WarmPrefillResult {
                            stage: job.stage,
                            session_id: job.session_id,
                            seq: job.seq,
                            total_tokens: total,
                            reused_tokens: reused,
                            prefilled_tokens: total.saturating_sub(reused),
                            prefill_ms: 0.0,
                            restore_ms: 0.0,
                            cached_snapshot,
                            used_live_vram: false,
                            fallback: false,
                        });
                    }
                    SchedulerMsg::WarmReset { client_id }
                    | SchedulerMsg::WarmRelease { client_id } => {
                        warm_tokens.remove(&client_id);
                    }
                }
            }
        });
        Self {
            tx,
            stats,
            mtp_enabled: false,
            green_ctx_enabled: false,
            max_seq_len: 1_048_576,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn spawn_gpu(engine: NemoChonkGpuEngine) -> Self {
        Self::spawn_gpu_with_config(engine, SchedulerConfig::default())
    }

    #[cfg(feature = "cuda")]
    pub fn spawn_gpu_with_config(engine: NemoChonkGpuEngine, cfg: SchedulerConfig) -> Self {
        Self::spawn_gpu_with_config_tp(engine, cfg, None)
    }

    #[cfg(feature = "cuda")]
    pub fn spawn_gpu_with_config_tp(
        engine: NemoChonkGpuEngine,
        cfg: SchedulerConfig,
        mirror: Option<TpMirror>,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel::<SchedulerMsg>();
        let stats = Arc::new(LiveStats::default());
        let mtp_enabled = engine.opts.mtp_enabled && cfg.mtp_max_concurrency > 0;
        let green_ctx_enabled = engine.opts.green_ctx_enabled;
        let max_seq_len = engine.opts.max_seq_len;
        let st = Arc::clone(&stats);

        std::thread::Builder::new()
            .name("nemochonk-gpu-worker".into())
            .spawn(move || {
                let engine = EngineRunner::new(engine, mirror);
                if let Some(cpu) = cfg.gpu_cpu {
                    let cpus = [cpu];
                    if pin_current_thread_to_cpus(&cpus) {
                        tracing::info!(cpu, "pinned GPU worker thread");
                    }
                }
                if let Err(e) = engine.bind_current_thread() {
                    tracing::error!(error = %e, "failed to bind CUDA context on GPU worker thread");
                    return;
                }
                run_gpu_scheduler_loop(engine, rx, st, cfg);
            })
            .expect("spawn gpu worker thread");

        Self {
            tx,
            stats,
            mtp_enabled,
            green_ctx_enabled,
            max_seq_len,
        }
    }
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread_to_cpus(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread_to_cpus(_cpus: &[usize]) -> bool {
    false
}

#[cfg(feature = "cuda")]
struct ActiveJob {
    slot: usize,
    req: GenerationRequest,
    prefill_offset: usize,
    cached_tokens: usize,
    restore_ms: f64,
    chunks_run: usize,
    last_token: Option<u32>,
    generated: usize,
    rng_state: u64,
}

#[cfg(feature = "cuda")]
struct InFlightPrefill {
    job: ActiveJob,
    ladder: Gb10GreenCtxLadder,
    end: usize,
}

#[cfg(feature = "cuda")]
fn finalize_async_prefill(
    mut inflight: InFlightPrefill,
    tok_opt: Option<u32>,
    engine: &mut EngineRunner,
    prefilling: &mut VecDeque<ActiveJob>,
    decoding: &mut Vec<ActiveJob>,
    stats: &LiveStats,
    prefix_checkpoint_chunks: usize,
) {
    if inflight.job.req.cancel.is_cancelled() || inflight.job.req.tx.is_closed() {
        engine.free_slot(inflight.job.slot);
        stats.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        return;
    }
    inflight.job.prefill_offset = inflight.end;
    inflight.job.chunks_run += 1;
    if let Some(first_tok) = tok_opt {
        stats
            .total_prompt_tokens
            .fetch_add(inflight.job.req.prompt_tokens.len() as u64, Ordering::Relaxed);
        finish_or_advance_job(inflight.job, &[first_tok], engine, decoding, stats);
    } else {
        let chunk_size = engine.opts.max_prefill_chunk.max(64);
        if should_checkpoint_prefill_bounded(
            inflight.end,
            inflight.job.req.prompt_tokens.len(),
            inflight.job.chunks_run,
            chunk_size,
            prefix_checkpoint_chunks,
            false,
            MAX_CACHED_PREFIX_TOKENS,
        ) && let Err(e) = engine.checkpoint_slot_prefix(
            inflight.job.slot,
            &inflight.job.req.prompt_tokens[..inflight.end],
        ) {
            warn!(error = %e, slot = inflight.job.slot, "checkpoint_slot_prefix failed");
        }
        prefilling.push_front(inflight.job);
    }
}

#[cfg(feature = "cuda")]
fn send_warm_ack(job: WarmPrefillRequest, result: WarmPrefillResult) {
    let _ = job.ack.send(result);
}

#[cfg(feature = "cuda")]
fn warm_fallback_ack(job: WarmPrefillRequest) {
    let res = WarmPrefillResult::fallback(&job);
    send_warm_ack(job, res);
}

#[cfg(feature = "cuda")]
fn warm_partial_ack(active: &ActiveWarm) -> WarmPrefillResult {
    WarmPrefillResult {
        stage: active.job.stage,
        session_id: active.job.session_id.clone(),
        seq: active.job.seq,
        total_tokens: active.job.tokens.len(),
        reused_tokens: active.reused_tokens,
        prefilled_tokens: active.done_tokens.saturating_sub(active.reused_tokens),
        prefill_ms: active.prefill_ms,
        restore_ms: active.restore_ms,
        cached_snapshot: false,
        used_live_vram: false,
        fallback: true,
    }
}

#[cfg(feature = "cuda")]
fn warm_release_client(
    engine: &mut EngineRunner,
    client_id: u64,
    warm_slots: &mut HashMap<u64, WarmSlotState>,
    pending_warm: &mut HashMap<u64, WarmPrefillRequest>,
    active_warm: &mut Option<ActiveWarm>,
) {
    if let Some(job) = pending_warm.remove(&client_id) {
        warm_fallback_ack(job);
    }
    if active_warm
        .as_ref()
        .is_some_and(|act| act.job.client_id == client_id)
        && let Some(act) = active_warm.take()
    {
        let res = warm_partial_ack(&act);
        let _ = act.job.ack.send(res);
    }
    if let Some(st) = warm_slots.remove(&client_id) {
        engine.free_slot(st.slot);
    }
}

#[cfg(feature = "cuda")]
fn evict_oldest_warm_slot(
    engine: &mut EngineRunner,
    warm_slots: &mut HashMap<u64, WarmSlotState>,
    pending_warm: &mut HashMap<u64, WarmPrefillRequest>,
    active_warm: &mut Option<ActiveWarm>,
) -> bool {
    let Some(old_cid) = warm_slots
        .iter()
        .min_by_key(|(_, st)| st.last_used)
        .map(|(cid, _)| *cid)
    else {
        return false;
    };
    warm_release_client(engine, old_cid, warm_slots, pending_warm, active_warm);
    true
}

#[cfg(feature = "cuda")]
fn warm_begin_job(
    engine: &mut EngineRunner,
    job: WarmPrefillRequest,
    warm_slots: &mut HashMap<u64, WarmSlotState>,
    pending_warm: &mut HashMap<u64, WarmPrefillRequest>,
    active_warm: &mut Option<ActiveWarm>,
    warm_touch: &mut u64,
) -> Option<ActiveWarm> {
    let total = job.tokens.len();
    if total == 0 {
        let stage = job.stage;
        let sid = job.session_id.clone();
        let seq = job.seq;
        send_warm_ack(
            job,
            WarmPrefillResult {
                stage,
                session_id: sid,
                seq,
                total_tokens: 0,
                reused_tokens: 0,
                prefilled_tokens: 0,
                prefill_ms: 0.0,
                restore_ms: 0.0,
                cached_snapshot: false,
                used_live_vram: false,
                fallback: false,
            },
        );
        return None;
    }

    let mut existing_reuse: Option<(usize, usize, f64)> = None;
    if let Some(st) = warm_slots.get(&job.client_id) {
        let lcp = longest_common_prefix(&st.tokens, &job.tokens);
        if lcp == st.tokens.len() && lcp > 0 {
            existing_reuse = Some((st.slot, lcp, 0.0));
        }
    }
    let (slot, reused, restore_ms) = if let Some(found) = existing_reuse {
        found
    } else {
        if let Some(st) = warm_slots.remove(&job.client_id) {
            engine.free_slot(st.slot);
        }
        let t0 = Instant::now();
        let mut alloc = engine.alloc_and_restore_prefix(&job.tokens);
        while let Err(ref e) = alloc {
            if !is_slot_busy_err(e)
                || !evict_oldest_warm_slot(engine, warm_slots, pending_warm, active_warm)
            {
                break;
            }
            alloc = engine.alloc_and_restore_prefix(&job.tokens);
        }
        let (slot, restored) = match alloc {
            Ok(pair) => pair,
            Err(e) => {
                if !is_slot_busy_err(&e) {
                    error!(error = %e, "warm alloc_and_restore_prefix failed");
                }
                let res = WarmPrefillResult::fallback(&job);
                send_warm_ack(job, res);
                return None;
            }
        };
        let rms = t0.elapsed().as_secs_f64() * 1000.0;
        (slot, restored.min(total), rms)
    };

    *warm_touch = warm_touch.wrapping_add(1);
    let touch = *warm_touch;
    warm_slots.insert(
        job.client_id,
        WarmSlotState {
            slot,
            tokens: job.tokens[..reused].to_vec(),
            last_used: touch,
        },
    );

    if reused == total {
        let cached_snapshot = if job.stage == WarmStage::System
            && total > 0
            && total <= MAX_CACHED_PREFIX_TOKENS
        {
            engine.checkpoint_slot_prefix(slot, &job.tokens).is_ok()
        } else {
            false
        };
        let stage = job.stage;
        let sid = job.session_id.clone();
        let seq = job.seq;
        send_warm_ack(
            job,
            WarmPrefillResult {
                stage,
                session_id: sid,
                seq,
                total_tokens: total,
                reused_tokens: reused,
                prefilled_tokens: 0,
                prefill_ms: 0.0,
                restore_ms,
                cached_snapshot,
                used_live_vram: false,
                fallback: false,
            },
        );
        return None;
    }

    Some(ActiveWarm {
        job,
        slot,
        reused_tokens: reused,
        done_tokens: reused,
        restore_ms,
        prefill_ms: 0.0,
    })
}

#[cfg(feature = "cuda")]
fn warm_step_chunk(
    engine: &mut EngineRunner,
    active: &mut ActiveWarm,
    warm_slots: &mut HashMap<u64, WarmSlotState>,
    chunk: usize,
) -> Result<bool> {
    let total = active.job.tokens.len();
    if active.done_tokens >= total {
        return Ok(true);
    }
    let end = (active.done_tokens + chunk.max(1)).min(total);
    engine.select_streams(Gb10GreenCtxLadder::FullGpu);
    let t0 = Instant::now();
    {
        let slice = &active.job.tokens[active.done_tokens..end];
        let chunks: [(usize, &[u32], Option<GpuSampleReq>); 1] = [(active.slot, slice, None)];
        engine.prefill_ragged_batch_gpu_ex(&chunks, false)?;
    }
    let prev_end = active.done_tokens;
    active.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
    active.done_tokens = end;
    if let Some(st) = warm_slots.get_mut(&active.job.client_id) {
        st.slot = active.slot;
        if st.tokens.len() == prev_end {
            st.tokens.extend_from_slice(&active.job.tokens[prev_end..end]);
        } else {
            st.tokens = active.job.tokens[..end].to_vec();
        }
    }
    Ok(end == total)
}

#[cfg(feature = "cuda")]
fn warm_complete_job(
    engine: &mut EngineRunner,
    active: ActiveWarm,
    warm_slots: &mut HashMap<u64, WarmSlotState>,
) {
    let total = active.job.tokens.len();
    let cached_snapshot = if active.job.stage == WarmStage::System
        && total > 0
        && total <= MAX_CACHED_PREFIX_TOKENS
    {
        engine.checkpoint_slot_prefix(active.slot, &active.job.tokens).is_ok()
    } else {
        false
    };
    if let Some(st) = warm_slots.get_mut(&active.job.client_id) {
        st.slot = active.slot;
        if st.tokens.len() != total {
            st.tokens.clone_from(&active.job.tokens);
        }
    }
    let res = WarmPrefillResult {
        stage: active.job.stage,
        session_id: active.job.session_id.clone(),
        seq: active.job.seq,
        total_tokens: total,
        reused_tokens: active.reused_tokens,
        prefilled_tokens: total.saturating_sub(active.reused_tokens),
        prefill_ms: active.prefill_ms,
        restore_ms: active.restore_ms,
        cached_snapshot,
        used_live_vram: false,
        fallback: false,
    };
    send_warm_ack(active.job, res);
}

#[cfg(feature = "cuda")]
fn run_gpu_scheduler_loop(
    mut engine: EngineRunner,
    mut rx: mpsc::UnboundedReceiver<SchedulerMsg>,
    stats: Arc<LiveStats>,
    cfg: SchedulerConfig,
) {
    let max_slots = engine.opts.max_concurrent_slots;
    let chunk_size = engine.opts.max_prefill_chunk.max(64);
    let warm_chunk = warm_chunk_tokens(engine.opts.max_prefill_chunk);
    let mtp_policy = MtpPolicy {
        enabled: engine.opts.mtp_enabled,
        max_concurrency: cfg.mtp_max_concurrency,
    };
    let mut waiting: VecDeque<GenerationRequest> = VecDeque::new();
    let mut prefilling: VecDeque<ActiveJob> = VecDeque::new();
    let mut decoding: Vec<ActiveJob> = Vec::with_capacity(max_slots);
    let mut next_decoding: Vec<ActiveJob> = Vec::with_capacity(max_slots);
    let mut prefill_rems: Vec<usize> = Vec::with_capacity(max_slots);
    let mut d_pairs: Vec<(usize, u32)> = Vec::with_capacity(max_slots);
    let mut d_samples: Vec<GpuSampleReq> = Vec::with_capacity(max_slots);
    let mut in_flight_prefill: Option<InFlightPrefill> = None;
    let mut last_ladder = Gb10GreenCtxLadder::FullGpu;
    let mut pending_warm: HashMap<u64, WarmPrefillRequest> = HashMap::new();
    let mut active_warm: Option<ActiveWarm> = None;
    let mut warm_slots: HashMap<u64, WarmSlotState> = HashMap::new();
    let mut warm_touch = 0u64;

    loop {
        let no_live_work = in_flight_prefill.is_none()
            && waiting.is_empty()
            && prefilling.is_empty()
            && decoding.is_empty();
        if no_live_work && active_warm.is_none() && pending_warm.is_empty() {
            engine.flush_mirror();
            stats.active_decode_slots.store(0, Ordering::Relaxed);
            stats
                .active_kv_bytes
                .store(engine.active_kv_bytes() as u64, Ordering::Relaxed);
            match rx.blocking_recv() {
                Some(SchedulerMsg::Gen(r)) => waiting.push_back(r),
                Some(SchedulerMsg::Warm(j)) => {
                    pending_warm.insert(j.client_id, j);
                }
                Some(SchedulerMsg::WarmReset { client_id })
                | Some(SchedulerMsg::WarmRelease { client_id }) => {
                    warm_release_client(
                        &mut engine,
                        client_id,
                        &mut warm_slots,
                        &mut pending_warm,
                        &mut active_warm,
                    );
                }
                None => break,
            }
            if cfg.batch_coalesce_us > 0 {
                let deadline =
                    Instant::now() + std::time::Duration::from_micros(cfg.batch_coalesce_us);
                while waiting.len() < max_slots {
                    while let Ok(msg) = rx.try_recv() {
                        match msg {
                            SchedulerMsg::Gen(r) => waiting.push_back(r),
                            SchedulerMsg::Warm(j) => {
                                if let Some(old) = pending_warm.insert(j.client_id, j) {
                                    warm_fallback_ack(old);
                                }
                            }
                            SchedulerMsg::WarmReset { client_id }
                            | SchedulerMsg::WarmRelease { client_id } => {
                                warm_release_client(
                                    &mut engine,
                                    client_id,
                                    &mut warm_slots,
                                    &mut pending_warm,
                                    &mut active_warm,
                                );
                            }
                        }
                    }
                    if waiting.len() >= max_slots {
                        break;
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let sleep_for = (deadline - now).min(std::time::Duration::from_micros(50));
                    std::thread::sleep(sleep_for);
                }
            }
        }
        while let Ok(msg) = rx.try_recv() {
            match msg {
                SchedulerMsg::Gen(r) => waiting.push_back(r),
                SchedulerMsg::Warm(j) => {
                    if let Some(old) = pending_warm.insert(j.client_id, j) {
                        warm_fallback_ack(old);
                    }
                }
                SchedulerMsg::WarmReset { client_id }
                | SchedulerMsg::WarmRelease { client_id } => {
                    warm_release_client(
                        &mut engine,
                        client_id,
                        &mut warm_slots,
                        &mut pending_warm,
                        &mut active_warm,
                    );
                }
            }
        }

        let live_busy = in_flight_prefill.is_some()
            || !waiting.is_empty()
            || !prefilling.is_empty()
            || !decoding.is_empty();
        if live_busy && !pending_warm.is_empty() {
            for (_, job) in pending_warm.drain() {
                warm_fallback_ack(job);
            }
        }

        if in_flight_prefill.is_some() {
            let done = match engine.poll_prefill_done() {
                Ok(d) => d,
                Err(e) => {
                    error!(error = %e, "poll_prefill_done failed");
                    if let Some(inflight) = in_flight_prefill.take() {
                        let _ = inflight.job.req.tx.send(GenEvent::Error(e.to_string()));
                        engine.free_slot(inflight.job.slot);
                    }
                    continue;
                }
            };
            if done || decoding.is_empty() {
                let inflight = in_flight_prefill.take().unwrap();
                match engine.take_prefill_result() {
                    Ok(Some((_, _, tok_opt))) => {
                        finalize_async_prefill(
                            inflight,
                            tok_opt,
                            &mut engine,
                            &mut prefilling,
                            &mut decoding,
                            &stats,
                            cfg.prefix_checkpoint_chunks,
                        );
                    }
                    Ok(None) => {
                        prefilling.push_front(inflight.job);
                    }
                    Err(e) => {
                        error!(error = %e, "take_prefill_result failed");
                        let _ = inflight.job.req.tx.send(GenEvent::Error(e.to_string()));
                        engine.free_slot(inflight.job.slot);
                    }
                }
            }
        }

        waiting.retain(|r| {
            if r.cancel.is_cancelled() {
                stats.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                false
            } else {
                true
            }
        });
        let pre_len = prefilling.len();
        for _ in 0..pre_len {
            let job = prefilling.pop_front().unwrap();
            if job.req.cancel.is_cancelled() || job.req.tx.is_closed() {
                engine.free_slot(job.slot);
                stats.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                prefilling.push_back(job);
            }
        }

        let mut i = 0;
        while i < decoding.len() {
            if decoding[i].req.cancel.is_cancelled() || decoding[i].req.tx.is_closed() {
                let job = decoding.swap_remove(i);
                engine.free_slot(job.slot);
                stats.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                i += 1;
            }
        }

        while prefilling.len() + decoding.len() + usize::from(in_flight_prefill.is_some())
            < max_slots
            && let Some(req) = waiting.pop_front()
        {
            if req.prompt_tokens.is_empty() {
                let _ = req.tx.send(GenEvent::Error("empty prompt".into()));
                continue;
            }
            let t0 = Instant::now();
            let first_img_pos = req.first_image_pos();
            let mut alloc = match first_img_pos {
                Some(p) if p <= 1 => engine.alloc_slot().map(|s| (s, 0usize)),
                Some(p) => engine.alloc_and_restore_prefix(&req.prompt_tokens[..p]),
                None => engine.alloc_and_restore_prefix(&req.prompt_tokens),
            };
            while let Err(ref e) = alloc {
                if !is_slot_busy_err(e)
                    || !evict_oldest_warm_slot(
                        &mut engine,
                        &mut warm_slots,
                        &mut pending_warm,
                        &mut active_warm,
                    )
                {
                    break;
                }
                alloc = match first_img_pos {
                    Some(p) if p <= 1 => engine.alloc_slot().map(|s| (s, 0usize)),
                    Some(p) => engine.alloc_and_restore_prefix(&req.prompt_tokens[..p]),
                    None => engine.alloc_and_restore_prefix(&req.prompt_tokens),
                };
            }
            match alloc {
                Ok((slot, cached_tokens)) => {
                    let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let _ = req.tx.send(GenEvent::Started {
                        cached_tokens,
                        state_restore_ms: restore_ms,
                    });
                    let seed = req.sampling.seed;
                    prefilling.push_back(ActiveJob {
                        slot,
                        req,
                        prefill_offset: cached_tokens,
                        cached_tokens,
                        restore_ms,
                        chunks_run: 0,
                        last_token: None,
                        generated: 0,
                        rng_state: seed,
                    });
                }
                Err(e) if is_slot_busy_err(&e) => {
                    waiting.push_front(req);
                    break;
                }
                Err(e) => {
                    error!(error = %e, "alloc_and_restore_prefix failed");
                    let _ = req.tx.send(GenEvent::Error(e.to_string()));
                }
            }
        }

        stats
            .active_decode_slots
            .store(decoding.len() as u64, Ordering::Relaxed);
        stats
            .active_kv_bytes
            .store(engine.active_kv_bytes() as u64, Ordering::Relaxed);

        if let Some(ref inflight) = in_flight_prefill {
            if decoding.is_empty() {
                continue;
            }
            d_pairs.clear();
            d_samples.clear();
            for j in &mut decoding {
                d_pairs.push((j.slot, j.last_token.unwrap_or(EOS_TOKEN_ID)));
                let s = j.rng_state;
                j.rng_state = j.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                d_samples.push(GpuSampleReq {
                    temperature: j.req.sampling.temperature,
                    top_p: j.req.sampling.top_p,
                    min_p: j.req.sampling.min_p,
                    seed: s,
                });
            }
            let ladder = inflight.ladder;
            std::mem::swap(&mut decoding, &mut next_decoding);
            match engine.step_decode_while_prefill_gpu(ladder, &d_pairs, &d_samples) {
                Ok(d_toks) => {
                    stats.green_mixed_steps.fetch_add(1, Ordering::Relaxed);
                    for (job, tok) in next_decoding.drain(..).zip(d_toks) {
                        finish_or_advance_job(job, &[tok], &mut engine, &mut decoding, &stats);
                    }
                }
                Err(e) => {
                    error!(error = %e, "async decode while prefill failed");
                    for job in next_decoding.drain(..) {
                        let _ = job.req.tx.send(GenEvent::Error(e.to_string()));
                        engine.free_slot(job.slot);
                    }
                }
            }
            continue;
        }

        if active_warm
            .as_ref()
            .is_some_and(|act| pending_warm.contains_key(&act.job.client_id))
            && let Some(act) = active_warm.take()
        {
            let res = warm_partial_ack(&act);
            let _ = act.job.ack.send(res);
        }

        // Warm prefill only runs when the GPU worker has no live work pending.
        if waiting.is_empty()
            && in_flight_prefill.is_none()
            && prefilling.is_empty()
            && decoding.is_empty()
        {
            if active_warm.is_none() {
                if let Some(cid) = pending_warm.keys().next().copied()
                    && let Some(job) = pending_warm.remove(&cid)
                {
                    let next = warm_begin_job(
                        &mut engine,
                        job,
                        &mut warm_slots,
                        &mut pending_warm,
                        &mut active_warm,
                        &mut warm_touch,
                    );
                    active_warm = next;
                    continue;
                }
            } else if let Some(mut act) = active_warm.take() {
                match warm_step_chunk(&mut engine, &mut act, &mut warm_slots, warm_chunk) {
                    Ok(true) => warm_complete_job(&mut engine, act, &mut warm_slots),
                    Ok(false) => active_warm = Some(act),
                    Err(e) => {
                        tracing::warn!(error = %e, "warm prefill chunk failed");
                        let res = warm_partial_ack(&act);
                        let _ = act.job.ack.send(res);
                    }
                }
                continue;
            }
        }

        if prefilling.is_empty() && decoding.is_empty() {
            continue;
        }

        let ladder = if !prefilling.is_empty() {
            prefill_rems.clear();
            prefill_rems.extend(
                prefilling
                    .iter()
                    .map(|j| j.req.prompt_tokens.len().saturating_sub(j.prefill_offset)),
            );
            if should_use_split_green_ctx(engine.opts.green_ctx_enabled, engine.opts.tp_size) {
                plan_scheduler_green_ladder(
                    &prefill_rems,
                    engine.active_kv_bytes(),
                    !decoding.is_empty(),
                )
            } else {
                Gb10GreenCtxLadder::FullGpu
            }
        } else {
            Gb10GreenCtxLadder::FullGpu
        };
        if ladder != last_ladder {
            last_ladder = ladder;
            stats.green_transitions.fetch_add(1, Ordering::Relaxed);
        }

        if ladder.is_split()
            && !prefilling.is_empty()
            && !decoding.is_empty()
            && prefilling.front().is_some_and(|j| j.req.image_embeds.is_none())
        {
            let mut pjob = prefilling.pop_front().unwrap();
            let end = (pjob.prefill_offset + chunk_size).min(pjob.req.prompt_tokens.len());
            let is_final = end == pjob.req.prompt_tokens.len();
            let p_slice = &pjob.req.prompt_tokens[pjob.prefill_offset..end];
            let p_sample = if is_final {
                let s = pjob.rng_state;
                pjob.rng_state = pjob.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                Some(GpuSampleReq {
                    temperature: pjob.req.sampling.temperature,
                    top_p: pjob.req.sampling.top_p,
                    min_p: pjob.req.sampling.min_p,
                    seed: s,
                })
            } else {
                None
            };
            match engine.launch_prefill_chunk_async(ladder, pjob.slot, p_slice, p_sample) {
                Ok(()) => {
                    in_flight_prefill = Some(InFlightPrefill {
                        job: pjob,
                        ladder,
                        end,
                    });
                    continue;
                }
                Err(e) if e.to_string().contains("CUDA event unavailable") => {
                    warn!(error = %e, "async prefill event unavailable; falling back to sync mixed step");
                    d_pairs.clear();
                    d_samples.clear();
                    for j in &mut decoding {
                        d_pairs.push((j.slot, j.last_token.unwrap_or(EOS_TOKEN_ID)));
                        let s = j.rng_state;
                        j.rng_state = j.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        d_samples.push(GpuSampleReq {
                            temperature: j.req.sampling.temperature,
                            top_p: j.req.sampling.top_p,
                            min_p: j.req.sampling.min_p,
                            seed: s,
                        });
                    }
                    match engine.step_mixed_prefill_and_decode_gpu(
                        ladder,
                        pjob.slot,
                        p_slice,
                        p_sample,
                        &d_pairs,
                        &d_samples,
                    ) {
                        Ok((p_tok_opt, d_toks)) => {
                            stats.green_mixed_steps.fetch_add(1, Ordering::Relaxed);
                            pjob.prefill_offset = end;
                            pjob.chunks_run += 1;
                            std::mem::swap(&mut decoding, &mut next_decoding);
                            for (job, tok) in next_decoding.drain(..).zip(d_toks) {
                                finish_or_advance_job(
                                    job,
                                    &[tok],
                                    &mut engine,
                                    &mut decoding,
                                    &stats,
                                );
                            }
                            if let Some(first_tok) = p_tok_opt {
                                stats.total_prompt_tokens.fetch_add(
                                    pjob.req.prompt_tokens.len() as u64,
                                    Ordering::Relaxed,
                                );
                                finish_or_advance_job(
                                    pjob,
                                    &[first_tok],
                                    &mut engine,
                                    &mut decoding,
                                    &stats,
                                );
                            } else {
                                if should_checkpoint_prefill_bounded(
                                    end,
                                    pjob.req.prompt_tokens.len(),
                                    pjob.chunks_run,
                                    chunk_size,
                                    cfg.prefix_checkpoint_chunks,
                                    false,
                                    MAX_CACHED_PREFIX_TOKENS,
                                ) && let Err(e) = engine.checkpoint_slot_prefix(
                                    pjob.slot,
                                    &pjob.req.prompt_tokens[..end],
                                ) {
                                    warn!(error = %e, slot = pjob.slot, "checkpoint_slot_prefix failed");
                                }
                                prefilling.push_front(pjob);
                            }
                        }
                        Err(e2) => {
                            error!(error = %e2, "mixed Green Context step failed");
                            let _ = pjob.req.tx.send(GenEvent::Error(e2.to_string()));
                            engine.free_slot(pjob.slot);
                        }
                    }
                }
                Err(e) => {
                    error!(error = %e, "launch_prefill_chunk_async failed");
                    let _ = pjob.req.tx.send(GenEvent::Error(e.to_string()));
                    engine.free_slot(pjob.slot);
                }
            }
            continue;
        }

        if !prefilling.is_empty() {
            engine.select_streams(Gb10GreenCtxLadder::FullGpu);
            let plan = plan_ragged_prefill_batch(&prefill_rems, chunk_size);
            let mut batch_jobs: Vec<(ActiveJob, usize, usize, bool, Option<GpuSampleReq>)> =
                Vec::with_capacity(plan.len());
            for (take_idx, &(_, planned_len)) in plan.iter().enumerate() {
                let mut pjob = prefilling.pop_front().unwrap();
                let prompt_len = pjob.req.prompt_tokens.len();
                let raw_end = (pjob.prefill_offset + planned_len).min(prompt_len);
                let aligned_stop = (prompt_len.saturating_sub(1) / 64) * 64;
                let cache_cap = pjob
                    .req
                    .first_image_pos()
                    .map_or(MAX_CACHED_PREFIX_TOKENS, |p| p.min(MAX_CACHED_PREFIX_TOKENS));
                let is_aligned_stop = should_align_prefill_stop(
                    plan.len(),
                    take_idx,
                    prompt_len,
                    pjob.prefill_offset,
                    raw_end,
                    cache_cap,
                );
                let end = if is_aligned_stop {
                    aligned_stop
                } else {
                    raw_end
                };
                let is_final = end == prompt_len;
                let sample_opt = if is_final {
                    let s = pjob.rng_state;
                    pjob.rng_state = pjob.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    Some(GpuSampleReq {
                        temperature: pjob.req.sampling.temperature,
                        top_p: pjob.req.sampling.top_p,
                        min_p: pjob.req.sampling.min_p,
                        seed: s,
                    })
                } else {
                    None
                };
                let start = pjob.prefill_offset;
                batch_jobs.push((pjob, start, end, is_aligned_stop, sample_opt));
            }

            let skip_mtp_prefill =
                should_skip_mtp_prefill(decoding.len(), batch_jobs.len(), cfg.mtp_max_concurrency);
            let chunk_imgs: Vec<Option<nemochonk_core::ChunkImageEmbeds>> = batch_jobs
                .iter()
                .map(|(job, start, end, _, _)| {
                    job.req
                        .image_embeds
                        .as_deref()
                        .and_then(|im| im.slice_range(*start, *end))
                })
                .collect();
            let any_img = chunk_imgs.iter().any(Option::is_some);
            let prefill_res = if any_img {
                let img_refs: Vec<(
                    usize,
                    &[u32],
                    Option<GpuSampleReq>,
                    Option<&nemochonk_core::ChunkImageEmbeds>,
                )> = batch_jobs
                    .iter()
                    .zip(chunk_imgs.iter())
                    .map(|((job, start, end, _, sr), im)| {
                        (job.slot, &job.req.prompt_tokens[*start..*end], *sr, im.as_ref())
                    })
                    .collect();
                engine.prefill_ragged_batch_with_images(&img_refs, skip_mtp_prefill)
            } else {
                let chunk_refs: Vec<(usize, &[u32], Option<GpuSampleReq>)> = batch_jobs
                    .iter()
                    .map(|(job, start, end, _, sr)| {
                        (job.slot, &job.req.prompt_tokens[*start..*end], *sr)
                    })
                    .collect();
                engine.prefill_ragged_batch_gpu_ex(&chunk_refs, skip_mtp_prefill)
            };
            match prefill_res {
                Ok(results) => {
                    for ((mut pjob, _, end, is_aligned_stop, _), tok_opt) in
                        batch_jobs.into_iter().zip(results)
                    {
                        pjob.prefill_offset = end;
                        pjob.chunks_run += 1;
                        if let Some(first_tok) = tok_opt {
                            stats
                                .total_prompt_tokens
                                .fetch_add(pjob.req.prompt_tokens.len() as u64, Ordering::Relaxed);
                            finish_or_advance_job(
                                pjob,
                                &[first_tok],
                                &mut engine,
                                &mut decoding,
                                &stats,
                            );
                        } else {
                            let cache_cap = pjob
                                .req
                                .first_image_pos()
                                .map_or(MAX_CACHED_PREFIX_TOKENS, |p| {
                                    p.min(MAX_CACHED_PREFIX_TOKENS)
                                });
                            if should_checkpoint_prefill_bounded(
                                end,
                                pjob.req.prompt_tokens.len(),
                                pjob.chunks_run,
                                chunk_size,
                                cfg.prefix_checkpoint_chunks,
                                is_aligned_stop,
                                cache_cap,
                            ) && let Err(e) = engine.checkpoint_slot_prefix(
                                pjob.slot,
                                &pjob.req.prompt_tokens[..end],
                            ) {
                                warn!(error = %e, slot = pjob.slot, "checkpoint_slot_prefix failed");
                            }
                            prefilling.push_back(pjob);
                        }
                    }
                }
                Err(e) => {
                    warn!(error = %e, "prefill_ragged_batch_gpu failed");
                    for (pjob, _, _, _, _) in batch_jobs {
                        let _ = pjob.req.tx.send(GenEvent::Error(e.to_string()));
                        engine.free_slot(pjob.slot);
                    }
                }
            }
            if decoding.is_empty() {
                continue;
            }
        }

        engine.select_streams(Gb10GreenCtxLadder::FullGpu);
        if mtp_policy.should_use_mtp_c1(decoding.len()) {
            let mut job = decoding.pop().unwrap();
            let cur_tok = job.last_token.unwrap_or(EOS_TOKEN_ID);
            let sample = if job.req.sampling.temperature <= 1e-5 {
                None
            } else {
                let s = job.rng_state;
                job.rng_state = job.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(4));
                Some(GpuSampleReq {
                    temperature: job.req.sampling.temperature,
                    top_p: job.req.sampling.top_p,
                    min_p: job.req.sampling.min_p,
                    seed: s,
                })
            };
            match engine.decode_speculative_mtp_c1_gpu(job.slot, cur_tok, sample) {
                Ok(outcome) => {
                    stats
                        .mtp_proposed
                        .fetch_add(outcome.proposed_drafts as u64, Ordering::Relaxed);
                    stats
                        .mtp_accepted_drafts
                        .fetch_add(outcome.accepted_drafts as u64, Ordering::Relaxed);
                    stats.mtp_steps.fetch_add(1, Ordering::Relaxed);
                    finish_or_advance_job(
                        job,
                        &outcome.accepted_tokens,
                        &mut engine,
                        &mut decoding,
                        &stats,
                    );
                }
                Err(e) => {
                    error!(error = %e, "MTP decode step failed");
                    let _ = job.req.tx.send(GenEvent::Error(e.to_string()));
                    engine.free_slot(job.slot);
                }
            }
        } else if !decoding.is_empty() {
            let all_greedy = decoding.iter().all(|j| j.req.sampling.temperature <= 1e-5);
            d_pairs.clear();
            d_samples.clear();
            if all_greedy {
                for j in &decoding {
                    d_pairs.push((j.slot, j.last_token.unwrap_or(EOS_TOKEN_ID)));
                }
            } else {
                for j in &mut decoding {
                    d_pairs.push((j.slot, j.last_token.unwrap_or(EOS_TOKEN_ID)));
                    let s = j.rng_state;
                    j.rng_state = j.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    d_samples.push(GpuSampleReq {
                        temperature: j.req.sampling.temperature,
                        top_p: j.req.sampling.top_p,
                        min_p: j.req.sampling.min_p,
                        seed: s,
                    });
                }
            }
            let sample_slice = if all_greedy {
                None
            } else {
                Some(d_samples.as_slice())
            };
            std::mem::swap(&mut decoding, &mut next_decoding);
            match engine.decode_batch_gpu(&d_pairs, sample_slice, false) {
                Ok(toks) => {
                    for (job, tok) in next_decoding.drain(..).zip(toks) {
                        finish_or_advance_job(job, &[tok], &mut engine, &mut decoding, &stats);
                    }
                }
                Err(e) => {
                    error!(error = %e, "batched GPU decode failed");
                    for job in next_decoding.drain(..) {
                        let _ = job.req.tx.send(GenEvent::Error(e.to_string()));
                        engine.free_slot(job.slot);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn finish_or_advance_job(
    mut job: ActiveJob,
    emitted: &[u32],
    engine: &mut EngineRunner,
    decoding: &mut Vec<ActiveJob>,
    stats: &LiveStats,
) {
    let mut finish_reason: Option<&'static str> = None;
    for &tok in emitted {
        job.generated += 1;
        stats.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
        let is_stop = job.req.sampling.stop_token_ids.contains(&tok);
        if is_stop {
            finish_reason = Some("stop");
            break;
        }
        if job.req.tx.send(GenEvent::Token { id: tok }).is_err() {
            engine.free_slot(job.slot);
            stats.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            return;
        }
        job.last_token = Some(tok);
        if job.generated >= job.req.sampling.max_tokens {
            finish_reason = Some("length");
            break;
        }
    }

    if let Some(reason) = finish_reason {
        let _ = job.req.tx.send(GenEvent::Done {
            prompt_tokens: job.req.prompt_tokens.len(),
            cached_tokens: job.cached_tokens,
            completion_tokens: job.generated,
            finish_reason: reason.to_string(),
            state_restore_ms: job.restore_ms,
        });
        engine.free_slot(job.slot);
        stats.requests_completed.fetch_add(1, Ordering::Relaxed);
    } else {
        decoding.push(job);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded_sampling_are_deterministic() {
        let logits = vec![0.1, 2.5, 1.0, 2.4, -3.0];
        let greedy = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut s = 123u64;
        assert_eq!(sample_logits(&logits, &greedy, &mut s), 1);

        let stochastic = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            min_p: 0.05,
            ..Default::default()
        };
        let mut s1 = 999u64;
        let mut s2 = 999u64;
        assert_eq!(
            sample_logits(&logits, &stochastic, &mut s1),
            sample_logits(&logits, &stochastic, &mut s2)
        );
    }

    #[test]
    fn ragged_prefill_packs_burst_and_avoids_split_sm_for_short_prompts() {
        let rems = vec![30usize; 64];
        let plan = plan_ragged_prefill_batch(&rems, 2048);
        assert_eq!(plan.len(), 64);
        assert_eq!(plan.iter().map(|&(_, n)| n).sum::<usize>(), 1920);
        assert_eq!(
            plan_scheduler_green_ladder(&rems, 0, true),
            Gb10GreenCtxLadder::RaggedInline
        );

        let long_rems = vec![8192usize, 8192usize];
        assert_eq!(
            plan_scheduler_green_ladder(&long_rems, 0, true),
            Gb10GreenCtxLadder::HeavyMixed
        );

        let long_plan = plan_ragged_prefill_batch(&long_rems, 2048);
        assert_eq!(long_plan, vec![(0, 2048)]);
    }

    #[test]
    fn mtp_policy_and_checkpoint_cadence_behave_predictably() {
        let disabled = MtpPolicy {
            enabled: true,
            max_concurrency: 0,
        };
        assert!(!disabled.should_use_mtp_c1(1));
        assert!(!disabled.should_use_mtp_for_batch(1));

        let c1_only = MtpPolicy {
            enabled: true,
            max_concurrency: 1,
        };
        assert!(c1_only.should_use_mtp_c1(1));
        assert!(!c1_only.should_use_mtp_c1(2));
        assert!(!c1_only.should_use_mtp_for_batch(2));

        let batched = MtpPolicy {
            enabled: true,
            max_concurrency: 4,
        };
        assert!(batched.should_use_mtp_c1(1));
        assert!(!batched.should_use_mtp_c1(2));
        assert!(batched.should_use_mtp_for_batch(4));
        assert!(!batched.should_use_mtp_for_batch(5));

        assert!(!should_checkpoint_chunk(1, 0));
        assert!(should_checkpoint_chunk(1, 1));
        assert!(!should_checkpoint_chunk(1, 4));
        assert!(should_checkpoint_chunk(4, 4));
        assert!(should_checkpoint_chunk(8, 4));
        assert!(!should_checkpoint_prefill(1, 0, true));
        assert!(should_checkpoint_prefill(1, 4, true));
        assert!(!should_checkpoint_prefill(1, 4, false));
        assert!(should_checkpoint_prefill(4, 4, false));
        assert!(!should_skip_mtp_prefill(0, 1, 1));
        assert!(should_skip_mtp_prefill(0, 2, 1));
        assert!(should_skip_mtp_prefill(1, 1, 1));
        assert!(!should_skip_mtp_prefill(1, 1, 2));

        let cfg = SchedulerConfig::default();
        assert_eq!(cfg.batch_coalesce_us, 0);
        assert_eq!(cfg.mtp_max_concurrency, 1);
        assert_eq!(cfg.prefix_checkpoint_chunks, 4);
    }

    #[test]
    fn bounded_prefix_checkpoint_skips_past_cap_and_avoids_eviction_storms() {
        assert!(should_use_split_green_ctx(true, 1));
        assert!(!should_use_split_green_ctx(true, 2));
        assert!(!should_use_split_green_ctx(false, 1));

        // Short prompt <= 32K keeps existing cadence = 4.
        assert!(!should_checkpoint_prefill_bounded(4096, 24_000, 2, 2048, 4, false, 32_768));
        assert!(should_checkpoint_prefill_bounded(8192, 24_000, 4, 2048, 4, false, 32_768));
        assert!(should_checkpoint_prefill_bounded(16_384, 24_000, 8, 2048, 4, false, 32_768));
        assert!(should_checkpoint_prefill_bounded(23_936, 24_000, 12, 2048, 4, true, 32_768));

        // 128K prompt with 32K cap: never spams checkpoints at 8K/16K/24K or past 32K.
        let mut saved_32k = Vec::new();
        for chunk_idx in 1..=64usize {
            let end = chunk_idx * 2048;
            if should_checkpoint_prefill_bounded(end, 131_072, chunk_idx, 2048, 4, false, 32_768) {
                saved_32k.push(end);
            }
        }
        assert_eq!(saved_32k, vec![32_768]);

        // 128K prompt with 128K cap: at most 3 intermediate checkpoints (32K, 64K, 96K).
        let mut saved_128k = Vec::new();
        for chunk_idx in 1..=64usize {
            let end = chunk_idx * 2048;
            if should_checkpoint_prefill_bounded(end, 131_072, chunk_idx, 2048, 4, false, 131_072) {
                saved_128k.push(end);
            }
        }
        assert_eq!(saved_128k, vec![32_768, 65_536, 98_304]);

        // 1M prompt with 1M cap: at most 3 intermediate checkpoints (256K, 512K, 768K).
        let mut saved_1m = Vec::new();
        for chunk_idx in 1..=512usize {
            let end = chunk_idx * 2048;
            if should_checkpoint_prefill_bounded(
                end,
                1_048_576,
                chunk_idx,
                2048,
                4,
                false,
                1_048_576,
            ) {
                saved_1m.push(end);
            }
        }
        assert_eq!(saved_1m, vec![262_144, 524_288, 786_432]);
        assert!(!should_checkpoint_prefill_bounded(32_768, 131_072, 16, 2048, 0, true, 131_072));
        assert!(!should_checkpoint_prefill_bounded(32_800, 131_072, 16, 2048, 4, true, 32_768));

        // Aligned stop works up to MAX_CACHED_PREFIX_TOKENS (e.g. 128K and 1M turns)
        // so turn 2 reuses 99.9%+ of the prompt instead of re-prefilling a coarse gap.
        assert!(should_align_prefill_stop(1, 0, 131_072, 129_024, 131_072, 1_048_576));
        assert!(should_align_prefill_stop(1, 0, 1_048_576, 1_046_528, 1_048_576, 1_048_576));
        assert!(!should_align_prefill_stop(1, 0, 131_072, 129_024, 131_072, 32_768));
        assert!(!should_align_prefill_stop(2, 0, 100, 0, 100, 1_048_576));
        assert!(!should_align_prefill_stop(1, 0, 64, 0, 64, 1_048_576));
    }

    #[test]
    fn warm_helpers_cap_and_prefix_reuse() {
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(longest_common_prefix(&[], &[1, 2]), 0);
        assert_eq!(longest_common_prefix(&[1, 2], &[1, 2]), 2);
        assert_eq!(warm_max_tokens(1_048_576), DEFAULT_WARM_MAX_TOKENS);
        assert_eq!(warm_max_tokens(128), 127);
        assert_eq!(warm_chunk_tokens(2048), WARM_CHUNK_DEFAULT_TOKENS);
        assert_eq!(warm_chunk_tokens(64), 64);
    }

    #[test]
    fn mock_scheduler_warm_prefill_reuses_prefix_and_supports_fallback() {
        let sched = SchedulerHandle::spawn_mock();
        let (tx, rx) = oneshot::channel();
        sched
            .submit_warm(WarmPrefillRequest {
                client_id: 7,
                stage: WarmStage::System,
                session_id: Some("s".into()),
                seq: None,
                tokens: vec![1, 2, 3, 4],
                ack: tx,
            })
            .unwrap();
        let first = rx.blocking_recv().unwrap();
        assert_eq!(first.total_tokens, 4);
        assert_eq!(first.reused_tokens, 0);
        assert_eq!(first.prefilled_tokens, 4);
        assert!(first.cached_snapshot);
        assert!(!first.used_live_vram);
        assert!(!first.fallback);

        let (tx, rx) = oneshot::channel();
        sched
            .submit_warm(WarmPrefillRequest {
                client_id: 7,
                stage: WarmStage::Draft,
                session_id: Some("s".into()),
                seq: Some(2),
                tokens: vec![1, 2, 3, 4, 5, 6],
                ack: tx,
            })
            .unwrap();
        let second = rx.blocking_recv().unwrap();
        assert_eq!(second.total_tokens, 6);
        assert_eq!(second.reused_tokens, 4);
        assert_eq!(second.prefilled_tokens, 2);
        assert!(!second.cached_snapshot);
        assert_eq!(second.seq, Some(2));

        let busy = SchedulerHandle::spawn_mock_with_warm_fallback(true);
        let (tx, rx) = oneshot::channel();
        busy.submit_warm(WarmPrefillRequest {
            client_id: 9,
            stage: WarmStage::System,
            session_id: None,
            seq: None,
            tokens: vec![1, 2, 3],
            ack: tx,
        })
        .unwrap();
        let fb = rx.blocking_recv().unwrap();
        assert_eq!(fb.prefilled_tokens, 0);
        assert_eq!(fb.reused_tokens, 0);
        assert!(fb.fallback);
    }

    #[test]
    fn cancel_handle_toggles_cleanly() {
        let h = CancelHandle::new();
        assert!(!h.is_cancelled());
        h.cancel();
        assert!(h.is_cancelled());
    }

    #[test]
    fn mock_scheduler_streams_tokens_and_completes() {
        let sched = SchedulerHandle::spawn_mock();
        let (tx, mut rx) = mpsc::unbounded_channel();
        sched
            .submit(GenerationRequest {
                prompt_tokens: vec![1, 2, 3],
                image_embeds: None,
                sampling: SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
                cancel: CancelHandle::new(),
                tx,
            })
            .unwrap();
        let mut toks = 0usize;
        let mut done = false;
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                GenEvent::Started { .. } => {}
                GenEvent::Token { .. } => toks += 1,
                GenEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    assert_eq!(prompt_tokens, 3);
                    assert_eq!(completion_tokens, 4);
                    done = true;
                    break;
                }
                GenEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(done);
        assert_eq!(toks, 4);
    }
}
