#[cfg(feature = "cuda")]
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(feature = "cuda")]
use std::time::Instant;

use anyhow::Result;
use serde::Serialize;
use tokio::sync::mpsc;
#[cfg(feature = "cuda")]
use tracing::{error, warn};

use nemochonk_core::config::EOS_TOKEN_ID;
use nemochonk_core::{Gb10GreenCtxLadder, plan_gb10_split};

#[cfg(feature = "cuda")]
use nemochonk_model::gpu_engine::{GpuSampleReq, NemoChonkGpuEngine};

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

#[derive(Debug, Clone, Default)]
pub struct CancelHandle {
    cancelled: Arc<AtomicBool>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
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
    Token { id: u32 },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        finish_reason: String,
    },
    Error(String),
}

pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub sampling: SamplingParams,
    pub cancel: CancelHandle,
    pub tx: mpsc::UnboundedSender<GenEvent>,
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
    tx: mpsc::UnboundedSender<GenerationRequest>,
    pub stats: Arc<LiveStats>,
    pub mtp_enabled: bool,
    pub green_ctx_enabled: bool,
}

impl SchedulerHandle {
    pub fn submit(&self, req: GenerationRequest) -> Result<()> {
        self.tx
            .send(req)
            .map_err(|_| anyhow::anyhow!("scheduler worker stopped"))
    }

    pub fn profile_snapshot(&self) -> ProfileSnapshot {
        self.stats.snapshot(self.mtp_enabled, self.green_ctx_enabled)
    }

    pub fn spawn_mock() -> Self {
        let (tx, mut rx) = mpsc::unbounded_channel::<GenerationRequest>();
        let stats = Arc::new(LiveStats::default());
        let st = Arc::clone(&stats);
        std::thread::spawn(move || {
            while let Some(req) = rx.blocking_recv() {
                let p_len = req.prompt_tokens.len();
                let n = req.sampling.max_tokens.min(16);
                let mut emitted = 0usize;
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
                });
                st.requests_completed.fetch_add(1, Ordering::Relaxed);
                st.total_prompt_tokens
                    .fetch_add(p_len as u64, Ordering::Relaxed);
                st.total_decode_tokens
                    .fetch_add(emitted as u64, Ordering::Relaxed);
            }
        });
        Self {
            tx,
            stats,
            mtp_enabled: false,
            green_ctx_enabled: false,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn spawn_gpu(engine: NemoChonkGpuEngine) -> Self {
        let (tx, rx) = mpsc::unbounded_channel::<GenerationRequest>();
        let stats = Arc::new(LiveStats::default());
        let mtp_enabled = engine.opts.mtp_enabled;
        let green_ctx_enabled = engine.opts.green_ctx_enabled;
        let st = Arc::clone(&stats);

        std::thread::Builder::new()
            .name("nemochonk-gpu-worker".into())
            .spawn(move || {
                pin_to_gb10_pcore();
                if let Err(e) = engine.bind_current_thread() {
                    tracing::error!(error = %e, "failed to bind CUDA context on GPU worker thread");
                    return;
                }
                run_gpu_scheduler_loop(engine, rx, st);
            })
            .expect("spawn gpu worker thread");

        Self {
            tx,
            stats,
            mtp_enabled,
            green_ctx_enabled,
        }
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn pin_to_gb10_pcore() {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(15, &mut set);
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        if rc == 0 {
            tracing::info!("pinned GPU worker thread to GB10 P-core cpu15");
        }
    }
}

#[cfg(all(feature = "cuda", not(target_os = "linux")))]
fn pin_to_gb10_pcore() {}

#[cfg(feature = "cuda")]
struct ActiveJob {
    slot: usize,
    req: GenerationRequest,
    prefill_offset: usize,
    cached_tokens: usize,
    last_token: Option<u32>,
    generated: usize,
    rng_state: u64,
}

#[cfg(feature = "cuda")]
fn run_gpu_scheduler_loop(
    mut engine: NemoChonkGpuEngine,
    mut rx: mpsc::UnboundedReceiver<GenerationRequest>,
    stats: Arc<LiveStats>,
) {
    let max_slots = engine.opts.max_concurrent_slots;
    let chunk_size = engine.opts.max_prefill_chunk.max(64);
    let mut waiting: VecDeque<GenerationRequest> = VecDeque::new();
    let mut prefilling: VecDeque<ActiveJob> = VecDeque::new();
    let mut decoding: Vec<ActiveJob> = Vec::new();
    let mut last_ladder = Gb10GreenCtxLadder::FullGpu;

    loop {
        if waiting.is_empty() && prefilling.is_empty() && decoding.is_empty() {
            stats.active_decode_slots.store(0, Ordering::Relaxed);
            stats
                .active_kv_bytes
                .store(engine.active_kv_bytes() as u64, Ordering::Relaxed);
            match rx.blocking_recv() {
                Some(r) => waiting.push_back(r),
                None => break,
            }
        }
        while let Ok(r) = rx.try_recv() {
            waiting.push_back(r);
        }

        waiting.retain(|r| {
            if r.cancel.is_cancelled() {
                stats.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                false
            } else {
                true
            }
        });
        let mut keep_pre = VecDeque::with_capacity(prefilling.len());
        while let Some(job) = prefilling.pop_front() {
            if job.req.cancel.is_cancelled() || job.req.tx.is_closed() {
                engine.free_slot(job.slot);
                stats.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                keep_pre.push_back(job);
            }
        }
        prefilling = keep_pre;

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

        while prefilling.len() + decoding.len() < max_slots
            && let Some(req) = waiting.pop_front()
        {
            if req.prompt_tokens.is_empty() {
                let _ = req.tx.send(GenEvent::Error("empty prompt".into()));
                continue;
            }
            match engine.alloc_slot() {
                Ok(slot) => {
                    let cached_tokens = engine
                        .restore_cached_prefix(slot, &req.prompt_tokens)
                        .unwrap_or(0);
                    let seed = req.sampling.seed;
                    prefilling.push_back(ActiveJob {
                        slot,
                        req,
                        prefill_offset: cached_tokens,
                        cached_tokens,
                        last_token: None,
                        generated: 0,
                        rng_state: seed,
                    });
                }
                Err(_) => {
                    waiting.push_front(req);
                    break;
                }
            }
        }

        stats
            .active_decode_slots
            .store(decoding.len() as u64, Ordering::Relaxed);
        stats
            .active_kv_bytes
            .store(engine.active_kv_bytes() as u64, Ordering::Relaxed);

        if prefilling.is_empty() && decoding.is_empty() {
            continue;
        }

        let prefill_rems: Vec<usize> = prefilling
            .iter()
            .map(|j| j.req.prompt_tokens.len().saturating_sub(j.prefill_offset))
            .collect();
        let ladder = if engine.opts.green_ctx_enabled {
            plan_scheduler_green_ladder(&prefill_rems, engine.active_kv_bytes(), !decoding.is_empty())
        } else {
            Gb10GreenCtxLadder::FullGpu
        };
        if ladder != last_ladder {
            last_ladder = ladder;
            stats.green_transitions.fetch_add(1, Ordering::Relaxed);
        }

        if ladder.is_split() && !prefilling.is_empty() && !decoding.is_empty() {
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
            let d_pairs: Vec<(usize, u32)> = decoding
                .iter()
                .map(|j| (j.slot, j.last_token.unwrap_or(EOS_TOKEN_ID)))
                .collect();
            let d_samples: Vec<GpuSampleReq> = decoding
                .iter_mut()
                .map(|j| {
                    let s = j.rng_state;
                    j.rng_state = j.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    GpuSampleReq {
                        temperature: j.req.sampling.temperature,
                        top_p: j.req.sampling.top_p,
                        min_p: j.req.sampling.min_p,
                        seed: s,
                    }
                })
                .collect();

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
                    let mut cur_dec = std::mem::take(&mut decoding);
                    for (job, tok) in cur_dec.drain(..).zip(d_toks) {
                        finish_or_advance_job(job, &[tok], &mut engine, &mut decoding, &stats);
                    }
                    if let Some(first_tok) = p_tok_opt {
                        stats
                            .total_prompt_tokens
                            .fetch_add(pjob.req.prompt_tokens.len() as u64, Ordering::Relaxed);
                        finish_or_advance_job(pjob, &[first_tok], &mut engine, &mut decoding, &stats);
                    } else {
                        let _ = engine.checkpoint_slot_prefix(pjob.slot, &pjob.req.prompt_tokens);
                        prefilling.push_front(pjob);
                    }
                }
                Err(e) => {
                    error!(error = %e, "mixed Green Context step failed");
                    let _ = pjob.req.tx.send(GenEvent::Error(e.to_string()));
                    engine.free_slot(pjob.slot);
                }
            }
            continue;
        }

        if !prefilling.is_empty() {
            engine.select_streams(Gb10GreenCtxLadder::FullGpu);
            let plan = plan_ragged_prefill_batch(&prefill_rems, chunk_size);
            let mut batch_jobs: Vec<(ActiveJob, usize, usize, Option<GpuSampleReq>)> =
                Vec::with_capacity(plan.len());
            for (take_idx, &(_, planned_len)) in plan.iter().enumerate() {
                let mut pjob = prefilling.pop_front().unwrap();
                let prompt_len = pjob.req.prompt_tokens.len();
                let raw_end = (pjob.prefill_offset + planned_len).min(prompt_len);
                let aligned_stop = (prompt_len.saturating_sub(1) / 64) * 64;
                let end = if plan.len() == 1
                    && take_idx == 0
                    && prompt_len <= 32_768
                    && aligned_stop > pjob.prefill_offset
                    && aligned_stop < raw_end
                    && raw_end == prompt_len
                {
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
                batch_jobs.push((pjob, start, end, sample_opt));
            }

            let t0 = Instant::now();
            let chunk_refs: Vec<(usize, &[u32], Option<GpuSampleReq>)> = batch_jobs
                .iter()
                .map(|(job, start, end, sr)| (job.slot, &job.req.prompt_tokens[*start..*end], *sr))
                .collect();
            match engine.prefill_ragged_batch_gpu(&chunk_refs) {
                Ok(results) => {
                    let _ = t0;
                    for ((mut pjob, _, end, _), tok_opt) in batch_jobs.into_iter().zip(results) {
                        pjob.prefill_offset = end;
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
                            let _ = engine.checkpoint_slot_prefix(pjob.slot, &pjob.req.prompt_tokens);
                            prefilling.push_back(pjob);
                        }
                    }
                }
                Err(e) => {
                    warn!(error = %e, "prefill_ragged_batch_gpu failed");
                    for (pjob, _, _, _) in batch_jobs {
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
        if decoding.len() == 1 && engine.opts.mtp_enabled {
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
            let pairs: Vec<(usize, u32)> = decoding
                .iter()
                .map(|j| (j.slot, j.last_token.unwrap_or(EOS_TOKEN_ID)))
                .collect();
            let gpu_samples = if all_greedy {
                None
            } else {
                Some(
                    decoding
                        .iter_mut()
                        .map(|j| {
                            let s = j.rng_state;
                            j.rng_state = j.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                            GpuSampleReq {
                                temperature: j.req.sampling.temperature,
                                top_p: j.req.sampling.top_p,
                                min_p: j.req.sampling.min_p,
                                seed: s,
                            }
                        })
                        .collect::<Vec<_>>(),
                )
            };
            let mut cur_dec = std::mem::take(&mut decoding);
            match engine.decode_batch_gpu(&pairs, gpu_samples.as_deref(), false) {
                Ok(toks) => {
                    for (job, tok) in cur_dec.drain(..).zip(toks) {
                        finish_or_advance_job(job, &[tok], &mut engine, &mut decoding, &stats);
                    }
                }
                Err(e) => {
                    error!(error = %e, "batched GPU decode failed");
                    for job in cur_dec.drain(..) {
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
    engine: &mut NemoChonkGpuEngine,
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
}
