use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use qwen4_core::EngineRole;
use thiserror::Error;
use tokio::sync::mpsc;

use crate::backend::{BackendError, FinishReason, InferenceBackend, PageId, RequestId, TokenId};
use crate::scheduler::{OverlapScheduler, SchedulerConfig, SchedulerError, SchedulerRequest};

const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
    #[error("scheduler error: {0}")]
    Scheduler(#[from] SchedulerError),
    #[error("no available prefill workers")]
    NoPrefillWorkers,
    #[error("no available decode workers")]
    NoDecodeWorkers,
    #[error("empty prompt")]
    EmptyPrompt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerEndpoint {
    pub id: String,
    pub role: EngineRole,
    pub addr: String,
    pub active_load: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffStage {
    Queued,
    Prefilling,
    TransferringKvSsm,
    Decoding,
    Completed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffRecord {
    pub request_id: RequestId,
    pub bootstrap_room_id: u64,
    pub prefill_worker_id: String,
    pub decode_worker_id: String,
    pub peer_rdma_addr: Option<String>,
    pub stage: HandoffStage,
    pub prompt_tokens: usize,
    pub prefix_cached_tokens: usize,
    pub kv_page_ids: Vec<PageId>,
    pub ssm_slot_id: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct TokenDelta {
    pub token_id: TokenId,
    pub text: String,
    pub finish_reason: Option<FinishReason>,
}

pub struct RoutedStream {
    pub request_id: RequestId,
    pub prompt_tokens: usize,
    pub rx: mpsc::Receiver<Result<TokenDelta, RouterError>>,
}

const MAX_PREFIX_INDEX_BLOCKS: usize = 65_536;
const MAX_METRIC_SAMPLES: usize = 4_096;
const MAX_RETAINED_HANDOFFS: usize = 4_096;

/// Prefix-aware page-block hash index mapping cached prompt prefixes to Prefill workers.
#[derive(Debug, Clone)]
pub struct PrefixCacheIndex {
    page_size: usize,
    max_blocks: usize,
    blocks: HashMap<u64, Vec<String>>,
    insertion_order: VecDeque<u64>,
    lookups: u64,
    hits: u64,
}

impl Default for PrefixCacheIndex {
    fn default() -> Self {
        Self::new(qwen4_core::DEFAULT_PAGE_SIZE)
    }
}

impl PrefixCacheIndex {
    pub fn new(page_size: usize) -> Self {
        Self::with_capacity(page_size, MAX_PREFIX_INDEX_BLOCKS)
    }

    pub fn with_capacity(page_size: usize, max_blocks: usize) -> Self {
        Self {
            page_size: page_size.max(1),
            max_blocks: max_blocks.max(1),
            blocks: HashMap::new(),
            insertion_order: VecDeque::new(),
            lookups: 0,
            hits: 0,
        }
    }

    pub fn lookup_best_worker(&mut self, tokens: &[TokenId]) -> Option<(String, usize)> {
        self.lookups += 1;
        let mut best: Option<(String, usize)> = None;
        let mut hash = FNV_OFFSET_BASIS;

        for (block_idx, chunk) in tokens.chunks_exact(self.page_size).enumerate() {
            hash = chain_block_hash(hash, chunk);
            if let Some(workers) = self.blocks.get(&hash)
                && let Some(worker_id) = workers.first()
            {
                best = Some((worker_id.clone(), (block_idx + 1) * self.page_size));
            } else {
                break;
            }
        }

        if best.is_some() {
            self.hits += 1;
        }
        best
    }

    pub fn record_prefix(&mut self, worker_id: &str, tokens: &[TokenId]) {
        let mut hash = FNV_OFFSET_BASIS;
        for chunk in tokens.chunks_exact(self.page_size) {
            hash = chain_block_hash(hash, chunk);
            let is_new = !self.blocks.contains_key(&hash);
            if is_new {
                while self.blocks.len() >= self.max_blocks {
                    if let Some(oldest) = self.insertion_order.pop_front() {
                        self.blocks.remove(&oldest);
                    } else {
                        break;
                    }
                }
                self.insertion_order.push_back(hash);
            }
            let entry = self.blocks.entry(hash).or_default();
            if !entry.iter().any(|w| w == worker_id) {
                entry.push(worker_id.to_string());
            }
        }
    }

    pub fn lookups(&self) -> u64 {
        self.lookups
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn hit_rate(&self) -> f64 {
        if self.lookups == 0 {
            0.0
        } else {
            self.hits as f64 / self.lookups as f64
        }
    }
}

fn chain_block_hash(mut hash: u64, chunk: &[TokenId]) -> u64 {
    for &tok in chunk {
        for byte in tok.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

#[derive(Debug, Clone, Default)]
pub struct MetricsSnapshot {
    pub active_requests: usize,
    pub total_requests: u64,
    pub completed_requests: u64,
    pub failed_requests: u64,
    pub ttft_count: u64,
    pub ttft_sum_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p99_ms: f64,
    pub itl_count: u64,
    pub itl_sum_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p99_ms: f64,
    pub total_generated_tokens: u64,
    pub tokens_per_second: f64,
    pub prefix_cache_lookups: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_hit_rate: f64,
}

impl MetricsSnapshot {
    pub fn to_prometheus_text(&self) -> String {
        format!(
            "# HELP qwen4_ttft_ms_p50 P50 time-to-first-token in milliseconds\n\
             # TYPE qwen4_ttft_ms_p50 gauge\n\
             qwen4_ttft_ms_p50 {:.6}\n\
             # HELP qwen4_ttft_ms_p99 P99 time-to-first-token in milliseconds\n\
             # TYPE qwen4_ttft_ms_p99 gauge\n\
             qwen4_ttft_ms_p99 {:.6}\n\
             # HELP qwen4_ttft_ms_sum Sum of time-to-first-token observations in milliseconds\n\
             # TYPE qwen4_ttft_ms_sum counter\n\
             qwen4_ttft_ms_sum {:.6}\n\
             # HELP qwen4_ttft_ms_count Number of time-to-first-token observations\n\
             # TYPE qwen4_ttft_ms_count counter\n\
             qwen4_ttft_ms_count {}\n\
             # HELP qwen4_itl_ms_p50 P50 inter-token latency in milliseconds\n\
             # TYPE qwen4_itl_ms_p50 gauge\n\
             qwen4_itl_ms_p50 {:.6}\n\
             # HELP qwen4_itl_ms_p99 P99 inter-token latency in milliseconds\n\
             # TYPE qwen4_itl_ms_p99 gauge\n\
             qwen4_itl_ms_p99 {:.6}\n\
             # HELP qwen4_itl_ms_sum Sum of inter-token latency observations in milliseconds\n\
             # TYPE qwen4_itl_ms_sum counter\n\
             qwen4_itl_ms_sum {:.6}\n\
             # HELP qwen4_itl_ms_count Number of inter-token latency observations\n\
             # TYPE qwen4_itl_ms_count counter\n\
             qwen4_itl_ms_count {}\n\
             # HELP qwen4_active_requests Currently in-flight requests\n\
             # TYPE qwen4_active_requests gauge\n\
             qwen4_active_requests {}\n\
             # HELP qwen4_requests_total Total requests accepted\n\
             # TYPE qwen4_requests_total counter\n\
             qwen4_requests_total {}\n\
             # HELP qwen4_requests_completed_total Total completed requests\n\
             # TYPE qwen4_requests_completed_total counter\n\
             qwen4_requests_completed_total {}\n\
             # HELP qwen4_requests_failed_total Total failed requests\n\
             # TYPE qwen4_requests_failed_total counter\n\
             qwen4_requests_failed_total {}\n\
             # HELP qwen4_tokens_per_second Aggregate decode throughput in tokens per second\n\
             # TYPE qwen4_tokens_per_second gauge\n\
             qwen4_tokens_per_second {:.6}\n\
             # HELP qwen4_prefix_cache_hit_rate Prefix cache hit rate (0.0 to 1.0)\n\
             # TYPE qwen4_prefix_cache_hit_rate gauge\n\
             qwen4_prefix_cache_hit_rate {:.6}\n",
            self.ttft_p50_ms,
            self.ttft_p99_ms,
            self.ttft_sum_ms,
            self.ttft_count,
            self.itl_p50_ms,
            self.itl_p99_ms,
            self.itl_sum_ms,
            self.itl_count,
            self.active_requests,
            self.total_requests,
            self.completed_requests,
            self.failed_requests,
            self.tokens_per_second,
            self.prefix_cache_hit_rate,
        )
    }
}

#[derive(Debug, Default)]
struct MetricsState {
    active_requests: usize,
    total_requests: u64,
    completed_requests: u64,
    failed_requests: u64,
    ttft_count: u64,
    ttft_samples_ms: VecDeque<f64>,
    ttft_sum_ms: f64,
    itl_count: u64,
    itl_samples_ms: VecDeque<f64>,
    itl_sum_ms: f64,
    total_generated_tokens: u64,
    total_generation_secs: f64,
}

impl MetricsState {
    fn push_ttft(&mut self, ms: f64) {
        self.ttft_count += 1;
        self.ttft_sum_ms += ms;
        if self.ttft_samples_ms.len() >= MAX_METRIC_SAMPLES {
            self.ttft_samples_ms.pop_front();
        }
        self.ttft_samples_ms.push_back(ms);
    }

    fn push_itl(&mut self, ms: f64) {
        self.itl_count += 1;
        self.itl_sum_ms += ms;
        if self.itl_samples_ms.len() >= MAX_METRIC_SAMPLES {
            self.itl_samples_ms.pop_front();
        }
        self.itl_samples_ms.push_back(ms);
    }

    fn snapshot(&self, prefix_lookups: u64, prefix_hits: u64, hit_rate: f64) -> MetricsSnapshot {
        let tokens_per_second = if self.total_generated_tokens > 0 {
            self.total_generated_tokens as f64 / self.total_generation_secs.max(1e-6)
        } else {
            0.0
        };
        MetricsSnapshot {
            active_requests: self.active_requests,
            total_requests: self.total_requests,
            completed_requests: self.completed_requests,
            failed_requests: self.failed_requests,
            ttft_count: self.ttft_count,
            ttft_sum_ms: self.ttft_sum_ms,
            ttft_p50_ms: percentile(&self.ttft_samples_ms, 0.50),
            ttft_p99_ms: percentile(&self.ttft_samples_ms, 0.99),
            itl_count: self.itl_count,
            itl_sum_ms: self.itl_sum_ms,
            itl_p50_ms: percentile(&self.itl_samples_ms, 0.50),
            itl_p99_ms: percentile(&self.itl_samples_ms, 0.99),
            total_generated_tokens: self.total_generated_tokens,
            tokens_per_second,
            prefix_cache_lookups: prefix_lookups,
            prefix_cache_hits: prefix_hits,
            prefix_cache_hit_rate: hit_rate,
        }
    }
}

fn percentile(samples: &VecDeque<f64>, p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = samples.iter().copied().collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank = ((p * sorted.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[rank]
}

struct RouterState {
    workers: Vec<WorkerEndpoint>,
    prefix_index: PrefixCacheIndex,
    handoffs: HashMap<RequestId, HandoffRecord>,
    handoff_order: VecDeque<RequestId>,
    metrics: MetricsState,
}

pub struct Router {
    backend: Arc<dyn InferenceBackend>,
    role: EngineRole,
    scheduler_config: SchedulerConfig,
    peer_rdma_addr: Option<String>,
    next_request_id: AtomicU64,
    next_bootstrap_room: AtomicU64,
    state: Arc<Mutex<RouterState>>,
}

impl Router {
    pub fn new(
        backend: Arc<dyn InferenceBackend>,
        role: EngineRole,
        scheduler_config: SchedulerConfig,
        peer_rdma_addr: Option<String>,
    ) -> Self {
        let default_workers = vec![
            WorkerEndpoint {
                id: "prefill-0".to_string(),
                role: EngineRole::Prefill,
                addr: "local://prefill-0".to_string(),
                active_load: 0,
            },
            WorkerEndpoint {
                id: "decode-0".to_string(),
                role: EngineRole::Decode,
                addr: peer_rdma_addr
                    .clone()
                    .unwrap_or_else(|| "local://decode-0".to_string()),
                active_load: 0,
            },
        ];

        let page_size = scheduler_config.page_size;
        Self {
            backend,
            role,
            scheduler_config,
            peer_rdma_addr,
            next_request_id: AtomicU64::new(1),
            next_bootstrap_room: AtomicU64::new(1000),
            state: Arc::new(Mutex::new(RouterState {
                workers: default_workers,
                prefix_index: PrefixCacheIndex::new(page_size),
                handoffs: HashMap::new(),
                handoff_order: VecDeque::new(),
                metrics: MetricsState::default(),
            })),
        }
    }

    pub fn role(&self) -> EngineRole {
        self.role
    }

    pub fn model_id(&self) -> &str {
        self.backend.model_id()
    }

    pub fn register_worker(&self, worker: WorkerEndpoint) {
        let mut guard = self.state.lock().expect("router state lock");
        if let Some(existing) = guard.workers.iter_mut().find(|w| w.id == worker.id) {
            *existing = worker;
        } else {
            guard.workers.push(worker);
        }
    }

    pub fn handoff_state(&self, request_id: RequestId) -> Option<HandoffRecord> {
        let guard = self.state.lock().expect("router state lock");
        guard.handoffs.get(&request_id).cloned()
    }

    pub fn metrics_snapshot(&self) -> MetricsSnapshot {
        let guard = self.state.lock().expect("router state lock");
        guard.metrics.snapshot(
            guard.prefix_index.lookups(),
            guard.prefix_index.hits(),
            guard.prefix_index.hit_rate(),
        )
    }

    pub async fn submit_chat_stream(
        &self,
        prompt: String,
        max_tokens: usize,
    ) -> Result<RoutedStream, RouterError> {
        if prompt.is_empty() {
            return Err(RouterError::EmptyPrompt);
        }

        let prompt_tokens = self.backend.tokenize(&prompt)?;
        let prompt_len = prompt_tokens.len();
        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let bootstrap_room_id = self.next_bootstrap_room.fetch_add(1, Ordering::Relaxed);

        let (prefill_worker_id, decode_worker_id) = {
            let mut guard = self.state.lock().expect("router state lock");
            let prefix_hit = guard.prefix_index.lookup_best_worker(&prompt_tokens);

            let prefill_id = match prefix_hit {
                Some((ref worker_id, _))
                    if guard
                        .workers
                        .iter()
                        .any(|w| w.id == *worker_id && w.role == EngineRole::Prefill) =>
                {
                    worker_id.clone()
                }
                _ => guard
                    .workers
                    .iter()
                    .filter(|w| w.role == EngineRole::Prefill)
                    .min_by_key(|w| w.active_load)
                    .map(|w| w.id.clone())
                    .ok_or(RouterError::NoPrefillWorkers)?,
            };

            let decode_id = guard
                .workers
                .iter()
                .filter(|w| w.role == EngineRole::Decode)
                .min_by_key(|w| w.active_load)
                .map(|w| w.id.clone())
                .ok_or(RouterError::NoDecodeWorkers)?;

            let prefix_cached_tokens = prefix_hit.map_or(0, |(_, matched)| matched);
            guard.prefix_index.record_prefix(&prefill_id, &prompt_tokens);

            for w in &mut guard.workers {
                if w.id == prefill_id || w.id == decode_id {
                    w.active_load += 1;
                }
            }

            guard.metrics.active_requests += 1;
            guard.metrics.total_requests += 1;
            while guard.handoffs.len() >= MAX_RETAINED_HANDOFFS {
                if let Some(old_id) = guard.handoff_order.pop_front() {
                    guard.handoffs.remove(&old_id);
                } else {
                    break;
                }
            }
            guard.handoff_order.push_back(request_id);
            guard.handoffs.insert(
                request_id,
                HandoffRecord {
                    request_id,
                    bootstrap_room_id,
                    prefill_worker_id: prefill_id.clone(),
                    decode_worker_id: decode_id.clone(),
                    peer_rdma_addr: self.peer_rdma_addr.clone(),
                    stage: HandoffStage::Queued,
                    prompt_tokens: prompt_len,
                    prefix_cached_tokens,
                    kv_page_ids: Vec::new(),
                    ssm_slot_id: None,
                },
            );

            (prefill_id, decode_id)
        };

        let (tx, rx) = mpsc::channel(64);
        let backend = Arc::clone(&self.backend);
        let state = Arc::clone(&self.state);
        let base_config = self.scheduler_config.clone();

        tokio::spawn(async move {
            let outcome = run_1p1d_request(
                request_id,
                prompt_tokens,
                max_tokens.max(1),
                backend,
                base_config,
                Arc::clone(&state),
                tx.clone(),
            )
            .await;

            // Keep `tx` alive until final metrics and handoff stage are committed so draining `rx`
            // strictly observes completed state with no race.
            let mut guard = state.lock().expect("router state lock");
            guard.metrics.active_requests = guard.metrics.active_requests.saturating_sub(1);
            for w in &mut guard.workers {
                if w.id == prefill_worker_id || w.id == decode_worker_id {
                    w.active_load = w.active_load.saturating_sub(1);
                }
            }
            match outcome {
                Ok(()) => {
                    guard.metrics.completed_requests += 1;
                    if let Some(rec) = guard.handoffs.get_mut(&request_id) {
                        rec.stage = HandoffStage::Completed;
                    }
                }
                Err(err) => {
                    guard.metrics.failed_requests += 1;
                    if let Some(rec) = guard.handoffs.get_mut(&request_id) {
                        rec.stage = HandoffStage::Failed;
                    }
                    let _ = tx.try_send(Err(err));
                }
            }
            drop(guard);
            drop(tx);
        });

        Ok(RoutedStream {
            request_id,
            prompt_tokens: prompt_len,
            rx,
        })
    }
}

async fn run_1p1d_request(
    request_id: RequestId,
    prompt_tokens: Vec<TokenId>,
    max_tokens: usize,
    backend: Arc<dyn InferenceBackend>,
    base_config: SchedulerConfig,
    state: Arc<Mutex<RouterState>>,
    tx: mpsc::Sender<Result<TokenDelta, RouterError>>,
) -> Result<(), RouterError> {
    let outcome = run_1p1d_request_inner(
        request_id,
        prompt_tokens,
        max_tokens,
        Arc::clone(&backend),
        base_config,
        state,
        tx,
    )
    .await;

    // Always notify the backend to release active decode streams, DFlash2 caches, and KV/SSM slots
    // whether the request completed normally, hit an error, or the client disconnected early.
    let cleanup_diff = crate::scheduler::StepDiff {
        step_id: 0,
        slot: crate::scheduler::BufferSlot::SlotA,
        role: EngineRole::Decode,
        added_requests: Vec::new(),
        removed_requests: vec![request_id],
        active_updates: Vec::new(),
        handoff_ready: Vec::new(),
        total_scheduled_tokens: 0,
    };
    let _ = backend.execute_step(&cleanup_diff).await;

    outcome
}

async fn run_1p1d_request_inner(
    request_id: RequestId,
    prompt_tokens: Vec<TokenId>,
    max_tokens: usize,
    backend: Arc<dyn InferenceBackend>,
    base_config: SchedulerConfig,
    state: Arc<Mutex<RouterState>>,
    tx: mpsc::Sender<Result<TokenDelta, RouterError>>,
) -> Result<(), RouterError> {
    let request_start = Instant::now();

    // Stage 1: Chunked Prefill on Prefill Scheduler profile.
    {
        let mut guard = state.lock().expect("router state lock");
        if let Some(rec) = guard.handoffs.get_mut(&request_id) {
            rec.stage = HandoffStage::Prefilling;
        }
    }

    let mut prefill_cfg = base_config.clone();
    prefill_cfg.role = EngineRole::Prefill;
    let mut prefill_sched = OverlapScheduler::new(prefill_cfg);
    prefill_sched.submit_request(SchedulerRequest::new_prompt(
        request_id,
        prompt_tokens.clone(),
        max_tokens,
    ))?;

    let mut handoff_receipt = None;
    while let Some(diff) = prefill_sched.prepare_next_step()? {
        let output = backend.execute_step(&diff).await?;
        for receipt in &output.completed_prefills {
            if receipt.request_id == request_id {
                handoff_receipt = Some(receipt.clone());
            }
        }
        prefill_sched.commit_step_output(output)?;
        if handoff_receipt.is_some() {
            break;
        }
    }

    let receipt = handoff_receipt.ok_or_else(|| {
        RouterError::Backend(BackendError::Execution(
            "prefill completed without KV+SSM handoff receipt".to_string(),
        ))
    })?;

    // Stage 2: KV + SSM RDMA Handoff Transition.
    {
        let mut guard = state.lock().expect("router state lock");
        if let Some(rec) = guard.handoffs.get_mut(&request_id) {
            rec.stage = HandoffStage::TransferringKvSsm;
            rec.kv_page_ids = receipt.kv_page_ids.clone();
            rec.ssm_slot_id = Some(receipt.ssm_slot_id);
        }
    }

    // Stage 3: Pure Decode on Decode Scheduler profile (zero prefill stalls).
    {
        let mut guard = state.lock().expect("router state lock");
        if let Some(rec) = guard.handoffs.get_mut(&request_id) {
            rec.stage = HandoffStage::Decoding;
        }
    }

    let mut decode_cfg = base_config;
    decode_cfg.role = EngineRole::Decode;
    let mut decode_sched = OverlapScheduler::new(decode_cfg);
    decode_sched.submit_request(SchedulerRequest::from_handoff(
        request_id,
        prompt_tokens,
        max_tokens,
        receipt.kv_page_ids,
        receipt.ssm_slot_id,
    ))?;

    let mut first_token_time: Option<Instant> = None;
    let mut prev_token_time: Option<Instant> = None;
    let mut generated_count = 0usize;

    while let Some(diff) = decode_sched.prepare_next_step()? {
        let output = backend.execute_step(&diff).await?;
        let mut finished = false;

        for sampled in &output.sampled_tokens {
            if sampled.request_id != request_id {
                continue;
            }
            for (idx, &tok_id) in sampled.token_ids.iter().enumerate() {
                let now = Instant::now();
                let is_last_in_block = idx + 1 == sampled.token_ids.len();
                generated_count += 1;

                {
                    let mut guard = state.lock().expect("router state lock");
                    if first_token_time.is_none() {
                        let ttft_ms = now.duration_since(request_start).as_secs_f64() * 1000.0;
                        guard.metrics.push_ttft(ttft_ms);
                        first_token_time = Some(now);
                    } else if let Some(prev) = prev_token_time {
                        let itl_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
                        guard.metrics.push_itl(itl_ms);
                    }
                    guard.metrics.total_generated_tokens += 1;
                }
                prev_token_time = Some(now);

                let text = backend.detokenize(&[tok_id])?;
                let finish_reason = if generated_count >= max_tokens {
                    Some(if is_last_in_block {
                        sampled.finish_reason.unwrap_or(FinishReason::Length)
                    } else {
                        FinishReason::Length
                    })
                } else if is_last_in_block {
                    sampled.finish_reason
                } else {
                    None
                };
                if finish_reason.is_some() {
                    finished = true;
                }

                if tx
                    .send(Ok(TokenDelta {
                        token_id: tok_id,
                        text,
                        finish_reason,
                    }))
                    .await
                    .is_err()
                {
                    finished = true;
                    break;
                }

                if finished {
                    break;
                }
            }
        }

        decode_sched.commit_step_output(output)?;
        if finished {
            // Drain final removal diff cleanly if any.
            let _ = decode_sched.prepare_next_step()?;
            break;
        }
    }

    let elapsed_secs = request_start.elapsed().as_secs_f64();
    {
        let mut guard = state.lock().expect("router state lock");
        guard.metrics.total_generation_secs += elapsed_secs;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockBackend;

    #[test]
    fn prefix_cache_index_prefers_worker_with_longest_matching_prefix() {
        let mut index = PrefixCacheIndex::new(4);
        let shared: Vec<TokenId> = (0..12).collect();
        index.record_prefix("prefill-0", &shared);

        // First 8 tokens match prefill-0 (2 full 4-token pages).
        let mut query = shared[..8].to_vec();
        query.extend([99, 100, 101, 102]);
        let hit = index.lookup_best_worker(&query);
        assert_eq!(hit, Some(("prefill-0".to_string(), 8)));
        assert!(index.hit_rate() > 0.0);
    }

    #[tokio::test]
    async fn router_tracks_1p1d_handoff_and_records_ttft_and_itl_metrics() {
        let backend = Arc::new(MockBackend::default_qwen4());
        let router = Router::new(
            backend,
            EngineRole::Router,
            SchedulerConfig::default(),
            Some("10.0.0.2:7000".to_string()),
        );

        let mut stream = router
            .submit_chat_stream("Explain 1P1D disaggregation".to_string(), 32)
            .await
            .unwrap();
        let req_id = stream.request_id;

        let mut collected = String::new();
        let mut count = 0usize;
        while let Some(item) = stream.rx.recv().await {
            let delta = item.unwrap();
            collected.push_str(&delta.text);
            count += 1;
        }
        assert!(count >= 2);
        assert!(collected.contains("<think>"));
        assert!(collected.contains("Hello from Spark Qwen4!"));

        let handoff = router.handoff_state(req_id).unwrap();
        assert_eq!(handoff.stage, HandoffStage::Completed);
        assert_eq!(handoff.peer_rdma_addr.as_deref(), Some("10.0.0.2:7000"));

        let metrics = router.metrics_snapshot();
        assert_eq!(metrics.active_requests, 0);
        assert_eq!(metrics.completed_requests, 1);
        assert_eq!(metrics.ttft_count, 1);
        assert!(metrics.itl_count >= 1);
        assert!(metrics.tokens_per_second > 0.0);
    }

    #[tokio::test]
    async fn router_records_prefix_cache_hits_on_repeated_long_prompts() {
        let backend = Arc::new(MockBackend::default_qwen4());
        let router = Router::new(
            backend,
            EngineRole::Router,
            SchedulerConfig::default(),
            None,
        );
        let shared_prefix = "A".repeat(128);

        let mut s1 = router
            .submit_chat_stream(format!("{shared_prefix} question 1"), 16)
            .await
            .unwrap();
        while s1.rx.recv().await.is_some() {}

        let mut s2 = router
            .submit_chat_stream(format!("{shared_prefix} question 2"), 16)
            .await
            .unwrap();
        let req2 = s2.request_id;
        while s2.rx.recv().await.is_some() {}

        let h2 = router.handoff_state(req2).unwrap();
        assert_eq!(h2.prefix_cached_tokens, 128);
        let metrics = router.metrics_snapshot();
        assert_eq!(metrics.prefix_cache_lookups, 2);
        assert_eq!(metrics.prefix_cache_hits, 1);
        assert!((metrics.prefix_cache_hit_rate - 0.5).abs() < 1e-9);
    }

    #[tokio::test]
    async fn router_enforces_exact_max_tokens_when_speculative_block_exceeds_limit() {
        use crate::backend::{BackendStepOutput, BoxFuture, PrefillHandoffReceipt, SampledToken};
        use crate::scheduler::{RequestPhase, StepDiff};

        struct BurstSpecBackend;
        impl InferenceBackend for BurstSpecBackend {
            fn model_id(&self) -> &str {
                "burst-spec"
            }
            fn tokenize(&self, prompt: &str) -> Result<Vec<TokenId>, BackendError> {
                Ok(prompt.bytes().map(|b| u32::from(b) + 1).collect())
            }
            fn detokenize(&self, token_ids: &[TokenId]) -> Result<String, BackendError> {
                Ok(token_ids.iter().map(|t| format!("t{t}")).collect())
            }
            fn execute_step<'a>(
                &'a self,
                diff: &'a StepDiff,
            ) -> BoxFuture<'a, Result<BackendStepOutput, BackendError>> {
                Box::pin(async move {
                    let mut completed_prefills = Vec::new();
                    let mut sampled_tokens = Vec::new();
                    for added in &diff.added_requests {
                        if added.phase == RequestPhase::Prefill
                            && diff.handoff_ready.contains(&added.request_id)
                        {
                            completed_prefills.push(PrefillHandoffReceipt {
                                request_id: added.request_id,
                                kv_page_ids: added.initial_page_ids.clone(),
                                ssm_slot_id: added.ssm_slot_id,
                                prefilled_tokens: added.num_computed_tokens,
                            });
                        } else if added.phase == RequestPhase::Decode {
                            // Simulate a 5-token DFlash2 accepted speculative block
                            sampled_tokens.push(SampledToken {
                                request_id: added.request_id,
                                token_ids: vec![10, 11, 12, 13, 14],
                                finish_reason: None,
                            });
                        }
                    }
                    Ok(BackendStepOutput {
                        step_id: diff.step_id,
                        slot: diff.slot,
                        sampled_tokens,
                        completed_prefills,
                    })
                })
            }
        }

        let router = Router::new(
            Arc::new(BurstSpecBackend),
            EngineRole::Router,
            SchedulerConfig::default(),
            None,
        );
        let mut stream = router
            .submit_chat_stream("hello".to_string(), 2)
            .await
            .unwrap();
        let mut received = Vec::new();
        while let Some(item) = stream.rx.recv().await {
            received.push(item.unwrap());
        }
        assert_eq!(
            received.len(),
            2,
            "router must cap speculative block output strictly at max_tokens=2"
        );
        assert_eq!(received[0].finish_reason, None);
        assert_eq!(received[1].finish_reason, Some(FinishReason::Length));
    }

    #[test]
    fn router_bounds_prefix_index_and_metrics_samples() {
        let mut index = PrefixCacheIndex::new(16);
        for i in 0..(MAX_PREFIX_INDEX_BLOCKS + 32) {
            index.record_prefix("w0", &[i as u32; 16]);
        }
        assert!(
            index.blocks.len() <= MAX_PREFIX_INDEX_BLOCKS,
            "PrefixCacheIndex must stay bounded at MAX_PREFIX_INDEX_BLOCKS"
        );

        let mut metrics = MetricsState::default();
        for i in 0..(MAX_METRIC_SAMPLES + 50) {
            metrics.push_ttft(i as f64);
            metrics.push_itl(i as f64);
        }
        assert_eq!(metrics.ttft_samples_ms.len(), MAX_METRIC_SAMPLES);
        assert_eq!(metrics.itl_samples_ms.len(), MAX_METRIC_SAMPLES);
    }
}
