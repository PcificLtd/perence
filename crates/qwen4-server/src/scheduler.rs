use std::collections::{HashSet, VecDeque};

use qwen4_core::{DEFAULT_MAX_CONTEXT_TOKENS, DEFAULT_PAGE_SIZE, EngineRole};
use thiserror::Error;

use crate::backend::{BackendStepOutput, PageId, RequestId, TokenId};

/// Sentinel token ID used in double-buffered overlap step `N+1` when step `N` has not sampled yet.
pub const ASYNC_PLACEHOLDER_TOKEN_ID: TokenId = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferSlot {
    SlotA,
    SlotB,
}

impl BufferSlot {
    pub fn other(self) -> Self {
        match self {
            BufferSlot::SlotA => BufferSlot::SlotB,
            BufferSlot::SlotB => BufferSlot::SlotA,
        }
    }

    fn index(self) -> usize {
        match self {
            BufferSlot::SlotA => 0,
            BufferSlot::SlotB => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestPhase {
    Prefill,
    Decode,
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub role: EngineRole,
    pub chunk_size: usize,
    pub max_concurrency: usize,
    pub max_context_tokens: usize,
    pub page_size: usize,
    pub dflash2_block_size: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            role: EngineRole::Hybrid,
            chunk_size: 8_192,
            max_concurrency: 16,
            max_context_tokens: DEFAULT_MAX_CONTEXT_TOKENS,
            page_size: DEFAULT_PAGE_SIZE,
            dflash2_block_size: 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SchedulerRequest {
    pub request_id: RequestId,
    pub prompt_tokens: Vec<TokenId>,
    pub max_new_tokens: usize,
    /// Number of prompt tokens already prefilled (0 for raw prompts; `prompt_tokens.len()` for Decode handoffs).
    pub prefilled_tokens: usize,
    /// Page IDs already populated before admission (e.g., via RDMA KV handoff or prefix cache).
    pub existing_page_ids: Vec<PageId>,
    /// Linear-attention SSM/conv slot transferred from Prefill worker, if any.
    pub ssm_slot_id: Option<u32>,
}

impl SchedulerRequest {
    pub fn new_prompt(
        request_id: RequestId,
        prompt_tokens: Vec<TokenId>,
        max_new_tokens: usize,
    ) -> Self {
        Self {
            request_id,
            prompt_tokens,
            max_new_tokens,
            prefilled_tokens: 0,
            existing_page_ids: Vec::new(),
            ssm_slot_id: None,
        }
    }

    pub fn from_handoff(
        request_id: RequestId,
        prompt_tokens: Vec<TokenId>,
        max_new_tokens: usize,
        existing_page_ids: Vec<PageId>,
        ssm_slot_id: u32,
    ) -> Self {
        let prefilled_tokens = prompt_tokens.len();
        Self {
            request_id,
            prompt_tokens,
            max_new_tokens,
            prefilled_tokens,
            existing_page_ids,
            ssm_slot_id: Some(ssm_slot_id),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SchedulerError {
    #[error(
        "decode worker rejected unprefilled request {request_id} ({unprefilled_tokens} tokens remaining)"
    )]
    PrefillRejectedOnDecode {
        request_id: RequestId,
        unprefilled_tokens: usize,
    },
    #[error("prefill worker rejected decode-only handoff request {request_id}")]
    DecodeRejectedOnPrefill { request_id: RequestId },
    #[error("scheduler cannot execute steps directly for role {0:?}")]
    UnsupportedRole(EngineRole),
    #[error("request {request_id} exceeds max context ({tokens} > {max_context_tokens})")]
    ContextLimitExceeded {
        request_id: RequestId,
        tokens: usize,
        max_context_tokens: usize,
    },
    #[error("duplicate request id {0}")]
    DuplicateRequest(RequestId),
    #[error("empty prompt for request {0}")]
    EmptyPrompt(RequestId),
    #[error("buffer slot {0:?} is still executing on GPU")]
    SlotBusy(BufferSlot),
    #[error("slot {slot:?} has no in-flight step matching step_id {step_id}")]
    UnknownInFlightStep { step_id: u64, slot: BufferSlot },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedRequest {
    pub request_id: RequestId,
    pub phase: RequestPhase,
    pub initial_tokens: Vec<TokenId>,
    pub initial_page_ids: Vec<PageId>,
    pub num_computed_tokens: usize,
    pub ssm_slot_id: u32,
    pub dflash2_verify_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveStreamDiff {
    pub request_id: RequestId,
    pub phase: RequestPhase,
    pub new_token_ids: Vec<TokenId>,
    pub uses_async_placeholder: bool,
    pub newly_appended_page_ids: Vec<PageId>,
    pub num_computed_tokens: usize,
    pub dflash2_verify_tokens: usize,
}

/// Minimal stateful diff emitted by the Overlap Scheduler for double-buffered GPU execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepDiff {
    pub step_id: u64,
    pub slot: BufferSlot,
    pub role: EngineRole,
    pub added_requests: Vec<AddedRequest>,
    pub removed_requests: Vec<RequestId>,
    pub active_updates: Vec<ActiveStreamDiff>,
    /// On `EngineRole::Prefill`, requests completing their final prefill chunk on this step.
    pub handoff_ready: Vec<RequestId>,
    pub total_scheduled_tokens: usize,
}

impl StepDiff {
    pub fn is_empty(&self) -> bool {
        self.added_requests.is_empty()
            && self.removed_requests.is_empty()
            && self.active_updates.is_empty()
    }
}

#[derive(Debug, Clone)]
struct ActiveStream {
    request_id: RequestId,
    prompt_tokens: Vec<TokenId>,
    max_new_tokens: usize,
    phase: RequestPhase,
    scheduled_prefill_tokens: usize,
    num_computed_tokens: usize,
    generated_tokens: usize,
    last_sampled_token: Option<TokenId>,
    pending_in_flight_steps: usize,
    page_ids: Vec<PageId>,
    ssm_slot_id: u32,
    handoff_dispatched: bool,
    finished: bool,
}

#[derive(Debug, Clone)]
struct InFlightSlot {
    step_id: u64,
    scheduled_ids: Vec<RequestId>,
    handoff_ids: Vec<RequestId>,
}

pub struct OverlapScheduler {
    config: SchedulerConfig,
    next_step_id: u64,
    next_slot: BufferSlot,
    in_flight: [Option<InFlightSlot>; 2],
    waiting: VecDeque<SchedulerRequest>,
    active: Vec<ActiveStream>,
    known_ids: HashSet<RequestId>,
    pending_removals: Vec<RequestId>,
    next_page_id: PageId,
    free_pages: Vec<PageId>,
    next_ssm_slot: u32,
    free_ssm_slots: Vec<u32>,
}

impl OverlapScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            next_step_id: 1,
            next_slot: BufferSlot::SlotA,
            in_flight: [None, None],
            waiting: VecDeque::new(),
            active: Vec::new(),
            known_ids: HashSet::new(),
            pending_removals: Vec::new(),
            next_page_id: 0,
            free_pages: Vec::new(),
            next_ssm_slot: 0,
            free_ssm_slots: Vec::new(),
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn submit_request(&mut self, req: SchedulerRequest) -> Result<(), SchedulerError> {
        if self.config.role == EngineRole::Router {
            return Err(SchedulerError::UnsupportedRole(EngineRole::Router));
        }
        if req.prompt_tokens.is_empty() {
            return Err(SchedulerError::EmptyPrompt(req.request_id));
        }
        if self.known_ids.contains(&req.request_id) {
            return Err(SchedulerError::DuplicateRequest(req.request_id));
        }

        let total_tokens = req.prompt_tokens.len().saturating_add(req.max_new_tokens);
        if total_tokens > self.config.max_context_tokens {
            return Err(SchedulerError::ContextLimitExceeded {
                request_id: req.request_id,
                tokens: total_tokens,
                max_context_tokens: self.config.max_context_tokens,
            });
        }

        let unprefilled = req.prompt_tokens.len().saturating_sub(req.prefilled_tokens);
        match self.config.role {
            EngineRole::Decode if unprefilled > 0 => {
                return Err(SchedulerError::PrefillRejectedOnDecode {
                    request_id: req.request_id,
                    unprefilled_tokens: unprefilled,
                });
            }
            EngineRole::Prefill if unprefilled == 0 => {
                return Err(SchedulerError::DecodeRejectedOnPrefill {
                    request_id: req.request_id,
                });
            }
            _ => {}
        }

        self.known_ids.insert(req.request_id);
        self.waiting.push_back(req);
        Ok(())
    }

    /// Prepare the next minimal `StepDiff` into the currently free double-buffer slot (`SlotA` or `SlotB`).
    pub fn prepare_next_step(&mut self) -> Result<Option<StepDiff>, SchedulerError> {
        if self.config.role == EngineRole::Router {
            return Err(SchedulerError::UnsupportedRole(EngineRole::Router));
        }

        let slot = self.next_slot;
        if self.in_flight[slot.index()].is_some() {
            return Err(SchedulerError::SlotBusy(slot));
        }

        let mut added_requests = Vec::new();
        let mut active_updates = Vec::new();
        let mut handoff_ready = Vec::new();
        let mut scheduled_ids = Vec::new();
        let mut total_scheduled_tokens = 0usize;
        let mut token_budget = self.config.chunk_size.max(1);
        let removed_requests = std::mem::take(&mut self.pending_removals);

        // 1. Schedule existing active streams first (minimal diff: only new token(s) + newly appended pages).
        let active_len = self.active.len();
        for idx in 0..active_len {
            if self.active[idx].finished || self.active[idx].handoff_dispatched {
                continue;
            }
            if token_budget == 0 {
                break;
            }

            let phase = self.active[idx].phase;
            match phase {
                RequestPhase::Prefill => {
                    let start = self.active[idx].scheduled_prefill_tokens;
                    let remaining = self.active[idx].prompt_tokens.len().saturating_sub(start);
                    if remaining == 0 {
                        continue;
                    }
                    let chunk_len = remaining.min(token_budget);
                    let end = start + chunk_len;
                    let new_token_ids = self.active[idx].prompt_tokens[start..end].to_vec();

                    self.active[idx].scheduled_prefill_tokens = end;
                    self.active[idx].num_computed_tokens = end;
                    let newly_appended_page_ids = self.ensure_pages_for_stream(idx);
                    self.active[idx].pending_in_flight_steps += 1;

                    let req_id = self.active[idx].request_id;
                    let num_computed = self.active[idx].num_computed_tokens;
                    if end == self.active[idx].prompt_tokens.len() {
                        match self.config.role {
                            EngineRole::Prefill => {
                                self.active[idx].handoff_dispatched = true;
                                handoff_ready.push(req_id);
                            }
                            EngineRole::Hybrid => {
                                if self.active[idx].max_new_tokens == 0 {
                                    self.active[idx].finished = true;
                                } else {
                                    self.active[idx].phase = RequestPhase::Decode;
                                    self.active[idx].last_sampled_token =
                                        self.active[idx].prompt_tokens.last().copied();
                                }
                            }
                            EngineRole::Decode | EngineRole::Router => {}
                        }
                    }

                    active_updates.push(ActiveStreamDiff {
                        request_id: req_id,
                        phase: RequestPhase::Prefill,
                        new_token_ids,
                        uses_async_placeholder: false,
                        newly_appended_page_ids,
                        num_computed_tokens: num_computed,
                        dflash2_verify_tokens: 0,
                    });
                    scheduled_ids.push(req_id);
                    token_budget = token_budget.saturating_sub(chunk_len);
                    total_scheduled_tokens += chunk_len;
                }
                RequestPhase::Decode => {
                    if self.config.role == EngineRole::Prefill {
                        continue;
                    }
                    let uses_async_placeholder = self.active[idx].pending_in_flight_steps > 0;
                    let tok = if uses_async_placeholder {
                        ASYNC_PLACEHOLDER_TOKEN_ID
                    } else {
                        self.active[idx]
                            .last_sampled_token
                            .or_else(|| self.active[idx].prompt_tokens.last().copied())
                            .unwrap_or(ASYNC_PLACEHOLDER_TOKEN_ID)
                    };

                    self.active[idx].num_computed_tokens += 1;
                    let newly_appended_page_ids = self.ensure_pages_for_stream(idx);
                    self.active[idx].pending_in_flight_steps += 1;

                    let req_id = self.active[idx].request_id;
                    let num_computed = self.active[idx].num_computed_tokens;
                    active_updates.push(ActiveStreamDiff {
                        request_id: req_id,
                        phase: RequestPhase::Decode,
                        new_token_ids: vec![tok],
                        uses_async_placeholder,
                        newly_appended_page_ids,
                        num_computed_tokens: num_computed,
                        dflash2_verify_tokens: self.config.dflash2_block_size,
                    });
                    scheduled_ids.push(req_id);
                    token_budget = token_budget.saturating_sub(1);
                    total_scheduled_tokens += 1;
                }
            }
        }

        // 2. Admit waiting requests up to `max_concurrency` and remaining `token_budget`.
        while self.active.len() < self.config.max_concurrency && token_budget > 0 {
            let Some(req) = self.waiting.pop_front() else {
                break;
            };

            let req_id = req.request_id;
            let unprefilled = req.prompt_tokens.len().saturating_sub(req.prefilled_tokens);
            let ssm_slot_id = match req.ssm_slot_id {
                Some(existing) => {
                    if existing >= self.next_ssm_slot {
                        self.next_ssm_slot = existing + 1;
                    }
                    existing
                }
                None => self.alloc_ssm_slot(),
            };

            let mut page_ids = req.existing_page_ids;
            if let Some(&max_existing) = page_ids.iter().max()
                && max_existing >= self.next_page_id
            {
                self.next_page_id = max_existing + 1;
            }

            if unprefilled > 0 {
                let start = req.prefilled_tokens;
                let chunk_len = unprefilled.min(token_budget);
                let end = start + chunk_len;
                let initial_tokens = req.prompt_tokens[start..end].to_vec();

                let needed_pages = self.pages_for_tokens(end);
                while page_ids.len() < needed_pages {
                    page_ids.push(self.alloc_page());
                }

                let mut phase = RequestPhase::Prefill;
                let mut handoff_dispatched = false;
                let mut finished = false;
                let mut last_sampled_token = None;
                if end == req.prompt_tokens.len() {
                    match self.config.role {
                        EngineRole::Prefill => {
                            handoff_dispatched = true;
                            handoff_ready.push(req_id);
                        }
                        EngineRole::Hybrid => {
                            if req.max_new_tokens == 0 {
                                finished = true;
                            } else {
                                phase = RequestPhase::Decode;
                                last_sampled_token = req.prompt_tokens.last().copied();
                            }
                        }
                        EngineRole::Decode | EngineRole::Router => {}
                    }
                }

                added_requests.push(AddedRequest {
                    request_id: req_id,
                    phase: RequestPhase::Prefill,
                    initial_tokens,
                    initial_page_ids: page_ids.clone(),
                    num_computed_tokens: end,
                    ssm_slot_id,
                    dflash2_verify_tokens: 0,
                });

                self.active.push(ActiveStream {
                    request_id: req_id,
                    prompt_tokens: req.prompt_tokens,
                    max_new_tokens: req.max_new_tokens,
                    phase,
                    scheduled_prefill_tokens: end,
                    num_computed_tokens: end,
                    generated_tokens: 0,
                    last_sampled_token,
                    pending_in_flight_steps: 1,
                    page_ids,
                    ssm_slot_id,
                    handoff_dispatched,
                    finished,
                });

                scheduled_ids.push(req_id);
                token_budget = token_budget.saturating_sub(chunk_len);
                total_scheduled_tokens += chunk_len;
            } else {
                // Pure decode handoff admission (zero prefill stalls).
                let seed_token = *req.prompt_tokens.last().expect("non-empty prompt");
                let num_computed = req.prefilled_tokens + 1;
                let needed_pages = self.pages_for_tokens(num_computed);
                while page_ids.len() < needed_pages {
                    page_ids.push(self.alloc_page());
                }

                added_requests.push(AddedRequest {
                    request_id: req_id,
                    phase: RequestPhase::Decode,
                    initial_tokens: vec![seed_token],
                    initial_page_ids: page_ids.clone(),
                    num_computed_tokens: num_computed,
                    ssm_slot_id,
                    dflash2_verify_tokens: self.config.dflash2_block_size,
                });

                self.active.push(ActiveStream {
                    request_id: req_id,
                    prompt_tokens: req.prompt_tokens,
                    max_new_tokens: req.max_new_tokens,
                    phase: RequestPhase::Decode,
                    scheduled_prefill_tokens: req.prefilled_tokens,
                    num_computed_tokens: num_computed,
                    generated_tokens: 0,
                    last_sampled_token: Some(seed_token),
                    pending_in_flight_steps: 1,
                    page_ids,
                    ssm_slot_id,
                    handoff_dispatched: false,
                    finished: false,
                });

                scheduled_ids.push(req_id);
                token_budget = token_budget.saturating_sub(1);
                total_scheduled_tokens += 1;
            }
        }

        let diff = StepDiff {
            step_id: self.next_step_id,
            slot,
            role: self.config.role,
            added_requests,
            removed_requests,
            active_updates,
            handoff_ready: handoff_ready.clone(),
            total_scheduled_tokens,
        };

        if diff.is_empty() {
            return Ok(None);
        }

        self.in_flight[slot.index()] = Some(InFlightSlot {
            step_id: self.next_step_id,
            scheduled_ids,
            handoff_ids: handoff_ready,
        });
        self.next_step_id += 1;
        self.next_slot = slot.other();

        Ok(Some(diff))
    }

    /// Commit GPU execution output for a previously staged slot, freeing that slot for the next overlap cycle.
    pub fn commit_step_output(&mut self, output: BackendStepOutput) -> Result<(), SchedulerError> {
        let slot_idx = output.slot.index();
        let in_flight = self.in_flight[slot_idx].as_ref().ok_or(
            SchedulerError::UnknownInFlightStep {
                step_id: output.step_id,
                slot: output.slot,
            },
        )?;
        if in_flight.step_id != output.step_id {
            return Err(SchedulerError::UnknownInFlightStep {
                step_id: output.step_id,
                slot: output.slot,
            });
        }
        let in_flight = self.in_flight[slot_idx].take().expect("checked above");

        for req_id in &in_flight.scheduled_ids {
            if let Some(stream) = self.active.iter_mut().find(|s| s.request_id == *req_id) {
                stream.pending_in_flight_steps = stream.pending_in_flight_steps.saturating_sub(1);
            }
        }

        for sampled in &output.sampled_tokens {
            if let Some(stream) = self
                .active
                .iter_mut()
                .find(|s| s.request_id == sampled.request_id)
            {
                let accepted = sampled.token_ids.len();
                if let Some(&last_tok) = sampled.token_ids.last() {
                    stream.last_sampled_token = Some(last_tok);
                }
                if accepted > 1 {
                    // Account for additional tokens accepted by DFlash2 speculative block verification.
                    stream.num_computed_tokens += accepted - 1;
                }
                stream.generated_tokens += accepted;
                if sampled.finish_reason.is_some()
                    || stream.generated_tokens >= stream.max_new_tokens
                {
                    stream.finished = true;
                }
            }
        }

        for handoff_id in &in_flight.handoff_ids {
            if let Some(stream) = self.active.iter_mut().find(|s| s.request_id == *handoff_id) {
                stream.finished = true;
            }
        }

        // Reclaim completed streams and emit them in the next `StepDiff::removed_requests`.
        let mut idx = 0;
        while idx < self.active.len() {
            if self.active[idx].finished && self.active[idx].pending_in_flight_steps == 0 {
                let removed = self.active.remove(idx);
                self.known_ids.remove(&removed.request_id);
                self.free_pages.extend(removed.page_ids);
                self.free_ssm_slots.push(removed.ssm_slot_id);
                self.pending_removals.push(removed.request_id);
            } else {
                idx += 1;
            }
        }

        Ok(())
    }

    pub fn is_slot_in_flight(&self, slot: BufferSlot) -> bool {
        self.in_flight[slot.index()].is_some()
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    fn pages_for_tokens(&self, tokens: usize) -> usize {
        let page_size = self.config.page_size.max(1);
        tokens.div_ceil(page_size)
    }

    fn alloc_page(&mut self) -> PageId {
        if let Some(reused) = self.free_pages.pop() {
            reused
        } else {
            let id = self.next_page_id;
            self.next_page_id += 1;
            id
        }
    }

    fn alloc_ssm_slot(&mut self) -> u32 {
        if let Some(reused) = self.free_ssm_slots.pop() {
            reused
        } else {
            let id = self.next_ssm_slot;
            self.next_ssm_slot += 1;
            id
        }
    }

    fn ensure_pages_for_stream(&mut self, stream_idx: usize) -> Vec<PageId> {
        let needed = self.pages_for_tokens(self.active[stream_idx].num_computed_tokens);
        let current = self.active[stream_idx].page_ids.len();
        let mut newly_appended = Vec::new();
        for _ in current..needed {
            let page = self.alloc_page();
            self.active[stream_idx].page_ids.push(page);
            newly_appended.push(page);
        }
        newly_appended
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{FinishReason, SampledToken};

    #[test]
    fn chunked_prefill_splits_20000_tokens_into_8192_chunks_and_minimal_pages() {
        let mut sched = OverlapScheduler::new(SchedulerConfig {
            role: EngineRole::Prefill,
            chunk_size: 8_192,
            max_concurrency: 16,
            ..Default::default()
        });
        let prompt: Vec<TokenId> = (0..20_000).collect();
        sched
            .submit_request(SchedulerRequest::new_prompt(1, prompt, 64))
            .unwrap();

        // Step 1 on SlotA: first 8,192 tokens (512 pages of 16 tokens).
        let diff1 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff1.slot, BufferSlot::SlotA);
        assert_eq!(diff1.added_requests.len(), 1);
        assert_eq!(diff1.added_requests[0].initial_tokens.len(), 8_192);
        assert_eq!(diff1.added_requests[0].initial_page_ids.len(), 512);
        assert!(diff1.handoff_ready.is_empty());

        // Double-buffered overlap: while SlotA is STILL in-flight, SlotB prepares chunk 2 (8,192 tokens).
        assert!(sched.is_slot_in_flight(BufferSlot::SlotA));
        let diff2 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff2.slot, BufferSlot::SlotB);
        assert!(diff2.added_requests.is_empty());
        assert_eq!(diff2.active_updates.len(), 1);
        assert_eq!(diff2.active_updates[0].new_token_ids.len(), 8_192);
        assert_eq!(diff2.active_updates[0].newly_appended_page_ids.len(), 512);
        assert!(diff2.handoff_ready.is_empty());

        // Both slots busy -> third prepare must fail until SlotA commits.
        assert_eq!(
            sched.prepare_next_step().unwrap_err(),
            SchedulerError::SlotBusy(BufferSlot::SlotA)
        );

        // Commit SlotA, then prepare chunk 3 (remaining 3,616 tokens = 226 pages of 16 tokens) on SlotA.
        sched
            .commit_step_output(BackendStepOutput {
                step_id: diff1.step_id,
                slot: BufferSlot::SlotA,
                sampled_tokens: vec![],
                completed_prefills: vec![],
            })
            .unwrap();

        let diff3 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff3.slot, BufferSlot::SlotA);
        assert_eq!(diff3.active_updates.len(), 1);
        assert_eq!(diff3.active_updates[0].new_token_ids.len(), 3_616);
        assert_eq!(diff3.active_updates[0].newly_appended_page_ids.len(), 226);
        assert_eq!(diff3.handoff_ready, vec![1]);
    }

    #[test]
    fn decode_emits_minimal_step_diff_and_double_buffers_with_async_placeholder() {
        let mut sched = OverlapScheduler::new(SchedulerConfig {
            role: EngineRole::Decode,
            chunk_size: 8_192,
            max_concurrency: 16,
            page_size: 64,
            dflash2_block_size: 8,
            ..Default::default()
        });

        // Hand off a 10-token prefilled request occupying page 0.
        let req = SchedulerRequest::from_handoff(7, (100..110).collect(), 32, vec![0], 3);
        sched.submit_request(req).unwrap();

        // Step 1 on SlotA: admit request into decode batch with DFlash2 verification block size 8.
        let diff1 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff1.slot, BufferSlot::SlotA);
        assert_eq!(diff1.added_requests.len(), 1);
        assert_eq!(diff1.added_requests[0].dflash2_verify_tokens, 8);
        assert_eq!(diff1.added_requests[0].initial_page_ids, vec![0]);

        // Step 2 overlapped on SlotB while SlotA is still executing: emits async placeholder, 0 new pages.
        let diff2 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff2.slot, BufferSlot::SlotB);
        assert!(diff2.added_requests.is_empty());
        assert_eq!(diff2.active_updates.len(), 1);
        assert!(diff2.active_updates[0].uses_async_placeholder);
        assert_eq!(
            diff2.active_updates[0].new_token_ids,
            vec![ASYNC_PLACEHOLDER_TOKEN_ID]
        );
        assert!(diff2.active_updates[0].newly_appended_page_ids.is_empty());

        // Commit SlotA and SlotB with sampled tokens, then Step 3 emits ONLY the single new token ID.
        sched
            .commit_step_output(BackendStepOutput {
                step_id: diff1.step_id,
                slot: BufferSlot::SlotA,
                sampled_tokens: vec![SampledToken {
                    request_id: 7,
                    token_ids: vec![501],
                    finish_reason: None,
                }],
                completed_prefills: vec![],
            })
            .unwrap();
        sched
            .commit_step_output(BackendStepOutput {
                step_id: diff2.step_id,
                slot: BufferSlot::SlotB,
                sampled_tokens: vec![SampledToken {
                    request_id: 7,
                    token_ids: vec![502],
                    finish_reason: None,
                }],
                completed_prefills: vec![],
            })
            .unwrap();

        let diff3 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff3.slot, BufferSlot::SlotA);
        assert!(diff3.added_requests.is_empty());
        assert_eq!(diff3.active_updates.len(), 1);
        assert!(!diff3.active_updates[0].uses_async_placeholder);
        assert_eq!(diff3.active_updates[0].new_token_ids, vec![502]);
        assert!(diff3.active_updates[0].newly_appended_page_ids.is_empty());

        // Finish request and confirm removal diff is emitted cleanly.
        sched
            .commit_step_output(BackendStepOutput {
                step_id: diff3.step_id,
                slot: BufferSlot::SlotA,
                sampled_tokens: vec![SampledToken {
                    request_id: 7,
                    token_ids: vec![503],
                    finish_reason: Some(FinishReason::Stop),
                }],
                completed_prefills: vec![],
            })
            .unwrap();

        let diff4 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff4.removed_requests, vec![7]);
        assert!(diff4.active_updates.is_empty());
    }

    #[test]
    fn decode_role_rejects_unprefilled_requests_to_prevent_prefill_stalls() {
        let mut sched = OverlapScheduler::new(SchedulerConfig {
            role: EngineRole::Decode,
            ..Default::default()
        });
        let err = sched
            .submit_request(SchedulerRequest::new_prompt(42, vec![1, 2, 3, 4], 16))
            .unwrap_err();
        assert_eq!(
            err,
            SchedulerError::PrefillRejectedOnDecode {
                request_id: 42,
                unprefilled_tokens: 4,
            }
        );
    }

    #[test]
    fn decode_appends_only_new_page_when_crossing_page_boundary() {
        let mut sched = OverlapScheduler::new(SchedulerConfig {
            role: EngineRole::Decode,
            page_size: 4,
            ..Default::default()
        });
        // 3 tokens already in page 0; admission adds token #4 (still page 0), next step adds token #5 (appends page 1).
        let req = SchedulerRequest::from_handoff(9, vec![10, 11, 12], 8, vec![0], 0);
        sched.submit_request(req).unwrap();

        let diff1 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff1.added_requests[0].initial_page_ids, vec![0]);
        sched
            .commit_step_output(BackendStepOutput {
                step_id: diff1.step_id,
                slot: diff1.slot,
                sampled_tokens: vec![SampledToken {
                    request_id: 9,
                    token_ids: vec![77],
                    finish_reason: None,
                }],
                completed_prefills: vec![],
            })
            .unwrap();

        let diff2 = sched.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff2.active_updates[0].new_token_ids, vec![77]);
        assert_eq!(diff2.active_updates[0].newly_appended_page_ids, vec![1]);
    }

    #[test]
    fn prefill_role_rejects_decode_handoff_and_hybrid_enforces_max_concurrency() {
        let mut prefill = OverlapScheduler::new(SchedulerConfig {
            role: EngineRole::Prefill,
            ..Default::default()
        });
        let err = prefill
            .submit_request(SchedulerRequest::from_handoff(1, vec![1, 2], 4, vec![0], 0))
            .unwrap_err();
        assert_eq!(err, SchedulerError::DecodeRejectedOnPrefill { request_id: 1 });

        let mut hybrid = OverlapScheduler::new(SchedulerConfig {
            role: EngineRole::Hybrid,
            max_concurrency: 2,
            ..Default::default()
        });
        for id in 1..=3 {
            hybrid
                .submit_request(SchedulerRequest::new_prompt(id, vec![10, 11], 4))
                .unwrap();
        }
        let diff1 = hybrid.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff1.added_requests.len(), 2);
        assert_eq!(hybrid.active_count(), 2);
        assert_eq!(hybrid.waiting_count(), 1);

        // Commit prefill step; both streams transition to Decode on the next step.
        hybrid
            .commit_step_output(BackendStepOutput {
                step_id: diff1.step_id,
                slot: diff1.slot,
                sampled_tokens: vec![],
                completed_prefills: vec![],
            })
            .unwrap();
        let diff2 = hybrid.prepare_next_step().unwrap().unwrap();
        assert_eq!(diff2.active_updates.len(), 2);
        assert!(diff2.active_updates.iter().all(|u| u.phase == RequestPhase::Decode));
    }
}
