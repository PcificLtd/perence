use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::model_config::{ReasoningEffort, THINK_END_TOKEN_ID};
use serde::{Deserialize, Serialize};

use crate::cuda_backend::align_batch_for_fp4_tensor_core;
use crate::green_ctx_scheduler::{
    GreenCtxSchedulerBank, MixedDispatchMode, OverlapDecisionInputs, SmPartitionProfile,
};
use crate::l2_arena::{L2ArenaMode, L2ResidencyDirective, Pro6000L2ArenaPlanner};
use crate::moe_dispatch::select_graph_bucket;
use crate::mtp_speculator::MtpAdaptiveController;
use crate::{
    PRO6000_DEFAULT_POWER_LIMIT_W, PRO6000_L2_BYTES, PRO6000_MAX_PERSISTING_L2_BYTES,
    PRO6000_MIN_POWER_LIMIT_W, PRO6000_SM_COUNT,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LanePriority {
    Interactive,
    BatchLongContext,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub priority: LanePriority,
    pub reasoning_effort: ReasoningEffort,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlotPhase {
    Prefill,
    Decode,
    Finished,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveSlot {
    pub request_id: u64,
    pub priority: LanePriority,
    pub reasoning_effort: ReasoningEffort,
    pub prompt_tokens: Vec<u32>,
    pub prefilled_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub shared_prefix_tokens: usize,
    pub phase: SlotPhase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub max_concurrent_slots: usize,
    pub max_prefill_chunk_tokens: usize,
    pub max_context_tokens: usize,
    pub page_size_tokens: usize,
    pub l2_mode: L2ArenaMode,
    pub max_mtp_depth: usize,
}

impl SchedulerConfig {
    pub const fn default_pro6000() -> Self {
        Self {
            max_concurrent_slots: 64,
            max_prefill_chunk_tokens: 4_096,
            max_context_tokens: 1_048_576,
            page_size_tokens: 64,
            l2_mode: L2ArenaMode::GdpPlusLatentAndShared,
            max_mtp_depth: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepPlan {
    pub interactive_ids: Vec<u64>,
    pub decode_ids: Vec<u64>,
    pub prefill_id: Option<u64>,
    pub prefill_chunk_tokens: usize,
    pub graph_bucket: usize,
    pub mtp_draft_width: usize,
    pub dispatch_mode: MixedDispatchMode,
    pub active_sm_profile: SmPartitionProfile,
    pub l2_directive: L2ResidencyDirective,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoalescedPrefillBatch {
    pub slot_ids: Vec<u64>,
    pub raw_tokens: usize,
    pub aligned_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsyncPipelineTick {

    DecodeOnlyWhilePrefillInFlight {
        decode_ids: Vec<u64>,
        graph_bucket: usize,
        mtp_draft_width: usize,
    },

    DualStreamAsync {
        decode_ids: Vec<u64>,
        prefill_batch: CoalescedPrefillBatch,
        active_sm_profile: SmPartitionProfile,
    },

    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerMetrics {
    pub active_slots: usize,
    pub waiting_interactive: usize,
    pub waiting_batch: usize,
    pub total_admitted: u64,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub radix_cached_pages: usize,
}

#[derive(Debug, Clone)]
struct RadixNode {
    children: HashMap<Vec<u32>, RadixNode>,
    refcount: usize,
}

impl RadixNode {
    fn new() -> Self {
        Self {
            children: HashMap::new(),
            refcount: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixMatch {
    pub matched_tokens: usize,
    pub shared_pages: usize,
}

#[derive(Debug, Clone)]
pub struct RadixPrefixCache {
    page_size: usize,
    root: RadixNode,
    total_pages: usize,
}

impl RadixPrefixCache {
    pub fn new(page_size: usize) -> Self {
        Self {
            page_size: page_size.max(1),
            root: RadixNode::new(),
            total_pages: 0,
        }
    }

    pub fn insert(&mut self, tokens: &[u32], ref_delta: usize) {
        let mut cursor = &mut self.root;
        for chunk in tokens.chunks_exact(self.page_size) {
            let key = chunk.to_vec();
            let existed = cursor.children.contains_key(&key);
            if !existed {
                self.total_pages += 1;
            }
            cursor = cursor.children.entry(key).or_insert_with(RadixNode::new);
            cursor.refcount += ref_delta;
        }
    }

    pub fn longest_match(&self, tokens: &[u32]) -> PrefixMatch {
        let mut cursor = &self.root;
        let mut shared_pages = 0usize;
        for chunk in tokens.chunks_exact(self.page_size) {
            if let Some(next) = cursor.children.get(chunk) {
                shared_pages += 1;
                cursor = next;
            } else {
                break;
            }
        }
        PrefixMatch {
            matched_tokens: shared_pages * self.page_size,
            shared_pages,
        }
    }

    pub fn cached_pages(&self) -> usize {
        self.total_pages
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsPrefillDelta {
    pub reused_prefix_tokens: usize,
    pub rollback_tokens: usize,
    pub new_tokens_to_prefill: Vec<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct WsPrefillSession {
    committed_tokens: Vec<u32>,
}

impl WsPrefillSession {
    pub fn new() -> Self {
        Self {
            committed_tokens: Vec::new(),
        }
    }

    pub fn update_tokens(&mut self, latest_tokens: &[u32]) -> WsPrefillDelta {
        let lcp = self
            .committed_tokens
            .iter()
            .zip(latest_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let rollback_tokens = self.committed_tokens.len().saturating_sub(lcp);
        let new_tokens_to_prefill = latest_tokens[lcp..].to_vec();
        self.committed_tokens = latest_tokens.to_vec();
        WsPrefillDelta {
            reused_prefix_tokens: lcp,
            rollback_tokens,
            new_tokens_to_prefill,
        }
    }

    pub fn committed_len(&self) -> usize {
        self.committed_tokens.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ServerGpuSample {
    pub die_temp_c: u16,
    pub mem_temp_c: u16,
    pub power_draw_w: f64,
    pub power_limit_w: f64,
    pub thermal_throttle_active: bool,
    pub power_cap_throttle_active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ServerEcuRegime {
    FullPerformance,
    PowerCapTrim,
    ThermalProtect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerEcuDecision {
    pub regime: ServerEcuRegime,
    pub effective_power_limit_w: u16,
    pub max_mtp_depth: usize,
    pub max_prefill_chunk: usize,
    pub trim_host_page_cache: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Pro6000TelemetryEcu {
    pub default_power_limit_w: f64,
    pub thermal_warn_c: u16,
    pub thermal_throttle_c: u16,
}

impl Default for Pro6000TelemetryEcu {
    fn default() -> Self {
        Self {
            default_power_limit_w: PRO6000_DEFAULT_POWER_LIMIT_W,
            thermal_warn_c: 80,
            thermal_throttle_c: 85,
        }
    }
}

impl Pro6000TelemetryEcu {
    pub fn evaluate(&self, sample: &ServerGpuSample, base_mtp_depth: usize) -> ServerEcuDecision {
        let live_limit = if sample.power_limit_w > 0.0 {
            sample
                .power_limit_w
                .clamp(PRO6000_MIN_POWER_LIMIT_W, PRO6000_DEFAULT_POWER_LIMIT_W)
        } else {
            self.default_power_limit_w
        };

        if sample.thermal_throttle_active
            || sample.die_temp_c >= self.thermal_throttle_c
            || sample.mem_temp_c >= 92
        {
            return ServerEcuDecision {
                regime: ServerEcuRegime::ThermalProtect,
                effective_power_limit_w: live_limit as u16,
                max_mtp_depth: base_mtp_depth.min(2),
                max_prefill_chunk: 2_048,
                trim_host_page_cache: false,
            };
        }

        if sample.power_cap_throttle_active
            || sample.die_temp_c >= self.thermal_warn_c
            || sample.power_draw_w >= live_limit * 0.96
        {
            return ServerEcuDecision {
                regime: ServerEcuRegime::PowerCapTrim,
                effective_power_limit_w: live_limit as u16,
                max_mtp_depth: base_mtp_depth.min(3),
                max_prefill_chunk: 4_096,
                trim_host_page_cache: false,
            };
        }

        ServerEcuDecision {
            regime: ServerEcuRegime::FullPerformance,
            effective_power_limit_w: live_limit as u16,
            max_mtp_depth: base_mtp_depth.min(3),
            max_prefill_chunk: 8_192,
            trim_host_page_cache: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SlotMtpGovernor {
    max_depth: usize,
    active_depth: usize,
    ema_k: [f64; 3],
    plain_ms_per_tok: f64,
    ema_ms_per_tok: f64,
    cooldown_steps: usize,
}

impl SlotMtpGovernor {
    pub fn new(max_depth: usize) -> Self {
        let clamped = max_depth.min(3);
        Self {
            max_depth: clamped,
            active_depth: clamped,
            ema_k: [0.65, 0.45, 0.28],
            plain_ms_per_tok: 1.95,
            ema_ms_per_tok: 1.50,
            cooldown_steps: 0,
        }
    }

    pub const fn active_depth(&self) -> usize {
        self.active_depth
    }

    pub fn observe_round(
        &mut self,
        depth_used: usize,
        round_ms: f64,
        draft_accepted: &[bool],
        emitted_tokens: &[u32],
    ) {
        let crossed_think_end = emitted_tokens.contains(&THINK_END_TOKEN_ID);
        if depth_used == 0 {
            self.plain_ms_per_tok = 0.8 * self.plain_ms_per_tok + 0.2 * round_ms.max(0.1);
            if crossed_think_end {

                self.cooldown_steps = 0;
                self.active_depth = 1.min(self.max_depth);
                self.ema_k[0] = self.ema_k[0].max(0.50);
                return;
            }
            if self.cooldown_steps > 0 {
                self.cooldown_steps -= 1;
                if self.cooldown_steps == 0 && self.max_depth > 0 {
                    self.active_depth = 1;
                }
            }
            return;
        }

        let alpha = 0.30;
        for (pos, &ok) in draft_accepted.iter().enumerate().take(3) {
            let v = if ok { 1.0 } else { 0.0 };
            self.ema_k[pos] = (1.0 - alpha) * self.ema_k[pos] + alpha * v;
        }

        let committed = emitted_tokens.len().max(1) as f64;
        let step_ms_per_tok = round_ms / committed;
        self.ema_ms_per_tok = (1.0 - alpha) * self.ema_ms_per_tok + alpha * step_ms_per_tok;

        let mut allowed = self.max_depth;
        if self.ema_k[0] < 0.28 {
            allowed = 0;
        } else if self.ema_k[1] < 0.22 {
            allowed = allowed.min(1);
        } else if self.ema_k[2] < 0.18 {
            allowed = allowed.min(2);
        }

        if self.ema_ms_per_tok > self.plain_ms_per_tok * 1.03 {
            allowed = allowed.min(self.active_depth.saturating_sub(1));
        }

        if crossed_think_end {
            allowed = allowed.max(1.min(self.max_depth));
        } else if allowed > self.active_depth && self.ema_ms_per_tok < self.plain_ms_per_tok * 0.88
        {
            allowed = (self.active_depth + 1).min(allowed);
        }

        if allowed == 0 && self.active_depth > 0 {
            self.cooldown_steps = 16;
        }
        self.active_depth = allowed;
    }
}

#[derive(Debug)]
pub struct Pro6000Scheduler {
    config: SchedulerConfig,
    next_id: u64,
    active: BTreeMap<u64, ActiveSlot>,
    slot_mtp_guards: HashMap<u64, SlotMtpGovernor>,
    mtp_canary_tripped: bool,
    interactive_queue: VecDeque<AdmissionRequest>,
    batch_queue: VecDeque<AdmissionRequest>,
    radix: RadixPrefixCache,
    green_ctx: GreenCtxSchedulerBank,
    l2_arena: Pro6000L2ArenaPlanner,
    mtp_ctrl: MtpAdaptiveController,
    ecu: Pro6000TelemetryEcu,
    total_admitted: u64,
    total_completed: u64,
    total_cancelled: u64,
    total_prefix_lookups: u64,
    total_prefix_hits: u64,
}

impl Pro6000Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            radix: RadixPrefixCache::new(config.page_size_tokens),
            green_ctx: GreenCtxSchedulerBank::preallocate_for_sm_count(PRO6000_SM_COUNT),
            l2_arena: Pro6000L2ArenaPlanner::new(
                PRO6000_L2_BYTES,
                PRO6000_MAX_PERSISTING_L2_BYTES,
            ),
            mtp_ctrl: MtpAdaptiveController::new(config.max_mtp_depth),
            ecu: Pro6000TelemetryEcu::default(),
            config,
            next_id: 1,
            active: BTreeMap::new(),
            slot_mtp_guards: HashMap::new(),
            mtp_canary_tripped: false,
            interactive_queue: VecDeque::new(),
            batch_queue: VecDeque::new(),
            total_admitted: 0,
            total_completed: 0,
            total_cancelled: 0,
            total_prefix_lookups: 0,
            total_prefix_hits: 0,
        }
    }

    pub fn config(&self) -> SchedulerConfig {
        self.config
    }

    pub fn admit(&mut self, req: AdmissionRequest) -> Result<u64, String> {
        if req.prompt_tokens.is_empty() || req.prompt_tokens.len() > self.config.max_context_tokens
        {
            return Err(format!(
                "prompt length {} outside 1..={}",
                req.prompt_tokens.len(),
                self.config.max_context_tokens
            ));
        }

        if self.active.len() >= self.config.max_concurrent_slots {
            match req.priority {
                LanePriority::Interactive => self.interactive_queue.push_back(req),
                LanePriority::BatchLongContext => self.batch_queue.push_back(req),
            }
            return Err("scheduler at max_concurrent_slots; request queued".to_string());
        }

        Ok(self.activate_request(req))
    }

    fn activate_request(&mut self, req: AdmissionRequest) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let hit = self.radix.longest_match(&req.prompt_tokens);
        self.total_prefix_lookups += 1;
        if hit.matched_tokens > 0 {
            self.total_prefix_hits += 1;
        }
        self.radix.insert(&req.prompt_tokens, 1);
        let prefilled = hit.matched_tokens.min(req.prompt_tokens.len().saturating_sub(1));
        let slot = ActiveSlot {
            request_id: id,
            priority: req.priority,
            reasoning_effort: req.reasoning_effort,
            prompt_tokens: req.prompt_tokens,
            prefilled_tokens: prefilled,
            generated_tokens: Vec::new(),
            max_new_tokens: req.max_new_tokens,
            shared_prefix_tokens: prefilled,
            phase: SlotPhase::Prefill,
        };
        self.active.insert(id, slot);
        self.total_admitted += 1;
        id
    }

    pub fn cancel(&mut self, request_id: u64) -> bool {
        if let Some(slot) = self.active.remove(&request_id) {
            let _ = slot.phase;
            self.total_cancelled += 1;
            self.drain_queues();
            true
        } else {
            false
        }
    }

    fn drain_queues(&mut self) {
        while self.active.len() < self.config.max_concurrent_slots {
            if let Some(req) = self.interactive_queue.pop_front() {
                self.activate_request(req);
            } else if let Some(req) = self.batch_queue.pop_front() {
                self.activate_request(req);
            } else {
                break;
            }
        }
    }

    pub fn plan_next_step(&mut self) -> StepPlan {
        let mut interactive_ids = Vec::new();
        let mut decode_ids = Vec::new();
        let mut chosen_prefill: Option<(u64, usize)> = None;

        for (&id, slot) in &self.active {
            if slot.priority == LanePriority::Interactive {
                interactive_ids.push(id);
            }
            match slot.phase {
                SlotPhase::Decode => decode_ids.push(id),
                SlotPhase::Prefill => {
                    let remaining = slot.prompt_tokens.len().saturating_sub(slot.prefilled_tokens);
                    let should_take = match chosen_prefill {
                        None => true,
                        Some((prev_id, _)) => {
                            slot.priority == LanePriority::Interactive
                                && self.active[&prev_id].priority != LanePriority::Interactive
                        }
                    };
                    if should_take {
                        chosen_prefill = Some((id, remaining));
                    }
                }
                SlotPhase::Finished | SlotPhase::Cancelled => {}
            }
        }

        let (prefill_id, prefill_chunk_tokens) = match chosen_prefill {
            Some((id, rem)) => (Some(id), rem.min(self.config.max_prefill_chunk_tokens)),
            None => (None, 0),
        };

        let dispatch_mode = self.green_ctx.decide(OverlapDecisionInputs {
            active_decode_slots: decode_ids.len(),
            prefill_tokens: prefill_chunk_tokens,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        });

        let active_slots = decode_ids.len().max(1);
        let graph_bucket = select_graph_bucket(active_slots);
        let mtp_draft_width = self.effective_mtp_width(&decode_ids);
        let l2_directive = self.l2_arena.plan(self.config.l2_mode, active_slots, &[]);

        StepPlan {
            interactive_ids,
            decode_ids,
            prefill_id,
            prefill_chunk_tokens,
            graph_bucket,
            mtp_draft_width,
            dispatch_mode,
            active_sm_profile: self.green_ctx.active_profile,
            l2_directive,
        }
    }

    pub fn effective_mtp_width(&self, decode_ids: &[u64]) -> usize {
        if self.mtp_canary_tripped || decode_ids.is_empty() {
            return 0;
        }
        let batch_cap = self.mtp_ctrl.recommended_width(decode_ids.len());
        if batch_cap == 0 {
            return 0;
        }
        let slot_cap = decode_ids
            .iter()
            .filter_map(|id| self.slot_mtp_guards.get(id).map(SlotMtpGovernor::active_depth))
            .min()
            .unwrap_or(batch_cap);
        batch_cap.min(slot_cap)
    }

    pub fn observe_slot_mtp_round(
        &mut self,
        request_id: u64,
        depth_used: usize,
        round_ms: f64,
        draft_accepted: &[bool],
        emitted_tokens: &[u32],
    ) {
        let max_depth = self.config.max_mtp_depth;
        let guard = self
            .slot_mtp_guards
            .entry(request_id)
            .or_insert_with(|| SlotMtpGovernor::new(max_depth));
        guard.observe_round(depth_used, round_ms, draft_accepted, emitted_tokens);
    }

    pub fn record_mtp_canary_check(&mut self, expected_target_tok: u32, observed_mtp_tok: u32) {
        if expected_target_tok != observed_mtp_tok {
            self.mtp_canary_tripped = true;
        }
    }

    pub const fn is_mtp_canary_tripped(&self) -> bool {
        self.mtp_canary_tripped
    }

    pub fn apply_telemetry(&mut self, sample: &ServerGpuSample) -> ServerEcuDecision {
        let decision = self.ecu.evaluate(sample, self.config.max_mtp_depth);
        self.config.max_prefill_chunk_tokens = decision.max_prefill_chunk;
        decision
    }

    pub fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            active_slots: self.active.len(),
            waiting_interactive: self.interactive_queue.len(),
            waiting_batch: self.batch_queue.len(),
            total_admitted: self.total_admitted,
            total_completed: self.total_completed,
            total_cancelled: self.total_cancelled,
            radix_cached_pages: self.radix.cached_pages(),
        }
    }

    pub fn mark_slot_decoding(&mut self, request_id: u64) -> bool {
        if let Some(slot) = self.active.get_mut(&request_id) {
            slot.prefilled_tokens = slot.prompt_tokens.len();
            slot.phase = SlotPhase::Decode;
            true
        } else {
            false
        }
    }

    pub fn slot_shared_prefix_tokens(&self, request_id: u64) -> usize {
        self.active
            .get(&request_id)
            .map(|s| s.shared_prefix_tokens)
            .unwrap_or(0)
    }

    pub fn prefix_hit_rate(&self) -> f64 {
        if self.total_prefix_lookups == 0 {
            0.0
        } else {
            (self.total_prefix_hits as f64) / (self.total_prefix_lookups as f64)
        }
    }

    pub fn plan_coalesced_prefill_batch(&self) -> CoalescedPrefillBatch {
        let mut slot_ids = Vec::new();
        let mut raw_tokens = 0usize;
        let budget = self.config.max_prefill_chunk_tokens;

        for pass_interactive in [true, false] {
            for (&id, slot) in &self.active {
                if slot.phase != SlotPhase::Prefill {
                    continue;
                }
                let is_int = slot.priority == LanePriority::Interactive;
                if is_int != pass_interactive {
                    continue;
                }
                let rem = slot.prompt_tokens.len().saturating_sub(slot.prefilled_tokens);
                if rem == 0 {
                    continue;
                }
                let take = rem.min(budget.saturating_sub(raw_tokens));
                if take == 0 {
                    break;
                }
                slot_ids.push(id);
                raw_tokens += take;
                if raw_tokens >= budget {
                    break;
                }
            }
        }
        CoalescedPrefillBatch {
            slot_ids,
            raw_tokens,
            aligned_tokens: align_batch_for_fp4_tensor_core(raw_tokens),
        }
    }

    pub fn plan_async_pipeline_tick(&mut self, compute_stream_busy: bool) -> AsyncPipelineTick {
        let decode_ids: Vec<u64> = self
            .active
            .iter()
            .filter(|(_, s)| s.phase == SlotPhase::Decode)
            .map(|(&id, _)| id)
            .collect();
        let prefill_batch = self.plan_coalesced_prefill_batch();

        if decode_ids.is_empty() && prefill_batch.slot_ids.is_empty() {
            return AsyncPipelineTick::Idle;
        }

        let active_dec = decode_ids.len().max(1);
        let graph_bucket = select_graph_bucket(active_dec);
        let mtp_draft_width = self.effective_mtp_width(&decode_ids);

        if compute_stream_busy && !decode_ids.is_empty() {
            return AsyncPipelineTick::DecodeOnlyWhilePrefillInFlight {
                decode_ids,
                graph_bucket,
                mtp_draft_width,
            };
        }

        let _ = self.green_ctx.decide(OverlapDecisionInputs {
            active_decode_slots: decode_ids.len(),
            prefill_tokens: prefill_batch.aligned_tokens,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        });

        AsyncPipelineTick::DualStreamAsync {
            decode_ids,
            prefill_batch,
            active_sm_profile: self.green_ctx.active_profile,
        }
    }
}
