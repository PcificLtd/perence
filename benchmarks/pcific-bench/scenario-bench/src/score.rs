use crate::fixtures::{guard_response_schema, FixtureBank, FlowKind, GuardVerdict};
use crate::runner::{ObservedToolCall, RequestStatus, ScenarioEvent};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

pub const DEFAULT_REPEATS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HappyTargetsMs {
    pub studio_ms: f64,
    pub guard_ms: f64,
    pub ask_ms: f64,
}

impl Default for HappyTargetsMs {
    fn default() -> Self {
        Self {
            studio_ms: 8_000.0,
            guard_ms: 5_000.0,
            ask_ms: 6_000.0,
        }
    }
}

impl HappyTargetsMs {
    pub fn target_for(&self, flow: FlowKind) -> f64 {
        match flow {
            FlowKind::Studio => self.studio_ms,
            FlowKind::Guard => self.guard_ms,
            FlowKind::Ask => self.ask_ms,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DistributionStats {
    pub n: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
    pub iqr: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestScore {
    pub request_id: String,
    pub session_id: String,
    pub turn_index: usize,
    pub flow: FlowKind,
    pub case_id: String,
    pub completed: bool,
    pub cancelled: bool,
    pub is_error: bool,
    pub slow: bool,
    pub met_happy_target: bool,
    pub happy_target_ms: f64,
    pub queue_wait_ms: f64,
    pub ttft_ms: Option<f64>,
    pub ttft_after_thinking_ms: Option<f64>,
    pub e2e_ms: f64,
    pub output_tokens: usize,
    pub thinking_tokens: usize,
    pub output_tok_per_sec: f64,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionScore {
    pub session_id: String,
    pub flow: FlowKind,
    pub case_id: String,
    pub completed: bool,
    pub cancelled: bool,
    pub is_error: bool,
    pub turns_completed: usize,
    pub total_e2e_ms: f64,
    pub valid_json: Option<bool>,
    pub schema_valid_tool_calls: Option<bool>,
    pub batching_used: Option<bool>,
    pub clarifying_question_asked: Option<bool>,
    pub documents_requested: Option<bool>,
    pub guard_verdict_accurate: Option<bool>,
    pub context_preserved: Option<bool>,
    pub corrupted_by_other_cancel: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FlowSummary {
    pub requests_total: usize,
    pub requests_completed: usize,
    pub requests_cancelled: usize,
    pub slow_requests: usize,
    pub error_requests: usize,
    pub happy_target_ms: f64,
    pub happy_target_share: f64,
    pub ttft_ms: DistributionStats,
    pub ttft_after_thinking_ms: DistributionStats,
    pub e2e_ms: DistributionStats,
    pub output_tok_per_sec: DistributionStats,
    pub itl_p50_ms: DistributionStats,
    pub itl_p95_ms: DistributionStats,
    pub queue_wait_ms: DistributionStats,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CorrectnessSummary {
    pub valid_json_passed: usize,
    pub valid_json_total: usize,
    pub schema_valid_tools_passed: usize,
    pub schema_valid_tools_total: usize,
    pub batching_passed: usize,
    pub batching_total: usize,
    pub clarifying_question_passed: usize,
    pub clarifying_question_total: usize,
    pub documents_requested_passed: usize,
    pub documents_requested_total: usize,
    pub guard_verdict_passed: usize,
    pub guard_verdict_total: usize,
    pub followup_context_passed: usize,
    pub followup_context_total: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CancelSummary {
    pub cancels_attempted: usize,
    pub cancels_completed: usize,
    pub stop_latency_ms: DistributionStats,
    pub leaked_tokens_total: usize,
    pub other_sessions_corrupted: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepeatScore {
    pub repeat_index: usize,
    pub happy_targets_ms: HappyTargetsMs,
    pub requests: Vec<RequestScore>,
    pub sessions: Vec<SessionScore>,
    pub overall: FlowSummary,
    pub by_flow: BTreeMap<FlowKind, FlowSummary>,
    pub correctness: CorrectnessSummary,
    pub cancels: CancelSummary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateFlowDistributions {
    pub happy_target_ms: f64,
    pub happy_target_share: DistributionStats,
    pub ttft_p50_ms: DistributionStats,
    pub ttft_p95_ms: DistributionStats,
    pub ttft_after_thinking_p50_ms: DistributionStats,
    pub e2e_p50_ms: DistributionStats,
    pub e2e_p95_ms: DistributionStats,
    pub output_tok_per_sec_p50: DistributionStats,
    pub itl_p50_ms: DistributionStats,
    pub itl_p95_ms: DistributionStats,
    pub queue_wait_p50_ms: DistributionStats,
    pub slow_requests_total: usize,
    pub error_requests_total: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggregateScore {
    pub repeats: usize,
    pub overall: AggregateFlowDistributions,
    pub by_flow: BTreeMap<FlowKind, AggregateFlowDistributions>,
    pub valid_json_rate: DistributionStats,
    pub schema_valid_tool_rate: DistributionStats,
    pub batching_rate: DistributionStats,
    pub clarifying_question_rate: DistributionStats,
    pub documents_requested_rate: DistributionStats,
    pub guard_verdict_accuracy: DistributionStats,
    pub followup_context_rate: DistributionStats,
    pub cancel_stop_p50_ms: DistributionStats,
    pub cancel_leaked_tokens_total: usize,
    pub cancel_corrupted_sessions_total: usize,
}

fn guard_validator() -> &'static jsonschema::Validator {
    static VAL: OnceLock<jsonschema::Validator> = OnceLock::new();
    VAL.get_or_init(|| {
        let schema = guard_response_schema();
        jsonschema::validator_for(&schema).expect("guard schema must compile")
    })
}

fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 1.0);
    let pos = clamped * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn compute_distribution(values: &[f64]) -> DistributionStats {
    let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return DistributionStats::default();
    }
    clean.sort_by(|a, b| a.total_cmp(b));
    let n = clean.len();
    let mean = clean.iter().sum::<f64>() / (n as f64);
    let std_dev = if n > 1 {
        let var = clean
            .iter()
            .map(|v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / ((n - 1) as f64);
        var.sqrt()
    } else {
        0.0
    };
    let p25 = sorted_quantile(&clean, 0.25);
    let p50 = sorted_quantile(&clean, 0.50);
    let p75 = sorted_quantile(&clean, 0.75);
    let p95 = sorted_quantile(&clean, 0.95);
    DistributionStats {
        n,
        mean,
        std_dev,
        min: clean[0],
        p50,
        p95,
        max: clean[n - 1],
        iqr: (p75 - p25).max(0.0),
    }
}

fn summarize_flow(reqs: &[&RequestScore], happy_target_ms: f64) -> FlowSummary {
    let requests_total = reqs.len();
    let completed: Vec<&RequestScore> = reqs.iter().copied().filter(|r| r.completed).collect();
    let requests_completed = completed.len();
    let requests_cancelled = reqs.iter().filter(|r| r.cancelled).count();
    let slow_requests = completed.iter().filter(|r| r.slow).count();
    let error_requests = reqs.iter().filter(|r| r.is_error).count();
    let happy_met = completed.iter().filter(|r| r.met_happy_target).count();
    let happy_target_share = if requests_completed > 0 {
        (happy_met as f64) / (requests_completed as f64)
    } else {
        0.0
    };

    let ttft_vals: Vec<f64> = completed.iter().filter_map(|r| r.ttft_ms).collect();
    let ttft_after_vals: Vec<f64> = completed
        .iter()
        .filter_map(|r| r.ttft_after_thinking_ms)
        .collect();
    let e2e_vals: Vec<f64> = completed.iter().map(|r| r.e2e_ms).collect();
    let tps_vals: Vec<f64> = completed.iter().map(|r| r.output_tok_per_sec).collect();
    let itl_p50_vals: Vec<f64> = completed.iter().filter_map(|r| r.itl_p50_ms).collect();
    let itl_p95_vals: Vec<f64> = completed.iter().filter_map(|r| r.itl_p95_ms).collect();
    let queue_vals: Vec<f64> = completed.iter().map(|r| r.queue_wait_ms).collect();

    FlowSummary {
        requests_total,
        requests_completed,
        requests_cancelled,
        slow_requests,
        error_requests,
        happy_target_ms,
        happy_target_share,
        ttft_ms: compute_distribution(&ttft_vals),
        ttft_after_thinking_ms: compute_distribution(&ttft_after_vals),
        e2e_ms: compute_distribution(&e2e_vals),
        output_tok_per_sec: compute_distribution(&tps_vals),
        itl_p50_ms: compute_distribution(&itl_p50_vals),
        itl_p95_ms: compute_distribution(&itl_p95_vals),
        queue_wait_ms: compute_distribution(&queue_vals),
    }
}

fn parse_guard_verdict(val: &Value) -> Option<GuardVerdict> {
    match val.get("verdict").and_then(|v| v.as_str())? {
        "approve" => Some(GuardVerdict::Approve),
        "flag" => Some(GuardVerdict::Flag),
        "reject" => Some(GuardVerdict::Reject),
        _ => None,
    }
}

fn doc_keyword_in_text(doc: &str, lower_text: &str) -> bool {
    match doc {
        "receipt" => lower_text.contains("receipt") || lower_text.contains("proof of purchase"),
        "tracking_number" => lower_text.contains("tracking"),
        "damage_photo" => lower_text.contains("damage") || lower_text.contains("photo"),
        "packaging_photo" => lower_text.contains("packaging") || lower_text.contains("box"),
        "sizing_tag_photo" => lower_text.contains("tag") || lower_text.contains("size label"),
        other => lower_text.contains(other),
    }
}

struct SessionAccumulator {
    session_id: String,
    flow: FlowKind,
    case_id: String,
    completed: bool,
    cancelled: bool,
    is_error: bool,
    turns_completed: usize,
    corrupted_by_other_cancel: bool,
    req_e2e_ms: f64,
    texts_by_turn: Vec<(usize, String)>,
    all_tools: Vec<ObservedToolCall>,
}

pub fn score_event_log(
    events: &[ScenarioEvent],
    bank: &FixtureBank,
    targets: HappyTargetsMs,
    repeat_index: usize,
) -> RepeatScore {
    let mut requests = Vec::new();
    let mut session_map: BTreeMap<String, SessionAccumulator> = BTreeMap::new();
    let mut cancels_attempted = 0usize;
    let mut cancels_completed = 0usize;
    let mut cancel_stops = Vec::new();
    let mut leaked_tokens_total = 0usize;

    for ev in events {
        match ev {
            ScenarioEvent::CancelRequested { .. } => {
                cancels_attempted += 1;
            }
            ScenarioEvent::CancelCompleted {
                stop_latency_ms,
                leaked_tokens_after_cancel,
                ..
            } => {
                cancels_completed += 1;
                cancel_stops.push(*stop_latency_ms);
                leaked_tokens_total += *leaked_tokens_after_cancel;
            }
            ScenarioEvent::RequestCompleted {
                request_id,
                session_id,
                turn_index,
                flow,
                case_id,
                status,
                queue_wait_ms,
                ttft_ms,
                ttft_after_thinking_ms,
                e2e_ms,
                output_tokens,
                thinking_tokens,
                itl_ms_samples,
                visible_text,
                tool_calls,
                ..
            } => {
                let completed = *status == RequestStatus::Completed;
                let cancelled = *status == RequestStatus::Cancelled;
                let is_error = matches!(
                    status,
                    RequestStatus::HttpError
                        | RequestStatus::Timeout
                        | RequestStatus::TransportError
                );
                let target_ms = targets.target_for(*flow);
                let slow = completed && *e2e_ms > target_ms;
                let met_happy_target = completed && *e2e_ms <= target_ms;
                let output_tok_per_sec = if *e2e_ms > 0.0 && *output_tokens > 0 {
                    (*output_tokens as f64) / (*e2e_ms / 1000.0)
                } else {
                    0.0
                };
                let itl_dist = compute_distribution(itl_ms_samples);
                let (itl_p50_ms, itl_p95_ms) = if itl_dist.n > 0 {
                    (Some(itl_dist.p50), Some(itl_dist.p95))
                } else {
                    (None, None)
                };

                requests.push(RequestScore {
                    request_id: request_id.clone(),
                    session_id: session_id.clone(),
                    turn_index: *turn_index,
                    flow: *flow,
                    case_id: case_id.clone(),
                    completed,
                    cancelled,
                    is_error,
                    slow,
                    met_happy_target,
                    happy_target_ms: target_ms,
                    queue_wait_ms: *queue_wait_ms,
                    ttft_ms: *ttft_ms,
                    ttft_after_thinking_ms: *ttft_after_thinking_ms,
                    e2e_ms: *e2e_ms,
                    output_tokens: *output_tokens,
                    thinking_tokens: *thinking_tokens,
                    output_tok_per_sec,
                    itl_p50_ms,
                    itl_p95_ms,
                });

                let entry = session_map
                    .entry(session_id.clone())
                    .or_insert_with(|| SessionAccumulator {
                        session_id: session_id.clone(),
                        flow: *flow,
                        case_id: case_id.clone(),
                        completed,
                        cancelled,
                        is_error,
                        turns_completed: 0,
                        corrupted_by_other_cancel: false,
                        req_e2e_ms: 0.0,
                        texts_by_turn: Vec::new(),
                        all_tools: Vec::new(),
                    });
                entry.req_e2e_ms += *e2e_ms;
                if !visible_text.trim().is_empty() {
                    entry.texts_by_turn.push((*turn_index, visible_text.clone()));
                }
                entry.all_tools.extend(tool_calls.iter().cloned());
            }
            ScenarioEvent::SessionCompleted {
                session_id,
                flow,
                case_id,
                status,
                turns_completed,
                corrupted_by_other_cancel,
                ..
            } => {
                let completed = *status == RequestStatus::Completed;
                let cancelled = *status == RequestStatus::Cancelled;
                let is_error = matches!(
                    status,
                    RequestStatus::HttpError
                        | RequestStatus::Timeout
                        | RequestStatus::TransportError
                );
                let entry = session_map
                    .entry(session_id.clone())
                    .or_insert_with(|| SessionAccumulator {
                        session_id: session_id.clone(),
                        flow: *flow,
                        case_id: case_id.clone(),
                        completed,
                        cancelled,
                        is_error,
                        turns_completed: *turns_completed,
                        corrupted_by_other_cancel: *corrupted_by_other_cancel,
                        req_e2e_ms: 0.0,
                        texts_by_turn: Vec::new(),
                        all_tools: Vec::new(),
                    });
                entry.completed = completed;
                entry.cancelled = cancelled;
                entry.is_error = is_error;
                entry.turns_completed = *turns_completed;
                entry.corrupted_by_other_cancel = *corrupted_by_other_cancel;
            }
            _ => {}
        }
    }

    let mut correctness = CorrectnessSummary::default();
    let mut sessions = Vec::with_capacity(session_map.len());
    let mut other_sessions_corrupted = 0usize;

    for (_, mut acc) in session_map {
        acc.texts_by_turn.sort_by_key(|(t, _)| *t);
        if acc.corrupted_by_other_cancel {
            other_sessions_corrupted += 1;
        }

        let mut valid_json: Option<bool> = None;
        let mut schema_valid_tool_calls: Option<bool> = None;
        let mut batching_used: Option<bool> = None;
        let mut clarifying_question_asked: Option<bool> = None;
        let mut documents_requested: Option<bool> = None;
        let mut guard_verdict_accurate: Option<bool> = None;
        let mut context_preserved: Option<bool> = None;

        // Only evaluate quality checks on completed sessions (cancelled/error sessions are tracked separately).
        if acc.completed {
            if !acc.all_tools.is_empty() {
                let mut all_ok = true;
                for tc in &acc.all_tools {
                    correctness.schema_valid_tools_total += 1;
                    if tc.schema_valid {
                        correctness.schema_valid_tools_passed += 1;
                    } else {
                        all_ok = false;
                    }
                }
                schema_valid_tool_calls = Some(all_ok);
            }

            match acc.flow {
                FlowKind::Studio => {
                    if let Some(case) = bank.find_studio_case(&acc.case_id) {
                        if case.expect_batch_update {
                            correctness.batching_total += 1;
                            let max_batched = acc
                                .all_tools
                                .iter()
                                .filter(|tc| {
                                    tc.tool_name == "batch_update_listing" && tc.schema_valid
                                })
                                .filter_map(|tc| {
                                    tc.arguments
                                        .get("updates")
                                        .and_then(|u| u.as_object())
                                        .map(|m| m.len())
                                })
                                .max()
                                .unwrap_or(0);
                            let passed = max_batched >= case.min_batched_fields;
                            if passed {
                                correctness.batching_passed += 1;
                            }
                            batching_used = Some(passed);
                        }

                        if !case.missing_fields.is_empty() {
                            correctness.clarifying_question_total += 1;
                            let combined = acc
                                .texts_by_turn
                                .iter()
                                .map(|(_, t)| t.as_str())
                                .collect::<Vec<_>>()
                                .join("\n");
                            let lower = combined.to_ascii_lowercase();
                            let asked = combined.contains('?')
                                || case
                                    .expected_question_keywords
                                    .iter()
                                    .any(|kw| lower.contains(&kw.to_ascii_lowercase()));
                            if asked {
                                correctness.clarifying_question_passed += 1;
                            }
                            clarifying_question_asked = Some(asked);
                        }
                    }
                }
                FlowKind::Guard => {
                    if let Some(case) = bank.find_guard_case(&acc.case_id) {
                        correctness.valid_json_total += 1;
                        correctness.guard_verdict_total += 1;

                        let raw = acc
                            .texts_by_turn
                            .last()
                            .map(|(_, t)| t.trim())
                            .unwrap_or("");
                        let has_fence = raw.contains("```");
                        let parsed = if !has_fence {
                            serde_json::from_str::<Value>(raw).ok()
                        } else {
                            None
                        };
                        let is_valid = parsed
                            .as_ref()
                            .is_some_and(|v| guard_validator().is_valid(v));
                        if is_valid {
                            correctness.valid_json_passed += 1;
                        }
                        valid_json = Some(is_valid);

                        let verdict_ok = parsed
                            .as_ref()
                            .and_then(parse_guard_verdict)
                            .is_some_and(|v| case.expected_verdicts.contains(&v));
                        if verdict_ok {
                            correctness.guard_verdict_passed += 1;
                        }
                        guard_verdict_accurate = Some(verdict_ok);
                    }
                }
                FlowKind::Ask => {
                    if let Some(case) = bank.find_ask_case(&acc.case_id) {
                        if !case.required_documents.is_empty() {
                            correctness.documents_requested_total += 1;
                            let mut tool_docs: BTreeSet<String> = BTreeSet::new();
                            for tc in &acc.all_tools {
                                if tc.tool_name == "request_documents"
                                    && tc.schema_valid
                                    && let Some(arr) = tc
                                        .arguments
                                        .get("requested_documents")
                                        .and_then(|v| v.as_array())
                                {
                                    for d in arr {
                                        if let Some(s) = d.as_str() {
                                            tool_docs.insert(s.to_string());
                                        }
                                    }
                                }
                            }
                            let first_turn_lower = acc
                                .texts_by_turn
                                .first()
                                .map(|(_, t)| t.to_ascii_lowercase())
                                .unwrap_or_default();

                            let all_requested = case.required_documents.iter().all(|req| {
                                tool_docs.contains(req) || doc_keyword_in_text(req, &first_turn_lower)
                            });
                            if all_requested {
                                correctness.documents_requested_passed += 1;
                            }
                            documents_requested = Some(all_requested);
                        }

                        if acc.texts_by_turn.len() >= 2 && !case.context_anchor_terms.is_empty() {
                            correctness.followup_context_total += 1;
                            let last_lower = acc
                                .texts_by_turn
                                .last()
                                .map(|(_, t)| t.to_ascii_lowercase())
                                .unwrap_or_default();
                            let kept = case
                                .context_anchor_terms
                                .iter()
                                .any(|term| last_lower.contains(&term.to_ascii_lowercase()));
                            if kept {
                                correctness.followup_context_passed += 1;
                            }
                            context_preserved = Some(kept);
                        }
                    }
                }
            }
        }

        sessions.push(SessionScore {
            session_id: acc.session_id,
            flow: acc.flow,
            case_id: acc.case_id,
            completed: acc.completed,
            cancelled: acc.cancelled,
            is_error: acc.is_error,
            turns_completed: acc.turns_completed,
            total_e2e_ms: acc.req_e2e_ms,
            valid_json,
            schema_valid_tool_calls,
            batching_used,
            clarifying_question_asked,
            documents_requested,
            guard_verdict_accurate,
            context_preserved,
            corrupted_by_other_cancel: acc.corrupted_by_other_cancel,
        });
    }

    let all_refs: Vec<&RequestScore> = requests.iter().collect();
    let overall_target =
        (targets.studio_ms + targets.guard_ms + targets.ask_ms) / 3.0;
    let overall = summarize_flow(&all_refs, overall_target);

    let mut by_flow = BTreeMap::new();
    for flow in [FlowKind::Studio, FlowKind::Guard, FlowKind::Ask] {
        let subset: Vec<&RequestScore> = requests.iter().filter(|r| r.flow == flow).collect();
        by_flow.insert(flow, summarize_flow(&subset, targets.target_for(flow)));
    }

    let cancels = CancelSummary {
        cancels_attempted,
        cancels_completed,
        stop_latency_ms: compute_distribution(&cancel_stops),
        leaked_tokens_total,
        other_sessions_corrupted,
    };

    RepeatScore {
        repeat_index,
        happy_targets_ms: targets,
        requests,
        sessions,
        overall,
        by_flow,
        correctness,
        cancels,
    }
}

fn rate_opt(passed: usize, total: usize) -> Option<f64> {
    if total > 0 {
        Some((passed as f64) / (total as f64))
    } else {
        None
    }
}

fn aggregate_flow_slice(summaries: &[&FlowSummary]) -> AggregateFlowDistributions {
    let happy_target_ms = summaries.first().map(|s| s.happy_target_ms).unwrap_or(0.0);
    let happy_shares: Vec<f64> = summaries
        .iter()
        .filter(|s| s.requests_completed > 0)
        .map(|s| s.happy_target_share)
        .collect();
    let ttft_p50: Vec<f64> = summaries
        .iter()
        .filter(|s| s.ttft_ms.n > 0)
        .map(|s| s.ttft_ms.p50)
        .collect();
    let ttft_p95: Vec<f64> = summaries
        .iter()
        .filter(|s| s.ttft_ms.n > 0)
        .map(|s| s.ttft_ms.p95)
        .collect();
    let ttft_after_p50: Vec<f64> = summaries
        .iter()
        .filter(|s| s.ttft_after_thinking_ms.n > 0)
        .map(|s| s.ttft_after_thinking_ms.p50)
        .collect();
    let e2e_p50: Vec<f64> = summaries
        .iter()
        .filter(|s| s.e2e_ms.n > 0)
        .map(|s| s.e2e_ms.p50)
        .collect();
    let e2e_p95: Vec<f64> = summaries
        .iter()
        .filter(|s| s.e2e_ms.n > 0)
        .map(|s| s.e2e_ms.p95)
        .collect();
    let tps_p50: Vec<f64> = summaries
        .iter()
        .filter(|s| s.output_tok_per_sec.n > 0)
        .map(|s| s.output_tok_per_sec.p50)
        .collect();
    let itl_p50: Vec<f64> = summaries
        .iter()
        .filter(|s| s.itl_p50_ms.n > 0)
        .map(|s| s.itl_p50_ms.p50)
        .collect();
    let itl_p95: Vec<f64> = summaries
        .iter()
        .filter(|s| s.itl_p95_ms.n > 0)
        .map(|s| s.itl_p95_ms.p95)
        .collect();
    let queue_p50: Vec<f64> = summaries
        .iter()
        .filter(|s| s.queue_wait_ms.n > 0)
        .map(|s| s.queue_wait_ms.p50)
        .collect();

    AggregateFlowDistributions {
        happy_target_ms,
        happy_target_share: compute_distribution(&happy_shares),
        ttft_p50_ms: compute_distribution(&ttft_p50),
        ttft_p95_ms: compute_distribution(&ttft_p95),
        ttft_after_thinking_p50_ms: compute_distribution(&ttft_after_p50),
        e2e_p50_ms: compute_distribution(&e2e_p50),
        e2e_p95_ms: compute_distribution(&e2e_p95),
        output_tok_per_sec_p50: compute_distribution(&tps_p50),
        itl_p50_ms: compute_distribution(&itl_p50),
        itl_p95_ms: compute_distribution(&itl_p95),
        queue_wait_p50_ms: compute_distribution(&queue_p50),
        slow_requests_total: summaries.iter().map(|s| s.slow_requests).sum(),
        error_requests_total: summaries.iter().map(|s| s.error_requests).sum(),
    }
}

pub fn aggregate_repeats(repeats: &[RepeatScore]) -> AggregateScore {
    let overall_slice: Vec<&FlowSummary> = repeats.iter().map(|r| &r.overall).collect();
    let overall = aggregate_flow_slice(&overall_slice);

    let mut by_flow = BTreeMap::new();
    for flow in [FlowKind::Studio, FlowKind::Guard, FlowKind::Ask] {
        let slice: Vec<&FlowSummary> = repeats
            .iter()
            .filter_map(|r| r.by_flow.get(&flow))
            .collect();
        by_flow.insert(flow, aggregate_flow_slice(&slice));
    }

    let valid_json: Vec<f64> = repeats
        .iter()
        .filter_map(|r| rate_opt(r.correctness.valid_json_passed, r.correctness.valid_json_total))
        .collect();
    let schema_tools: Vec<f64> = repeats
        .iter()
        .filter_map(|r| {
            rate_opt(
                r.correctness.schema_valid_tools_passed,
                r.correctness.schema_valid_tools_total,
            )
        })
        .collect();
    let batching: Vec<f64> = repeats
        .iter()
        .filter_map(|r| rate_opt(r.correctness.batching_passed, r.correctness.batching_total))
        .collect();
    let clarify: Vec<f64> = repeats
        .iter()
        .filter_map(|r| {
            rate_opt(
                r.correctness.clarifying_question_passed,
                r.correctness.clarifying_question_total,
            )
        })
        .collect();
    let docs: Vec<f64> = repeats
        .iter()
        .filter_map(|r| {
            rate_opt(
                r.correctness.documents_requested_passed,
                r.correctness.documents_requested_total,
            )
        })
        .collect();
    let guard_acc: Vec<f64> = repeats
        .iter()
        .filter_map(|r| {
            rate_opt(
                r.correctness.guard_verdict_passed,
                r.correctness.guard_verdict_total,
            )
        })
        .collect();
    let followup: Vec<f64> = repeats
        .iter()
        .filter_map(|r| {
            rate_opt(
                r.correctness.followup_context_passed,
                r.correctness.followup_context_total,
            )
        })
        .collect();
    let cancel_stops: Vec<f64> = repeats
        .iter()
        .filter(|r| r.cancels.stop_latency_ms.n > 0)
        .map(|r| r.cancels.stop_latency_ms.p50)
        .collect();

    AggregateScore {
        repeats: repeats.len(),
        overall,
        by_flow,
        valid_json_rate: compute_distribution(&valid_json),
        schema_valid_tool_rate: compute_distribution(&schema_tools),
        batching_rate: compute_distribution(&batching),
        clarifying_question_rate: compute_distribution(&clarify),
        documents_requested_rate: compute_distribution(&docs),
        guard_verdict_accuracy: compute_distribution(&guard_acc),
        followup_context_rate: compute_distribution(&followup),
        cancel_stop_p50_ms: compute_distribution(&cancel_stops),
        cancel_leaked_tokens_total: repeats.iter().map(|r| r.cancels.leaked_tokens_total).sum(),
        cancel_corrupted_sessions_total: repeats
            .iter()
            .map(|r| r.cancels.other_sessions_corrupted)
            .sum(),
    }
}
