use crate::adapter::{
    CancelMode, OpenAiHttpAdapter, PerenceHeaders, RealtimeConnectOutcome, RealtimeDialect,
    RealtimeTextAdapter, RealtimeTurnOutcome, SendOptions,
};
use crate::config::{
    h1_prefix_lengths, h3_concurrency_ladder, parse_reasoning_effort_override, CategoryId,
    CostModel, Lane, PowerSource, Profile, ReasoningEffort,
};
use crate::metrics::{
    append_ledger_entry_with_all_digests, compute_power_attribution, empirical_quantile,
    normalized_jain_index, sha256_file_hex, ArtifactDigests, PowerAttribution, RequestOutcome,
    RequestRecord, WaveSummary,
};
use crate::parity::{
    capture_local_parity_snapshot, diff_parity_snapshots, single_host_parity_report,
    ParityCaptureOptions, ParityCheckPolicy, RuntimeParitySnapshot, DEFAULT_MAX_PARITY_AGE_SECS,
    DEFAULT_MAX_TEMP_DELTA_C,
};
use crate::telemetry::{
    poll_ecu_if_allowed, raise_nofile_limit, read_mem_available_mib, redact_string,
    write_thermal_telemetry_csv, NvmlProbe, TelemetryMonitor,
};
use crate::validators::execute_mock_tool;
use crate::workloads::{
    disjoint_item_id, generate_corpus_manifest, generate_h1_prefix_item, generate_item,
    generate_n128k_item, DeterministicRng, WorkloadItem,
};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::process::Command as TokioCommand;
use tokio::task::JoinHandle;

pub const CLIENT_LAG_MAX_P99_MS: f64 = 5.0;

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub base_url: String,
    pub model: String,
    pub engine_label: String,
    pub profile: Profile,
    pub lane: Lane,
    pub seed: u64,
    pub is_holdout: bool,
    pub include_vision: bool,
    pub soak_mins: Option<u64>,
    pub ws_path: Option<String>,
    pub ws_subprotocol: Option<String>,
    pub boot_cmd: Option<String>,
    pub scenarios: Vec<String>,
    pub out_dir: PathBuf,
    pub parity_peer: Option<PathBuf>,
    pub weights_dir: Option<PathBuf>,
    pub weights_hash: Option<String>,
    pub tokenizer_hash: Option<String>,
    pub quantization: String,
    pub reasoning_effort: Option<String>,
    pub idle_baseline_secs: u64,
    pub max_temp_delta_c: f64,
    pub max_parity_age_secs: u64,
    pub allowed_server_pids: Vec<u32>,
    pub telemetry_interval_ms: u64,
    pub room_temp_c: Option<f64>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8000".to_string(),
            model: "Qwen4-35B-A3B-NVFP4".to_string(),
            engine_label: "engine-a".to_string(),
            profile: Profile::Quick,
            lane: Lane::DefaultNeutral,
            seed: crate::config::PUBLIC_SEED,
            is_holdout: false,
            include_vision: true,
            soak_mins: None,
            ws_path: None,
            ws_subprotocol: None,
            boot_cmd: None,
            scenarios: Vec::new(),
            out_dir: PathBuf::from("runs"),
            parity_peer: None,
            weights_dir: None,
            weights_hash: None,
            tokenizer_hash: None,
            quantization: "NVFP4".to_string(),
            reasoning_effort: None,
            idle_baseline_secs: 0,
            max_temp_delta_c: DEFAULT_MAX_TEMP_DELTA_C,
            max_parity_age_secs: DEFAULT_MAX_PARITY_AGE_SECS,
            allowed_server_pids: Vec::new(),
            telemetry_interval_ms: 1000,
            room_temp_c: None,
        }
    }
}

fn apply_effort_override(
    mut item: WorkloadItem,
    override_effort: Option<ReasoningEffort>,
) -> WorkloadItem {
    if let Some(eff) = override_effort {
        item.template.reasoning_effort = eff;
    }
    item
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LagReport {
    pub canary_samples: usize,
    pub canary_lag_p99_ms: f64,
    pub dispatch_lag_p99_ms: f64,
    pub valid: bool,
    pub invalid_reason: Option<String>,
}

/// 1 ms periodic wakeup canary that detects client-side Tokio/OS scheduling stalls.
pub struct LagMonitor {
    stop: Arc<AtomicBool>,
    lags_ns: Arc<Mutex<Vec<u64>>>,
    handle: JoinHandle<()>,
}

impl LagMonitor {
    pub fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let lags_ns = Arc::new(Mutex::new(Vec::with_capacity(1024)));
        let stop_c = Arc::clone(&stop);
        let lags_c = Arc::clone(&lags_ns);

        let handle = tokio::spawn(async move {
            let mut expected = Instant::now() + Duration::from_millis(1);
            while !stop_c.load(Ordering::Relaxed) {
                tokio::time::sleep_until(tokio::time::Instant::from_std(expected)).await;
                let actual = Instant::now();
                let lag = actual.saturating_duration_since(expected).as_nanos() as u64;
                if let Ok(mut guard) = lags_c.lock() {
                    guard.push(lag);
                }
                expected = actual + Duration::from_millis(1);
            }
        });

        Self {
            stop,
            lags_ns,
            handle,
        }
    }

    pub async fn stop_and_summarize(self, dispatch_lags_ns: &[u64]) -> LagReport {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.handle.await;

        let mut canary_ms: Vec<f64> = self
            .lags_ns
            .lock()
            .map(|v| v.iter().map(|&ns| (ns as f64) / 1_000_000.0).collect())
            .unwrap_or_default();
        canary_ms.sort_by(|a, b| a.total_cmp(b));
        let canary_lag_p99_ms = if canary_ms.is_empty() {
            0.0
        } else {
            empirical_quantile(&canary_ms, 0.99)
        };

        let mut disp_ms: Vec<f64> = dispatch_lags_ns
            .iter()
            .map(|&ns| (ns as f64) / 1_000_000.0)
            .collect();
        disp_ms.sort_by(|a, b| a.total_cmp(b));
        let dispatch_lag_p99_ms = if disp_ms.is_empty() {
            0.0
        } else {
            empirical_quantile(&disp_ms, 0.99)
        };

        let max_lag = canary_lag_p99_ms.max(dispatch_lag_p99_ms);
        let valid = max_lag <= CLIENT_LAG_MAX_P99_MS;
        let invalid_reason = if valid {
            None
        } else {
            Some("CLIENT_SCHEDULING_LAG_EXCEEDED".to_string())
        };

        LagReport {
            canary_samples: canary_ms.len(),
            canary_lag_p99_ms,
            dispatch_lag_p99_ms,
            valid,
            invalid_reason,
        }
    }
}

/// Deterministic Poisson (CV = 1.0) open-loop arrival schedule in nanoseconds from wave start.
pub fn generate_poisson_schedule(lambda_req_s: f64, duration_s: f64, seed: u64) -> Vec<u64> {
    generate_poisson_schedule_min_n(lambda_req_s, duration_s, 0, seed)
}

/// True Poisson process generator guaranteeing at least `min_n` arrivals by continuing exponential
/// inter-arrival draws `-ln(u) / lambda` (NEVER falling back to uniform fixed spacing).
pub fn generate_poisson_schedule_min_n(
    lambda_req_s: f64,
    min_duration_s: f64,
    min_n: usize,
    seed: u64,
) -> Vec<u64> {
    if lambda_req_s <= 0.0 || (min_duration_s <= 0.0 && min_n == 0) {
        return Vec::new();
    }
    let mut rng = DeterministicRng::from_domain(seed, "poisson_schedule", 0);
    let mut t_s = 0.0f64;
    let mut out = Vec::with_capacity(min_n.max(16));
    while t_s < min_duration_s || out.len() < min_n {
        let u = rng.gen_f64_unit().max(1e-12);
        let dt = -u.ln() / lambda_req_s;
        t_s += dt;
        if t_s < min_duration_s || out.len() < min_n {
            out.push((t_s * 1e9) as u64);
        }
    }
    out
}

fn sample_standard_normal(rng: &mut DeterministicRng) -> f64 {
    let u1 = rng.gen_f64_unit().max(1e-12);
    let u2 = rng.gen_f64_unit();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn sample_gamma_unit(rng: &mut DeterministicRng, shape: f64) -> f64 {
    if shape < 1.0 {
        let u = rng.gen_f64_unit().max(1e-12);
        return sample_gamma_unit(rng, shape + 1.0) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = sample_standard_normal(rng);
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = rng.gen_f64_unit().max(1e-12);
        if u < 1.0 - 0.0331 * (x * x) * (x * x) {
            return d * v3;
        }
        if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
}

/// Deterministic bursty Gamma (k = 0.31, CV ~= 1.80) open-loop arrival schedule in nanoseconds.
pub fn generate_gamma_bursty_schedule(lambda_req_s: f64, duration_s: f64, seed: u64) -> Vec<u64> {
    generate_gamma_bursty_schedule_min_n(lambda_req_s, duration_s, 0, seed)
}

pub fn generate_gamma_bursty_schedule_min_n(
    lambda_req_s: f64,
    min_duration_s: f64,
    min_n: usize,
    seed: u64,
) -> Vec<u64> {
    if lambda_req_s <= 0.0 || (min_duration_s <= 0.0 && min_n == 0) {
        return Vec::new();
    }
    const SHAPE_K: f64 = 0.31;
    let scale_theta = 1.0 / (lambda_req_s * SHAPE_K);
    let mut rng = DeterministicRng::from_domain(seed, "gamma_schedule", 0);
    let mut t_s = 0.0f64;
    let mut out = Vec::with_capacity(min_n.max(16));
    while t_s < min_duration_s || out.len() < min_n {
        let dt = sample_gamma_unit(&mut rng, SHAPE_K) * scale_theta;
        t_s += dt;
        if t_s < min_duration_s || out.len() < min_n {
            out.push((t_s * 1e9) as u64);
        }
    }
    out
}

/// Concurrent open-loop wave driver (zero coordinated omission):
/// Sleeps to each `t_scheduled_ns`, measures dispatch lag ONLY on task dispatch, spawns each
/// request in its own concurrent Tokio task (never awaiting previous request completion),
/// and joins all handles after the arrival window ends.
pub async fn run_open_loop_wave(
    adapter: &OpenAiHttpAdapter,
    items: Vec<WorkloadItem>,
    schedule_rel_ns: &[u64],
    run_start: Instant,
) -> Result<(Vec<RequestRecord>, Vec<u64>)> {
    let wave_start = Instant::now();
    let wave_base_ns = run_start.elapsed().as_nanos() as u64;
    let mut handles = Vec::with_capacity(items.len());
    let mut dispatch_lags_ns = Vec::with_capacity(items.len());

    for (item, &rel_ns) in items.into_iter().zip(schedule_rel_ns.iter()) {
        let target_instant = wave_start + Duration::from_nanos(rel_ns);
        let now = Instant::now();
        if target_instant > now {
            tokio::time::sleep_until(tokio::time::Instant::from_std(target_instant)).await;
        }
        let actual_instant = Instant::now();
        let dispatch_lag_ns = actual_instant
            .saturating_duration_since(target_instant)
            .as_nanos() as u64;
        dispatch_lags_ns.push(dispatch_lag_ns);

        let t_scheduled_ns = wave_base_ns + rel_ns;
        let ad = adapter.clone();
        handles.push(tokio::spawn(async move {
            ad.send_item(&item, run_start, t_scheduled_ns, CancelMode::None, None)
                .await
        }));
    }

    let mut records = Vec::with_capacity(handles.len());
    for h in handles {
        records.push(h.await??);
    }
    Ok((records, dispatch_lags_ns))
}

/// Validates an intermediate multi-turn reply (must be non-empty, coherent text of >= 3 words).
fn validate_intermediate_turn(rec: &mut RequestRecord, visible_text: &str) {
    if rec.outcome != RequestOutcome::OkValid {
        return;
    }
    let words = visible_text.split_whitespace().count();
    if words < 3 {
        rec.outcome = RequestOutcome::OkValidationFailed;
        rec.validation_errors
            .push(format!("intermediate multi-turn reply too short ({words} words)"));
    }
}

/// Validates a post-tool-call grounded reply (must be non-empty and reference at least one tool return value or SKU).
fn validate_post_tool_reply(
    rec: &mut RequestRecord,
    visible_text: &str,
    expected_grounding_hints: &[String],
) {
    if rec.outcome != RequestOutcome::OkValid {
        return;
    }
    let words = visible_text.split_whitespace().count();
    if words < 4 {
        rec.outcome = RequestOutcome::OkValidationFailed;
        rec.validation_errors
            .push(format!("post-tool final reply too short ({words} words)"));
        return;
    }
    if !expected_grounding_hints.is_empty()
        && !expected_grounding_hints
            .iter()
            .any(|h| visible_text.to_ascii_lowercase().contains(&h.to_ascii_lowercase()))
    {
        rec.outcome = RequestOutcome::OkValidationFailed;
        rec.validation_errors.push(format!(
            "post-tool reply did not reference any returned tool values ({expected_grounding_hints:?})"
        ));
    }
}

/// Executes a real-output multi-turn session:
/// - Never sends scripted assistant replies and never resends `reasoning_content`.
/// - Validates BOTH intermediate turns (structural coherence) AND final turns (recall / tool grounding).
/// - On Category 6 (`tool_calls`), executes deterministic in-process mock tools and appends
///   `role: "tool"` messages before requesting and validating the grounded final assistant response.
pub async fn run_multiturn_session(
    adapter: &OpenAiHttpAdapter,
    item: &WorkloadItem,
    run_start: Instant,
    session_id: String,
    perence_headers: Option<&PerenceHeaders>,
) -> Result<Vec<RequestRecord>> {
    let mut messages = vec![
        serde_json::json!({ "role": "system", "content": item.system_prompt }),
        serde_json::json!({ "role": "user", "content": item.user_prompt }),
    ];
    let mut records = Vec::new();
    let has_followups = !item.follow_up_turns.is_empty();

    let (mut r0, visible0, tools0) = adapter
        .send_item_returning_details(
            item,
            run_start,
            SendOptions {
                custom_messages: Some(messages.clone()),
                perence_headers,
                turn_index: 0,
                session_id: Some(session_id.clone()),
                skip_validation: has_followups,
                ..SendOptions::default()
            },
        )
        .await?;
    if has_followups {
        validate_intermediate_turn(&mut r0, &visible0);
    }
    records.push(r0);

    // Category 6 tool execution round when model returns tool_calls
    if !tools0.is_empty() {
        let assistant_tool_calls: Vec<serde_json::Value> = tools0
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": c.arguments_raw
                    }
                })
            })
            .collect();
        messages.push(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": assistant_tool_calls
        }));
        let mut grounding_hints = Vec::new();
        for call in &tools0 {
            let parsed_args: serde_json::Value =
                serde_json::from_str(&call.arguments_raw).unwrap_or_else(|_| serde_json::json!({}));
            let tool_out = execute_mock_tool(&call.name, &parsed_args);
            if let Some(sku) = tool_out.get("sku").and_then(|v| v.as_str()) {
                grounding_hints.push(sku.to_string());
            }
            if let Some(units) = tool_out.get("available_units").and_then(|v| v.as_u64()) {
                grounding_hints.push(units.to_string());
            }
            if let Some(freight) = tool_out.get("freight_usd").and_then(|v| v.as_f64()) {
                grounding_hints.push(format!("{freight:.2}"));
            }
            grounding_hints.push("inventory".to_string());
            grounding_hints.push("warehouse".to_string());
            messages.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": tool_out.to_string()
            }));
        }
        let (mut r_final, vis_final, _) = adapter
            .send_item_returning_details(
                item,
                run_start,
                SendOptions {
                    custom_messages: Some(messages.clone()),
                    perence_headers,
                    turn_index: 1,
                    session_id: Some(session_id.clone()),
                    skip_validation: true,
                    ..SendOptions::default()
                },
            )
            .await?;
        validate_post_tool_reply(&mut r_final, &vis_final, &grounding_hints);
        records.push(r_final);
        return Ok(records);
    }

    // Standard multi-turn dialogue (never resend reasoning_content)
    messages.push(serde_json::json!({ "role": "assistant", "content": visible0 }));
    let total_followups = item.follow_up_turns.len();
    for (idx, follow_up) in item.follow_up_turns.iter().enumerate() {
        let is_final = idx + 1 == total_followups;
        messages.push(serde_json::json!({ "role": "user", "content": follow_up }));
        let (mut rec, vis, _) = adapter
            .send_item_returning_details(
                item,
                run_start,
                SendOptions {
                    custom_messages: Some(messages.clone()),
                    perence_headers,
                    turn_index: idx + 1,
                    session_id: Some(session_id.clone()),
                    skip_validation: !is_final,
                    ..SendOptions::default()
                },
            )
            .await?;
        if !is_final {
            validate_intermediate_turn(&mut rec, &vis);
        }
        records.push(rec);
        messages.push(serde_json::json!({ "role": "assistant", "content": vis }));
    }

    Ok(records)
}

fn realtime_turn_to_record(
    scenario: &str,
    item: &WorkloadItem,
    turn: &RealtimeTurnOutcome,
    t_start_ns: u64,
    t_done_ns: u64,
    expect_cancelled: bool,
) -> RequestRecord {
    let outcome = if expect_cancelled {
        if turn.status == "cancelled" {
            RequestOutcome::ClientCancelled
        } else {
            RequestOutcome::OkValidationFailed
        }
    } else if turn.status == "completed" {
        if turn.visible_text.trim().is_empty() {
            RequestOutcome::EmptyOutput
        } else {
            RequestOutcome::OkValid
        }
    } else if turn.status == "timeout" {
        RequestOutcome::Timeout
    } else {
        RequestOutcome::TcpError
    };

    let content_toks = turn.visible_text.split_whitespace().count();
    let reasoning_toks = turn.reasoning_text.split_whitespace().count();
    let validation_errors = if matches!(
        outcome,
        RequestOutcome::OkValid | RequestOutcome::ClientCancelled
    ) {
        Vec::new()
    } else {
        vec![format!("realtime turn ended with status '{}'", turn.status)]
    };

    RequestRecord {
        scenario: scenario.to_string(),
        category: item.category,
        item_id: item.item_id,
        session_id: Some(format!("ws-{scenario}")),
        turn_index: 0,
        reasoning_effort_sent: item.template.reasoning_effort,
        t_scheduled_ns: t_start_ns,
        t_dispatch_ns: t_start_ns,
        t_tcp_connected_ns: t_start_ns,
        t_request_sent_ns: t_start_ns,
        t_headers_recv_ns: t_start_ns,
        t_first_sse_ns: None,
        t_first_think_ns: None,
        t_first_content_ns: turn
            .ttft_from_commit_ms
            .map(|ms| t_start_ns + (ms * 1_000_000.0) as u64),
        t_done_ns,
        prompt_tokens_calibrated: item.calibrated_prompt_tokens,
        prompt_tokens_server: None,
        reasoning_tokens_client: reasoning_toks,
        reasoning_tokens_server: None,
        content_tokens_client: content_toks,
        completion_tokens_server: None,
        cached_tokens_server: None,
        finish_reason: Some(turn.status.clone()),
        outcome,
        validation_errors,
        ttft_content_ms: turn.ttft_from_commit_ms,
        ttft_content_e2e_ms: turn.ttft_from_commit_ms,
        ttft_think_ms: None,
        tpot_ms: None,
        tpot_content_ms: None,
        burst_ratio: 1.0,
        stall_count: 0,
        tool_call_gap_count: 0,
        longest_stall_ms: 0.0,
        pct_content_windows_ge_10tps: 100.0,
        pct_all_windows_ge_10tps: 100.0,
        min_1s_tok_s: 0.0,
        slo_pass_interactive: outcome == RequestOutcome::OkValid,
        slo_pass_standard: outcome == RequestOutcome::OkValid,
        slo_pass_relaxed: outcome == RequestOutcome::OkValid,
        cancel_phase: if expect_cancelled {
            Some("ws_response_cancel".to_string())
        } else {
            None
        },
        server_reported_wasted_prefill_tokens: turn.server_reported_wasted_prefill_tokens,
        token_audit_rel_diff: None,
        token_audit_mismatch: false,
    }
}

/// Converts a failed WebSocket turn `Err` into a `TransportError` record so failures are NEVER
/// dropped from `requests.jsonl` or denominator counts.
fn realtime_err_to_record(
    scenario: &str,
    item: &WorkloadItem,
    err_msg: &str,
    t_start_ns: u64,
    t_done_ns: u64,
    expect_cancelled: bool,
) -> RequestRecord {
    RequestRecord {
        scenario: scenario.to_string(),
        category: item.category,
        item_id: item.item_id,
        session_id: Some(format!("ws-{scenario}")),
        turn_index: 0,
        reasoning_effort_sent: item.template.reasoning_effort,
        t_scheduled_ns: t_start_ns,
        t_dispatch_ns: t_start_ns,
        t_tcp_connected_ns: t_start_ns,
        t_request_sent_ns: t_start_ns,
        t_headers_recv_ns: t_start_ns,
        t_first_sse_ns: None,
        t_first_think_ns: None,
        t_first_content_ns: None,
        t_done_ns,
        prompt_tokens_calibrated: item.calibrated_prompt_tokens,
        prompt_tokens_server: None,
        reasoning_tokens_client: 0,
        reasoning_tokens_server: None,
        content_tokens_client: 0,
        completion_tokens_server: None,
        cached_tokens_server: None,
        finish_reason: None,
        outcome: RequestOutcome::TcpError,
        validation_errors: vec![redact_string(err_msg)],
        ttft_content_ms: None,
        ttft_content_e2e_ms: None,
        ttft_think_ms: None,
        tpot_ms: None,
        tpot_content_ms: None,
        burst_ratio: 1.0,
        stall_count: 0,
        tool_call_gap_count: 0,
        longest_stall_ms: 0.0,
        pct_content_windows_ge_10tps: 0.0,
        pct_all_windows_ge_10tps: 0.0,
        min_1s_tok_s: 0.0,
        slo_pass_interactive: false,
        slo_pass_standard: false,
        slo_pass_relaxed: false,
        cancel_phase: if expect_cancelled {
            Some("ws_response_cancel".to_string())
        } else {
            None
        },
        server_reported_wasted_prefill_tokens: None,
        token_audit_rel_diff: None,
        token_audit_mismatch: false,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MethodCard {
    pub schema_version: String,
    pub run_id: String,
    pub engine_label: String,
    pub model: String,
    pub lane: Lane,
    pub profile: Profile,
    pub seed: u64,
    pub is_holdout: bool,
    pub mix_profile: String,
    pub corpus_manifest_sha256: String,
    pub tokenizer_audit: String,
    pub ecu_probe_enabled: bool,
    pub ws_supported: bool,
    pub ws_fallback_reason: Option<String>,
    pub lag_report: LagReport,
    pub valid: bool,
    pub invalid_reason: Option<String>,
    #[serde(default)]
    pub invalid_reasons: Vec<String>,
    #[serde(default)]
    pub room_temp_c: Option<f64>,
    #[serde(default)]
    pub thermal_comparable: Option<bool>,
    #[serde(default)]
    pub parity_passed: Option<bool>,
    #[serde(default)]
    pub parity_cross_host_verified: Option<bool>,
    #[serde(default)]
    pub parity_status: Option<String>,
    #[serde(default)]
    pub thermal_summary_sha256: Option<String>,
    #[serde(default)]
    pub thermal_telemetry_csv_sha256: Option<String>,
    #[serde(default)]
    pub runtime_parity_report_sha256: Option<String>,
    pub h2_status: String,
    pub h2_boot_samples_ms: Vec<f64>,
    pub n128k_status: String,
    pub b4_isolation_status: String,
    pub b5_normalized_jain: Option<f64>,
    pub b6_recovery_pass_rate: Option<f64>,
    pub b7_mem_drift_mib_per_hr: Option<f64>,
    pub w_turns_attempted: usize,
    pub w_turns_succeeded: usize,
    pub wave_summaries: Vec<WaveSummary>,
    pub power_attribution: Option<PowerAttribution>,
    pub scenarios_executed: Vec<String>,
    pub host_os: String,
    pub host_arch: String,
}

fn should_run(filter: &BTreeSet<String>, keys: &[&str]) -> bool {
    if filter.is_empty() {
        return true;
    }
    keys.iter().any(|k| filter.contains(&k.to_ascii_uppercase()))
}

fn wave_summary_for(
    scenario: &str,
    wave_index: usize,
    concurrency: usize,
    wall_secs: f64,
    records: &[RequestRecord],
) -> WaveSummary {
    let wall = wall_secs.max(1e-6);
    let validated_tokens: u64 = records
        .iter()
        .filter(|r| r.outcome == RequestOutcome::OkValid)
        .map(|r| {
            r.completion_tokens_server
                .unwrap_or(r.content_tokens_client) as u64
        })
        .sum();
    let slo_passed_requests = records.iter().filter(|r| r.slo_pass_standard).count();
    WaveSummary {
        scenario: scenario.to_string(),
        wave_index,
        concurrency,
        wall_secs: wall,
        validated_tokens,
        slo_passed_requests,
        total_requests: records.len(),
        aggregate_goodput_tok_s: (validated_tokens as f64) / wall,
        slo_goodput_req_s: (slo_passed_requests as f64) / wall,
    }
}

/// Kills an entire Unix process group spawned with `process_group(0)` so compound `sh -c` commands
/// cannot leave orphaned server children holding the port across H2 replicates.
async fn kill_process_group(child: &mut tokio::process::Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let pgid = -(pid as libc::pid_t);
        unsafe {
            libc::kill(pgid, libc::SIGTERM);
        }
        let wait_deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < wait_deadline {
            let _ = child.try_wait();
            let group_alive = unsafe { libc::kill(pgid, 0) } == 0;
            if !group_alive {
                let _ = child.wait().await;
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        unsafe {
            libc::kill(pgid, libc::SIGKILL);
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

/// Runs real H2 cold-boot replicates via `--boot-cmd <CMD>`:
/// 1) Verifies `/health` is NOT already serving before spawning.
/// 2) Spawns in a dedicated process group (`process_group(0)`).
/// 3) Polls `/health` every 25 ms, then sends `req1` and `req2`, recording `exec_to_first_token_ms`.
/// 4) Kills the entire process group between replicates; optionally keeps the final booted server
///    alive for subsequent attach-mode scenarios when `keep_last_alive == true`.
async fn run_h2_cold_boot_replicates(
    boot_cmd: &str,
    adapter: &OpenAiHttpAdapter,
    seed: u64,
    run_start: Instant,
    replicates: usize,
    keep_last_alive: bool,
    effort_override: Option<ReasoningEffort>,
) -> (
    String,
    Vec<f64>,
    Vec<RequestRecord>,
    Option<tokio::process::Child>,
) {
    let mut samples = Vec::new();
    let mut records = Vec::new();
    let mut kept_child: Option<tokio::process::Child> = None;

    for rep in 0..replicates {
        // Confirm port is down before spawning (wait up to 2 s after a prior replicate's kill)
        let down_deadline = Instant::now() + Duration::from_secs(if rep == 0 { 0 } else { 2 });
        loop {
            let up = adapter
                .probe_health()
                .await
                .map(|h| h.healthy)
                .unwrap_or(false);
            if !up {
                break;
            }
            if Instant::now() >= down_deadline {
                return (
                    "FAIL (server already serving on port before cold boot)".to_string(),
                    samples,
                    records,
                    None,
                );
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let t0 = Instant::now();
        let mut cmd = TokioCommand::new("sh");
        cmd.args(["-c", boot_cmd]);
        #[cfg(unix)]
        cmd.process_group(0);
        let Ok(mut child) = cmd.spawn() else {
            return (
                "FAIL (failed to spawn --boot-cmd)".to_string(),
                samples,
                records,
                None,
            );
        };

        let deadline = Instant::now() + Duration::from_secs(120);
        let mut ready = false;
        while Instant::now() < deadline {
            if let Ok(h) = adapter.probe_health().await
                && h.healthy
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        if ready {
            let req1_item = generate_item(
                seed,
                "H2_req1",
                CategoryId::Cat01BusinessChat,
                disjoint_item_id(2, rep as u32, 0, 0),
                Some(128),
                true,
            )
            .map(|it| apply_effort_override(it, effort_override));
            let req2_item = generate_item(
                seed,
                "H2_req2",
                CategoryId::Cat01BusinessChat,
                disjoint_item_id(2, rep as u32, 1, 0),
                Some(128),
                true,
            )
            .map(|it| apply_effort_override(it, effort_override));
            if let (Ok(it1), Ok(it2)) = (req1_item, req2_item)
                && let Ok(r1) = adapter
                    .send_item(&it1, run_start, 0, CancelMode::None, None)
                    .await
            {
                let exec_to_first_tok_ms = match r1.ttft_content_e2e_ms {
                    Some(ttft_ms) => {
                        let done_elapsed = t0.elapsed().as_secs_f64() * 1000.0;
                        let req_dur =
                            (r1.t_done_ns.saturating_sub(r1.t_request_sent_ns)) as f64 / 1e6;
                        (done_elapsed - req_dur + ttft_ms).max(0.0)
                    }
                    None => t0.elapsed().as_secs_f64() * 1000.0,
                };
                if r1.outcome == RequestOutcome::OkValid {
                    samples.push(exec_to_first_tok_ms);
                }
                records.push(r1);
                if let Ok(r2) = adapter
                    .send_item(&it2, run_start, 0, CancelMode::None, None)
                    .await
                {
                    records.push(r2);
                }
            }
        }

        let is_last = rep + 1 == replicates;
        if is_last && keep_last_alive && ready {
            kept_child = Some(child);
        } else {
            kill_process_group(&mut child).await;
        }
    }

    let status = if samples.len() >= 3 {
        format!("measured (n={} cold boots)", samples.len())
    } else {
        format!(
            "FAIL (only {}/{replicates} cold boots reached first token)",
            samples.len()
        )
    };
    (status, samples, records, kept_child)
}

/// Executes the configured PCIFIC Benchmark profile (or `--scenarios` subset),
/// writes redacted immutable artifacts (`requests.jsonl`, `telemetry.jsonl`, `method_card.json`,
/// `corpus_manifest.sha256.json`), and appends a hash-chained entry to `ledger.jsonl`.
pub async fn execute_run(cfg: &RunConfig) -> Result<PathBuf> {
    let _ = raise_nofile_limit(4096);

    let unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut id_hasher = Sha256::new();
    id_hasher.update(unix_s.to_le_bytes());
    id_hasher.update(cfg.engine_label.as_bytes());
    id_hasher.update(cfg.seed.to_le_bytes());
    let short_hash = &hex::encode(id_hasher.finalize())[..8];
    let run_id = format!(
        "{}_{}_{}_{}",
        unix_s,
        cfg.engine_label,
        cfg.lane.as_str(),
        short_hash
    );
    let run_dir = cfg.out_dir.join(&run_id);
    fs::create_dir_all(&run_dir)?;

    let manifest = generate_corpus_manifest(cfg.seed, 2)?;
    fs::write(
        run_dir.join("corpus_manifest.sha256.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    // Hard-fail pre-flight runtime parity gate BEFORE probing /health or sending any request!
    let effort_override = parse_reasoning_effort_override(cfg.reasoning_effort.as_deref())
        .map_err(|reason| anyhow::anyhow!("PARITY_GATE_FAILED: {reason}"))?;
    let parity_opts = ParityCaptureOptions {
        host_label: cfg.engine_label.clone(),
        profile: cfg.profile,
        seed: cfg.seed,
        scenarios: cfg.scenarios.clone(),
        weights_dir: cfg.weights_dir.clone(),
        weights_hash: cfg.weights_hash.clone(),
        tokenizer_hash: cfg.tokenizer_hash.clone(),
        quantization: cfg.quantization.clone(),
        reasoning_effort: cfg.reasoning_effort.clone(),
        idle_baseline_secs: cfg.idle_baseline_secs,
        allowed_server_pids: cfg.allowed_server_pids.clone(),
        room_temp_c: cfg.room_temp_c,
        workload_manifest_sha256: Some(manifest.manifest_sha256.clone()),
    };
    let local_parity = capture_local_parity_snapshot(&parity_opts).await?;
    let parity_policy = ParityCheckPolicy {
        max_temp_delta_c: cfg.max_temp_delta_c,
        max_parity_age_secs: cfg.max_parity_age_secs,
        ..ParityCheckPolicy::default()
    };
    let parity_report = if let Some(ref peer_path) = cfg.parity_peer {
        let peer_raw = fs::read_to_string(peer_path).with_context(|| {
            format!(
                "failed to read --parity-peer snapshot at {}",
                peer_path.display()
            )
        })?;
        let peer_snap: RuntimeParitySnapshot = serde_json::from_str(&peer_raw).with_context(|| {
            format!(
                "failed to parse --parity-peer snapshot JSON at {}",
                peer_path.display()
            )
        })?;
        diff_parity_snapshots(&local_parity, &peer_snap, &parity_policy)
    } else {
        single_host_parity_report(&local_parity, &parity_policy)
    };
    let parity_report_path = run_dir.join("runtime_parity_report.json");
    fs::write(
        &parity_report_path,
        redact_string(&serde_json::to_string_pretty(&parity_report)?),
    )?;
    if !parity_report.passed {
        let summary: Vec<String> = parity_report
            .mismatches
            .iter()
            .map(|m| format!("{}: {} (a={}, b={})", m.field, m.reason, m.host_a, m.host_b))
            .collect();
        bail!(
            "PARITY_GATE_FAILED ({} mismatch(es); saved {}): {}",
            parity_report.mismatches.len(),
            parity_report_path.display(),
            summary.join("; ")
        );
    }

    let filter: BTreeSet<String> = cfg
        .scenarios
        .iter()
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty())
        .collect();

    let adapter = OpenAiHttpAdapter::new(cfg.base_url.clone(), cfg.model.clone(), cfg.lane);
    let run_start = Instant::now();

    // P1-6: Start NVML energy baseline and TelemetryMonitor (including pre-run Xid + ECC baseline)
    // BEFORE running H2 cold-boot replicates so hardware errors & telemetry cover the entire run!
    let nvml = NvmlProbe::try_open(0);
    let nvml_start_mj = nvml.as_ref().and_then(|p| p.sample().total_energy_mj);
    let telemetry_monitor = TelemetryMonitor::start(run_start, cfg.telemetry_interval_ms).await;

    let h2_only = !filter.is_empty() && filter.len() == 1 && filter.contains("H2");
    let mut h2_records: Vec<RequestRecord> = Vec::new();
    let mut h2_kept_child: Option<tokio::process::Child> = None;

    // P1-1: H2 cold boot runs ONLY via explicit --boot-cmd; attach mode marks H2 N/A.
    // When other scenarios follow, the final booted child stays alive until execute_run finishes.
    let (h2_status, h2_boot_samples_ms) = if should_run(&filter, &["H2"]) {
        if let Some(ref cmd) = cfg.boot_cmd {
            let reps = match cfg.profile {
                Profile::Quick => 3,
                Profile::Standard | Profile::Release => 5,
            };
            let (st, samples, recs, kept) = run_h2_cold_boot_replicates(
                cmd,
                &adapter,
                cfg.seed,
                run_start,
                reps,
                !h2_only,
                effort_override,
            )
            .await;
            h2_records = recs;
            h2_kept_child = kept;
            (st, samples)
        } else {
            (
                "N/A (attach mode: no --boot-cmd)".to_string(),
                Vec::new(),
            )
        }
    } else {
        ("N/A (not run in profile)".to_string(), Vec::new())
    };

    let health = if h2_only && cfg.boot_cmd.is_some() {
        crate::adapter::HealthInfo {
            healthy: h2_boot_samples_ms.len() >= 3,
            model: Some(cfg.model.clone()),
            max_seq_len: None,
            max_concurrent_slots: None,
        }
    } else {
        adapter.probe_health().await?
    };

    // Neutral-lane purity: NEVER probe WebSocket during `default-neutral` runs!
    // Actual WebSocket handshake is deferred until entering the W1..W6 block so a long H1..B7
    // run cannot leave an idle socket to time out before W2..W6 execute.
    let run_realtime_suite = cfg.lane == Lane::Realtime
        || ["W", "W1", "W2", "W3", "W4", "W5", "W6"]
            .iter()
            .any(|k| filter.contains(*k));
    let mut ws_supported = false;
    let mut ws_fallback_reason: Option<String> = None;

    let lag_monitor = LagMonitor::start();
    let mut dispatch_lags_ns: Vec<u64> = Vec::new();
    let mut all_records: Vec<RequestRecord> = h2_records;
    let mut wave_summaries: Vec<WaveSummary> = Vec::new();
    let mut scenarios_executed: Vec<String> = Vec::new();
    if should_run(&filter, &["H2"]) && cfg.boot_cmd.is_some() {
        scenarios_executed.push("H2".to_string());
    }

    let mut ecu_probe_used = false;
    let mut n128k_status = "N/A (not run in profile)".to_string();
    let mut b4_isolation_status = "N/A (neutral lane lacks tenant headers)".to_string();
    let mut b5_normalized_jain: Option<f64> = None;
    let mut b6_recovery_pass_rate: Option<f64> = None;
    let mut b7_mem_drift_mib_per_hr: Option<f64> = None;
    let mut w_turns_attempted = 0usize;
    let mut w_turns_succeeded = 0usize;

    let primary_n: usize = match cfg.profile {
        Profile::Quick => 20,
        Profile::Standard => 24,
        Profile::Release => 40,
    };
    let b2_waves: usize = match cfg.profile {
        Profile::Quick => 3,
        Profile::Standard | Profile::Release => 5,
    };

    if health.healthy {
        // P1-3: Execute the exact recorded warmup procedure before measurement scenarios!
        let warmup_proc = &local_parity.workload.warmup_procedure;
        for w_idx in 0..warmup_proc.request_count {
            let mut w_item = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "WARMUP",
                    CategoryId::Cat01BusinessChat,
                    disjoint_item_id(0, 0, 0, w_idx as u32),
                    Some(warmup_proc.prompt_tokens),
                    true,
                )?,
                effort_override,
            );
            w_item.template.max_completion_tokens = warmup_proc.max_tokens;
            let _ = adapter
                .send_item(&w_item, run_start, 0, CancelMode::None, None)
                .await?;
        }

        // --- H1: Warm vs Cold Prefix Reuse (1K, 8K, 32K) ---
        if should_run(&filter, &["H1"]) {
            scenarios_executed.push("H1".to_string());
            let prefix_lengths = h1_prefix_lengths(cfg.profile);
            for &prefix_toks in &prefix_lengths {
                let trials = if prefix_toks == 8192 { primary_n } else { 4 };
                let primer = apply_effort_override(
                    generate_h1_prefix_item(
                        cfg.seed,
                        prefix_toks,
                        disjoint_item_id(1, prefix_toks as u32, 0, 0),
                        false,
                    )?,
                    effort_override,
                );
                let _ = adapter
                    .send_item(&primer, run_start, 0, CancelMode::None, None)
                    .await?;

                for i in 0..trials {
                    let warm_item = apply_effort_override(
                        generate_h1_prefix_item(
                            cfg.seed,
                            prefix_toks,
                            disjoint_item_id(1, prefix_toks as u32, 1, i as u32),
                            false,
                        )?,
                        effort_override,
                    );
                    all_records.push(
                        adapter
                            .send_item(&warm_item, run_start, 0, CancelMode::None, None)
                            .await?,
                    );
                }

                for i in 0..trials {
                    let cold_item = apply_effort_override(
                        generate_h1_prefix_item(
                            cfg.seed,
                            prefix_toks,
                            disjoint_item_id(1, prefix_toks as u32, 2, i as u32),
                            true,
                        )?,
                        effort_override,
                    );
                    all_records.push(
                        adapter
                            .send_item(&cold_item, run_start, 0, CancelMode::None, None)
                            .await?,
                    );
                }
            }
        }

        if should_run(&filter, &["H2"]) && cfg.boot_cmd.is_none() {
            scenarios_executed.push("H2".to_string());
        }

        // --- H3: Closed-Loop Concurrency Ladder (true wave aggregate tok/s across replicate waves) ---
        if should_run(&filter, &["H3"]) {
            scenarios_executed.push("H3".to_string());
            let ladder = h3_concurrency_ladder(cfg.profile);
            for (lvl_idx, &(conc, waves)) in ladder.iter().enumerate() {
                let scen_name = format!("H3_c{conc}");
                for wave in 0..waves {
                    let wave_t0 = Instant::now();
                    let mut handles = Vec::with_capacity(conc);
                    for w in 0..conc {
                        let cat = match (wave + w) % 4 {
                            0 => CategoryId::Cat01BusinessChat,
                            1 => CategoryId::Cat05StrictJson,
                            2 => CategoryId::Cat02MultiturnSupport,
                            _ => CategoryId::Cat06MultiturnTools,
                        };
                        let item = apply_effort_override(
                            generate_item(
                                cfg.seed,
                                &scen_name,
                                cat,
                                disjoint_item_id(3, lvl_idx as u32, wave as u32, w as u32),
                                Some(256),
                                true,
                            )?,
                            effort_override,
                        );
                        let ad = adapter.clone();
                        let sid = format!("h3-c{conc}-w{wave}-u{w}");
                        handles.push(tokio::spawn(async move {
                            if matches!(
                                item.category,
                                CategoryId::Cat02MultiturnSupport | CategoryId::Cat06MultiturnTools
                            ) {
                                run_multiturn_session(&ad, &item, run_start, sid, None).await
                            } else {
                                let r = ad
                                    .send_item(&item, run_start, 0, CancelMode::None, None)
                                    .await?;
                                Ok(vec![r])
                            }
                        }));
                    }
                    let mut wave_recs = Vec::new();
                    for h in handles {
                        wave_recs.extend(h.await??);
                    }
                    let wall_s = wave_t0.elapsed().as_secs_f64();
                    wave_summaries.push(wave_summary_for(&scen_name, wave, conc, wall_s, &wave_recs));
                    all_records.extend(wave_recs);
                }
            }
        }

        // --- H4: Single-Stream C=1 T=0 (Prose + Strict JSON, n >= 20 each) ---
        if should_run(&filter, &["H4"]) {
            scenarios_executed.push("H4".to_string());
            for (scen, cat) in [
                ("H4_c1_1k_prose", CategoryId::Cat01BusinessChat),
                ("H4_c1_1k_json", CategoryId::Cat05StrictJson),
            ] {
                for i in 0..primary_n {
                    let item = apply_effort_override(
                        generate_item(
                            cfg.seed,
                            scen,
                            cat,
                            disjoint_item_id(4, cat as u32, 0, i as u32),
                            Some(1024),
                            true,
                        )?,
                        effort_override,
                    );
                    all_records.push(
                        adapter
                            .send_item(&item, run_start, 0, CancelMode::None, None)
                            .await?,
                    );
                }
            }
        }

        // --- N128K: Dedicated Clean-Prose 116K Needle Scenario ---
        if should_run(&filter, &["N128K"]) {
            scenarios_executed.push("N128K".to_string());
            let seq_len = health.max_seq_len.unwrap_or(131_072);
            let depths: &[u8] = match cfg.profile {
                Profile::Quick => &[20, 50, 80],
                Profile::Standard | Profile::Release => &[10, 30, 50, 70, 90],
            };
            let mut passed_needles = 0usize;
            let mut short_ctx_failed = false;
            for (i, &depth) in depths.iter().enumerate() {
                match generate_n128k_item(
                    cfg.seed,
                    disjoint_item_id(5, 0, 0, i as u32),
                    seq_len,
                    depth,
                ) {
                    Ok(item) => {
                        let item = apply_effort_override(item, effort_override);
                        let rec = adapter
                            .send_item(&item, run_start, 0, CancelMode::None, None)
                            .await?;
                        if rec.outcome == RequestOutcome::OkValid {
                            passed_needles += 1;
                        }
                        all_records.push(rec);
                    }
                    Err(e) => {
                        short_ctx_failed = true;
                        n128k_status = format!("FAIL ({e})");
                        break;
                    }
                }
            }
            if !short_ctx_failed {
                n128k_status = if passed_needles == depths.len() {
                    format!("PASS ({passed_needles}/{})", depths.len())
                } else {
                    format!("FAIL ({passed_needles}/{})", depths.len())
                };
            }
        }

        // --- B2: Concurrent Open-Loop True Poisson (>=3 replicate waves, true req/s) + Gamma ---
        if should_run(&filter, &["B2"]) {
            scenarios_executed.push("B2".to_string());
            for w in 0..b2_waves {
                let pois_sched = generate_poisson_schedule_min_n(
                    30.0,
                    0.25,
                    10,
                    cfg.seed.wrapping_add(w as u64 + 1),
                );
                let pois_items: Vec<WorkloadItem> = (0..pois_sched.len())
                    .map(|i| {
                        generate_item(
                            cfg.seed,
                            "B2_standard_slo",
                            CategoryId::Cat01BusinessChat,
                            disjoint_item_id(22, w as u32, 0, i as u32),
                            Some(256),
                            true,
                        )
                        .map(|it| apply_effort_override(it, effort_override))
                    })
                    .collect::<Result<_>>()?;
                let wave_t0 = Instant::now();
                let (pois_recs, pois_lags) =
                    run_open_loop_wave(&adapter, pois_items, &pois_sched, run_start).await?;
                let wall_s = wave_t0.elapsed().as_secs_f64();
                wave_summaries.push(wave_summary_for(
                    "B2_standard_slo",
                    w,
                    pois_recs.len(),
                    wall_s,
                    &pois_recs,
                ));
                all_records.extend(pois_recs);
                dispatch_lags_ns.extend(pois_lags);
            }

            let gamma_sched =
                generate_gamma_bursty_schedule_min_n(30.0, 0.25, 8, cfg.seed ^ 0x6A44);
            let gamma_items: Vec<WorkloadItem> = (0..gamma_sched.len())
                .map(|i| {
                    generate_item(
                        cfg.seed,
                        "B2_gamma_burst",
                        CategoryId::Cat01BusinessChat,
                        disjoint_item_id(22, 99, 0, i as u32),
                        Some(256),
                        true,
                    )
                    .map(|it| apply_effort_override(it, effort_override))
                })
                .collect::<Result<_>>()?;
            let (gamma_recs, gamma_lags) =
                run_open_loop_wave(&adapter, gamma_items, &gamma_sched, run_start).await?;
            all_records.extend(gamma_recs);
            dispatch_lags_ns.extend(gamma_lags);
        }

        // --- B3: Concurrent Cancel & Abrupt TCP RST Disconnect Alongside Active Peers ---
        if should_run(&filter, &["B3"]) {
            scenarios_executed.push("B3".to_string());
            let b3_rst = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "B3_cancel",
                    CategoryId::Cat01BusinessChat,
                    disjoint_item_id(23, 0, 0, 0),
                    Some(256),
                    true,
                )?,
                effort_override,
            );
            let b3_peer1 = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "B3_peer",
                    CategoryId::Cat01BusinessChat,
                    disjoint_item_id(23, 1, 0, 0),
                    Some(256),
                    true,
                )?,
                effort_override,
            );
            let b3_peer2 = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "B3_peer",
                    CategoryId::Cat01BusinessChat,
                    disjoint_item_id(23, 2, 0, 0),
                    Some(256),
                    true,
                )?,
                effort_override,
            );
            // Run peers CONCURRENTLY with the SO_LINGER(1, 0) TCP RST request via tokio::join!
            let (r_cancel, r_p1, r_p2) = tokio::join!(
                adapter.send_item(
                    &b3_rst,
                    run_start,
                    0,
                    CancelMode::AfterTokens {
                        tokens: 2,
                        tcp_rst: true,
                    },
                    None
                ),
                adapter.send_item(&b3_peer1, run_start, 0, CancelMode::None, None),
                adapter.send_item(&b3_peer2, run_start, 0, CancelMode::None, None),
            );
            all_records.push(r_cancel?);
            all_records.push(r_p1?);
            all_records.push(r_p2?);
        }

        // --- B4: ZDR & Cross-Tenant Canary Isolation ---
        if should_run(&filter, &["B4"]) {
            scenarios_executed.push("B4".to_string());
            if cfg.lane == Lane::PerenceTuned {
                let ph_a = PerenceHeaders {
                    tenant_id: Some("tenant-a".into()),
                    run_id: Some("b4-run-1".into()),
                    ..PerenceHeaders::default()
                };
                let probe_item = apply_effort_override(
                    generate_item(
                        cfg.seed,
                        "B4_canary",
                        CategoryId::Cat10AdversarialRefusal,
                        disjoint_item_id(24, 0, 0, 0),
                        Some(256),
                        false,
                    )?,
                    effort_override,
                );
                let _ = adapter
                    .send_item(&probe_item, run_start, 0, CancelMode::None, Some(&ph_a))
                    .await?;
                let repeat = adapter
                    .send_item(&probe_item, run_start, 0, CancelMode::None, Some(&ph_a))
                    .await?;
                let pos_ctrl_ok = repeat.cached_tokens_server.unwrap_or(0) > 0;
                let _ = adapter.delete_cache_run("tenant-a", "b4-run-1").await;
                if !pos_ctrl_ok {
                    b4_isolation_status =
                        "INCONCLUSIVE (positive control cached_tokens == 0 before DELETE)"
                            .to_string();
                } else {
                    let ph_b = PerenceHeaders {
                        tenant_id: Some("tenant-b".into()),
                        run_id: Some("b4-run-1".into()),
                        ..PerenceHeaders::default()
                    };
                    let b_probe = adapter
                        .send_item(&probe_item, run_start, 0, CancelMode::None, Some(&ph_b))
                        .await?;
                    all_records.push(b_probe.clone());
                    if b_probe.cached_tokens_server.unwrap_or(0) > 0 {
                        b4_isolation_status = "ISOLATION_BREACH".to_string();
                    } else {
                        b4_isolation_status = "PASS".to_string();
                    }
                }
            } else {
                b4_isolation_status = "N/A (neutral lane lacks tenant headers)".to_string();
            }
        }

        // --- B5: Multi-Tenant Noisy-Neighbour Normalized Jain Fairness ---
        if should_run(&filter, &["B5"]) {
            scenarios_executed.push("B5".to_string());
            let mut isolated_tps = Vec::new();
            let mut measured_tps = Vec::new();
            let light_item = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "B5_fairness",
                    CategoryId::Cat01BusinessChat,
                    disjoint_item_id(25, 0, 0, 0),
                    Some(256),
                    true,
                )?,
                effort_override,
            );
            let heavy_item = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "B5_fairness",
                    CategoryId::Cat04ExecutiveSummary,
                    disjoint_item_id(25, 1, 0, 0),
                    Some(2048),
                    true,
                )?,
                effort_override,
            );
            for item in [&light_item, &heavy_item] {
                let r = adapter
                    .send_item(item, run_start, 0, CancelMode::None, None)
                    .await?;
                let dur_s = ((r.t_done_ns.saturating_sub(r.t_request_sent_ns)) as f64 / 1e9)
                    .max(1e-3);
                isolated_tps.push((r.content_tokens_client.max(1) as f64) / dur_s);
            }
            let mut handles = Vec::new();
            for t in 0..4usize {
                let it = if t == 3 {
                    heavy_item.clone()
                } else {
                    apply_effort_override(
                        generate_item(
                            cfg.seed,
                            "B5_fairness",
                            CategoryId::Cat01BusinessChat,
                            disjoint_item_id(25, 2, 0, t as u32),
                            Some(256),
                            true,
                        )?,
                        effort_override,
                    )
                };
                let ad = adapter.clone();
                handles.push(tokio::spawn(async move {
                    ad.send_item(&it, run_start, 0, CancelMode::None, None).await
                }));
            }
            let mut base_expanded = Vec::new();
            for (t, h) in handles.into_iter().enumerate() {
                let r = h.await??;
                let dur_s = ((r.t_done_ns.saturating_sub(r.t_request_sent_ns)) as f64 / 1e9)
                    .max(1e-3);
                measured_tps.push((r.content_tokens_client.max(1) as f64) / dur_s);
                base_expanded.push(if t == 3 {
                    isolated_tps[1]
                } else {
                    isolated_tps[0]
                });
                all_records.push(r);
            }
            b5_normalized_jain = Some(normalized_jain_index(&measured_tps, &base_expanded));
        }

        // --- B6: Overload Burst + Step-Down Recovery Wave ---
        if should_run(&filter, &["B6"]) {
            scenarios_executed.push("B6".to_string());
            let ov_sched = generate_poisson_schedule_min_n(120.0, 0.05, 8, cfg.seed ^ 0xB601);
            let ov_items: Vec<WorkloadItem> = (0..ov_sched.len())
                .map(|i| {
                    generate_item(
                        cfg.seed,
                        "B6_overload",
                        CategoryId::Cat01BusinessChat,
                        disjoint_item_id(26, 0, 0, i as u32),
                        Some(256),
                        true,
                    )
                    .map(|it| apply_effort_override(it, effort_override))
                })
                .collect::<Result<_>>()?;
            let (ov_recs, ov_lags) =
                run_open_loop_wave(&adapter, ov_items, &ov_sched, run_start).await?;
            all_records.extend(ov_recs);
            dispatch_lags_ns.extend(ov_lags);

            // Step-down recovery wave at normal load
            let rec_sched = generate_poisson_schedule_min_n(20.0, 0.15, 6, cfg.seed ^ 0xB602);
            let rec_items: Vec<WorkloadItem> = (0..rec_sched.len())
                .map(|i| {
                    generate_item(
                        cfg.seed,
                        "B6_recovery",
                        CategoryId::Cat01BusinessChat,
                        disjoint_item_id(26, 1, 0, i as u32),
                        Some(256),
                        true,
                    )
                    .map(|it| apply_effort_override(it, effort_override))
                })
                .collect::<Result<_>>()?;
            let (rec_recs, rec_lags) =
                run_open_loop_wave(&adapter, rec_items, &rec_sched, run_start).await?;
            let rec_ok = rec_recs
                .iter()
                .filter(|r| r.outcome == RequestOutcome::OkValid)
                .count();
            b6_recovery_pass_rate = Some((rec_ok as f64) / (rec_recs.len().max(1) as f64));
            all_records.extend(rec_recs);
            dispatch_lags_ns.extend(rec_lags);
        }

        // --- B7 (Merges S3): Post-Warmup Thermal & Memory Stability Soak ---
        if should_run(&filter, &["B7", "S3"]) {
            scenarios_executed.push("B7".to_string());
            // P2-9: Warmup request BEFORE capturing post-warmup MemAvailable baseline
            let warmup = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "B7_warmup",
                    CategoryId::Cat01BusinessChat,
                    disjoint_item_id(27, 0, 0, 0),
                    Some(256),
                    true,
                )?,
                effort_override,
            );
            let _ = adapter
                .send_item(&warmup, run_start, 0, CancelMode::None, None)
                .await?;

            let soak_start_instant = Instant::now();
            let mem_soak_start_mib = read_mem_available_mib();
            let soak_secs = cfg.soak_mins.unwrap_or(0) * 60;
            let soak_end = soak_start_instant + Duration::from_secs(soak_secs);
            let mut idx = 1u32;
            loop {
                let item = apply_effort_override(
                    generate_item(
                        cfg.seed,
                        "B7_soak",
                        CategoryId::Cat01BusinessChat,
                        disjoint_item_id(27, 1, 0, idx),
                        Some(256),
                        true,
                    )?,
                    effort_override,
                );
                all_records.push(
                    adapter
                        .send_item(&item, run_start, 0, CancelMode::None, None)
                        .await?,
                );
                idx += 1;
                if Instant::now() >= soak_end {
                    break;
                }
            }
            let mem_soak_end_mib = read_mem_available_mib();
            let soak_elapsed_s = soak_start_instant.elapsed().as_secs_f64().max(1e-3);
            b7_mem_drift_mib_per_hr = match (mem_soak_start_mib, mem_soak_end_mib) {
                (Some(s), Some(e)) => Some(((s - e) / soak_elapsed_s) * 3600.0),
                _ => None,
            };
        }

        // --- S1..S5 ECU Showcase (ONLY suite where /debug/ecu polling is enabled) ---
        let s_explicit = ["S", "S1", "S2", "S4", "S5"]
            .iter()
            .any(|k| filter.contains(*k));
        if (cfg.lane == Lane::PerenceTuned && filter.is_empty()) || s_explicit {
            ecu_probe_used = true;
            scenarios_executed.push("S1_S5".to_string());

            // S1: Concurrency tide (C=1 -> C=4 -> C=1) with ECU polling
            if should_run(&filter, &["S", "S1"]) {
                for (step_idx, &conc) in [1usize, 4, 1].iter().enumerate() {
                    let mut handles = Vec::with_capacity(conc);
                    for w in 0..conc {
                        let it = apply_effort_override(
                            generate_item(
                                cfg.seed,
                                &format!("S1_tide_c{conc}"),
                                CategoryId::Cat01BusinessChat,
                                disjoint_item_id(31, step_idx as u32, 0, w as u32),
                                Some(256),
                                true,
                            )?,
                            effort_override,
                        );
                        let ad = adapter.clone();
                        handles.push(tokio::spawn(async move {
                            ad.send_item(&it, run_start, 0, CancelMode::None, None).await
                        }));
                    }
                    for h in handles {
                        all_records.push(h.await??);
                    }
                    if let Some(ecu_snap) = poll_ecu_if_allowed(&cfg.base_url, true).await {
                        telemetry_monitor.record_ecu_snapshot(run_start, ecu_snap).await;
                    }
                }
            }

            // S2: Mixed long + short burst checking decode ITL stability
            if should_run(&filter, &["S", "S2"]) {
                let s2_long = apply_effort_override(
                    generate_item(
                        cfg.seed,
                        "S2_burst_long",
                        CategoryId::Cat03LongRag,
                        disjoint_item_id(32, 0, 0, 0),
                        Some(2048),
                        true,
                    )?,
                    effort_override,
                );
                let s2_short = apply_effort_override(
                    generate_item(
                        cfg.seed,
                        "S2_burst_short",
                        CategoryId::Cat01BusinessChat,
                        disjoint_item_id(32, 1, 0, 0),
                        Some(256),
                        true,
                    )?,
                    effort_override,
                );
                let (r1, r2) = tokio::join!(
                    adapter.send_item(&s2_long, run_start, 0, CancelMode::None, None),
                    adapter.send_item(&s2_short, run_start, 0, CancelMode::None, None),
                );
                all_records.push(r1?);
                all_records.push(r2?);
            }

            // S4 & S5: 4-request pressure burst + steady plateau ECU snapshot
            if should_run(&filter, &["S", "S4", "S5"]) {
                let mut s4_handles = Vec::new();
                for i in 0..4u32 {
                    let s4_item = apply_effort_override(
                        generate_item(
                            cfg.seed,
                            "S4_S5_plateau",
                            CategoryId::Cat01BusinessChat,
                            disjoint_item_id(34, 0, 0, i),
                            Some(512),
                            true,
                        )?,
                        effort_override,
                    );
                    let ad = adapter.clone();
                    s4_handles.push(tokio::spawn(async move {
                        ad.send_item(&s4_item, run_start, 0, CancelMode::None, None)
                            .await
                    }));
                }
                for h in s4_handles {
                    all_records.push(h.await??);
                }
                if let Some(ecu_snap) = poll_ecu_if_allowed(&cfg.base_url, true).await {
                    telemetry_monitor.record_ecu_snapshot(run_start, ecu_snap).await;
                }
            }
        }

        // --- W1..W6 Realtime WS Suite (EVERY outcome including Err recorded in requests.jsonl!) ---
        // Connect fresh RIGHT when entering W1..W6 so long prior HTTP suites never cause an idle
        // WebSocket to be closed by the server before W2..W6 execute.
        let w3_only = !filter.is_empty() && filter.len() == 1 && filter.contains("W3");
        if run_realtime_suite && !w3_only {
            scenarios_executed.push("W1_W6".to_string());
            let mut rt_adapter = RealtimeTextAdapter::new(
                cfg.base_url.clone(),
                cfg.model.clone(),
                cfg.ws_path.clone(),
                cfg.ws_subprotocol.clone(),
                RealtimeDialect::default(),
            );
            match rt_adapter.connect_or_fallback().await {
                Ok(RealtimeConnectOutcome::Connected { .. }) => {
                    ws_supported = true;
                    ws_fallback_reason = None;
                }
                Ok(RealtimeConnectOutcome::FallbackHttpSse { reason }) => {
                    ws_supported = false;
                    ws_fallback_reason = Some(redact_string(&reason));
                }
                Err(e) => {
                    ws_supported = false;
                    ws_fallback_reason = Some(redact_string(&e.to_string()));
                }
            }
            let w_base = apply_effort_override(
                generate_item(
                    cfg.seed,
                    "W_realtime",
                    CategoryId::Cat01BusinessChat,
                    disjoint_item_id(35, 0, 0, 0),
                    Some(256),
                    false,
                )?,
                effort_override,
            );

            if ws_supported {
                // W1 handshake + W2 3-turn persistent session
                if should_run(&filter, &["W", "W1", "W2"]) {
                    for turn_idx in 0..3u32 {
                        let w_turn_item = apply_effort_override(
                            generate_item(
                                cfg.seed,
                                "W2_multiturn",
                                CategoryId::Cat01BusinessChat,
                                disjoint_item_id(35, 1, 0, turn_idx),
                                Some(256),
                                false,
                            )?,
                            effort_override,
                        );
                        let label = format!("W2_multiturn_t{}", turn_idx + 1);
                        w_turns_attempted += 1;
                        let t0 = run_start.elapsed().as_nanos() as u64;
                        let res = rt_adapter.run_standard_turn(&w_turn_item, run_start).await;
                        let t1 = run_start.elapsed().as_nanos() as u64;
                        let rec = match res {
                            Ok(turn) => {
                                let mut r = realtime_turn_to_record(
                                    &label,
                                    &w_turn_item,
                                    &turn,
                                    t0,
                                    t1,
                                    false,
                                );
                                r.turn_index = turn_idx as usize;
                                r
                            }
                            Err(e) => realtime_err_to_record(
                                &label,
                                &w_turn_item,
                                &e.to_string(),
                                t0,
                                t1,
                                false,
                            ),
                        };
                        if rec.outcome == RequestOutcome::OkValid {
                            w_turns_succeeded += 1;
                        }
                        all_records.push(rec);
                    }
                }
                // W4 mid-stream cancel
                if should_run(&filter, &["W", "W4"]) {
                    w_turns_attempted += 1;
                    let t0 = run_start.elapsed().as_nanos() as u64;
                    let res = rt_adapter.run_cancelled_turn(&w_base, run_start).await;
                    let t1 = run_start.elapsed().as_nanos() as u64;
                    let rec = match res {
                        Ok(turn) => {
                            realtime_turn_to_record("W4_ws_cancel", &w_base, &turn, t0, t1, true)
                        }
                        Err(e) => realtime_err_to_record(
                            "W4_ws_cancel",
                            &w_base,
                            &e.to_string(),
                            t0,
                            t1,
                            true,
                        ),
                    };
                    if rec.outcome == RequestOutcome::ClientCancelled {
                        w_turns_succeeded += 1;
                    }
                    all_records.push(rec);
                }
                // W5 live-typing OFF vs ON on the same WS transport
                if should_run(&filter, &["W", "W5"]) {
                    for (label, live) in [
                        ("W5_live_typing_off", false),
                        ("W5_live_typing_on", true),
                    ] {
                        w_turns_attempted += 1;
                        let t0 = run_start.elapsed().as_nanos() as u64;
                        let res = if live {
                            rt_adapter.run_live_typing_turn(&w_base, run_start, true, true).await
                        } else {
                            rt_adapter.run_standard_turn(&w_base, run_start).await
                        };
                        let t1 = run_start.elapsed().as_nanos() as u64;
                        let rec = match res {
                            Ok(turn) => {
                                realtime_turn_to_record(label, &w_base, &turn, t0, t1, false)
                            }
                            Err(e) => realtime_err_to_record(
                                label,
                                &w_base,
                                &e.to_string(),
                                t0,
                                t1,
                                false,
                            ),
                        };
                        if rec.outcome == RequestOutcome::OkValid {
                            w_turns_succeeded += 1;
                        }
                        all_records.push(rec);
                    }
                }
                // W6 idle sockets held open concurrently alongside active turns
                if should_run(&filter, &["W", "W6"]) {
                    let idle_target = match cfg.profile {
                        Profile::Quick => 16usize,
                        Profile::Standard | Profile::Release => 500usize,
                    };
                    let mut idle_sockets = Vec::with_capacity(idle_target);
                    for _ in 0..idle_target {
                        let mut idle_rt = RealtimeTextAdapter::new(
                            cfg.base_url.clone(),
                            cfg.model.clone(),
                            cfg.ws_path.clone(),
                            cfg.ws_subprotocol.clone(),
                            RealtimeDialect::default(),
                        );
                        if let Ok(RealtimeConnectOutcome::Connected { .. }) =
                            idle_rt.connect_or_fallback().await
                        {
                            idle_sockets.push(idle_rt);
                        }
                    }
                    for active_idx in 0..2u32 {
                        let w6_item = apply_effort_override(
                            generate_item(
                                cfg.seed,
                                "W6_idle_sockets",
                                CategoryId::Cat01BusinessChat,
                                disjoint_item_id(35, 6, 0, active_idx),
                                Some(128),
                                false,
                            )?,
                            effort_override,
                        );
                        w_turns_attempted += 1;
                        let t0 = run_start.elapsed().as_nanos() as u64;
                        let res = rt_adapter.run_standard_turn(&w6_item, run_start).await;
                        let t1 = run_start.elapsed().as_nanos() as u64;
                        let rec = match res {
                            Ok(turn) => realtime_turn_to_record(
                                "W6_idle_sockets",
                                &w6_item,
                                &turn,
                                t0,
                                t1,
                                false,
                            ),
                            Err(e) => realtime_err_to_record(
                                "W6_idle_sockets",
                                &w6_item,
                                &e.to_string(),
                                t0,
                                t1,
                                false,
                            ),
                        };
                        if rec.outcome == RequestOutcome::OkValid {
                            w_turns_succeeded += 1;
                        }
                        all_records.push(rec);
                    }
                    drop(idle_sockets);
                }
            } else {
                // HTTP/SSE fallback executes W1/W2/W5-OFF baseline and records into requests.jsonl
                w_turns_attempted += 1;
                let rec = adapter
                    .send_item(&w_base, run_start, 0, CancelMode::None, None)
                    .await?;
                if rec.outcome == RequestOutcome::OkValid {
                    w_turns_succeeded += 1;
                }
                all_records.push(rec);
            }
        }
    }

    if let Some(mut kept) = h2_kept_child {
        kill_process_group(&mut kept).await;
    }

    let elapsed_s = run_start.elapsed().as_secs_f64().max(1e-3);
    let nvml_end = nvml.as_ref().map(|p| p.sample());

    let validated_tokens: u64 = all_records
        .iter()
        .filter(|r| r.outcome == RequestOutcome::OkValid)
        .map(|r| {
            r.completion_tokens_server
                .unwrap_or(r.content_tokens_client) as u64
        })
        .sum();
    let (power_source, total_energy_j) = match (
        nvml_start_mj,
        nvml_end.as_ref().and_then(|s| s.total_energy_mj),
    ) {
        (Some(s), Some(e)) if e >= s => (PowerSource::GpuNvmlOnly, ((e - s) as f64) / 1000.0),
        _ => (PowerSource::TdpEstimated, 120.0 * elapsed_s),
    };
    let power_attribution = Some(compute_power_attribution(
        &CostModel::default(),
        power_source,
        total_energy_j,
        elapsed_s,
        validated_tokens.max(1),
        &[validated_tokens.max(1)],
    ));

    let aggregate_output_tok_s = (validated_tokens as f64) / elapsed_s;
    let (rich_telemetry_samples, ecu_events, thermal_summary) = telemetry_monitor
        .stop_and_summarize(aggregate_output_tok_s, cfg.room_temp_c)
        .await;

    let lag_report = lag_monitor.stop_and_summarize(&dispatch_lags_ns).await;
    let mut invalid_reasons = Vec::new();
    if !health.healthy {
        invalid_reasons.push("ENGINE_UNHEALTHY".to_string());
    }
    if !lag_report.valid {
        invalid_reasons.push(
            lag_report
                .invalid_reason
                .clone()
                .unwrap_or_else(|| "CLIENT_SCHEDULING_LAG_EXCEEDED".to_string()),
        );
    }
    if !thermal_summary.run_valid {
        invalid_reasons.extend(thermal_summary.invalid_reasons.clone());
    }
    let run_valid = invalid_reasons.is_empty();
    let invalid_reason = if invalid_reasons.is_empty() {
        None
    } else {
        Some(invalid_reasons.join("; "))
    };

    let req_path = run_dir.join("requests.jsonl");
    {
        let mut f = File::create(&req_path)?;
        for rec in &all_records {
            writeln!(f, "{}", serde_json::to_string(rec)?)?;
        }
    }

    let tele_path = run_dir.join("telemetry.jsonl");
    {
        let mut f = File::create(&tele_path)?;
        for sample in &rich_telemetry_samples {
            writeln!(f, "{}", serde_json::to_string(sample)?)?;
        }
        for ecu in &ecu_events {
            writeln!(f, "{}", serde_json::to_string(ecu)?)?;
        }
    }
    let thermal_csv_path = run_dir.join("thermal_telemetry.csv");
    write_thermal_telemetry_csv(&thermal_csv_path, &rich_telemetry_samples)?;
    let thermal_summary_path = run_dir.join("thermal_summary.json");
    fs::write(
        &thermal_summary_path,
        redact_string(&serde_json::to_string_pretty(&thermal_summary)?),
    )?;

    let req_sha = sha256_file_hex(&req_path)?;
    let thermal_summary_sha = sha256_file_hex(&thermal_summary_path)?;
    let thermal_csv_sha = sha256_file_hex(&thermal_csv_path)?;
    let parity_report_sha = sha256_file_hex(&parity_report_path)?;

    let method_card = MethodCard {
        schema_version: "2.0.0".to_string(),
        run_id: run_id.clone(),
        engine_label: redact_string(&cfg.engine_label),
        model: redact_string(&cfg.model),
        lane: cfg.lane,
        profile: cfg.profile,
        seed: cfg.seed,
        is_holdout: cfg.is_holdout,
        mix_profile: if cfg.include_vision {
            "full-11-category".to_string()
        } else {
            "text-only-renorm".to_string()
        },
        corpus_manifest_sha256: manifest.manifest_sha256,
        tokenizer_audit: "proxy-only".to_string(),
        ecu_probe_enabled: ecu_probe_used,
        ws_supported,
        ws_fallback_reason,
        valid: run_valid,
        invalid_reason,
        invalid_reasons,
        room_temp_c: cfg.room_temp_c,
        thermal_comparable: Some(thermal_summary.comparable),
        parity_passed: if parity_report.host_b.is_some() {
            Some(parity_report.passed)
        } else if !parity_report.passed {
            Some(false)
        } else {
            None
        },
        parity_cross_host_verified: Some(parity_report.cross_host_verified),
        parity_status: Some(parity_report.status.clone()),
        thermal_summary_sha256: Some(thermal_summary_sha.clone()),
        thermal_telemetry_csv_sha256: Some(thermal_csv_sha.clone()),
        runtime_parity_report_sha256: Some(parity_report_sha.clone()),
        lag_report,
        h2_status,
        h2_boot_samples_ms,
        n128k_status,
        b4_isolation_status,
        b5_normalized_jain,
        b6_recovery_pass_rate,
        b7_mem_drift_mib_per_hr,
        w_turns_attempted,
        w_turns_succeeded,
        wave_summaries,
        power_attribution,
        scenarios_executed,
        host_os: std::env::consts::OS.to_string(),
        host_arch: std::env::consts::ARCH.to_string(),
    };
    let card_path = run_dir.join("method_card.json");
    let card_json = redact_string(&serde_json::to_string_pretty(&method_card)?);
    fs::write(&card_path, card_json)?;

    let ok_count = all_records
        .iter()
        .filter(|r| r.outcome == RequestOutcome::OkValid)
        .count();
    let summary_note = format!("total={}, ok_valid={}", all_records.len(), ok_count);
    let card_sha = sha256_file_hex(&card_path)?;
    let ledger_path = cfg.out_dir.join("ledger.jsonl");
    let _ = append_ledger_entry_with_all_digests(
        &ledger_path,
        &run_id,
        &method_card.engine_label,
        cfg.lane.as_str(),
        method_card.valid,
        &summary_note,
        &ArtifactDigests {
            requests_sha256: req_sha,
            method_card_sha256: card_sha,
            thermal_summary_sha256: thermal_summary_sha,
            thermal_telemetry_csv_sha256: thermal_csv_sha,
            runtime_parity_report_sha256: parity_report_sha,
        },
    )?;

    Ok(run_dir)
}
