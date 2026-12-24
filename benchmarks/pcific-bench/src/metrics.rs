use crate::config::{CategoryId, CostModel, PowerSource, ReasoningEffort};
use crate::workloads::DeterministicRng;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

pub const STALL_THRESHOLD_MS: f64 = 250.0;
pub const READING_FLOOR_TOK_S: f64 = 10.0;
pub const MIN_REL_IMPROVEMENT_WIN: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestOutcome {
    OkValid,
    OkValidationFailed,
    TruncatedLength,
    SseErrorEvent,
    Http4xx,
    Http5xx,
    Timeout,
    TcpError,
    PartialStream,
    EmptyOutput,
    ClientCancelled,
}

impl RequestOutcome {
    pub fn is_slo_failure(&self) -> bool {
        !matches!(self, Self::OkValid | Self::ClientCancelled)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ChunkTiming {
    pub arrival_ns: u64,
    pub tokens: usize,
    pub is_content: bool,
    pub is_tool_call: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamMetricSummary {
    pub stall_count: usize,
    pub tool_call_gap_count: usize,
    pub longest_stall_ms: f64,
    pub burst_ratio: f64,
    pub pct_content_windows_ge_10tps: f64,
    pub pct_all_windows_ge_10tps: f64,
    pub min_1s_tok_s: f64,
    pub itl_chunk_ms: Vec<f64>,
    pub itl_per_token_ms: Vec<f64>,
}

/// Computes ITL, stall count (separating tool-call gaps), and 1-second sliding windows.
/// Content-only 10 tok/s windows start at `t_first_content_ns` (excluding the thinking phase).
pub fn compute_stream_metrics(
    chunks: &[ChunkTiming],
    t_first_any_ns: u64,
    t_first_content_ns: u64,
    t_done_ns: u64,
) -> StreamMetricSummary {
    let mut stall_count = 0usize;
    let mut tool_call_gap_count = 0usize;
    let mut longest_stall_ms = 0.0f64;
    let mut itl_chunk_ms = Vec::new();
    let mut itl_per_token_ms = Vec::new();

    for w in chunks.windows(2) {
        let gap_ms = (w[1].arrival_ns.saturating_sub(w[0].arrival_ns) as f64) / 1_000_000.0;
        itl_chunk_ms.push(gap_ms);
        let tok = w[1].tokens.max(1);
        let amortized = gap_ms / (tok as f64);
        for _ in 0..tok {
            itl_per_token_ms.push(amortized);
        }
        if gap_ms > STALL_THRESHOLD_MS {
            if w[1].is_tool_call {
                tool_call_gap_count += 1;
            } else {
                stall_count += 1;
                if gap_ms > longest_stall_ms {
                    longest_stall_ms = gap_ms;
                }
            }
        }
    }

    let burst_ratio = if chunks.is_empty() {
        0.0
    } else {
        let total_toks: usize = chunks.iter().map(|c| c.tokens).sum();
        (total_toks as f64) / (chunks.len() as f64)
    };

    let (pct_content_windows_ge_10tps, min_content_1s) =
        sliding_1s_windows(chunks, t_first_content_ns, t_done_ns, true);
    let (pct_all_windows_ge_10tps, min_all_1s) =
        sliding_1s_windows(chunks, t_first_any_ns, t_done_ns, false);

    StreamMetricSummary {
        stall_count,
        tool_call_gap_count,
        longest_stall_ms,
        burst_ratio,
        pct_content_windows_ge_10tps,
        pct_all_windows_ge_10tps,
        min_1s_tok_s: min_content_1s.min(min_all_1s),
        itl_chunk_ms,
        itl_per_token_ms,
    }
}

fn sliding_1s_windows(
    chunks: &[ChunkTiming],
    t_start_ns: u64,
    t_end_ns: u64,
    content_only: bool,
) -> (f64, f64) {
    let one_sec_ns = 1_000_000_000u64;
    let step_ns = 100_000_000u64;
    if t_end_ns.saturating_sub(t_start_ns) < one_sec_ns {
        let toks: usize = chunks
            .iter()
            .filter(|c| !content_only || c.is_content)
            .map(|c| c.tokens)
            .sum();
        let dur_s = ((t_end_ns.saturating_sub(t_start_ns) as f64) / 1e9).max(1e-3);
        let rate = (toks as f64) / dur_s;
        return (if rate >= READING_FLOOR_TOK_S { 100.0 } else { 0.0 }, rate);
    }

    let mut total_windows = 0usize;
    let mut passing_windows = 0usize;
    let mut min_rate = f64::INFINITY;
    let mut w = t_start_ns;
    while w + one_sec_ns <= t_end_ns {
        let w_end = w + one_sec_ns;
        let toks: usize = chunks
            .iter()
            .filter(|c| {
                (!content_only || c.is_content) && c.arrival_ns >= w && c.arrival_ns <= w_end
            })
            .map(|c| c.tokens)
            .sum();
        let rate = toks as f64;
        if rate >= READING_FLOOR_TOK_S {
            passing_windows += 1;
        }
        if rate < min_rate {
            min_rate = rate;
        }
        total_windows += 1;
        w += step_ns;
    }

    let pct = if total_windows == 0 {
        100.0
    } else {
        100.0 * (passing_windows as f64) / (total_windows as f64)
    };
    (pct, if min_rate.is_finite() { min_rate } else { 0.0 })
}

pub fn extra_ttft_ms_for_prompt(prompt_tokens: usize) -> f64 {
    if prompt_tokens <= 8192 {
        0.0
    } else {
        1000.0 * ((prompt_tokens - 8192) as f64 / 8192.0)
    }
}

pub fn request_slo_pass(
    outcome: RequestOutcome,
    prompt_tokens: usize,
    ttft_content_ms: Option<f64>,
    tpot_ms: Option<f64>,
    ttft_budget_ms: f64,
    tpot_budget_ms: f64,
) -> bool {
    if outcome != RequestOutcome::OkValid {
        return false;
    }
    let Some(ttft) = ttft_content_ms else {
        return false;
    };
    let effective_ttft = ttft_budget_ms + extra_ttft_ms_for_prompt(prompt_tokens);
    if ttft > effective_ttft {
        return false;
    }
    if let Some(tpot) = tpot_ms
        && tpot > tpot_budget_ms
    {
        return false;
    }
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestRecord {
    pub scenario: String,
    pub category: CategoryId,
    pub item_id: u64,
    pub session_id: Option<String>,
    pub turn_index: usize,
    pub reasoning_effort_sent: ReasoningEffort,
    pub t_scheduled_ns: u64,
    pub t_dispatch_ns: u64,
    pub t_tcp_connected_ns: u64,
    pub t_request_sent_ns: u64,
    pub t_headers_recv_ns: u64,
    pub t_first_sse_ns: Option<u64>,
    pub t_first_think_ns: Option<u64>,
    pub t_first_content_ns: Option<u64>,
    pub t_done_ns: u64,
    pub prompt_tokens_calibrated: usize,
    pub prompt_tokens_server: Option<usize>,
    pub reasoning_tokens_client: usize,
    pub reasoning_tokens_server: Option<usize>,
    pub content_tokens_client: usize,
    pub completion_tokens_server: Option<usize>,
    pub cached_tokens_server: Option<usize>,
    pub finish_reason: Option<String>,
    pub outcome: RequestOutcome,
    pub validation_errors: Vec<String>,
    pub ttft_content_ms: Option<f64>,
    pub ttft_content_e2e_ms: Option<f64>,
    pub ttft_think_ms: Option<f64>,
    pub tpot_ms: Option<f64>,
    pub tpot_content_ms: Option<f64>,
    pub burst_ratio: f64,
    pub stall_count: usize,
    pub tool_call_gap_count: usize,
    pub longest_stall_ms: f64,
    pub pct_content_windows_ge_10tps: f64,
    pub pct_all_windows_ge_10tps: f64,
    pub min_1s_tok_s: f64,
    pub slo_pass_interactive: bool,
    pub slo_pass_standard: bool,
    pub slo_pass_relaxed: bool,
    pub cancel_phase: Option<String>,
    pub server_reported_wasted_prefill_tokens: Option<usize>,
    #[serde(default)]
    pub token_audit_rel_diff: Option<f64>,
    #[serde(default)]
    pub token_audit_mismatch: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveSummary {
    pub scenario: String,
    pub wave_index: usize,
    pub concurrency: usize,
    pub wall_secs: f64,
    pub validated_tokens: u64,
    pub slo_passed_requests: usize,
    pub total_requests: usize,
    pub aggregate_goodput_tok_s: f64,
    pub slo_goodput_req_s: f64,
}

/// Pre-registered minimum sample size per quantile: `p <= 0.5 => 20`, else `ceil(10 / (1 - p))`.
pub fn min_samples_for_quantile(p: f64) -> usize {
    if p <= 0.5 {
        20
    } else {
        (10.0 / (1.0 - p)).ceil() as usize
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum QuantileResult {
    Value {
        censored: f64,
        uncensored_ok_only: Option<f64>,
        n: usize,
    },
    InsufficientN {
        n: usize,
        required: usize,
    },
}

pub fn empirical_quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() as f64) * p).ceil().max(1.0) as usize - 1;
    sorted[idx.min(sorted.len() - 1)]
}

/// Computes censored quantile (failed requests = `+inf`) with `INSUFFICIENT_N` guard.
pub fn censored_quantile(samples: &[(f64, bool)], p: f64) -> QuantileResult {
    let required = min_samples_for_quantile(p);
    if samples.len() < required {
        return QuantileResult::InsufficientN {
            n: samples.len(),
            required,
        };
    }

    let mut censored_vals: Vec<f64> = samples
        .iter()
        .map(|&(v, ok)| if ok && v.is_finite() { v } else { f64::INFINITY })
        .collect();
    censored_vals.sort_by(|a, b| a.total_cmp(b));
    let censored = empirical_quantile(&censored_vals, p);

    let mut ok_vals: Vec<f64> = samples
        .iter()
        .filter(|&&(v, ok)| ok && v.is_finite())
        .map(|&(v, _)| v)
        .collect();
    ok_vals.sort_by(|a, b| a.total_cmp(b));
    let uncensored_ok_only = if ok_vals.is_empty() {
        None
    } else {
        Some(empirical_quantile(&ok_vals, p))
    };

    QuantileResult::Value {
        censored,
        uncensored_ok_only,
        n: samples.len(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapComparison {
    pub point_a: f64,
    pub point_b: f64,
    pub diff_ci_95: (f64, f64),
    pub ratio_ci_95: (f64, f64),
    pub rel_improvement: f64,
    pub p_value_approx: f64,
    pub has_infinite_tail: bool,
}

fn sorted_quantile_copy(vals: &[f64], p: f64) -> f64 {
    let mut tmp = vals.to_vec();
    tmp.sort_by(|a, b| a.total_cmp(b));
    empirical_quantile(&tmp, p)
}

/// Deterministic 10,000-resample paired or unpaired bootstrap 95% difference and ratio CIs.
/// Handles censored `+inf` failures safely using a finite high sentinel cap so CI bounds are never `NaN`.
pub fn bootstrap_diff_and_ratio(
    a: &[f64],
    b: &[f64],
    quantile_p: f64,
    paired: bool,
    lower_is_better: bool,
    resamples: usize,
    seed: u64,
) -> BootstrapComparison {
    let raw_point_a = sorted_quantile_copy(a, quantile_p);
    let raw_point_b = sorted_quantile_copy(b, quantile_p);
    let has_infinite_tail = !raw_point_a.is_finite() || !raw_point_b.is_finite();

    // Compute a deterministic finite sentinel cap above all finite values to prevent `inf - inf = NaN`
    let max_finite = a
        .iter()
        .chain(b.iter())
        .copied()
        .filter(|v| v.is_finite())
        .fold(1000.0f64, f64::max);
    let sentinel = max_finite * 10.0;

    let safe_a: Vec<f64> = a
        .iter()
        .map(|&v| if v.is_finite() { v } else { sentinel })
        .collect();
    let safe_b: Vec<f64> = b
        .iter()
        .map(|&v| if v.is_finite() { v } else { sentinel })
        .collect();

    let point_a = sorted_quantile_copy(&safe_a, quantile_p);
    let point_b = sorted_quantile_copy(&safe_b, quantile_p);

    let rel_improvement = if point_b.abs() < 1e-12 || has_infinite_tail {
        0.0
    } else if lower_is_better {
        (point_b - point_a) / point_b
    } else {
        (point_a - point_b) / point_b
    };

    let b_count = resamples.max(100);
    let mut rng = DeterministicRng::from_domain(seed ^ 0x57A7_B007, "bootstrap", 0);
    let mut diffs = Vec::with_capacity(b_count);
    let mut ratios = Vec::with_capacity(b_count);
    let mut buf_a = Vec::with_capacity(safe_a.len());
    let mut buf_b = Vec::with_capacity(safe_b.len());

    let pair_n = safe_a.len().min(safe_b.len());
    let mut better_count = 0usize;
    let mut worse_count = 0usize;
    let mut tie_count = 0usize;

    for _ in 0..b_count {
        buf_a.clear();
        buf_b.clear();
        if paired && pair_n > 0 {
            for _ in 0..pair_n {
                let idx = rng.gen_range_usize(0, pair_n);
                buf_a.push(safe_a[idx]);
                buf_b.push(safe_b[idx]);
            }
        } else {
            for _ in 0..safe_a.len() {
                let idx = rng.gen_range_usize(0, safe_a.len());
                buf_a.push(safe_a[idx]);
            }
            for _ in 0..safe_b.len() {
                let idx = rng.gen_range_usize(0, safe_b.len());
                buf_b.push(safe_b[idx]);
            }
        }

        buf_a.sort_by(|x, y| x.total_cmp(y));
        buf_b.sort_by(|x, y| x.total_cmp(y));
        let qa = empirical_quantile(&buf_a, quantile_p);
        let qb = empirical_quantile(&buf_b, quantile_p);
        let d = qa - qb;
        let r = if qb.abs() < 1e-12 { 1.0 } else { qa / qb };
        diffs.push(d);
        ratios.push(r);
        if d.abs() < 1e-12 {
            tie_count += 1;
        } else if (lower_is_better && d < 0.0) || (!lower_is_better && d > 0.0) {
            better_count += 1;
        } else {
            worse_count += 1;
        }
    }

    diffs.sort_by(|x, y| x.total_cmp(y));
    ratios.sort_by(|x, y| x.total_cmp(y));
    let diff_ci_95 = (
        empirical_quantile(&diffs, 0.025),
        empirical_quantile(&diffs, 0.975),
    );
    let ratio_ci_95 = (
        empirical_quantile(&ratios, 0.025),
        empirical_quantile(&ratios, 0.975),
    );
    // Exact two-sided mid-p bootstrap p-value: identical ties (d == 0) yield p == 1.0 (never 0.0)
    let tail_prob =
        ((better_count.min(worse_count) as f64) + 0.5 * (tie_count as f64)) / (b_count as f64);
    let p_value_approx = (2.0 * tail_prob).clamp(0.0, 1.0);

    BootstrapComparison {
        point_a: if raw_point_a.is_finite() {
            raw_point_a
        } else {
            f64::INFINITY
        },
        point_b: if raw_point_b.is_finite() {
            raw_point_b
        } else {
            f64::INFINITY
        },
        diff_ci_95,
        ratio_ci_95,
        rel_improvement,
        p_value_approx,
        has_infinite_tail,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ComparisonVerdict {
    Win,
    Loss,
    Tie,
    NoContest,
}

/// Evaluates WIN/LOSS/TIE/NO CONTEST using the 95% difference/ratio CI (never marginal overlap)
/// and >= 5.0% practical effect threshold. Invalid or insufficient-N arms yield NO CONTEST.
pub fn evaluate_verdict(
    a_valid: bool,
    b_valid: bool,
    sufficient_n: bool,
    cmp: &BootstrapComparison,
    lower_is_better: bool,
) -> ComparisonVerdict {
    if !a_valid || !b_valid || !sufficient_n {
        return ComparisonVerdict::NoContest;
    }
    // P2-5: If one arm has >50% failures (+inf censored median) while the other is finite,
    // the mostly-failing arm loses cleanly (NO CONTEST only when BOTH fail >50% or invalid).
    match (cmp.point_a.is_finite(), cmp.point_b.is_finite()) {
        (true, false) => return ComparisonVerdict::Win,
        (false, true) => return ComparisonVerdict::Loss,
        (false, false) => return ComparisonVerdict::NoContest,
        (true, true) => {}
    }

    let a_strictly_better = if lower_is_better {
        cmp.diff_ci_95.1 < 0.0 && cmp.ratio_ci_95.1 < 1.0
    } else {
        cmp.diff_ci_95.0 > 0.0 && cmp.ratio_ci_95.0 > 1.0
    };
    let b_strictly_better = if lower_is_better {
        cmp.diff_ci_95.0 > 0.0 && cmp.ratio_ci_95.0 > 1.0
    } else {
        cmp.diff_ci_95.1 < 0.0 && cmp.ratio_ci_95.1 < 1.0
    };

    if a_strictly_better && cmp.rel_improvement >= MIN_REL_IMPROVEMENT_WIN {
        ComparisonVerdict::Win
    } else if b_strictly_better && cmp.rel_improvement <= -MIN_REL_IMPROVEMENT_WIN {
        ComparisonVerdict::Loss
    } else {
        ComparisonVerdict::Tie
    }
}

/// Holm-Bonferroni step-down multiplicity filter across pre-registered primary WIN rows.
pub fn apply_holm_bonferroni(p_values: &[f64], alpha: f64) -> Vec<bool> {
    let m = p_values.len();
    let mut indexed: Vec<(usize, f64)> = p_values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut significant = vec![false; m];
    for (rank, &(orig_idx, p)) in indexed.iter().enumerate() {
        let thresh = alpha / ((m - rank) as f64);
        if p <= thresh {
            significant[orig_idx] = true;
        } else {
            break;
        }
    }
    significant
}

fn t_crit_975(df: usize) -> f64 {
    match df {
        0 => f64::INFINITY,
        1 => 12.706,
        2 => 4.303,
        3 => 3.182,
        4 => 2.776,
        5 => 2.571,
        6 => 2.447,
        7 => 2.365,
        8 => 2.306,
        9 => 2.262,
        10 => 2.228,
        11..=15 => 2.160,
        16..=20 => 2.093,
        21..=30 => 2.045,
        _ => 1.960,
    }
}

/// Two-sample Welch-Satterthwaite log-ratio Student-t 95% CI across independent replicate runs.
pub fn student_t_log_ratio_ci(replicates_a: &[f64], replicates_b: &[f64]) -> Option<(f64, f64)> {
    if replicates_a.len() < 3 || replicates_b.len() < 3 {
        return None;
    }
    if replicates_a.iter().any(|&v| v <= 0.0 || !v.is_finite())
        || replicates_b.iter().any(|&v| v <= 0.0 || !v.is_finite())
    {
        return None;
    }
    let ya: Vec<f64> = replicates_a.iter().map(|v| v.ln()).collect();
    let yb: Vec<f64> = replicates_b.iter().map(|v| v.ln()).collect();
    let na = ya.len() as f64;
    let nb = yb.len() as f64;
    let ma = ya.iter().sum::<f64>() / na;
    let mb = yb.iter().sum::<f64>() / nb;
    let va = ya.iter().map(|x| (x - ma).powi(2)).sum::<f64>() / (na - 1.0);
    let vb = yb.iter().map(|x| (x - mb).powi(2)).sum::<f64>() / (nb - 1.0);
    let se_sq = va / na + vb / nb;
    if se_sq <= 0.0 {
        let ratio = (ma - mb).exp();
        return Some((ratio, ratio));
    }
    let df_num = se_sq * se_sq;
    let df_den = ((va / na).powi(2) / (na - 1.0)) + ((vb / nb).powi(2) / (nb - 1.0));
    let df = (df_num / df_den).floor().max(1.0) as usize;
    let half = t_crit_975(df) * se_sq.sqrt();
    let diff = ma - mb;
    Some(((diff - half).exp(), (diff + half).exp()))
}

/// Normalized Jain's Fairness Index: normalizes each tenant's throughput by its isolated baseline.
pub fn normalized_jain_index(measured_tps: &[f64], isolated_tps: &[f64]) -> f64 {
    let n = measured_tps.len().min(isolated_tps.len());
    if n == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for i in 0..n {
        let base = isolated_tps[i].max(1e-9);
        let r = (measured_tps[i].max(0.0)) / base;
        sum += r;
        sum_sq += r * r;
    }
    if sum_sq <= 0.0 {
        0.0
    } else {
        (sum * sum) / ((n as f64) * sum_sq)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PowerAttribution {
    pub power_source: PowerSource,
    pub total_joules_per_valid_tok: f64,
    pub above_idle_joules_per_valid_tok: f64,
    pub usd_per_1m_valid_tok: f64,
    pub tenant_joule_shares: Vec<f64>,
}

pub fn power_from_counters(
    start_mj: Option<u64>,
    end_mj: Option<u64>,
    elapsed_secs: f64,
    validated_tokens: u64,
) -> Option<PowerAttribution> {
    let delta = end_mj?.checked_sub(start_mj?)?;
    if delta == 0 || validated_tokens == 0 {
        return None;
    }
    Some(compute_power_attribution(
        &CostModel::default(),
        PowerSource::GpuNvmlOnly,
        delta as f64 / 1000.,
        elapsed_secs,
        validated_tokens,
        &[validated_tokens],
    ))
}

pub fn compute_power_attribution(
    cost: &CostModel,
    power_source: PowerSource,
    total_energy_joules: f64,
    elapsed_secs: f64,
    validated_tokens: u64,
    tenant_tokens: &[u64],
) -> PowerAttribution {
    let toks = validated_tokens.max(1) as f64;
    let total_j_per_tok = total_energy_joules / toks;
    let idle_joules = cost.idle_power_watts * elapsed_secs.max(0.0);
    let above_idle_j = (total_energy_joules - idle_joules).max(0.0);
    let above_idle_j_per_tok = above_idle_j / toks;

    let hours = elapsed_secs.max(1e-6) / 3600.0;
    let life_hours =
        cost.depreciation_months * 30.4375 * 24.0 * cost.target_utilization.max(0.05);
    let hw_usd = (cost.hardware_purchase_usd / life_hours) * hours;
    let kwh = (total_energy_joules / 3_600_000.0) * cost.facility_pue;
    let elec_usd = kwh * cost.electricity_usd_per_kwh;
    let usd_per_1m_valid_tok = ((hw_usd + elec_usd) / toks) * 1_000_000.0;

    let sum_tenant: u64 = tenant_tokens.iter().sum();
    let tenant_joule_shares = if sum_tenant == 0 {
        vec![0.0; tenant_tokens.len()]
    } else {
        tenant_tokens
            .iter()
            .map(|&t| total_energy_joules * ((t as f64) / (sum_tenant as f64)))
            .collect()
    };

    PowerAttribution {
        power_source,
        total_joules_per_valid_tok: total_j_per_tok,
        above_idle_joules_per_valid_tok: above_idle_j_per_tok,
        usd_per_1m_valid_tok,
        tenant_joule_shares,
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArtifactDigests {
    pub requests_sha256: String,
    pub method_card_sha256: String,
    pub thermal_summary_sha256: String,
    pub thermal_telemetry_csv_sha256: String,
    pub runtime_parity_report_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerPayload {
    pub prev_hash: String,
    pub run_id: String,
    pub engine: String,
    pub lane: String,
    pub valid: bool,
    pub summary_note: String,
    pub requests_sha256: String,
    pub method_card_sha256: String,
    #[serde(default)]
    pub thermal_summary_sha256: String,
    #[serde(default)]
    pub thermal_telemetry_csv_sha256: String,
    #[serde(default)]
    pub runtime_parity_report_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub run_id: String,
    pub engine: String,
    pub lane: String,
    pub valid: bool,
    pub summary_note: String,
    pub requests_sha256: String,
    pub method_card_sha256: String,
    #[serde(default)]
    pub thermal_summary_sha256: String,
    #[serde(default)]
    pub thermal_telemetry_csv_sha256: String,
    #[serde(default)]
    pub runtime_parity_report_sha256: String,
    pub prev_hash: String,
    pub entry_hash: String,
}

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(hex::encode(h.finalize()))
}

fn compute_ledger_hash_canonical(payload: &LedgerPayload) -> Result<String> {
    let canonical = serde_json::to_string(payload)?;
    let mut h = Sha256::new();
    h.update(canonical.as_bytes());
    Ok(hex::encode(h.finalize()))
}

pub fn append_ledger_entry_with_all_digests(
    ledger_path: &Path,
    run_id: &str,
    engine: &str,
    lane: &str,
    valid: bool,
    summary_note: &str,
    digests: &ArtifactDigests,
) -> Result<LedgerEntry> {
    let prev_hash = if ledger_path.exists() {
        let file = fs::File::open(ledger_path)?;
        let reader = BufReader::new(file);
        let mut last_hash = "GENESIS".to_string();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let entry: LedgerEntry = serde_json::from_str(&line)?;
            last_hash = entry.entry_hash;
        }
        last_hash
    } else {
        "GENESIS".to_string()
    };

    let payload = LedgerPayload {
        prev_hash: prev_hash.clone(),
        run_id: run_id.to_string(),
        engine: engine.to_string(),
        lane: lane.to_string(),
        valid,
        summary_note: summary_note.to_string(),
        requests_sha256: digests.requests_sha256.clone(),
        method_card_sha256: digests.method_card_sha256.clone(),
        thermal_summary_sha256: digests.thermal_summary_sha256.clone(),
        thermal_telemetry_csv_sha256: digests.thermal_telemetry_csv_sha256.clone(),
        runtime_parity_report_sha256: digests.runtime_parity_report_sha256.clone(),
    };
    let entry_hash = compute_ledger_hash_canonical(&payload)?;
    let entry = LedgerEntry {
        run_id: payload.run_id,
        engine: payload.engine,
        lane: payload.lane,
        valid: payload.valid,
        summary_note: payload.summary_note,
        requests_sha256: payload.requests_sha256,
        method_card_sha256: payload.method_card_sha256,
        thermal_summary_sha256: payload.thermal_summary_sha256,
        thermal_telemetry_csv_sha256: payload.thermal_telemetry_csv_sha256,
        runtime_parity_report_sha256: payload.runtime_parity_report_sha256,
        prev_hash,
        entry_hash,
    };

    if let Some(parent) = ledger_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ledger_path)?;
    writeln!(f, "{}", serde_json::to_string(&entry)?)?;
    Ok(entry)
}

pub fn append_ledger_entry_with_digests(
    ledger_path: &Path,
    run_id: &str,
    engine: &str,
    lane: &str,
    valid: bool,
    summary_note: &str,
    digests: (&str, &str),
) -> Result<LedgerEntry> {
    append_ledger_entry_with_all_digests(
        ledger_path,
        run_id,
        engine,
        lane,
        valid,
        summary_note,
        &ArtifactDigests {
            requests_sha256: digests.0.to_string(),
            method_card_sha256: digests.1.to_string(),
            ..ArtifactDigests::default()
        },
    )
}

pub fn append_ledger_entry(
    ledger_path: &Path,
    run_id: &str,
    engine: &str,
    lane: &str,
    valid: bool,
    summary_note: &str,
) -> Result<LedgerEntry> {
    append_ledger_entry_with_digests(ledger_path, run_id, engine, lane, valid, summary_note, ("", ""))
}

fn verify_artifact_digest(
    run_dir: &Path,
    run_id: &str,
    file_name: &str,
    expected_sha256: &str,
) -> Result<()> {
    if expected_sha256.is_empty() {
        return Ok(());
    }
    let path = run_dir.join(file_name);
    if !path.exists() {
        bail!(
            "ledger artifact missing for run '{}': {}",
            run_id,
            path.display()
        );
    }
    let actual = sha256_file_hex(&path)?;
    if actual != expected_sha256 {
        bail!("artifact tamper detected for run '{run_id}': {file_name} SHA-256 mismatch");
    }
    Ok(())
}

pub fn verify_ledger_chain_and_collect_entries(ledger_path: &Path) -> Result<Vec<LedgerEntry>> {
    if !ledger_path.exists() {
        bail!("ledger file not found at {}", ledger_path.display());
    }
    let runs_root = ledger_path.parent();
    let file = fs::File::open(ledger_path)?;
    let reader = BufReader::new(file);
    let mut expected_prev = "GENESIS".to_string();
    let mut entries = Vec::new();

    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let entry: LedgerEntry = serde_json::from_str(&line)?;
        if entry.prev_hash != expected_prev {
            bail!(
                "ledger chain broken at line {}: prev_hash mismatch",
                idx + 1
            );
        }
        let payload = LedgerPayload {
            prev_hash: entry.prev_hash.clone(),
            run_id: entry.run_id.clone(),
            engine: entry.engine.clone(),
            lane: entry.lane.clone(),
            valid: entry.valid,
            summary_note: entry.summary_note.clone(),
            requests_sha256: entry.requests_sha256.clone(),
            method_card_sha256: entry.method_card_sha256.clone(),
            thermal_summary_sha256: entry.thermal_summary_sha256.clone(),
            thermal_telemetry_csv_sha256: entry.thermal_telemetry_csv_sha256.clone(),
            runtime_parity_report_sha256: entry.runtime_parity_report_sha256.clone(),
        };
        let recomputed = compute_ledger_hash_canonical(&payload)?;
        if entry.entry_hash != recomputed {
            bail!(
                "ledger tamper detected at line {}: entry_hash mismatch",
                idx + 1
            );
        }
        // Verify on-disk SHA-256 digests for ALL artifacts recorded in the ledger entry
        if let Some(root) = runs_root {
            let run_dir = root.join(&entry.run_id);
            verify_artifact_digest(
                &run_dir,
                &entry.run_id,
                "requests.jsonl",
                &entry.requests_sha256,
            )?;
            verify_artifact_digest(
                &run_dir,
                &entry.run_id,
                "method_card.json",
                &entry.method_card_sha256,
            )?;
            verify_artifact_digest(
                &run_dir,
                &entry.run_id,
                "thermal_summary.json",
                &entry.thermal_summary_sha256,
            )?;
            verify_artifact_digest(
                &run_dir,
                &entry.run_id,
                "thermal_telemetry.csv",
                &entry.thermal_telemetry_csv_sha256,
            )?;
            verify_artifact_digest(
                &run_dir,
                &entry.run_id,
                "runtime_parity_report.json",
                &entry.runtime_parity_report_sha256,
            )?;
        }
        expected_prev = entry.entry_hash.clone();
        entries.push(entry);
    }
    Ok(entries)
}

pub fn verify_ledger_chain(ledger_path: &Path) -> Result<usize> {
    Ok(verify_ledger_chain_and_collect_entries(ledger_path)?.len())
}
