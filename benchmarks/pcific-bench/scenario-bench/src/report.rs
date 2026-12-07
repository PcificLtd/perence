use crate::fixtures::FlowKind;
use crate::runner::ScenarioEvent;
use crate::score::{AggregateScore, DistributionStats, HappyTargetsMs, RepeatScore};
use crate::timeline::ReasoningEffort;
use anyhow::{Context, Result};
use bench_infra::parity::RuntimeParityReport;
use bench_infra::telemetry::ThermalSummary;
use serde::{Deserialize, Serialize};
use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub benchmark_version: String,
    pub marketplace: String,
    pub seed: u64,
    pub repeats: usize,
    pub profile_name: String,
    pub is_headline: bool,
    pub stress_only: bool,
    pub reasoning_effort: ReasoningEffort,
    pub transport_used: String,
    pub model: String,
    pub happy_targets_ms: HappyTargetsMs,
    pub parity_report: RuntimeParityReport,
    pub telemetry_summary: Option<ThermalSummary>,
    pub repeat_scores: Vec<RepeatScore>,
    pub aggregate: AggregateScore,
}

pub fn write_events_jsonl(path: &Path, events: &[ScenarioEvent]) -> Result<()> {
    let mut f = File::create(path)
        .with_context(|| format!("failed to create event log '{}'", path.display()))?;
    for ev in events {
        let line = serde_json::to_string(ev)?;
        writeln!(f, "{line}")?;
    }
    Ok(())
}

pub fn read_events_jsonl(path: &Path) -> Result<Vec<ScenarioEvent>> {
    let f = File::open(path)
        .with_context(|| format!("failed to open event log '{}'", path.display()))?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(&line)?);
    }
    Ok(out)
}

fn fmt_dist(d: &DistributionStats, unit: &str) -> String {
    if d.n == 0 {
        return "n/a".to_string();
    }
    if d.n == 1 {
        format!("{:.1}{unit}", d.mean)
    } else {
        format!(
            "{:.1}{unit} (sd {:.1}, min {:.1}, max {:.1})",
            d.mean, d.std_dev, d.min, d.max
        )
    }
}

fn fmt_pct_dist(d: &DistributionStats) -> String {
    if d.n == 0 {
        return "n/a".to_string();
    }
    if d.n == 1 {
        format!("{:.1}%", d.mean * 100.0)
    } else {
        format!(
            "{:.1}% (min {:.1}%, max {:.1}%)",
            d.mean * 100.0,
            d.min * 100.0,
            d.max * 100.0
        )
    }
}

pub fn render_markdown_summary(report: &BenchmarkReport) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# {} Marketplace Scenario Benchmark Summary", report.marketplace);
    let _ = writeln!(md);
    let _ = writeln!(md, "| Field | Value |");
    let _ = writeln!(md, "|---|---|");
    let _ = writeln!(md, "| Profile | `{}` (headline: {}, stress_only: {}) |", report.profile_name, report.is_headline, report.stress_only);
    let _ = writeln!(md, "| Model | `{}` |", report.model);
    let _ = writeln!(md, "| Seed | `{}` |", report.seed);
    let _ = writeln!(md, "| Repeats | `{}` |", report.repeats);
    let _ = writeln!(md, "| Reasoning Effort | `{}` |", report.reasoning_effort.as_str());
    let _ = writeln!(md, "| Transport | `{}` |", report.transport_used);
    let _ = writeln!(
        md,
        "| Runtime Parity Gate | `{}` ({}) |",
        if report.parity_report.passed { "PASS" } else { "FAIL" },
        report.parity_report.mode
    );
    if let Some(ref therm) = report.telemetry_summary {
        let peak_t = therm
            .gpu_temp_peak_c
            .map(|t| format!("{t:.1} C"))
            .unwrap_or_else(|| "n/a".to_string());
        let avg_w = therm
            .power_draw_mean_w
            .map(|w| format!("{w:.1} W"))
            .unwrap_or_else(|| "n/a".to_string());
        let throttled = therm.throttled_seconds_by_reason.values().any(|&s| s > 0.0);
        let _ = writeln!(
            md,
            "| Thermal / Telemetry | peak temp {}, avg power {}, throttled: {}, xid_new: {}, valid: {} |",
            peak_t, avg_w, throttled, therm.xid_new_count, therm.run_valid
        );
    }

    let _ = writeln!(md);
    let _ = writeln!(md, "## Per-Flow Latency, Throughput, and Happy-Target Share");
    let _ = writeln!(md);
    let _ = writeln!(
        md,
        "| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |"
    );
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|---|---|");

    let mut rows: Vec<(&str, &crate::score::AggregateFlowDistributions)> = vec![
        ("Overall", &report.aggregate.overall),
    ];
    for (label, flow) in [
        ("Studio", FlowKind::Studio),
        ("Guard", FlowKind::Guard),
        ("Ask", FlowKind::Ask),
    ] {
        if let Some(f) = report.aggregate.by_flow.get(&flow) {
            rows.push((label, f));
        }
    }

    for (label, agg) in rows {
        let _ = writeln!(
            md,
            "| {} | {:.0} ms | {} | {} | {} | {} / {} | {} | {} / {} | {} | {} | {} |",
            label,
            agg.happy_target_ms,
            fmt_pct_dist(&agg.happy_target_share),
            fmt_dist(&agg.ttft_p50_ms, " ms"),
            fmt_dist(&agg.ttft_after_thinking_p50_ms, " ms"),
            fmt_dist(&agg.e2e_p50_ms, " ms"),
            fmt_dist(&agg.e2e_p95_ms, " ms"),
            fmt_dist(&agg.output_tok_per_sec_p50, ""),
            fmt_dist(&agg.itl_p50_ms, " ms"),
            fmt_dist(&agg.itl_p95_ms, " ms"),
            fmt_dist(&agg.queue_wait_p50_ms, " ms"),
            agg.slow_requests_total,
            agg.error_requests_total
        );
    }

    let _ = writeln!(md);
    let _ = writeln!(md, "## Correctness and Cancel Isolation");
    let _ = writeln!(md);
    let _ = writeln!(md, "| Check | Score Across Repeats |");
    let _ = writeln!(md, "|---|---|");
    let _ = writeln!(
        md,
        "| Guard Valid Strict JSON | {} |",
        fmt_pct_dist(&report.aggregate.valid_json_rate)
    );
    let _ = writeln!(
        md,
        "| Guard Verdict Accuracy | {} |",
        fmt_pct_dist(&report.aggregate.guard_verdict_accuracy)
    );
    let _ = writeln!(
        md,
        "| Schema-Valid Tool Calls | {} |",
        fmt_pct_dist(&report.aggregate.schema_valid_tool_rate)
    );
    let _ = writeln!(
        md,
        "| Studio Batching Used | {} |",
        fmt_pct_dist(&report.aggregate.batching_rate)
    );
    let _ = writeln!(
        md,
        "| Studio Clarifying Question Asked | {} |",
        fmt_pct_dist(&report.aggregate.clarifying_question_rate)
    );
    let _ = writeln!(
        md,
        "| Ask Required Documents Requested | {} |",
        fmt_pct_dist(&report.aggregate.documents_requested_rate)
    );
    let _ = writeln!(
        md,
        "| Ask Follow-Up Context Preserved | {} |",
        fmt_pct_dist(&report.aggregate.followup_context_rate)
    );
    let _ = writeln!(
        md,
        "| Cancel Stop Latency p50 | {} |",
        fmt_dist(&report.aggregate.cancel_stop_p50_ms, " ms")
    );
    let _ = writeln!(
        md,
        "| Cancel Leaked Tokens (Total) | {} |",
        report.aggregate.cancel_leaked_tokens_total
    );
    let _ = writeln!(
        md,
        "| Other Sessions Corrupted by Cancel | {} |",
        report.aggregate.cancel_corrupted_sessions_total
    );

    md
}

pub fn write_report_bundle(
    out_dir: &Path,
    report: &BenchmarkReport,
    event_logs: &[Vec<ScenarioEvent>],
) -> Result<()> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output dir '{}'", out_dir.display()))?;

    for (idx, events) in event_logs.iter().enumerate() {
        let ev_path = out_dir.join(format!("events_repeat_{idx}.jsonl"));
        write_events_jsonl(&ev_path, events)?;
    }

    let json_path = out_dir.join("results.json");
    let json_pretty = serde_json::to_string_pretty(report)?;
    fs::write(&json_path, json_pretty)
        .with_context(|| format!("failed to write '{}'", json_path.display()))?;

    let md_path = out_dir.join("summary.md");
    let md = render_markdown_summary(report);
    fs::write(&md_path, md)
        .with_context(|| format!("failed to write '{}'", md_path.display()))?;

    Ok(())
}
