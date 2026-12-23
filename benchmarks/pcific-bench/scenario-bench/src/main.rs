// SPDX-License-Identifier: MIT

use anyhow::{bail, Context, Result};
use bench_infra::parity::{
    capture_local_parity_snapshot, diff_parity_snapshots, single_host_parity_report,
    ParityCaptureOptions, ParityCheckPolicy, RuntimeParitySnapshot,
};
use bench_infra::telemetry::{write_thermal_telemetry_csv, TelemetryMonitor};
use clap::{Args, Parser, Subcommand};
use scenario_bench::fixtures::{FixtureBank, MARKETPLACE_NAME};
use scenario_bench::mock_engine::{start_mock_engine, MockEngineConfig};
use scenario_bench::report::{
    read_events_jsonl, render_markdown_summary, write_report_bundle, BenchmarkReport,
};
use scenario_bench::runner::{run_timeline, RunnerConfig, TransportMode};
use scenario_bench::score::{
    aggregate_repeats, score_event_log, HappyTargetsMs, DEFAULT_REPEATS,
};
use scenario_bench::timeline::{build_timeline, parse_reasoning_effort, ProfileConfig};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "scenario-bench",
    version,
    about = "Open-source Threadline marketplace scenario benchmark for OpenAI-compatible HTTP/SSE and Realtime WebSocket engines"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run concurrent marketplace sessions against a live endpoint or in-process mock engine.
    Run(Box<RunArgs>),
    /// Re-score one or more saved events_repeat_*.jsonl files completely offline.
    Rescore {
        /// Event log files to re-score.
        #[arg(long, required = true, num_args = 1..)]
        events: Vec<PathBuf>,
        /// Customer-happy wait target for Studio requests in milliseconds.
        #[arg(long, default_value_t = 8000.0)]
        studio_target_ms: f64,
        /// Customer-happy wait target for Guard requests in milliseconds.
        #[arg(long, default_value_t = 5000.0)]
        guard_target_ms: f64,
        /// Customer-happy wait target for Ask requests in milliseconds.
        #[arg(long, default_value_t = 6000.0)]
        ask_target_ms: f64,
        /// Output directory for rescored.json.
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the deterministic arrival timeline for a profile and seed without calling any server.
    Plan {
        #[arg(long, default_value = "spark-default")]
        profile: String,
        #[arg(long)]
        peak_concurrency: Option<usize>,
        #[arg(long)]
        sessions: Option<usize>,
        #[arg(long)]
        reasoning_effort: Option<String>,
        #[arg(long, default_value_t = 20261207)]
        seed: u64,
    },
}

#[derive(Args, Debug)]
struct RunArgs {
    /// Endpoint base URL (required unless --mock-engine is set).
    #[arg(long)]
    base_url: Option<String>,
    /// Served model name.
    #[arg(long)]
    model: Option<String>,
    #[arg(long, default_value = "NVFP4")]
    quantization: String,
    /// Start an in-process deterministic mock engine on 127.0.0.1.
    #[arg(long, default_value_t = false)]
    mock_engine: bool,
    /// Mock engine prefill latency in milliseconds.
    #[arg(long, default_value_t = 6)]
    mock_prefill_ms: u64,
    /// Mock engine inter-token latency in milliseconds.
    #[arg(long, default_value_t = 2)]
    mock_itl_ms: u64,
    /// Disable WebSocket endpoint on mock engine to exercise HTTP fallback.
    #[arg(long, default_value_t = false)]
    mock_ws_disabled: bool,
    /// Named arrival profile: spark-default, large-gpu, or burst-stress.
    #[arg(long, default_value = "spark-default")]
    profile: String,
    /// Override peak concurrency (for large-gpu or burst-stress).
    #[arg(long)]
    peak_concurrency: Option<usize>,
    /// Override total session count (for large-gpu or burst-stress).
    #[arg(long)]
    sessions: Option<usize>,
    /// Reasoning effort: must be explicitly 'low' or 'medium' (refuses missing or 'high').
    #[arg(long)]
    reasoning_effort: Option<String>,
    /// Deterministic seed controlling arrivals, personas, and tool latencies.
    #[arg(long, default_value_t = 20261207)]
    seed: u64,
    /// Number of repeats to aggregate distributions across.
    #[arg(long, default_value_t = DEFAULT_REPEATS)]
    repeats: usize,
    /// Transport mode: auto, ws, or http.
    #[arg(long, default_value = "auto")]
    transport: String,
    /// Time scale for simulated human typing and inter-arrival waits (1.0 = real time).
    #[arg(long, default_value_t = 1.0)]
    time_scale: f64,
    /// Time scale for simulated web_search tool latency (1.0 = real 300-1500 ms).
    #[arg(long, default_value_t = 1.0)]
    web_search_sleep_scale: f64,
    /// Per-request timeout in seconds.
    #[arg(long, default_value_t = 180)]
    request_timeout_secs: u64,
    /// Customer-happy wait target for Studio requests in milliseconds.
    #[arg(long, default_value_t = 8000.0)]
    studio_target_ms: f64,
    /// Customer-happy wait target for Guard requests in milliseconds.
    #[arg(long, default_value_t = 5000.0)]
    guard_target_ms: f64,
    /// Customer-happy wait target for Ask requests in milliseconds.
    #[arg(long, default_value_t = 6000.0)]
    ask_target_ms: f64,
    /// Host label stored in runtime parity metadata.
    #[arg(long, default_value = "local")]
    host_label: String,
    /// Optional model weights directory for SHA-256 parity hashing.
    #[arg(long)]
    weights_dir: Option<PathBuf>,
    /// Optional peer RuntimeParitySnapshot JSON file for hard-fail parity gating.
    #[arg(long)]
    parity_peer: Option<PathBuf>,
    /// Seconds to sample idle GPU baseline before running (default 0 in mock mode, 3 live).
    #[arg(long)]
    idle_baseline_secs: Option<u64>,
    /// Disable 1-second background thermal/system telemetry monitor.
    #[arg(long, default_value_t = false)]
    no_telemetry: bool,
    /// Output directory for results.json, summary.md, events_repeat_*.jsonl, and telemetry.
    #[arg(long)]
    out: PathBuf,
}

fn resolve_profile(
    name: &str,
    peak_override: Option<usize>,
    sessions_override: Option<usize>,
) -> Result<ProfileConfig> {
    match name {
        "spark-default" => {
            let mut cfg = ProfileConfig::spark_default();
            if let Some(p) = peak_override {
                if p > 8 {
                    bail!("spark-default peak concurrency cannot exceed 8 (use --profile large-gpu)");
                }
                cfg.peak_concurrency = p.max(1);
            }
            if let Some(s) = sessions_override {
                cfg.total_sessions = s.max(3);
            }
            Ok(cfg)
        }
        "large-gpu" => Ok(ProfileConfig::large_gpu(
            peak_override.unwrap_or(24),
            sessions_override.unwrap_or(36),
        )),
        "burst-stress" => Ok(ProfileConfig::burst_stress(
            peak_override.or(sessions_override).unwrap_or(8),
        )),
        other => bail!(
            "unknown profile '{other}'; expected 'spark-default', 'large-gpu', or 'burst-stress'"
        ),
    }
}

fn parse_transport(raw: &str) -> Result<TransportMode> {
    match raw {
        "auto" => Ok(TransportMode::Auto),
        "ws" => Ok(TransportMode::WsOnly),
        "http" => Ok(TransportMode::HttpOnly),
        other => bail!("unknown transport '{other}'; expected 'auto', 'ws', or 'http'"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let bank = FixtureBank::load_default()?;

    match cli.command {
        Commands::Plan {
            profile,
            peak_concurrency,
            sessions,
            reasoning_effort,
            seed,
        } => {
            let effort = parse_reasoning_effort(reasoning_effort.as_deref())?;
            let prof = resolve_profile(&profile, peak_concurrency, sessions)?;
            let timeline = build_timeline(seed, &prof, effort, &bank)?;
            println!(
                "Profile: {} (headline={}, stress_only={})",
                timeline.profile_name, timeline.is_headline, timeline.stress_only
            );
            println!(
                "Seed: {} | Reasoning effort: {} | Sessions: {} | Est peak concurrency: {} (cap {}) | Est median active: {}",
                timeline.seed,
                timeline.reasoning_effort.as_str(),
                timeline.sessions.len(),
                timeline.max_estimated_concurrency(),
                timeline.peak_concurrency_cap,
                timeline.median_estimated_concurrency()
            );
            for s in &timeline.sessions {
                println!(
                    "  {:>6} ms | {} | {:<6} | {:<28} | cancel={:?}",
                    s.start_offset_ms,
                    s.session_id,
                    s.flow.as_str(),
                    s.case_id,
                    s.cancel_spec
                );
            }
        }
        Commands::Rescore {
            events,
            studio_target_ms,
            guard_target_ms,
            ask_target_ms,
            out,
        } => {
            let targets = HappyTargetsMs {
                studio_ms: studio_target_ms,
                guard_ms: guard_target_ms,
                ask_ms: ask_target_ms,
            };
            let mut repeat_scores = Vec::with_capacity(events.len());
            for (idx, path) in events.iter().enumerate() {
                let evs = read_events_jsonl(path)?;
                repeat_scores.push(score_event_log(&evs, &bank, targets, idx));
            }
            let aggregate = aggregate_repeats(&repeat_scores);
            fs::create_dir_all(&out)?;
            let out_json = serde_json::json!({
                "repeats": repeat_scores.len(),
                "happy_targets_ms": targets,
                "repeat_scores": repeat_scores,
                "aggregate": aggregate
            });
            fs::write(out.join("rescored.json"), serde_json::to_string_pretty(&out_json)?)?;
            println!(
                "Rescored {} event log(s) offline -> {}",
                events.len(),
                out.join("rescored.json").display()
            );
        }
        Commands::Run(boxed) => {
            let RunArgs {
                base_url,
                model,
                quantization,
                mock_engine,
                mock_prefill_ms,
                mock_itl_ms,
                mock_ws_disabled,
                profile,
                peak_concurrency,
                sessions,
                reasoning_effort,
                seed,
                repeats,
                transport,
                time_scale,
                web_search_sleep_scale,
                request_timeout_secs,
                studio_target_ms,
                guard_target_ms,
                ask_target_ms,
                host_label,
                weights_dir,
                parity_peer,
                idle_baseline_secs,
                no_telemetry,
                out,
            } = *boxed;
            let effort = parse_reasoning_effort(reasoning_effort.as_deref())?;
            let prof = resolve_profile(&profile, peak_concurrency, sessions)?;
            let transport_mode = parse_transport(&transport)?;
            let repeats = repeats.max(1);

            let mock_handle = if mock_engine {
                Some(
                    start_mock_engine(MockEngineConfig {
                        model_name: model
                            .clone()
                            .unwrap_or_else(|| "mock-threadline-v1".to_string()),
                        ws_enabled: !mock_ws_disabled,
                        prefill_ms: mock_prefill_ms,
                        thinking_tokens: 3,
                        itl_ms: mock_itl_ms,
                        leak_tokens_after_cancel: 0,
                        fail_every_nth_request: None,
                    })
                    .await?,
                )
            } else {
                None
            };

            let resolved_url = match (&mock_handle, base_url) {
                (Some(h), _) => h.base_url.clone(),
                (None, Some(u)) => u,
                (None, None) => bail!("--base-url is required unless --mock-engine is set"),
            };
            let resolved_model = model.unwrap_or_else(|| {
                if mock_engine {
                    "mock-threadline-v1".to_string()
                } else {
                    "default".to_string()
                }
            });

            // Capture runtime parity snapshot and enforce parity gate before firing requests.
            let idle_secs = idle_baseline_secs.unwrap_or(if mock_engine { 0 } else { 3 });
            let parity_opts = ParityCaptureOptions {
                host_label,
                seed,
                quantization,
                weights_dir,
                reasoning_effort: Some(effort.as_str().to_string()),
                idle_baseline_secs: idle_secs,
                ..Default::default()
            };
            let local_snap = capture_local_parity_snapshot(&parity_opts).await?;
            let parity_policy = ParityCheckPolicy::default();
            let parity_report = if let Some(peer_path) = parity_peer {
                let raw = fs::read_to_string(&peer_path).with_context(|| {
                    format!("failed to read parity peer '{}'", peer_path.display())
                })?;
                let peer_snap: RuntimeParitySnapshot = serde_json::from_str(&raw)?;
                diff_parity_snapshots(&local_snap, &peer_snap, &parity_policy)
            } else {
                single_host_parity_report(&local_snap, &parity_policy)
            };

            if !parity_report.passed {
                bail!(
                    "Runtime parity gate FAILED before run start: {:#?}",
                    parity_report.mismatches
                );
            }

            let timeline = build_timeline(seed, &prof, effort, &bank)?;
            let targets = HappyTargetsMs {
                studio_ms: studio_target_ms,
                guard_ms: guard_target_ms,
                ask_ms: ask_target_ms,
            };

            let mut runner_cfg = RunnerConfig::new(resolved_url, resolved_model.clone());
            runner_cfg.transport = transport_mode;
            runner_cfg.time_scale = time_scale;
            runner_cfg.web_search_sleep_scale = web_search_sleep_scale;
            runner_cfg.request_timeout_secs = request_timeout_secs;
            if mock_engine {
                runner_cfg.post_cancel_observe_ms = 30;
            }

            let run_start = Instant::now();
            let telemetry_mon = if no_telemetry {
                None
            } else {
                Some(TelemetryMonitor::start(run_start, 1000).await)
            };

            let mut event_logs = Vec::with_capacity(repeats);
            let mut repeat_scores = Vec::with_capacity(repeats);
            let mut transport_used = String::new();
            let mut total_output_tokens = 0usize;

            for r in 0..repeats {
                let output = run_timeline(&timeline, &bank, &runner_cfg, r).await?;
                transport_used = output.transport_used;
                let score = score_event_log(&output.events, &bank, targets, r);
                total_output_tokens += score
                    .requests
                    .iter()
                    .map(|rq| rq.output_tokens)
                    .sum::<usize>();
                repeat_scores.push(score);
                event_logs.push(output.events);
            }

            let total_elapsed_s = run_start.elapsed().as_secs_f64().max(1e-6);
            let agg_out_tps = (total_output_tokens as f64) / total_elapsed_s;

            let (telemetry_samples, telemetry_summary) = if let Some(mon) = telemetry_mon {
                let (samples, _ecu_events, summary) =
                    mon.stop_and_summarize(agg_out_tps, None).await;
                (Some(samples), Some(summary))
            } else {
                (None, None)
            };

            let aggregate = aggregate_repeats(&repeat_scores);
            let report = BenchmarkReport {
                benchmark_version: env!("CARGO_PKG_VERSION").to_string(),
                marketplace: MARKETPLACE_NAME.to_string(),
                seed,
                repeats,
                profile_name: timeline.profile_name,
                is_headline: timeline.is_headline,
                stress_only: timeline.stress_only,
                reasoning_effort: effort,
                transport_used,
                model: resolved_model,
                happy_targets_ms: targets,
                parity_report,
                telemetry_summary,
                repeat_scores,
                aggregate,
            };

            write_report_bundle(&out, &report, &event_logs)?;
            if let Some(samples) = telemetry_samples {
                write_thermal_telemetry_csv(&out.join("thermal_telemetry.csv"), &samples)?;
            }

            let summary = render_markdown_summary(&report);
            println!("{summary}");

            if let Some(h) = mock_handle {
                h.shutdown();
            }
        }
    }

    Ok(())
}

#[test]
fn run_logs_requested_quantization_without_changing_the_default() {
    for (flags, expected) in [(vec![], "NVFP4"), (vec!["--quantization", "INT8"], "INT8")] {
        let args = ["scenario-bench", "run", "--out", "sample"]
            .into_iter()
            .chain(flags);
        let Commands::Run(run) = Cli::try_parse_from(args).unwrap().command else {
            panic!("missing run command")
        };
        assert_eq!(run.quantization, expected);
    }
}
