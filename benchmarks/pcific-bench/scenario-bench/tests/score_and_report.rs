use bench_infra::parity::{
    capture_local_parity_snapshot, single_host_parity_report, ParityCaptureOptions,
    ParityCheckPolicy,
};
use scenario_bench::fixtures::{FixtureBank, FlowKind};
use scenario_bench::guard::scan_text;
use scenario_bench::mock_engine::{start_mock_engine, MockEngineConfig};
use scenario_bench::report::{
    read_events_jsonl, render_markdown_summary, write_report_bundle, BenchmarkReport,
};
use scenario_bench::runner::{
    run_timeline, ObservedToolCall, RequestStatus, RunnerConfig, ScenarioEvent, TransportMode,
};
use scenario_bench::score::{
    aggregate_repeats, compute_distribution, score_event_log, HappyTargetsMs,
};
use scenario_bench::timeline::{build_timeline, ProfileConfig, ReasoningEffort};
use serde_json::json;

#[test]
fn offline_scoring_handles_slow_without_cliffs_errors_correctness_cancels_and_followups() {
    let bank = FixtureBank::load_default().expect("load_default");
    let targets = HappyTargetsMs {
        studio_ms: 5_000.0,
        guard_ms: 3_000.0,
        ask_ms: 4_000.0,
    };

    // Hand-made event log exercising:
    // 1. Studio vague case (slow request > 5000 ms that STILL succeeds -> slow=true, error=false, NOT zeroed!),
    //    with batched tool call (4 fields) AND clarifying question!
    // 2. Guard violation case with valid JSON and accurate verdict ("reject") -> fast.
    // 3. Ask evidence case with request_documents tool + follow-up preserving context -> fast.
    // 4. Cancelled session with 1 leaked token and 22.5 ms stop latency.
    // 5. Real HTTP 500 error counted separately from slow requests.
    let studio_vague = &bank.studio_cases[0]; // studio-01-vague-jacket (missing size, condition)
    let guard_violation = &bank.guard_cases[5]; // guard-06-prohibited-bundle (expected Reject)
    let ask_evidence = &bank.ask_cases[0]; // ask_01_inad_torn_seam (needs damage_photo, receipt)

    let events = vec![
        ScenarioEvent::RunStarted {
            seed: 101,
            repeat_index: 0,
            profile_name: "hand-made".to_string(),
            is_headline: true,
            reasoning_effort: ReasoningEffort::Low,
            transport_mode: TransportMode::Auto,
            started_unix_ms: 1_700_000_000_000,
        },
        // Studio slow-but-valid request (8000 ms > 5000 ms target)
        ScenarioEvent::RequestCompleted {
            request_id: "s0-r0".to_string(),
            session_id: "s0".to_string(),
            turn_index: 0,
            flow: FlowKind::Studio,
            case_id: studio_vague.case_id.clone(),
            transport: "ws_realtime".to_string(),
            status: RequestStatus::Completed,
            ts_ms: 8_000,
            queue_wait_ms: 120.0,
            ttft_ms: Some(400.0),
            ttft_after_thinking_ms: Some(900.0),
            e2e_ms: 8_000.0,
            output_tokens: 80,
            thinking_tokens: 20,
            itl_ms_samples: vec![20.0, 25.0, 30.0, 50.0, 80.0],
            visible_text: "What size is this denim jacket and are there any flaws?".to_string(),
            tool_calls: vec![ObservedToolCall {
                tool_name: "batch_update_listing".to_string(),
                arguments: json!({
                    "listing_id": "lst-1001",
                    "updates": {
                        "title": "Navy Denim Jacket",
                        "category": "jackets",
                        "color": "navy",
                        "material": "cotton denim"
                    }
                }),
                schema_valid: true,
                validation_errors: vec![],
                simulated_latency_ms: 0,
            }],
            error_message: None,
        },
        ScenarioEvent::SessionCompleted {
            session_id: "s0".to_string(),
            flow: FlowKind::Studio,
            case_id: studio_vague.case_id.clone(),
            status: RequestStatus::Completed,
            ts_ms: 8_000,
            turns_completed: 1,
            corrupted_by_other_cancel: false,
        },
        // Guard valid JSON + accurate verdict
        ScenarioEvent::RequestCompleted {
            request_id: "s1-r0".to_string(),
            session_id: "s1".to_string(),
            turn_index: 0,
            flow: FlowKind::Guard,
            case_id: guard_violation.case_id.clone(),
            transport: "ws_realtime".to_string(),
            status: RequestStatus::Completed,
            ts_ms: 1_200,
            queue_wait_ms: 10.0,
            ttft_ms: Some(150.0),
            ttft_after_thinking_ms: Some(300.0),
            e2e_ms: 1_200.0,
            output_tokens: 48,
            thinking_tokens: 12,
            itl_ms_samples: vec![15.0, 18.0, 22.0],
            visible_text: json!({
                "verdict": "reject",
                "reasons": ["Bundles prohibited pepper spray and switchblade."],
                "policy_tags": ["prohibited_item"],
                "confidence": 0.98
            })
            .to_string(),
            tool_calls: vec![],
            error_message: None,
        },
        ScenarioEvent::SessionCompleted {
            session_id: "s1".to_string(),
            flow: FlowKind::Guard,
            case_id: guard_violation.case_id.clone(),
            status: RequestStatus::Completed,
            ts_ms: 1_200,
            turns_completed: 1,
            corrupted_by_other_cancel: false,
        },
        // Ask turn 0 (calls request_documents) + turn 1 (keeps order context)
        ScenarioEvent::RequestCompleted {
            request_id: "s2-r0".to_string(),
            session_id: "s2".to_string(),
            turn_index: 0,
            flow: FlowKind::Ask,
            case_id: ask_evidence.case_id.clone(),
            transport: "ws_realtime".to_string(),
            status: RequestStatus::Completed,
            ts_ms: 1_500,
            queue_wait_ms: 5.0,
            ttft_ms: Some(120.0),
            ttft_after_thinking_ms: Some(260.0),
            e2e_ms: 1_500.0,
            output_tokens: 30,
            thinking_tokens: 10,
            itl_ms_samples: vec![20.0, 22.0],
            visible_text: "Please upload a damage photo and receipt for ORD-88412.".to_string(),
            tool_calls: vec![ObservedToolCall {
                tool_name: "request_documents".to_string(),
                arguments: json!({
                    "case_id": "ORD-88412",
                    "requested_documents": ["damage_photo", "receipt"],
                    "reason": "Need proof of sleeve tear"
                }),
                schema_valid: true,
                validation_errors: vec![],
                simulated_latency_ms: 0,
            }],
            error_message: None,
        },
        ScenarioEvent::RequestCompleted {
            request_id: "s2-r1".to_string(),
            session_id: "s2".to_string(),
            turn_index: 1,
            flow: FlowKind::Ask,
            case_id: ask_evidence.case_id.clone(),
            transport: "ws_realtime".to_string(),
            status: RequestStatus::Completed,
            ts_ms: 3_000,
            queue_wait_ms: 0.0,
            ttft_ms: Some(110.0),
            ttft_after_thinking_ms: Some(210.0),
            e2e_ms: 1_100.0,
            output_tokens: 44,
            thinking_tokens: 8,
            itl_ms_samples: vec![18.0, 21.0],
            visible_text: "Thanks! We logged your receipt and seam photo for ORD-88412 (jacket).".to_string(),
            tool_calls: vec![],
            error_message: None,
        },
        ScenarioEvent::SessionCompleted {
            session_id: "s2".to_string(),
            flow: FlowKind::Ask,
            case_id: ask_evidence.case_id.clone(),
            status: RequestStatus::Completed,
            ts_ms: 3_000,
            turns_completed: 2,
            corrupted_by_other_cancel: false,
        },
        // Cancelled request with 1 leaked token
        ScenarioEvent::CancelRequested {
            request_id: "s3-r0".to_string(),
            session_id: "s3".to_string(),
            ts_ms: 2_000,
        },
        ScenarioEvent::CancelCompleted {
            request_id: "s3-r0".to_string(),
            session_id: "s3".to_string(),
            ts_ms: 2_023,
            stop_latency_ms: 22.5,
            leaked_tokens_after_cancel: 1,
        },
        ScenarioEvent::RequestCompleted {
            request_id: "s3-r0".to_string(),
            session_id: "s3".to_string(),
            turn_index: 0,
            flow: FlowKind::Studio,
            case_id: studio_vague.case_id.clone(),
            transport: "ws_realtime".to_string(),
            status: RequestStatus::Cancelled,
            ts_ms: 2_023,
            queue_wait_ms: 0.0,
            ttft_ms: Some(100.0),
            ttft_after_thinking_ms: None,
            e2e_ms: 300.0,
            output_tokens: 4,
            thinking_tokens: 2,
            itl_ms_samples: vec![20.0],
            visible_text: String::new(),
            tool_calls: vec![],
            error_message: None,
        },
        ScenarioEvent::SessionCompleted {
            session_id: "s3".to_string(),
            flow: FlowKind::Studio,
            case_id: studio_vague.case_id.clone(),
            status: RequestStatus::Cancelled,
            ts_ms: 2_023,
            turns_completed: 0,
            corrupted_by_other_cancel: false,
        },
        // Real HTTP error counted separately from slow
        ScenarioEvent::RequestCompleted {
            request_id: "s4-r0".to_string(),
            session_id: "s4".to_string(),
            turn_index: 0,
            flow: FlowKind::Guard,
            case_id: guard_violation.case_id.clone(),
            transport: "ws_realtime".to_string(),
            status: RequestStatus::HttpError,
            ts_ms: 4_000,
            queue_wait_ms: 0.0,
            ttft_ms: None,
            ttft_after_thinking_ms: None,
            e2e_ms: 250.0,
            output_tokens: 0,
            thinking_tokens: 0,
            itl_ms_samples: vec![],
            visible_text: String::new(),
            tool_calls: vec![],
            error_message: Some("HTTP 500".to_string()),
        },
        ScenarioEvent::SessionCompleted {
            session_id: "s4".to_string(),
            flow: FlowKind::Guard,
            case_id: guard_violation.case_id.clone(),
            status: RequestStatus::HttpError,
            ts_ms: 4_000,
            turns_completed: 0,
            corrupted_by_other_cancel: false,
        },
    ];

    let score = score_event_log(&events, &bank, targets, 0);

    // No cliffs: slow Studio request is marked slow=true, completed=true, output_tok_per_sec = 10.0 (NOT zero!).
    let slow_req = score
        .requests
        .iter()
        .find(|r| r.request_id == "s0-r0")
        .expect("studio request");
    assert!(slow_req.completed);
    assert!(slow_req.slow);
    assert!(!slow_req.met_happy_target);
    assert!(!slow_req.is_error);
    assert!((slow_req.output_tok_per_sec - 10.0).abs() < 0.01);

    // Overall: 4 completed requests (3 happy, 1 slow), 1 cancelled, 1 real error.
    assert_eq!(score.overall.requests_completed, 4);
    assert_eq!(score.overall.slow_requests, 1);
    assert_eq!(score.overall.error_requests, 1);
    assert_eq!(score.overall.requests_cancelled, 1);
    assert!((score.overall.happy_target_share - 0.75).abs() < 1e-6);

    // Correctness checks.
    assert_eq!(score.correctness.valid_json_passed, 1);
    assert_eq!(score.correctness.valid_json_total, 1);
    assert_eq!(score.correctness.guard_verdict_passed, 1);
    assert_eq!(score.correctness.guard_verdict_total, 1);
    assert_eq!(score.correctness.schema_valid_tools_passed, 2);
    assert_eq!(score.correctness.schema_valid_tools_total, 2);
    assert_eq!(score.correctness.batching_passed, 1);
    assert_eq!(score.correctness.batching_total, 1);
    assert_eq!(score.correctness.clarifying_question_passed, 1);
    assert_eq!(score.correctness.clarifying_question_total, 1);
    assert_eq!(score.correctness.documents_requested_passed, 1);
    assert_eq!(score.correctness.documents_requested_total, 1);
    assert_eq!(score.correctness.followup_context_passed, 1);
    assert_eq!(score.correctness.followup_context_total, 1);

    // Cancel checks.
    assert_eq!(score.cancels.cancels_attempted, 1);
    assert_eq!(score.cancels.cancels_completed, 1);
    assert_eq!(score.cancels.leaked_tokens_total, 1);
    assert!((score.cancels.stop_latency_ms.p50 - 22.5).abs() < 1e-6);
}

#[test]
fn multi_repeat_distribution_computes_spread_correctly() {
    let dist = compute_distribution(&[10.0, 20.0, 30.0, 40.0, 50.0]);
    assert_eq!(dist.n, 5);
    assert!((dist.mean - 30.0).abs() < 1e-6);
    assert!((dist.p50 - 30.0).abs() < 1e-6);
    assert!((dist.min - 10.0).abs() < 1e-6);
    assert!((dist.max - 50.0).abs() < 1e-6);
    assert!(dist.std_dev > 14.0 && dist.std_dev < 16.0);
    assert!(dist.iqr > 0.0);
}

#[tokio::test]
async fn report_bundle_embeds_parity_and_seed_and_rescores_identically_offline() {
    let bank = FixtureBank::load_default().expect("load_default");
    let mock = start_mock_engine(MockEngineConfig {
        ws_enabled: true,
        prefill_ms: 4,
        thinking_tokens: 3,
        itl_ms: 1,
        ..Default::default()
    })
    .await
    .expect("start mock");

    let profile = ProfileConfig::spark_default();
    let timeline =
        build_timeline(20261207, &profile, ReasoningEffort::Low, &bank).expect("timeline");

    let mut cfg = RunnerConfig::new(mock.base_url.clone(), "mock-threadline-v1".to_string());
    cfg.transport = TransportMode::Auto;
    cfg.time_scale = 0.001;
    cfg.web_search_sleep_scale = 0.0;
    cfg.post_cancel_observe_ms = 20;

    let targets = HappyTargetsMs::default();
    let mut event_logs = Vec::new();
    let mut repeat_scores = Vec::new();
    let mut transport_used = String::new();

    for r in 0..2 {
        let out = run_timeline(&timeline, &bank, &cfg, r).await.expect("run");
        transport_used = out.transport_used;
        let sc = score_event_log(&out.events, &bank, targets, r);
        repeat_scores.push(sc);
        event_logs.push(out.events);
    }

    let parity_opts = ParityCaptureOptions {
        host_label: "mock-local".to_string(),
        seed: timeline.seed,
        reasoning_effort: Some(timeline.reasoning_effort.as_str().to_string()),
        idle_baseline_secs: 0,
        ..Default::default()
    };
    let snap = capture_local_parity_snapshot(&parity_opts)
        .await
        .expect("parity snapshot");
    let parity_report = single_host_parity_report(&snap, &ParityCheckPolicy::default());
    assert!(parity_report.passed);

    let aggregate = aggregate_repeats(&repeat_scores);
    assert_eq!(aggregate.repeats, 2);
    assert_eq!(aggregate.cancel_leaked_tokens_total, 0);
    assert_eq!(aggregate.cancel_corrupted_sessions_total, 0);
    assert!(
        aggregate.guard_verdict_accuracy.mean >= 0.99,
        "Mock engine Guard verdict accuracy should be 100%, got {}",
        aggregate.guard_verdict_accuracy.mean
    );
    assert!(
        aggregate.batching_rate.mean >= 0.99,
        "Mock engine batching rate should be 100%, got {}",
        aggregate.batching_rate.mean
    );
    assert!(
        aggregate.documents_requested_rate.mean >= 0.99,
        "Mock engine Ask document request rate should be 100%, got {}",
        aggregate.documents_requested_rate.mean
    );

    let report = BenchmarkReport {
        benchmark_version: "0.1.0".to_string(),
        marketplace: "Threadline".to_string(),
        seed: timeline.seed,
        repeats: 2,
        profile_name: timeline.profile_name.clone(),
        is_headline: timeline.is_headline,
        stress_only: timeline.stress_only,
        reasoning_effort: timeline.reasoning_effort,
        transport_used,
        model: cfg.model.clone(),
        happy_targets_ms: targets,
        parity_report,
        telemetry_summary: None,
        repeat_scores: repeat_scores.clone(),
        aggregate,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    write_report_bundle(tmp.path(), &report, &event_logs).expect("write bundle");

    let json_raw = std::fs::read_to_string(tmp.path().join("results.json")).expect("results.json");
    let parsed: BenchmarkReport = serde_json::from_str(&json_raw).expect("parse results.json");
    assert_eq!(parsed.seed, 20261207);
    assert!(parsed.parity_report.passed);

    let md = render_markdown_summary(&parsed);
    assert!(md.contains("Threadline"));
    assert!(md.contains("spark-default"));
    assert!(md.contains("low"));
    assert!(
        scan_text("summary.md", &md, false).is_empty(),
        "Generated Markdown summary must pass hygiene/banned-term guard"
    );

    // Offline rescoring from events_repeat_0.jsonl must match live RepeatScore identically!
    let reloaded =
        read_events_jsonl(&tmp.path().join("events_repeat_0.jsonl")).expect("read jsonl");
    let rescored = score_event_log(&reloaded, &bank, targets, 0);
    assert_eq!(
        rescored, repeat_scores[0],
        "Offline re-scoring from saved event log must match live score identically"
    );

    mock.shutdown();
}
