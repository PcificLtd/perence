use scenario_bench::fixtures::{FixtureBank, FlowKind};
use scenario_bench::mock_engine::{start_mock_engine, MockEngineConfig};
use scenario_bench::runner::{
    run_timeline, RequestStatus, RunnerConfig, ScenarioEvent, TransportMode,
};
use scenario_bench::timeline::{
    build_timeline, CancelSpec, ProfileConfig, ReasoningEffort, ScheduledSession, SessionTimeline,
};

#[tokio::test]
async fn mock_engine_e2e_runs_all_flows_over_ws_and_http_fallback_deterministically() {
    let bank = FixtureBank::load_default().expect("load_default");
    let mock = start_mock_engine(MockEngineConfig {
        ws_enabled: true,
        prefill_ms: 4,
        thinking_tokens: 3,
        itl_ms: 1,
        ..Default::default()
    })
    .await
    .expect("start mock engine");

    let profile = ProfileConfig::spark_default();
    let timeline =
        build_timeline(20261207, &profile, ReasoningEffort::Low, &bank).expect("timeline");

    let mut cfg = RunnerConfig::new(mock.base_url.clone(), "mock-threadline-v1".to_string());
    cfg.transport = TransportMode::Auto;
    cfg.time_scale = 0.002;
    cfg.web_search_sleep_scale = 0.0;
    cfg.post_cancel_observe_ms = 30;

    let run_a = run_timeline(&timeline, &bank, &cfg, 0)
        .await
        .expect("run_a");
    let run_b = run_timeline(&timeline, &bank, &cfg, 0)
        .await
        .expect("run_b");

    // Must have exercised WebSocket on WS-capable mock engine.
    assert!(
        run_a.transport_used.contains("ws"),
        "Expected WS lane on WS-capable mock engine, got {}",
        run_a.transport_used
    );

    // Every session started and completed, with all 3 flows represented.
    let completed_sessions: Vec<_> = run_a
        .events
        .iter()
        .filter_map(|e| match e {
            ScenarioEvent::SessionCompleted {
                session_id,
                flow,
                status,
                corrupted_by_other_cancel,
                ..
            } => Some((session_id.clone(), *flow, *status, *corrupted_by_other_cancel)),
            _ => None,
        })
        .collect();
    assert_eq!(completed_sessions.len(), timeline.sessions.len());
    assert!(completed_sessions.iter().any(|(_, f, _, _)| *f == FlowKind::Studio));
    assert!(completed_sessions.iter().any(|(_, f, _, _)| *f == FlowKind::Guard));
    assert!(completed_sessions.iter().any(|(_, f, _, _)| *f == FlowKind::Ask));
    assert!(
        completed_sessions.iter().all(|(_, _, _, corrupted)| !corrupted),
        "Cancels must never corrupt other concurrent sessions"
    );

    // Cancel event was recorded with 0 leaked tokens.
    let cancels: Vec<_> = run_a
        .events
        .iter()
        .filter_map(|e| match e {
            ScenarioEvent::CancelCompleted {
                leaked_tokens_after_cancel,
                ..
            } => Some(*leaked_tokens_after_cancel),
            _ => None,
        })
        .collect();
    assert!(!cancels.is_empty(), "Expected at least one cancel event");
    assert!(
        cancels.iter().all(|&leaked| leaked == 0),
        "Healthy cancel must have 0 leaked tokens"
    );

    // Determinism: same seed produces identical visible responses and tool calls across runs.
    let mut outputs_a: Vec<_> = run_a
        .events
        .iter()
        .filter_map(|e| match e {
            ScenarioEvent::RequestCompleted {
                session_id,
                turn_index,
                status,
                visible_text,
                tool_calls,
                ..
            } => Some((
                session_id.clone(),
                *turn_index,
                *status,
                visible_text.clone(),
                tool_calls.len(),
            )),
            _ => None,
        })
        .collect();
    let mut outputs_b: Vec<_> = run_b
        .events
        .iter()
        .filter_map(|e| match e {
            ScenarioEvent::RequestCompleted {
                session_id,
                turn_index,
                status,
                visible_text,
                tool_calls,
                ..
            } => Some((
                session_id.clone(),
                *turn_index,
                *status,
                visible_text.clone(),
                tool_calls.len(),
            )),
            _ => None,
        })
        .collect();
    outputs_a.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    outputs_b.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    assert_eq!(outputs_a, outputs_b, "Same seed must give identical outputs");

    mock.shutdown();
}

#[tokio::test]
async fn runner_falls_back_to_http_on_ws_404_and_detects_leaked_tokens_after_cancel() {
    let bank = FixtureBank::load_default().expect("load_default");

    // Part A: WS disabled (404) -> clean automatic fallback to HTTP/SSE.
    let http_only_mock = start_mock_engine(MockEngineConfig {
        ws_enabled: false,
        prefill_ms: 4,
        thinking_tokens: 2,
        itl_ms: 1,
        ..Default::default()
    })
    .await
    .expect("start http-only mock");

    let mini_timeline = SessionTimeline {
        seed: 7,
        profile_name: "mini".to_string(),
        is_headline: true,
        stress_only: false,
        peak_concurrency_cap: 4,
        reasoning_effort: ReasoningEffort::Medium,
        sessions: vec![
            ScheduledSession {
                session_id: "s0".to_string(),
                flow: FlowKind::Studio,
                case_id: bank.studio_cases[0].case_id.clone(),
                start_offset_ms: 0,
                estimated_duration_ms: 5000,
                cancel_spec: None,
                triggered_by_session: None,
                followup_after_ms: None,
            },
            ScheduledSession {
                session_id: "s1".to_string(),
                flow: FlowKind::Guard,
                case_id: bank.guard_cases[0].case_id.clone(),
                start_offset_ms: 10,
                estimated_duration_ms: 3000,
                cancel_spec: None,
                triggered_by_session: None,
                followup_after_ms: None,
            },
        ],
    };

    let mut cfg = RunnerConfig::new(
        http_only_mock.base_url.clone(),
        "mock-threadline-v1".to_string(),
    );
    cfg.transport = TransportMode::Auto;
    cfg.time_scale = 0.0;
    cfg.web_search_sleep_scale = 0.0;
    cfg.post_cancel_observe_ms = 20;

    let out = run_timeline(&mini_timeline, &bank, &cfg, 0)
        .await
        .expect("http fallback run");
    assert_eq!(out.transport_used, "http_sse_fallback");
    assert!(out.events.iter().any(|e| matches!(
        e,
        ScenarioEvent::RequestCompleted {
            status: RequestStatus::Completed,
            ..
        }
    )));
    http_only_mock.shutdown();

    // Part B: Fault-injected mock that leaks 2 tokens after cancel over WS -> runner MUST catch it.
    let leaky_mock = start_mock_engine(MockEngineConfig {
        ws_enabled: true,
        prefill_ms: 2,
        thinking_tokens: 2,
        itl_ms: 2,
        leak_tokens_after_cancel: 2,
        ..Default::default()
    })
    .await
    .expect("start leaky mock");

    let cancel_timeline = SessionTimeline {
        seed: 9,
        profile_name: "cancel-leak-check".to_string(),
        is_headline: true,
        stress_only: false,
        peak_concurrency_cap: 2,
        reasoning_effort: ReasoningEffort::Low,
        sessions: vec![ScheduledSession {
            session_id: "s-cancel".to_string(),
            flow: FlowKind::Studio,
            case_id: bank.studio_cases[1].case_id.clone(),
            start_offset_ms: 0,
            estimated_duration_ms: 3000,
            cancel_spec: Some(CancelSpec::MidGeneration { after_tokens: 2 }),
            triggered_by_session: None,
            followup_after_ms: None,
        }],
    };

    let mut leak_cfg = RunnerConfig::new(
        leaky_mock.base_url.clone(),
        "mock-threadline-v1".to_string(),
    );
    leak_cfg.transport = TransportMode::WsOnly;
    leak_cfg.time_scale = 0.0;
    leak_cfg.web_search_sleep_scale = 0.0;
    leak_cfg.post_cancel_observe_ms = 80;

    let leak_out = run_timeline(&cancel_timeline, &bank, &leak_cfg, 0)
        .await
        .expect("leak check run");
    let leaked_total: usize = leak_out
        .events
        .iter()
        .filter_map(|e| match e {
            ScenarioEvent::CancelCompleted {
                leaked_tokens_after_cancel,
                ..
            } => Some(*leaked_tokens_after_cancel),
            _ => None,
        })
        .sum();
    assert!(
        leaked_total >= 2,
        "Runner must detect leaked tokens after cancel, got {leaked_total}"
    );
    leaky_mock.shutdown();
}
