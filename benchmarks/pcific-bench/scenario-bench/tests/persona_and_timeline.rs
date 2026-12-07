use scenario_bench::fixtures::{FixtureBank, FlowKind};
use scenario_bench::persona::{
    apply_typing_plan, build_ask_followup, build_seller_reply, generate_typing_plan, TypingStep,
};
use scenario_bench::timeline::{
    build_timeline, parse_reasoning_effort, ProfileConfig, ReasoningEffort,
};

#[test]
fn typing_plan_reconstructs_exact_text_has_pauses_backspaces_and_is_deterministic() {
    let target = "Listing my navy cotton denim jacket, size medium, tiny scuff near left cuff.";
    let plan_a = generate_typing_plan(12345, "sess-00", 0, target);
    let plan_b = generate_typing_plan(12345, "sess-00", 0, target);
    assert_eq!(plan_a, plan_b, "Same seed must produce identical typing plan");

    let reconstructed = apply_typing_plan(&plan_a);
    assert_eq!(reconstructed, target, "Typing plan must reconstruct exact text");

    let has_pause = plan_a.iter().any(|s| matches!(s, TypingStep::Pause { .. }));
    assert!(has_pause, "Human typing plan must include pauses");

    // Across a few seeded prompts, occasional backspaces must occur.
    let any_backspace = (0..10u64).any(|s| {
        generate_typing_plan(s + 1, "sess-01", 0, target)
            .iter()
            .any(|step| matches!(step, TypingStep::Backspace { count, .. } if *count > 0))
    });
    assert!(
        any_backspace,
        "Human typing engine must produce occasional backspaces across seeds"
    );
}

#[test]
fn seller_reply_and_ask_followup_use_case_data_and_human_delays() {
    let bank = FixtureBank::load_default().expect("load_default");
    let vague_case = bank
        .studio_cases
        .iter()
        .find(|c| !c.missing_fields.is_empty())
        .expect("vague studio case");

    let reply = build_seller_reply(
        77,
        "sess-00",
        vague_case,
        "I can draft the navy denim jacket listing! What size is it, and are there any flaws?",
    )
    .expect("seller should answer clarifying question");
    assert!((1000..=5000).contains(&reply.think_delay_ms));
    assert!(!reply.reply_text.is_empty());

    // If assistant did not ask a question, seller does not fabricate an unnecessary reply.
    let no_reply = build_seller_reply(
        77,
        "sess-00",
        vague_case,
        "Your listing has been submitted for safety review.",
    );
    assert!(no_reply.is_none());

    let ask_case = &bank.ask_cases[0];
    let fu1 = build_ask_followup(77, "sess-05", ask_case);
    let fu2 = build_ask_followup(77, "sess-05", ask_case);
    assert_eq!(fu1, fu2);
    assert!((1000..=5000).contains(&fu1.think_delay_ms));
    assert!(fu1.message.contains(&ask_case.order_id));
}

#[test]
fn reasoning_effort_guard_rejects_missing_empty_or_high_and_accepts_low_or_medium() {
    assert!(parse_reasoning_effort(None).is_err());
    assert!(parse_reasoning_effort(Some("")).is_err());
    assert!(parse_reasoning_effort(Some("high")).is_err());
    assert!(parse_reasoning_effort(Some("HIGH")).is_err());
    assert!(parse_reasoning_effort(Some("none")).is_err());
    assert!(parse_reasoning_effort(Some("auto")).is_err());

    assert_eq!(
        parse_reasoning_effort(Some("low")).expect("low allowed"),
        ReasoningEffort::Low
    );
    assert_eq!(
        parse_reasoning_effort(Some("medium")).expect("medium allowed"),
        ReasoningEffort::Medium
    );
}

#[test]
fn spark_default_timeline_is_deterministic_staggered_has_cancel_and_stays_within_peak_8() {
    let bank = FixtureBank::load_default().expect("load_default");
    let profile = ProfileConfig::spark_default();
    assert!(profile.is_headline);
    assert!(!profile.stress_only);
    assert_eq!(profile.peak_concurrency, 8);

    let t1 = build_timeline(20261207, &profile, ReasoningEffort::Low, &bank).expect("timeline 1");
    let t2 = build_timeline(20261207, &profile, ReasoningEffort::Low, &bank).expect("timeline 2");
    assert_eq!(t1, t2, "Same seed must produce an identical timeline");

    let t_other =
        build_timeline(999999, &profile, ReasoningEffort::Low, &bank).expect("other seed");
    assert_ne!(t1.sessions, t_other.sessions, "Different seeds must vary arrivals");

    assert!(t1.sessions.len() >= 12);
    // Narrative opening: 1 starts at t=0, 2nd joins later, one cancels mid-generation, 3rd joins later.
    assert_eq!(t1.sessions[0].start_offset_ms, 0);
    assert!(
        t1.sessions[1].start_offset_ms > 0,
        "Second user must join after the first starts"
    );
    assert!(
        t1.sessions[2].start_offset_ms > t1.sessions[1].start_offset_ms,
        "Third user must join after the second"
    );
    assert!(
        t1.sessions.iter().any(|s| s.cancel_spec.is_some()),
        "Timeline must include at least one mid-generation cancel"
    );

    // Must cover all three marketplace flows.
    assert!(t1.sessions.iter().any(|s| s.flow == FlowKind::Studio));
    assert!(t1.sessions.iter().any(|s| s.flow == FlowKind::Guard));
    assert!(t1.sessions.iter().any(|s| s.flow == FlowKind::Ask));

    // Must NEVER fire everyone in the same second.
    let at_zero = t1.sessions.iter().filter(|s| s.start_offset_ms < 1000).count();
    assert!(
        at_zero < t1.sessions.len() / 2,
        "spark-default must stagger arrivals, found {at_zero} in first second"
    );

    // Peak concurrency <= 8, typical active concurrency mostly 1..=4.
    let peak = t1.max_estimated_concurrency();
    assert!(
        (3..=8).contains(&peak),
        "spark-default estimated peak concurrency should be 3..=8, got {peak}"
    );
    let median = t1.median_estimated_concurrency();
    assert!(
        (1..=4).contains(&median),
        "spark-default median active concurrency should be 1..=4, got {median}"
    );
}

#[test]
fn large_gpu_and_burst_stress_profiles_behave_as_configured() {
    let bank = FixtureBank::load_default().expect("load_default");

    let large = ProfileConfig::large_gpu(24, 30);
    assert!(large.is_headline);
    assert!(!large.stress_only);
    assert_eq!(large.peak_concurrency, 24);
    let tl_large = build_timeline(42, &large, ReasoningEffort::Medium, &bank).expect("large");
    assert_eq!(tl_large.sessions.len(), 30);
    assert_eq!(tl_large.reasoning_effort, ReasoningEffort::Medium);
    assert!(
        tl_large
            .sessions
            .iter()
            .filter(|s| s.start_offset_ms < 1000)
            .count()
            < 10,
        "large-gpu profile must stagger arrivals"
    );

    let burst = ProfileConfig::burst_stress(8);
    assert!(!burst.is_headline, "burst-stress must NEVER be headline");
    assert!(burst.stress_only);
    let tl_burst = build_timeline(42, &burst, ReasoningEffort::Low, &bank).expect("burst");
    assert_eq!(tl_burst.sessions.len(), 8);
    assert!(tl_burst.sessions.iter().all(|s| s.start_offset_ms == 0));
}
