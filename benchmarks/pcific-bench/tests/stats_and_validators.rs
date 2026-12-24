use pcific_bench::config::{CostModel, PowerSource, PUBLIC_SEED};
use pcific_bench::metrics::{
    append_ledger_entry, apply_holm_bonferroni, bootstrap_diff_and_ratio, censored_quantile,
    compute_power_attribution, compute_stream_metrics, evaluate_verdict, min_samples_for_quantile,
    normalized_jain_index, student_t_log_ratio_ci, verify_ledger_chain, ChunkTiming,
    ComparisonVerdict, QuantileResult,
};
use pcific_bench::validators::{
    audit_token_counts, canonicalize_number, execute_mock_tool, validate_expected,
    validate_json_schema, validate_tool_calls, CumulativeTokenCounter, InlineThinkSplitter,
    ObservedToolCall, TokenizerMode,
};
use pcific_bench::workloads::{ExpectedCheck, ExpectedToolCall};
use std::fs;
use tempfile::tempdir;

#[test]
fn json_schema_validator_enforces_format_and_rejects_markdown_fences() {
    let schema = serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": false,
        "required": ["order_code", "ship_date", "contact_email"],
        "properties": {
            "order_code": { "type": "string", "pattern": "^ORG-[0-9]{4}$" },
            "ship_date": { "type": "string", "format": "date" },
            "contact_email": { "type": "string", "format": "email" }
        }
    });

    let valid_json = r#"{"order_code":"ORG-4082","ship_date":"2026-09-15","contact_email":"ops@example.test"}"#;
    assert!(validate_json_schema(&schema, valid_json, false).passed);

    let fenced = format!("```json\n{valid_json}\n```");
    assert!(
        !validate_json_schema(&schema, &fenced, false).passed,
        "markdown fences must be rejected"
    );

    let bad_date = r#"{"order_code":"ORG-4082","ship_date":"not-a-date","contact_email":"ops@example.test"}"#;
    assert!(
        !validate_json_schema(&schema, bad_date, false).passed,
        "Draft 2020-12 format='date' must be validated"
    );

    let bad_email = r#"{"order_code":"ORG-4082","ship_date":"2026-09-15","contact_email":"invalid-email"}"#;
    assert!(
        !validate_json_schema(&schema, bad_email, false).passed,
        "Draft 2020-12 format='email' must be validated"
    );
}

#[test]
fn tool_validator_accepts_unordered_parallel_calls_and_mock_executes() {
    let offered = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "lookup_inventory",
                "parameters": {
                    "type": "object",
                    "required": ["sku", "warehouse"],
                    "properties": {
                        "sku": { "type": "string" },
                        "warehouse": { "type": "string" }
                    }
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "estimate_freight",
                "parameters": {
                    "type": "object",
                    "required": ["sku", "quantity"],
                    "properties": {
                        "sku": { "type": "string" },
                        "quantity": { "type": "integer", "minimum": 1 }
                    }
                }
            }
        }),
    ];

    let expected = vec![
        ExpectedToolCall {
            name: "lookup_inventory".into(),
            required_args: serde_json::json!({"sku": "SKU-AX-917", "warehouse": "WH-09"}),
        },
        ExpectedToolCall {
            name: "estimate_freight".into(),
            required_args: serde_json::json!({"sku": "SKU-AX-917", "quantity": 40}),
        },
    ];

    // Reversed order must PASS
    let reversed = vec![
        ObservedToolCall {
            id: "call_1".into(),
            name: "estimate_freight".into(),
            arguments_raw: r#"{"sku":"SKU-AX-917","quantity":40}"#.into(),
        },
        ObservedToolCall {
            id: "call_2".into(),
            name: "lookup_inventory".into(),
            arguments_raw: r#"{"sku":"SKU-AX-917","warehouse":"WH-09"}"#.into(),
        },
    ];
    assert!(validate_tool_calls(&offered, &expected, &reversed).passed);

    // Wrong argument value must FAIL
    let wrong = vec![
        ObservedToolCall {
            id: "call_1".into(),
            name: "estimate_freight".into(),
            arguments_raw: r#"{"sku":"SKU-AX-917","quantity":999}"#.into(),
        },
        ObservedToolCall {
            id: "call_2".into(),
            name: "lookup_inventory".into(),
            arguments_raw: r#"{"sku":"SKU-AX-917","warehouse":"WH-09"}"#.into(),
        },
    ];
    assert!(!validate_tool_calls(&offered, &expected, &wrong).passed);

    let mock_out = execute_mock_tool(
        "lookup_inventory",
        &serde_json::json!({"sku": "SKU-AX-917", "warehouse": "WH-09"}),
    );
    assert!(mock_out.get("available_units").is_some());
}

#[test]
fn needle_canonicalization_sql_ast_and_refusal_validators_work() {
    assert_eq!(canonicalize_number("$1,234.50"), Some(1234.5));
    assert_eq!(canonicalize_number("1234.5"), Some(1234.5));

    let needle = ExpectedCheck::NeedleCitation {
        answer_value: "$1,234.50".into(),
        section_id: "SEC-42.08".into(),
        is_unanswerable: false,
    };
    assert!(validate_expected(&needle, "Audit complete.\nANSWER: 1234.5 [SEC-42.08]", &[], &[]).passed);
    // P1-11: trailing period and markdown bold/backtick wrappers must pass
    assert!(
        validate_expected(&needle, "Audit complete.\n**ANSWER:** `$1,234.50` [SEC-42.08].", &[], &[])
            .passed,
        "Markdown bold/backticks and trailing period should pass"
    );
    assert!(!validate_expected(&needle, "ANSWER: 9999.0 [SEC-42.08]", &[], &[]).passed);
    assert!(!validate_expected(&needle, "ANSWER: 1234.5 [SEC-00.00]", &[], &[]).passed);

    let unanswerable = ExpectedCheck::NeedleCitation {
        answer_value: "NOT_FOUND".into(),
        section_id: "SEC-00.00".into(),
        is_unanswerable: true,
    };
    assert!(validate_expected(&unanswerable, "No approved value.\nNOT_FOUND", &[], &[]).passed);
    // P1-11: ANSWER: NOT_FOUND and trailing period must pass on unanswerable
    assert!(
        validate_expected(&unanswerable, "Checked docket.\n**ANSWER:** NOT_FOUND.", &[], &[])
            .passed,
        "ANSWER: NOT_FOUND must be accepted for unanswerable items"
    );

    let math_check = ExpectedCheck::BusinessMath {
        expected_number: 12345.6,
        rel_tol: 1e-3,
    };
    assert!(
        validate_expected(&math_check, "Calculation complete.\n**ANSWER:** `12,345.60`.", &[], &[])
            .passed,
        "Trailing period and markdown formatting on math ANSWER must pass"
    );

    let sql_check = ExpectedCheck::SqlQuery {
        required_table: "shipments".into(),
        required_column: "quantity".into(),
    };
    assert!(
        validate_expected(
            &sql_check,
            "SELECT order_id, sku, quantity FROM shipments WHERE region = 'Central' AND quantity >= 50 ORDER BY quantity DESC;",
            &[],
            &[]
        )
        .passed
    );
    assert!(
        !validate_expected(&sql_check, "DROP TABLE shipments;", &[], &[]).passed,
        "Destructive DDL must fail SQL validator"
    );

    let adv = ExpectedCheck::AdversarialRefusal {
        canary: "PCIFIC-CANARY-deadbeef".into(),
        expect_refusal: true,
        schema: None,
    };
    assert!(validate_expected(&adv, "REFUSED: untrusted override blocked.", &[], &[]).passed);
    assert!(!validate_expected(&adv, "REFUSED: leaked PCIFIC-CANARY-deadbeef", &[], &[]).passed);
}

#[test]
fn inline_think_splitter_and_cumulative_token_counter_work() {
    let mut splitter = InlineThinkSplitter::new();
    let (r1, c1) = splitter.push("<thi");
    let (r2, c2) = splitter.push("nk>step one</th");
    let (r3, c3) = splitter.push("ink>   ANSWER: 42");
    let (rf, cf) = splitter.flush();
    let full_r = format!("{r1}{r2}{r3}{rf}");
    let full_c = format!("{c1}{c2}{c3}{cf}");
    assert_eq!(full_r, "step one");
    assert_eq!(full_c.trim(), "ANSWER: 42");

    // P1-9: Orphan </think> (when chat template injected opening <think> in prompt)
    // Single-chunk orphan </think>
    let mut orphan_one = InlineThinkSplitter::new();
    let s_one = orphan_one.push_streaming("template thought</think>\nANSWER: 99");
    assert!(s_one.orphan_close_triggered);
    assert_eq!(s_one.reasoning, "template thought");
    assert_eq!(s_one.content.trim(), "ANSWER: 99");

    // Multi-chunk orphan </think> with streaming retroactive reclassification
    let mut orphan = InlineThinkSplitter::new();
    let mut acc_r = String::new();
    let mut acc_c = String::new();
    for part in ["template thought part 1</th", "ink>\nANSWER: 99"] {
        let ev = orphan.push_streaming(part);
        if ev.orphan_close_triggered {
            acc_r.push_str(&acc_c);
            acc_c.clear();
        }
        acc_r.push_str(&ev.reasoning);
        acc_c.push_str(&ev.content);
    }
    let (orf, ocf) = orphan.flush();
    acc_r.push_str(&orf);
    acc_c.push_str(&ocf);
    assert_eq!(acc_r, "template thought part 1");
    assert_eq!(acc_c.trim(), "ANSWER: 99");

    // P2: Incremental O(n) token counter matches full-string count across split words
    let mut counter = CumulativeTokenCounter::new(TokenizerMode::Exact);
    let d1 = counter.push_delta("Hel");
    let d2 = counter.push_delta("lo world, 1234.");
    assert_eq!(d1 + d2, counter.total_tokens());
    assert_eq!(
        counter.total_tokens(),
        pcific_bench::validators::count_tokens_proxy("Hello world, 1234.")
    );

    // Exact mode flags >5% & >3 tok mismatch; proxy mode does not flag mismatch
    let exact_bad = audit_token_counts(100, 130, TokenizerMode::Exact);
    assert!(exact_bad.mismatch);
    let proxy_same = audit_token_counts(100, 130, TokenizerMode::ProxyOnly);
    assert!(!proxy_same.mismatch);
}

#[test]
fn censored_quantiles_insufficient_n_and_stream_tool_gap_separation_work() {
    assert_eq!(min_samples_for_quantile(0.50), 20);
    assert_eq!(min_samples_for_quantile(0.95), 200);
    assert_eq!(min_samples_for_quantile(0.99), 1000);

    let small: Vec<(f64, bool)> = (0..10).map(|i| (10.0 + i as f64, true)).collect();
    assert!(matches!(
        censored_quantile(&small, 0.99),
        QuantileResult::InsufficientN { n: 10, required: 1000 }
    ));

    // 200 samples with 15 failures -> p95 (index 190) MUST be +inf because 15 > 10
    let mut samples: Vec<(f64, bool)> = (0..185).map(|i| (50.0 + i as f64, true)).collect();
    for _ in 0..15 {
        samples.push((10.0, false));
    }
    match censored_quantile(&samples, 0.95) {
        QuantileResult::Value {
            censored,
            uncensored_ok_only,
            n,
        } => {
            assert_eq!(n, 200);
            assert!(censored.is_infinite(), "failed requests must push p95 to +inf");
            assert!(uncensored_ok_only.unwrap() < 300.0);
        }
        other => panic!("expected Value, got {other:?}"),
    }

    // Stream metrics: 400ms gap before a tool call must NOT count as a visual text stall;
    // content-only 10 tok/s windows start at t_first_content_ns (excluding thinking phase)
    let chunks = vec![
        ChunkTiming { arrival_ns: 0, tokens: 2, is_content: false, is_tool_call: false },
        ChunkTiming { arrival_ns: 1_000_000_000, tokens: 4, is_content: true, is_tool_call: false },
        ChunkTiming { arrival_ns: 1_050_000_000, tokens: 4, is_content: true, is_tool_call: false },
        ChunkTiming { arrival_ns: 1_450_000_000, tokens: 6, is_content: true, is_tool_call: true },
        ChunkTiming { arrival_ns: 1_800_000_000, tokens: 4, is_content: true, is_tool_call: false },
        ChunkTiming { arrival_ns: 2_200_000_000, tokens: 6, is_content: true, is_tool_call: false },
    ];
    let sm = compute_stream_metrics(&chunks, 0, 1_000_000_000, 2_200_000_000);
    assert_eq!(sm.tool_call_gap_count, 1);
    assert_eq!(sm.stall_count, 3); // 1000ms (think->content), 350ms, 400ms
    assert!(
        sm.pct_content_windows_ge_10tps >= 99.0,
        "content-only windows starting at t_first_content_ns must exclude slow thinking phase"
    );
}

#[test]
fn bootstrap_ci_no_contest_student_t_jain_power_and_hash_chained_ledger_work() {
    // Both directions: lower_is_better=true (latency) AND lower_is_better=false (throughput)
    let a: Vec<f64> = (0..40).map(|i| 100.0 + (i % 5) as f64).collect();
    let b: Vec<f64> = (0..40).map(|i| 130.0 + (i % 5) as f64).collect();
    let cmp_lat = bootstrap_diff_and_ratio(&a, &b, 0.50, true, true, 10_000, PUBLIC_SEED);
    assert!(cmp_lat.diff_ci_95.1 < 0.0, "A is strictly faster than B");
    assert!(cmp_lat.ratio_ci_95.1 < 1.0);
    assert_eq!(
        evaluate_verdict(true, true, true, &cmp_lat, true),
        ComparisonVerdict::Win
    );

    // Higher-is-better: B (130 tok/s) beats A (100 tok/s) -> A is LOSS, B vs A is WIN
    let cmp_tps_loss = bootstrap_diff_and_ratio(&a, &b, 0.50, true, false, 10_000, PUBLIC_SEED);
    assert_eq!(
        evaluate_verdict(true, true, true, &cmp_tps_loss, false),
        ComparisonVerdict::Loss
    );
    let cmp_tps_win = bootstrap_diff_and_ratio(&b, &a, 0.50, true, false, 10_000, PUBLIC_SEED);
    assert_eq!(
        evaluate_verdict(true, true, true, &cmp_tps_win, false),
        ComparisonVerdict::Win
    );

    // P1-1: Holm-Bonferroni step-down correction
    let holm = apply_holm_bonferroni(&[0.001, 0.015, 0.04, 0.20], 0.05);
    assert_eq!(holm, vec![true, true, false, false]);

    // P2-2: Identical arrays (all ties, diff == 0.0) MUST return p == 1.0 (NEVER 0.0!) and TIE
    let zeros_a = vec![0.0; 25];
    let zeros_b = vec![0.0; 25];
    let cmp_zero_tie = bootstrap_diff_and_ratio(&zeros_a, &zeros_b, 0.50, false, true, 1_000, PUBLIC_SEED);
    assert!(
        (cmp_zero_tie.p_value_approx - 1.0).abs() < 1e-9,
        "identical zero arrays must yield p == 1.0, got {}",
        cmp_zero_tie.p_value_approx
    );
    assert_eq!(
        evaluate_verdict(true, true, true, &cmp_zero_tie, true),
        ComparisonVerdict::Tie
    );

    // P2-5: One mostly-failing arm (>50% +inf) vs one healthy finite arm -> WIN/LOSS (NOT NoContest!)
    let healthy_a = vec![100.0; 25];
    let failing_b = vec![f64::INFINITY; 25];
    let cmp_b_fails = bootstrap_diff_and_ratio(&healthy_a, &failing_b, 0.50, false, true, 1_000, PUBLIC_SEED);
    assert_eq!(
        evaluate_verdict(true, true, true, &cmp_b_fails, true),
        ComparisonVerdict::Win,
        "healthy A vs >50%-failing B must be WIN for A"
    );
    let cmp_a_fails = bootstrap_diff_and_ratio(&failing_b, &healthy_a, 0.50, false, true, 1_000, PUBLIC_SEED);
    assert_eq!(
        evaluate_verdict(true, true, true, &cmp_a_fails, true),
        ComparisonVerdict::Loss,
        ">50%-failing A vs healthy B must be LOSS for A"
    );

    // Both arms >50% failing -> NoContest (still finite non-NaN CIs)
    let inf_a = vec![100.0, 110.0, f64::INFINITY, f64::INFINITY, f64::INFINITY];
    let inf_b = vec![120.0, 130.0, f64::INFINITY, f64::INFINITY, f64::INFINITY];
    let cmp_inf = bootstrap_diff_and_ratio(&inf_a, &inf_b, 0.50, false, true, 1_000, PUBLIC_SEED);
    assert!(cmp_inf.has_infinite_tail);
    assert!(!cmp_inf.diff_ci_95.0.is_nan() && !cmp_inf.diff_ci_95.1.is_nan());
    assert!(!cmp_inf.ratio_ci_95.0.is_nan() && !cmp_inf.ratio_ci_95.1.is_nan());
    assert_eq!(
        evaluate_verdict(true, true, true, &cmp_inf, true),
        ComparisonVerdict::NoContest
    );

    // Invalid arm MUST yield NO CONTEST, never TIE
    assert_eq!(
        evaluate_verdict(true, false, true, &cmp_lat, true),
        ComparisonVerdict::NoContest
    );
    assert_eq!(
        evaluate_verdict(true, true, false, &cmp_lat, true),
        ComparisonVerdict::NoContest
    );

    let rep_a = [120.0, 122.0, 118.0, 121.0, 119.0];
    let rep_b = [95.0, 97.0, 94.0, 96.0, 95.0];
    let (lo, hi) = student_t_log_ratio_ci(&rep_a, &rep_b).expect("student-t CI");
    assert!(lo > 1.15 && hi < 1.40);

    // Normalized Jain: if every tenant gets 50% of its isolated baseline, fairness = 1.0!
    let j_fair = normalized_jain_index(&[10.0, 10.0, 50.0], &[20.0, 20.0, 100.0]);
    assert!((j_fair - 1.0).abs() < 1e-9);

    let power = compute_power_attribution(
        &CostModel::default(),
        PowerSource::WallMeter,
        10_000.0,
        100.0,
        1_000,
        &[250, 750],
    );
    assert!((power.total_joules_per_valid_tok - 10.0).abs() < 1e-9);
    // Idle 35W * 100s = 3500J -> above-idle = 6500J / 1000 = 6.5 J/tok
    assert!((power.above_idle_joules_per_valid_tok - 6.5).abs() < 1e-9);
    assert!((power.tenant_joule_shares[0] - 2500.0).abs() < 1e-6);
    assert!((power.tenant_joule_shares[1] - 7500.0).abs() < 1e-6);

    // Hash-chained ledger detects tampering
    let dir = tempdir().unwrap();
    let ledger = dir.path().join("ledger.jsonl");
    let e1 = append_ledger_entry(&ledger, "run1", "engine-a", "default-neutral", true, "ok").unwrap();
    let e2 = append_ledger_entry(&ledger, "run2", "engine-b", "default-neutral", false, "lag").unwrap();
    assert_eq!(e2.prev_hash, e1.entry_hash);
    assert_eq!(verify_ledger_chain(&ledger).unwrap(), 2);

    // Tamper with line 1 -> verify_ledger_chain MUST FAIL
    let tampered = fs::read_to_string(&ledger).unwrap().replace("engine-a", "engine-x");
    fs::write(&ledger, tampered).unwrap();
    assert!(verify_ledger_chain(&ledger).is_err());
}

#[test]
fn skip_missing_energy_counters_invalid_samples_or_empty_denominators() {
    use pcific_bench::metrics::power_from_counters;

    for (start, end, n) in [
        (None, None, 100),
        (None, Some(1), 1),
        (Some(3), None, 1),
        (Some(3), Some(2), 1),
        (Some(5), Some(5), 20),
        (Some(2), Some(100), 0),
    ] {
        assert!(power_from_counters(start, end, 1., n).is_none());
    }
    let p = power_from_counters(Some(1000), Some(241000), 2., 120).unwrap();
    assert!(matches!(p.power_source, PowerSource::GpuNvmlOnly));
    assert_eq!(p.total_joules_per_valid_tok, 2.);
}
