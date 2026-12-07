use pcific_bench::config::{
    build_execution_plan, default_category_templates, generate_holdout_seed, timeout_seconds_for,
    validate_preregistration_reasoning, verify_config_matches_preregistration, CategoryId, Lane,
    Profile, ReasoningEffort, PUBLIC_SEED,
};
use pcific_bench::workloads::{
    calibrated_tokens_digit_aware, disjoint_item_id, generate_corpus_manifest, generate_item,
    generate_n128k_item, render_procedural_chart_png, renormalized_weights, DeterministicRng,
};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

#[test]
fn preregistration_and_default_templates_pin_reasoning_effort_to_low_or_medium_only() {
    let prereg_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("preregistration.json");
    let raw = fs::read_to_string(&prereg_path).expect("preregistration.json must exist");
    let json: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");

    // Must pass on committed preregistration.json AND match config.rs field-for-field
    validate_preregistration_reasoning(&json)
        .expect("committed preregistration.json must pass reasoning_effort pin check");
    verify_config_matches_preregistration(&json)
        .expect("config.rs default_category_templates must match preregistration.json");
    assert_eq!(
        default_category_templates()[&CategoryId::Cat10AdversarialRefusal].max_completion_tokens,
        1536
    );

    // Must cover every category in default_category_templates()
    let templates = default_category_templates();
    assert_eq!(templates.len(), CategoryId::all_with_n128k().len());
    for cat in CategoryId::all_with_n128k() {
        let tpl = templates
            .get(cat)
            .unwrap_or_else(|| panic!("missing template for {}", cat.as_str()));
        assert!(
            matches!(
                tpl.reasoning_effort,
                ReasoningEffort::Low | ReasoningEffort::Medium
            ),
            "template {} must be low or medium",
            cat.as_str()
        );
        assert!(
            !tpl.reasoning_rationale.trim().is_empty(),
            "template {} must include rationale",
            cat.as_str()
        );
        assert!(
            tpl.max_completion_tokens >= 1024,
            "template {} max_completion_tokens should fit low/medium thinking + answer",
            cat.as_str()
        );
    }

    // Negative test 1: setting reasoning_effort to "high" MUST FAIL
    let mut bad_high = json.clone();
    bad_high["neutral_lane_request_contract"]["per_category_templates"]["cat01_business_chat"]
        ["reasoning_effort"] = serde_json::json!("high");
    assert!(
        validate_preregistration_reasoning(&bad_high).is_err(),
        "reasoning_effort='high' must be rejected"
    );

    // Negative test 2: omitting reasoning_effort MUST FAIL
    let mut bad_missing = json.clone();
    bad_missing["neutral_lane_request_contract"]["per_category_templates"]["cat05_strict_json"]
        .as_object_mut()
        .unwrap()
        .remove("reasoning_effort");
    assert!(
        validate_preregistration_reasoning(&bad_missing).is_err(),
        "missing reasoning_effort must be rejected"
    );

    // Negative test 3: setting reasoning_effort to "none" MUST FAIL
    let mut bad_none = json;
    bad_none["neutral_lane_request_contract"]["per_category_templates"]["cat03_long_rag"]
        ["reasoning_effort"] = serde_json::json!("none");
    assert!(
        validate_preregistration_reasoning(&bad_none).is_err(),
        "reasoning_effort='none' must be rejected"
    );
}

#[test]
fn category_weights_sum_to_100_and_renormalize_without_vision() {
    let cats = CategoryId::all_business_mix();
    assert_eq!(cats.len(), 11);
    let sum: u32 = cats.iter().map(|c| c.weight_pct()).sum();
    assert_eq!(sum, 100);

    let full = renormalized_weights(true);
    assert_eq!(full.len(), 11);
    let sum_full: f64 = full.iter().map(|(_, w)| *w).sum();
    assert!((sum_full - 1.0).abs() < 1e-9);

    let no_vis = renormalized_weights(false);
    assert_eq!(no_vis.len(), 10);
    assert!(!no_vis.iter().any(|(c, _)| *c == CategoryId::Cat11PngChartVision));
    let sum_no_vis: f64 = no_vis.iter().map(|(_, w)| *w).sum();
    assert!((sum_no_vis - 1.0).abs() < 1e-9);
}

#[test]
fn prng_and_manifest_are_deterministic_and_holdout_seed_differs() {
    let mut rng_a = DeterministicRng::from_domain(PUBLIC_SEED, "cat01", 7);
    let mut rng_b = DeterministicRng::from_domain(PUBLIC_SEED, "cat01", 7);
    for _ in 0..32 {
        assert_eq!(rng_a.next_u64(), rng_b.next_u64());
        let v = rng_a.gen_range_u64(10, 50);
        assert!((10..50).contains(&v));
        let _ = rng_b.gen_range_u64(10, 50);
        let f = rng_a.gen_f64_unit();
        assert!((0.0..1.0).contains(&f));
        let _ = rng_b.gen_f64_unit();
    }

    let m1 = generate_corpus_manifest(PUBLIC_SEED, 2).expect("manifest 1");
    let m2 = generate_corpus_manifest(PUBLIC_SEED, 2).expect("manifest 2");
    assert_eq!(m1.manifest_sha256, m2.manifest_sha256);
    assert_eq!(
        m1.manifest_sha256,
        "275d382b6ef8251e9ce6081a32ffdcde6d98a9013a6975fa7b8526c11e03d4d3",
        "Golden SHA-256 for PUBLIC_SEED=20270419 must remain bit-identical across runs"
    );

    let (holdout_seed, commit_digest) = generate_holdout_seed().expect("CSPRNG holdout seed");
    assert_eq!(commit_digest.len(), 64);
    assert_ne!(holdout_seed, PUBLIC_SEED);

    let m_holdout = generate_corpus_manifest(holdout_seed, 2).expect("holdout manifest");
    assert_ne!(m1.manifest_sha256, m_holdout.manifest_sha256);
}

#[test]
fn disjoint_item_ids_and_cold_nonces_prevent_cross_scenario_collision() {
    let mut ids = HashSet::new();
    for s in 0..4u32 {
        for l in 0..4u32 {
            for r in 0..3u32 {
                for i in 0..5u32 {
                    let id = disjoint_item_id(s, l, r, i);
                    assert!(ids.insert(id), "collision on ({s},{l},{r},{i})");
                }
            }
        }
    }

    let cold_a = generate_item(PUBLIC_SEED, "H1", CategoryId::Cat01BusinessChat, 1, Some(512), true)
        .expect("cold_a");
    let cold_b = generate_item(PUBLIC_SEED, "H1", CategoryId::Cat01BusinessChat, 2, Some(512), true)
        .expect("cold_b");
    assert!(cold_a.nonce.is_some());
    assert_ne!(cold_a.nonce, cold_b.nonce);
}

#[test]
fn n128k_sizing_fits_131k_and_fails_on_short_context_engines() {
    let short_err = generate_n128k_item(PUBLIC_SEED, 0, 32_768, 50);
    assert!(
        short_err.is_err(),
        "short-context engine must score FAIL (error), not N/A"
    );

    let item = generate_n128k_item(PUBLIC_SEED, 0, 131_072, 50).expect("131K fits");
    assert_eq!(item.category, CategoryId::N128kNeedle);
    let digit_aware_toks = calibrated_tokens_digit_aware(&item.system_prompt)
        + calibrated_tokens_digit_aware(&item.user_prompt);
    assert!(
        digit_aware_toks <= 116_500,
        "N128K digit-aware token estimate ({digit_aware_toks}) must fit cleanly under 131K even with digit-splitting BPE"
    );
    assert!(digit_aware_toks >= 100_000);
    let digit_count = item.user_prompt.bytes().filter(u8::is_ascii_digit).count();
    let digit_ratio = (digit_count as f64) / (item.user_prompt.len().max(1) as f64);
    assert!(
        digit_ratio < 0.02,
        "N128K haystack must use clean prose with <2% digits, got {:.2}%",
        digit_ratio * 100.0
    );
    assert!(
        digit_aware_toks + (item.template.max_completion_tokens as usize) + 4096 <= 131_072
    );

    // P1-3: Cat01 and Cat05 must hit target length within +/-2%
    for cat in [CategoryId::Cat01BusinessChat, CategoryId::Cat05StrictJson] {
        let target = 1024usize;
        let generated = generate_item(PUBLIC_SEED, "cal", cat, 3, Some(target), false).unwrap();
        let diff = generated.calibrated_prompt_tokens.abs_diff(target) as f64 / (target as f64);
        assert!(
            diff <= 0.02,
            "{} calibrated {} tokens vs target {} (diff {:.2}% > 2%)",
            cat.as_str(),
            generated.calibrated_prompt_tokens,
            target,
            diff * 100.0
        );
    }
}

#[test]
fn procedural_png_chart_decodes_cleanly() {
    let quarters = [("Q1", 120u32), ("Q2", 240u32), ("Q3", 180u32), ("Q4", 310u32)];
    let bytes = render_procedural_chart_png(&quarters, "REVENUE MUSD").expect("render png");
    let decoder = png::Decoder::new(bytes.as_slice());
    let mut reader = decoder.read_info().expect("valid PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    assert!(info.width >= 320 && info.height >= 200);
    // Verify image is not uniform blank
    let first = buf[0];
    assert!(buf.iter().any(|&b| b != first));
}

#[test]
fn execution_plans_and_timeout_scaling_match_preregistration() {
    let quick = build_execution_plan(Profile::Quick, Lane::DefaultNeutral, None);
    assert!(quick.total_estimated_secs > 0 && quick.total_estimated_secs < 30 * 60);

    let standard = build_execution_plan(Profile::Standard, Lane::DefaultNeutral, None);
    assert!(standard.total_estimated_secs > quick.total_estimated_secs);
    assert!(standard.total_estimated_secs <= 4 * 3600);

    let release = build_execution_plan(Profile::Release, Lane::DefaultNeutral, None);
    assert!(release.total_estimated_secs > standard.total_estimated_secs);

    let templates = default_category_templates();
    let tpl_rag = &templates[&CategoryId::Cat03LongRag];
    let t_short = timeout_seconds_for(tpl_rag, 4_000);
    let t_long = timeout_seconds_for(tpl_rag, 32_000);
    assert!(t_short >= tpl_rag.base_timeout_s);
    assert!(t_long > t_short);
}
