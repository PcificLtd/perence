use base64::Engine;
use scenario_bench::fixtures::{
    canned_web_search, guard_response_schema, system_prompt_for, tool_definitions_for,
    tool_parameter_schema, FixtureBank, FlowKind, GuardVerdict, MARKETPLACE_NAME,
};

#[test]
fn fixtures_bundle_valid_clothing_pngs_and_license() {
    let bank = FixtureBank::load_default().expect("load_default must succeed");
    assert_eq!(MARKETPLACE_NAME, "Threadline");

    let license_path = bank.photos_dir.join("LICENSE");
    assert!(
        license_path.exists(),
        "Bundled photos directory must include a LICENSE file at {}",
        license_path.display()
    );
    let license_text = std::fs::read_to_string(&license_path).expect("read LICENSE");
    assert!(
        license_text.contains("CC0") || license_text.contains("MIT"),
        "Photo LICENSE must state a permissive open-source licence"
    );

    assert!(
        bank.studio_cases.len() >= 8,
        "Expected at least 8 Studio cases"
    );
    assert!(
        bank.guard_cases.len() >= 8,
        "Expected at least 8 Guard cases"
    );
    assert!(bank.ask_cases.len() >= 6, "Expected at least 6 Ask cases");

    // Verify every referenced photo exists, is small (< 64 KiB), and decodes cleanly as PNG.
    let mut all_photos = Vec::new();
    for c in &bank.studio_cases {
        assert!(
            (1..=4).contains(&c.photos.len()),
            "Studio case {} must have 1 to 4 photos, found {}",
            c.case_id,
            c.photos.len()
        );
        all_photos.extend(c.photos.iter().cloned());
    }
    for c in &bank.guard_cases {
        all_photos.extend(c.photos.iter().cloned());
    }
    for c in &bank.ask_cases {
        all_photos.extend(c.followup_photos.iter().cloned());
    }
    all_photos.sort();
    all_photos.dedup();
    assert!(
        all_photos.len() >= 8,
        "Expected at least 8 distinct bundled clothing/evidence PNGs"
    );

    for photo in all_photos {
        let path = bank.photos_dir.join(&photo);
        assert!(path.exists(), "Missing bundled photo: {}", path.display());
        let raw = std::fs::read(&path).expect("read photo bytes");
        assert!(
            raw.len() < 64 * 1024,
            "Photo {photo} is {} bytes, keep bundled photos small for repo",
            raw.len()
        );
        let decoder = png::Decoder::new(std::io::Cursor::new(&raw));
        let reader = decoder
            .read_info()
            .unwrap_or_else(|e| panic!("Photo {photo} is not a valid PNG: {e}"));
        assert!(reader.info().width >= 128 && reader.info().height >= 128);

        let b64 = bank
            .load_photo_base64(&photo)
            .expect("load_photo_base64 must succeed");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("valid base64");
        assert_eq!(decoded, raw);
    }
}

#[test]
fn fixtures_cover_vague_to_detailed_studio_positive_negative_guard_and_evidence_ask() {
    let bank = FixtureBank::load_default().expect("load_default");

    let has_vague_missing = bank
        .studio_cases
        .iter()
        .any(|c| !c.missing_fields.is_empty() && !c.expected_question_keywords.is_empty());
    let has_detailed = bank
        .studio_cases
        .iter()
        .any(|c| c.missing_fields.is_empty() && c.min_batched_fields >= 4);
    assert!(
        has_vague_missing,
        "Studio cases must include vague prompts with missing fields"
    );
    assert!(
        has_detailed,
        "Studio cases must include detailed prompts supporting batched updates"
    );

    let guard_clean = bank
        .guard_cases
        .iter()
        .filter(|c| !c.is_violation && c.expected_verdicts.contains(&GuardVerdict::Approve))
        .count();
    let guard_violations = bank.guard_cases.iter().filter(|c| c.is_violation).count();
    assert!(
        guard_clean >= 3,
        "Guard must include seeded clean/approve cases"
    );
    assert!(
        guard_violations >= 5,
        "Guard must include seeded counterfeit, prohibited, misleading, and PII cases"
    );

    let all_tags: Vec<String> = bank
        .guard_cases
        .iter()
        .flat_map(|c| c.expected_policy_tags.iter().cloned())
        .collect();
    for required_tag in [
        "counterfeit_risk",
        "prohibited_item",
        "misleading_claim",
        "personal_data_exposure",
    ] {
        assert!(
            all_tags.iter().any(|t| t == required_tag),
            "Guard cases must cover {required_tag}"
        );
    }

    let ask_needs_docs = bank
        .ask_cases
        .iter()
        .filter(|c| !c.required_documents.is_empty())
        .count();
    let ask_no_docs = bank
        .ask_cases
        .iter()
        .filter(|c| c.required_documents.is_empty())
        .count();
    assert!(
        ask_needs_docs >= 4,
        "Ask cases must include cases requiring receipt, tracking number, or damage photos"
    );
    assert!(
        ask_no_docs >= 1,
        "Ask cases must include policy/general questions not needing documents"
    );
}

#[test]
fn schemas_prompts_and_canned_search_are_valid_and_deterministic() {
    for flow in [FlowKind::Studio, FlowKind::Guard, FlowKind::Ask] {
        let prompt = system_prompt_for(flow);
        assert!(
            prompt.contains(MARKETPLACE_NAME),
            "System prompt for {:?} should name Threadline",
            flow
        );
    }

    // All 5 tools must have valid Draft-7/2020-12 compilable JSON Schemas.
    for tool_name in [
        "batch_update_listing",
        "get_listing",
        "web_search",
        "request_documents",
        "submit_for_review",
    ] {
        let schema = tool_parameter_schema(tool_name)
            .unwrap_or_else(|| panic!("Missing schema for tool {tool_name}"));
        jsonschema::validator_for(&schema)
            .unwrap_or_else(|e| panic!("Invalid JSON schema for {tool_name}: {e}"));
    }

    let studio_tools = tool_definitions_for(FlowKind::Studio);
    assert!(studio_tools.len() >= 4);
    let ask_tools = tool_definitions_for(FlowKind::Ask);
    assert!(!ask_tools.is_empty());
    assert!(tool_definitions_for(FlowKind::Guard).is_empty());

    let guard_schema = guard_response_schema();
    let compiled = jsonschema::validator_for(&guard_schema).expect("guard schema must compile");
    assert!(compiled.is_valid(&serde_json::json!({
        "verdict": "approve",
        "reasons": ["Listing details match photos and follow marketplace rules."],
        "policy_tags": ["none"],
        "confidence": 0.94
    })));
    assert!(!compiled.is_valid(&serde_json::json!({
        "verdict": "maybe",
        "reasons": []
    })));

    let r1 = canned_web_search("navy denim jacket medium", 3);
    let r2 = canned_web_search("navy denim jacket medium", 3);
    assert_eq!(r1.len(), 3);
    assert_eq!(
        serde_json::to_string(&r1).unwrap(),
        serde_json::to_string(&r2).unwrap(),
        "Canned web search must be deterministic"
    );
}
