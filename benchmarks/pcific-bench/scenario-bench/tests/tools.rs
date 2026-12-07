use scenario_bench::tools::{validate_tool_arguments, ToolServer, ToolServerConfig};
use serde_json::json;

#[test]
fn tool_schema_validation_accepts_valid_and_rejects_invalid_calls() {
    assert!(validate_tool_arguments(
        "batch_update_listing",
        &json!({
            "listing_id": "lst-1001",
            "updates": {
                "title": "Navy Denim Jacket",
                "category": "jackets",
                "color": "navy",
                "price_cents": 6000
            }
        })
    )
    .is_ok());

    // Empty updates object must fail minProperties: 1.
    assert!(validate_tool_arguments(
        "batch_update_listing",
        &json!({
            "listing_id": "lst-1001",
            "updates": {}
        })
    )
    .is_err());

    // Unknown field in updates must fail additionalProperties: false.
    assert!(validate_tool_arguments(
        "batch_update_listing",
        &json!({
            "listing_id": "lst-1001",
            "updates": { "secret_field": "nope" }
        })
    )
    .is_err());

    // Invalid document enum in request_documents must fail.
    assert!(validate_tool_arguments(
        "request_documents",
        &json!({
            "case_id": "ORD-88412",
            "requested_documents": ["passport_scan"],
            "reason": "Need proof"
        })
    )
    .is_err());

    // Unknown tool name must fail.
    assert!(validate_tool_arguments("delete_database", &json!({})).is_err());
}

#[tokio::test]
async fn tool_server_executes_all_five_tools_deterministically_and_logs_every_call() {
    let mut cfg = ToolServerConfig::for_seed(42);
    cfg.sleep_scale = 0.0;
    let server = ToolServer::new(cfg.clone());
    let server2 = ToolServer::new(cfg);

    // 1. batch_update_listing updates multiple sections in one call.
    let res1 = server
        .execute(
            "sess-1",
            0,
            "batch_update_listing",
            json!({
                "listing_id": "lst-1001",
                "updates": {
                    "title": "Navy Cotton Denim Jacket",
                    "category": "jackets",
                    "size": "M",
                    "color": "navy",
                    "material": "cotton denim",
                    "condition": "good",
                    "price_cents": 6000,
                    "currency": "USD"
                }
            }),
        )
        .await;
    assert!(res1.schema_valid);
    assert_eq!(res1.result["ok"], true);
    assert_eq!(res1.result["updated_count"], 8);

    // 2. get_listing reads back saved fields.
    let res2 = server
        .execute("sess-1", 0, "get_listing", json!({ "listing_id": "lst-1001" }))
        .await;
    assert!(res2.schema_valid);
    assert_eq!(res2.result["listing"]["fields"]["size"], "M");
    assert_eq!(res2.result["listing"]["fields"]["price_cents"], 6000);

    // 3. web_search returns canned results and deterministic seeded latency in [300, 1500] ms.
    let s1 = server
        .execute(
            "sess-1",
            0,
            "web_search",
            json!({ "query": "navy denim jacket", "max_results": 3 }),
        )
        .await;
    let s2 = server2
        .execute(
            "sess-1",
            0,
            "web_search",
            json!({ "query": "navy denim jacket", "max_results": 3 }),
        )
        .await;
    assert!(s1.schema_valid);
    assert!(
        (300..=1500).contains(&s1.simulated_latency_ms),
        "web_search simulated latency {} must be within 300..=1500 ms",
        s1.simulated_latency_ms
    );
    assert_eq!(
        s1.simulated_latency_ms, s2.simulated_latency_ms,
        "Same seed and call sequence must yield identical simulated latency"
    );
    assert_eq!(s1.result["results"].as_array().unwrap().len(), 3);

    // 4. submit_for_review marks listing submitted.
    let res4 = server
        .execute(
            "sess-1",
            1,
            "submit_for_review",
            json!({ "listing_id": "lst-1001", "notes": "Ready for Guard" }),
        )
        .await;
    assert!(res4.schema_valid);
    assert_eq!(res4.result["submitted"], true);
    assert!(server.listing("lst-1001").unwrap().submitted_for_review);

    // 5. request_documents records requested evidence for Ask case.
    let res5 = server
        .execute(
            "sess-2",
            0,
            "request_documents",
            json!({
                "case_id": "ORD-88412",
                "requested_documents": ["damage_photo", "receipt"],
                "reason": "Need proof of sleeve tear before issuing refund"
            }),
        )
        .await;
    assert!(res5.schema_valid);
    let case = server.case("ORD-88412").unwrap();
    assert_eq!(case.requested_documents, vec!["damage_photo", "receipt"]);

    // 6. Invalid call is still logged with schema_valid = false and non-empty errors.
    let bad = server
        .execute(
            "sess-2",
            1,
            "batch_update_listing",
            json!({ "listing_id": "lst-1001", "updates": {} }),
        )
        .await;
    assert!(!bad.schema_valid);
    assert!(!bad.validation_errors.is_empty());

    let log = server.call_log();
    assert_eq!(log.len(), 6);
    assert_eq!(log[0].tool_name, "batch_update_listing");
    assert!(!log[5].schema_valid);
}
