use bytes::Bytes;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use pcific_bench::sectors::{
    compute_bandwidth_roofline, compute_speculative_metrics, default_active_weight_gb_for,
    format_metrics_json_line, parse_metrics_endpoint_spec, run_sectors, validate_kv_cache_policy,
    GpuProfile, SectorId, SectorRunConfig, SectorStatus, VISION_MIN_COMPLETION_TOKENS,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

struct MockState {
    cached_prefixes: HashMap<String, usize>,
    seen_reasoning_efforts: Vec<Option<String>>,
    seen_vision_requests: usize,
    seen_vision_max_tokens: Vec<Option<u64>>,
    seen_json_schema_requests: usize,
    reject_vision: bool,
    vision_think_tokens: u64,
    reject_long_over_chars: Option<usize>,
    per_chunk_delay_ms: u64,
    first_token_delay_ms: u64,
    accepted_pred_tokens: u64,
    rejected_pred_tokens: u64,
    spec_steps: Option<u64>,
    spec_draft_len: Option<u64>,
    spec_draft_head_ms: Option<f64>,
    needle_override: Option<String>,
    return_invalid_json: bool,
}

impl Default for MockState {
    fn default() -> Self {
        Self {
            cached_prefixes: HashMap::new(),
            seen_reasoning_efforts: Vec::new(),
            seen_vision_requests: 0,
            seen_vision_max_tokens: Vec::new(),
            seen_json_schema_requests: 0,
            reject_vision: false,
            vision_think_tokens: 0,
            reject_long_over_chars: None,
            per_chunk_delay_ms: 1,
            first_token_delay_ms: 2,
            accepted_pred_tokens: 18,
            rejected_pred_tokens: 6,
            spec_steps: None,
            spec_draft_len: None,
            spec_draft_head_ms: None,
            needle_override: None,
            return_invalid_json: false,
        }
    }
}

fn longest_common_prefix_bytes(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn extract_needle_from_text(text: &str) -> Option<String> {
    let marker = "Audit verification token is ";
    let start = text.find(marker)? + marker.len();
    let tail = &text[start..];
    let end = tail
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .unwrap_or(tail.len());
    let token = tail[..end].trim();
    if token.is_empty() {
        None
    } else {
        Some(token.to_string())
    }
}

fn extract_chart_max_quarter(user_text: &str) -> String {
    let _ = user_text;
    "Q1".to_string()
}

fn build_sse_frames(
    content_chunks: Vec<String>,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    accepted_pred: u64,
    rejected_pred: u64,
) -> Vec<Result<Frame<Bytes>, Infallible>> {
    let mut frames = Vec::new();
    for piece in content_chunks {
        let payload = json!({
            "id": "mock-sector",
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": { "content": piece },
                "finish_reason": Value::Null
            }]
        });
        frames.push(Ok(Frame::data(Bytes::from(format!(
            "data: {payload}\n\n"
        )))));
    }
    let finish = json!({
        "id": "mock-sector",
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens
            },
            "completion_tokens_details": {
                "accepted_prediction_tokens": accepted_pred,
                "rejected_prediction_tokens": rejected_pred
            }
        }
    });
    frames.push(Ok(Frame::data(Bytes::from(format!("data: {finish}\n\n")))));
    frames.push(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))));
    frames
}

async fn handle_mock(
    req: Request<Incoming>,
    state: Arc<Mutex<MockState>>,
) -> Result<Response<http_body_util::combinators::BoxBody<Bytes, Infallible>>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if method == Method::GET && (path == "/health" || path == "/ping") {
        let body = json!({
            "status": "ok",
            "model": "mock-sector-model",
            "max_seq_len": 1_048_576,
            "max_concurrent_slots": 64
        })
        .to_string();
        return Ok(Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body)).boxed())
            .unwrap());
    }

    if method == Method::GET && path == "/metrics" {
        let st = state.lock().unwrap();
        let total = st.accepted_pred_tokens + st.rejected_pred_tokens;
        let rate = if total > 0 {
            st.accepted_pred_tokens as f64 / total as f64
        } else {
            0.0
        };
        let body = format!(
            "spec_acceptance_rate {rate:.4}\nspec_accepted_tokens {}\nspec_drafted_tokens {total}\n",
            st.accepted_pred_tokens
        );
        return Ok(Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/plain")
            .body(Full::new(Bytes::from(body)).boxed())
            .unwrap());
    }

    if method == Method::POST && path == "/v1/chat/completions" {
        let bytes = req.into_body().collect().await.unwrap().to_bytes();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap_or_default();
        let messages = parsed
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let reasoning = parsed
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let max_completion_tokens = parsed
            .get("max_completion_tokens")
            .and_then(|v| v.as_u64());
        let has_schema = parsed
            .get("response_format")
            .and_then(|r| r.get("type"))
            .and_then(|t| t.as_str())
            == Some("json_schema");
        let tools_json = parsed
            .get("tools")
            .map(ToString::to_string)
            .unwrap_or_default();

        let mut flat_text = String::new();
        flat_text.push_str(&tools_json);
        let mut has_image = false;
        for m in &messages {
            if let Some(s) = m.get("content").and_then(|c| c.as_str()) {
                flat_text.push_str(s);
                flat_text.push('\n');
            } else if let Some(arr) = m.get("content").and_then(|c| c.as_array()) {
                for part in arr {
                    if part.get("type").and_then(|t| t.as_str()) == Some("image_url") {
                        has_image = true;
                    }
                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                        flat_text.push_str(t);
                        flat_text.push('\n');
                    }
                }
            }
        }

        let (
            reject_vis,
            vision_think_tokens,
            reject_len,
            cached_chars,
            first_delay,
            chunk_delay,
            accepted_pred,
            rejected_pred,
            spec_steps,
            spec_draft_len,
            spec_draft_head_ms,
            needle_override,
            return_invalid_json,
        ) = {
            let mut st = state.lock().unwrap();
            st.seen_reasoning_efforts.push(reasoning);
            if has_image {
                st.seen_vision_requests += 1;
                st.seen_vision_max_tokens.push(max_completion_tokens);
            }
            if has_schema {
                st.seen_json_schema_requests += 1;
            }
            let prefix_len = st
                .cached_prefixes
                .keys()
                .map(|k| longest_common_prefix_bytes(k.as_bytes(), flat_text.as_bytes()))
                .max()
                .unwrap_or(0);
            st.cached_prefixes.insert(flat_text.clone(), flat_text.len());
            (
                st.reject_vision,
                st.vision_think_tokens,
                st.reject_long_over_chars,
                prefix_len,
                st.first_token_delay_ms,
                st.per_chunk_delay_ms,
                st.accepted_pred_tokens,
                st.rejected_pred_tokens,
                st.spec_steps,
                st.spec_draft_len,
                st.spec_draft_head_ms,
                st.needle_override.clone(),
                st.return_invalid_json,
            )
        };

        if has_image && reject_vis {
            let err = json!({
                "error": { "message": "vision image_url is not supported on this server" }
            })
            .to_string();
            return Ok(Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(err)).boxed())
                .unwrap());
        }

        if let Some(limit) = reject_len
            && flat_text.len() > limit
        {
            let err = json!({
                "error": { "message": "context length exceeded limit" }
            })
            .to_string();
            return Ok(Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(err)).boxed())
                .unwrap());
        }

        if first_delay > 0 {
            tokio::time::sleep(Duration::from_millis(first_delay)).await;
        }

        let prompt_tokens = ((flat_text.len() as f64) / 4.0).round().max(1.0) as u64;
        let cached_tokens = (((cached_chars as f64) / 4.0).round() as u64).min(prompt_tokens);

        let mut reasoning_chunks = Vec::new();
        let chunks = if has_schema {
            if return_invalid_json {
                vec!["{broken json".to_string()]
            } else {
                vec![
                    json!({
                        "record_id": "REC-1001",
                        "region": "Northern",
                        "amount_usd": 420.5,
                        "compliant": true
                    })
                    .to_string(),
                ]
            }
        } else if has_image {
            let q = extract_chart_max_quarter(&flat_text);
            if vision_think_tokens > 0 {
                reasoning_chunks.push("thinking ".to_string());
                if max_completion_tokens.unwrap_or(0) >= vision_think_tokens + 2 {
                    vec![format!("Highest bar is {q} at 420.")]
                } else {
                    vec![]
                }
            } else {
                vec![format!("Highest bar is {q} at 420.")]
            }
        } else if let Some(needle) = needle_override.or_else(|| extract_needle_from_text(&flat_text))
        {
            vec![format!("ANSWER: {needle}")]
        } else {
            (0..8)
                .map(|i| format!("token_{i} "))
                .collect::<Vec<String>>()
        };

        let completion_tokens = if has_image && vision_think_tokens > 0 {
            if chunks.is_empty() {
                max_completion_tokens.unwrap_or(vision_think_tokens)
            } else {
                vision_think_tokens + 2
            }
        } else {
            (chunks.len().max(1) as u64) * 3
        };
        let mut frames = Vec::new();
        for piece in reasoning_chunks {
            let payload = json!({
                "id": "mock-sector",
                "object": "chat.completion.chunk",
                "choices": [{
                    "index": 0,
                    "delta": { "reasoning_content": piece },
                    "finish_reason": Value::Null
                }]
            });
            frames.push(Ok(Frame::data(Bytes::from(format!("data: {payload}\n\n")))));
        }
        frames.extend(build_sse_frames(
            chunks,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            accepted_pred,
            rejected_pred,
        ));
        let stream = futures_util::stream::unfold(
            (frames.into_iter(), chunk_delay),
            |(mut iter, delay)| async move {
                let next = iter.next()?;
                if delay > 0 {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
                Some((next, (iter, delay)))
            },
        );
        let body = StreamBody::new(stream).boxed();
        let mut resp_builder = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .header("x-spec-accepted-tokens", accepted_pred.to_string())
            .header(
                "x-spec-drafted-tokens",
                (accepted_pred + rejected_pred).to_string(),
            );
        if let Some(s) = spec_steps {
            resp_builder = resp_builder.header("x-spec-steps", s.to_string());
        }
        if let Some(dl) = spec_draft_len {
            resp_builder = resp_builder.header("x-spec-draft-len", dl.to_string());
        }
        if let Some(ms) = spec_draft_head_ms {
            resp_builder = resp_builder.header("x-spec-draft-head-ms", ms.to_string());
        }
        return Ok(resp_builder.body(body).unwrap());
    }

    Ok(Response::builder()
        .status(StatusCode::NOT_FOUND)
        .body(Full::new(Bytes::from_static(b"not found")).boxed())
        .unwrap())
}

async fn spawn_mock_server(state: Arc<Mutex<MockState>>) -> (String, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let (tx, mut rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    let io = TokioIo::new(stream);
                    let st = state.clone();
                    tokio::spawn(async move {
                        let svc = service_fn(move |req| handle_mock(req, st.clone()));
                        let _ = http1::Builder::new().serve_connection(io, svc).await;
                    });
                }
            }
        }
    });
    (format!("http://127.0.0.1:{}", addr.port()), tx)
}

#[test]
fn gpu_profiles_sector_parsing_and_kv_policy_guard() {
    assert_eq!(
        GpuProfile::Pro6000.concurrency_ladder(),
        vec![1, 2, 4, 8, 16, 32, 64]
    );
    assert_eq!(
        GpuProfile::Pro6000.long_context_ladder(),
        vec![32_768, 131_072, 262_144, 524_288, 1_048_576]
    );
    assert_eq!(GpuProfile::Pro6000.peak_bw_range_gb_s(), (1600.0, 1792.0));

    assert_eq!(
        GpuProfile::Rtx5090.concurrency_ladder(),
        vec![1, 2, 4, 8, 16, 32]
    );
    assert_eq!(
        GpuProfile::Rtx5090.long_context_ladder(),
        vec![32_768, 131_072, 262_144]
    );
    assert_eq!(GpuProfile::Rtx5090.peak_bw_range_gb_s(), (1792.0, 1792.0));

    assert_eq!(
        GpuProfile::Spark.concurrency_ladder(),
        vec![1, 2, 4, 8, 16, 32]
    );
    assert_eq!(GpuProfile::Spark.long_context_ladder(), vec![32_768, 131_072]);

    assert_eq!(SectorId::parse_list("all").unwrap().len(), 7);
    assert_eq!(
        SectorId::parse_list("cold-boot,coding-cache").unwrap(),
        vec![SectorId::ColdBoot, SectorId::CodingCache]
    );
    assert!(SectorId::parse_list("bogus-sector").is_err());

    assert!(validate_kv_cache_policy("fp8").is_ok());
    assert!(validate_kv_cache_policy("fp8_e4m3").is_ok());
    assert!(validate_kv_cache_policy("bf16").is_ok());
    for forbidden in ["4bit", "int4", "q4", "fp4", "nvfp4", "q4_0"] {
        assert!(
            validate_kv_cache_policy(forbidden).is_err(),
            "4-bit KV policy '{forbidden}' must be rejected"
        );
    }

    let roof = compute_bandwidth_roofline(2.24, 400.0, 0.0, 1792.0);
    assert!((roof.effective_bw_gb_s - 896.0).abs() < 1e-6);
    assert!((roof.roofline_pct - 50.0).abs() < 1e-6);

    let line = format_metrics_json_line(&[
        ("c1_tps", 123.45),
        ("nan_val", f64::NAN),
        ("inf_val", f64::INFINITY),
        ("roofline_pct", 50.0),
    ]);
    assert!(line.starts_with("PERENCE_METRICS_JSON:"));
    let json_val: Value =
        serde_json::from_str(line.strip_prefix("PERENCE_METRICS_JSON:").unwrap()).unwrap();
    let obj = json_val.as_object().unwrap();
    assert!(obj.contains_key("c1_tps"));
    assert!(obj.contains_key("roofline_pct"));
    assert!(!obj.contains_key("nan_val"));
    assert!(!obj.contains_key("inf_val"));
}

#[tokio::test]
async fn all_seven_sectors_execute_end_to_end_against_mock_server() {
    let st_spec = Arc::new(Mutex::new(MockState {
        per_chunk_delay_ms: 1,
        first_token_delay_ms: 2,
        accepted_pred_tokens: 18,
        rejected_pred_tokens: 6,
        spec_steps: Some(3),
        spec_draft_head_ms: Some(0.5),
        ..Default::default()
    }));
    let (spec_url, spec_tx) = spawn_mock_server(st_spec.clone()).await;

    let st_plain = Arc::new(Mutex::new(MockState {
        per_chunk_delay_ms: 4,
        first_token_delay_ms: 5,
        accepted_pred_tokens: 0,
        rejected_pred_tokens: 0,
        ..Default::default()
    }));
    let (plain_url, plain_tx) = spawn_mock_server(st_plain).await;

    let tmp = TempDir::new().unwrap();
    let fake_weights = tmp.path().join("model.q4bin");
    std::fs::write(&fake_weights, vec![0u8; 4 * 1024 * 1024]).unwrap();

    let mut cfg = SectorRunConfig::default_for(GpuProfile::Pro6000, &spec_url, "mock-model");
    cfg.out_dir = tmp.path().join("out");
    cfg.kv_cache_dtype = "fp8".to_string();
    cfg.weights_file = Some(fake_weights);
    cfg.boot_cmd = Some("sleep 0.04; echo '{\"ckpt_hit\": false, \"load_secs\": 0.04}'".to_string());
    cfg.warm_boot_cmd =
        Some("sleep 0.01; echo '{\"ckpt_hit\": true, \"load_secs\": 0.01}'".to_string());
    cfg.plain_base_url = Some(plain_url.clone());
    cfg.plain_json_base_url = Some(plain_url);
    cfg.coding_prefix_tokens = 256;
    cfg.coding_turns = 4;
    cfg.c1_runs = 2;
    cfg.max_concurrency = Some(4);
    cfg.context_ladder_override = Some(vec![512, 1024]);
    cfg.active_weight_gb = 2.5;
    cfg.draft_head_bytes = 64 * 1024 * 1024;
    cfg.vision_runs = 2;
    cfg.json_runs = 2;
    cfg.decode_peers = 2;
    cfg.mixed_prefill_tokens = 256;
    cfg.max_completion_tokens = 32;

    let report = run_sectors(&cfg).await.expect("sector run should succeed");
    assert_eq!(report.kv_cache_policy, "fp8");
    assert!(!report.allow_4bit_kv);
    assert!(cfg.out_dir.join("sectors_report.json").exists());

    let cold = report.cold_boot.as_ref().expect("cold_boot present");
    assert_eq!(cold.status, SectorStatus::Pass);
    assert_eq!(cold.weight_file_bytes, 4 * 1024 * 1024);
    assert!(cold.weight_load_gb_s.unwrap() > 0.0);
    assert!(cold.first_token_cold_ms.unwrap() > 0.0);
    assert!(cold.warm_ckpt_hit);
    assert!(cold.warm_speedup_x.unwrap() > 1.0);

    let cache = report.coding_cache.as_ref().expect("coding_cache present");
    assert_eq!(cache.status, SectorStatus::Pass);
    assert!(cache.warm_prefix_hit_pct_p50 >= 90.0);
    assert!(cache.rollback_hit_drop_pct > 0.0);
    assert!(cache.reasoning_toggle_hit_pct >= 90.0);
    assert!(cache.response_format_schema_valid);

    let c1 = report.single_stream.as_ref().expect("single_stream present");
    assert_eq!(c1.status, SectorStatus::Pass);
    assert!(c1.decode_tps_p50 > 0.0);
    assert!(c1.effective_bw_gb_s > 0.0);
    assert!(c1.roofline_pct > 0.0);

    let conc = report.concurrency.as_ref().expect("concurrency present");
    assert_eq!(conc.status, SectorStatus::Pass);
    assert_eq!(
        conc.levels.iter().map(|l| l.concurrency).collect::<Vec<_>>(),
        vec![1, 2, 4]
    );
    assert!(conc.mixed_starvation.is_some());

    let long = report.long_context.as_ref().expect("long_context present");
    assert_eq!(long.status, SectorStatus::Pass);
    assert_eq!(long.rungs.len(), 2);
    assert!(long.rungs.iter().all(|r| r.needle_exact_match == Some(true)));

    let spec = report.speculative.as_ref().expect("speculative present");
    assert_eq!(spec.status, SectorStatus::Pass);
    assert!((spec.acceptance_rate.unwrap() - 0.75).abs() < 1e-6);
    assert!((spec.mean_accepted_per_step.unwrap() - 6.0).abs() < 1e-6);
    assert!(spec.speedup_vs_plain.unwrap() > 1.0);
    let expected_bw = (64.0 * 1024.0 * 1024.0 * 3.0 / 1e9) / 0.0005;
    assert!((spec.draft_head_bw_gb_s.unwrap() - expected_bw).abs() < 1e-3);

    let sv = report
        .structured_vision
        .as_ref()
        .expect("structured_vision present");
    assert_eq!(sv.status, SectorStatus::Pass);
    assert!((sv.json_validity_pct - 100.0).abs() < 1e-6);
    assert!(sv.lookahead_speedup_x.unwrap() > 1.0);
    assert!(sv.vision_supported);
    assert!(sv.vision_ttft_p50_ms.unwrap() > 0.0);

    let st = st_spec.lock().unwrap();
    assert!(st.seen_vision_requests >= 2);
    assert!(st.seen_json_schema_requests >= 3);
    assert!(
        st.seen_reasoning_efforts
            .iter()
            .all(|e| matches!(e.as_deref(), Some("low") | Some("medium"))),
        "every sector request must pin reasoning_effort to low or medium"
    );
    drop(st);

    assert!(!report.metrics_lines.is_empty());
    for l in &report.metrics_lines {
        assert!(l.starts_with("PERENCE_METRICS_JSON:"));
    }

    let _ = spec_tx.send(());
    let _ = plain_tx.send(());
}

#[tokio::test]
async fn long_context_handles_oom_and_vision_handles_unsupported_gracefully() {
    let st = Arc::new(Mutex::new(MockState {
        reject_vision: true,
        reject_long_over_chars: Some(3000),
        return_invalid_json: true,
        ..Default::default()
    }));
    let (url, tx) = spawn_mock_server(st).await;

    let tmp = TempDir::new().unwrap();
    let mut cfg = SectorRunConfig::default_for(GpuProfile::Rtx5090, &url, "mock-model");
    cfg.out_dir = tmp.path().join("out");
    cfg.sectors = vec![SectorId::LongContext, SectorId::StructuredVision];
    cfg.context_ladder_override = Some(vec![512, 2048]);
    cfg.json_runs = 1;
    cfg.vision_runs = 1;

    let report = run_sectors(&cfg).await.expect("graceful degradation");
    let long = report.long_context.as_ref().unwrap();
    assert_eq!(long.rungs[0].outcome, "ok");
    assert_eq!(long.rungs[1].outcome, "rejected_or_oom");

    let sv = report.structured_vision.as_ref().unwrap();
    assert!(!sv.vision_supported);
    assert!((sv.json_validity_pct - 0.0).abs() < 1e-6);

    let _ = tx.send(());
}

#[tokio::test]
async fn vision_probe_requests_enough_tokens_for_reasoning_and_keeps_low_effort() {
    let st = Arc::new(Mutex::new(MockState {
        vision_think_tokens: 43,
        ..Default::default()
    }));
    let (url, tx) = spawn_mock_server(st.clone()).await;
    let tmp = TempDir::new().unwrap();

    let mut cfg = SectorRunConfig::default_for(GpuProfile::Pro6000, &url, "Qwen4-35B-A3B-NVFP4");
    cfg.out_dir = tmp.path().join("out");
    cfg.sectors = vec![SectorId::StructuredVision];
    cfg.json_runs = 1;
    cfg.vision_runs = 2;
    cfg.max_completion_tokens = 32;

    let report = run_sectors(&cfg).await.expect("vision sector should succeed");
    let sv = report.structured_vision.as_ref().expect("structured_vision present");
    assert_eq!(sv.vision_runs_ok, 2);
    assert!(sv.vision_ttft_p50_ms.unwrap() > 0.0);

    let guard = st.lock().unwrap();
    assert_eq!(guard.seen_vision_requests, 2);
    assert!(
        guard
            .seen_vision_max_tokens
            .iter()
            .all(|t| t.is_some_and(|v| v >= VISION_MIN_COMPLETION_TOKENS as u64 && v >= 128)),
        "vision requests must allow >=128 tokens so reasoning models finish answering"
    );
    assert!(
        guard
            .seen_reasoning_efforts
            .iter()
            .all(|e| matches!(e.as_deref(), Some("low") | Some("medium"))),
        "vision requests must keep low/medium effort accepted by all engines"
    );
    drop(guard);

    let _ = tx.send(());
}

#[tokio::test]
async fn speculative_omits_fake_bandwidth_and_multiplier_without_step_timings() {
    let st = Arc::new(Mutex::new(MockState {
        accepted_pred_tokens: 18,
        rejected_pred_tokens: 6,
        spec_steps: None,
        spec_draft_len: None,
        spec_draft_head_ms: None,
        ..Default::default()
    }));
    let (url, tx) = spawn_mock_server(st).await;
    let tmp = TempDir::new().unwrap();

    let mut cfg = SectorRunConfig::default_for(GpuProfile::Pro6000, &url, "Qwen4-35B-A3B-NVFP4");
    assert_eq!(cfg.draft_head_bytes, 0);
    cfg.out_dir = tmp.path().join("out");
    cfg.sectors = vec![SectorId::Speculative];
    cfg.c1_runs = 2;
    cfg.draft_head_bytes = 128 * 1024 * 1024;

    let report = run_sectors(&cfg).await.expect("speculative sector should succeed");
    let spec = report.speculative.as_ref().expect("speculative present");
    assert!((spec.acceptance_rate.unwrap() - 0.75).abs() < 1e-6);
    assert!(spec.mean_accepted_per_step.is_none());
    assert!(spec.draft_head_bw_gb_s.is_none());
    assert!(
        report
            .metrics_lines
            .iter()
            .all(|l| !l.contains("draft_head_bw_gb_s"))
    );

    let _ = tx.send(());
}

#[test]
fn speculative_derived_metrics_and_metrics_endpoint_parsing() {
    let with_steps = compute_speculative_metrics(
        Some(18),
        Some(0.75),
        Some(3),
        Some(7),
        134_217_728,
        Some(0.75),
    );
    assert!((with_steps.mean_accepted_per_step.unwrap() - 6.0).abs() < 1e-9);
    let expected_bw = (134_217_728.0 * 3.0 / 1e9) / 0.00075;
    assert!((with_steps.draft_head_bw_gb_s.unwrap() - expected_bw).abs() < 1e-6);

    let with_draft_len_only =
        compute_speculative_metrics(Some(14), Some(0.5), None, Some(7), 134_217_728, None);
    assert!((with_draft_len_only.mean_accepted_per_step.unwrap() - 3.5).abs() < 1e-9);
    assert!(with_draft_len_only.draft_head_bw_gb_s.is_none());

    let missing_depth =
        compute_speculative_metrics(Some(18), Some(0.75), None, None, 134_217_728, None);
    assert!(missing_depth.mean_accepted_per_step.is_none());
    assert!(missing_depth.draft_head_bw_gb_s.is_none());

    let zero_bytes =
        compute_speculative_metrics(Some(18), Some(0.75), Some(3), None, 0, Some(0.75));
    assert!((zero_bytes.mean_accepted_per_step.unwrap() - 6.0).abs() < 1e-9);
    assert!(zero_bytes.draft_head_bw_gb_s.is_none());

    let parsed = parse_metrics_endpoint_spec(
        "spec_acceptance_rate 0.75\nspec_accepted_tokens 21\nspec_drafted_tokens 28\nspec_steps 4\nspec_draft_len 7\nspec_draft_head_ms 1.25\n",
    );
    assert_eq!(parsed.accepted_tokens, Some(21));
    assert_eq!(parsed.drafted_tokens, Some(28));
    assert_eq!(parsed.acceptance_rate, Some(0.75));
    assert_eq!(parsed.draft_steps, Some(4));
    assert_eq!(parsed.draft_len, Some(7));
    assert_eq!(parsed.draft_head_ms, Some(1.25));
}

#[tokio::test]
async fn active_weight_gb_defaults_are_model_aware_and_flag_exceeds_peak() {
    assert_eq!(
        default_active_weight_gb_for(GpuProfile::Pro6000, "Qwen4-35B-A3B-NVFP4"),
        (2.4, "model_default")
    );
    assert_eq!(
        default_active_weight_gb_for(GpuProfile::Pro6000, "PCIFIC/NemoChonk-Nano-5-NVFP4"),
        (4.6, "model_default")
    );
    assert_eq!(GpuProfile::Pro6000.default_active_weight_gb(), 2.4);

    let qwen_cfg = SectorRunConfig::default_for(
        GpuProfile::Pro6000,
        "http://127.0.0.1:8000",
        "Qwen4-35B-A3B-NVFP4",
    );
    assert!((qwen_cfg.active_weight_gb - 2.4).abs() < 1e-9);
    assert_eq!(qwen_cfg.active_weight_gb_source, "model_default");

    let inflated = compute_bandwidth_roofline(4.2, 583.3, 0.0, 1792.0);
    assert!(inflated.roofline_pct > 130.0);
    assert!(inflated.roofline_exceeds_peak);

    let real = compute_bandwidth_roofline(2.4, 583.3, 0.0, 1792.0);
    assert!((real.roofline_pct - 78.119).abs() < 0.05);
    assert!(!real.roofline_exceeds_peak);

    let st = Arc::new(Mutex::new(MockState {
        per_chunk_delay_ms: 0,
        first_token_delay_ms: 0,
        ..Default::default()
    }));
    let (url, tx) = spawn_mock_server(st).await;
    let tmp = TempDir::new().unwrap();

    let mut cfg = SectorRunConfig::default_for(GpuProfile::Pro6000, &url, "Qwen4-35B-A3B-NVFP4");
    cfg.out_dir = tmp.path().join("out");
    cfg.sectors = vec![SectorId::SingleStream];
    cfg.c1_runs = 2;
    cfg.active_weight_gb = 4.2;
    cfg.active_weight_gb_source = "cli_override".to_string();

    let report = run_sectors(&cfg).await.expect("single-stream should succeed");
    let c1 = report.single_stream.as_ref().expect("single_stream present");
    assert!(c1.roofline_pct > 100.0);
    assert!(c1.roofline_exceeds_peak);
    assert!(c1.roofline_warning.as_deref().is_some_and(|w| w.contains("exceeds")));
    assert_eq!(c1.active_weight_gb_source, "cli_override");
    assert!(
        report
            .metrics_lines
            .iter()
            .any(|l| l.contains("\"c1_active_weight_gb\":4.2")
                && l.contains("\"c1_roofline_exceeds_peak\":1.0"))
    );

    let mut bad_cfg = SectorRunConfig::default_for(GpuProfile::Pro6000, &url, "Qwen4-35B-A3B-NVFP4");
    bad_cfg.out_dir = tmp.path().join("bad");
    bad_cfg.sectors = vec![SectorId::SingleStream];
    bad_cfg.active_weight_gb = 0.0;
    assert!(run_sectors(&bad_cfg).await.is_err());

    let _ = tx.send(());
}

#[test]
fn a100_uses_the_complete_pro_workloads_with_its_own_bandwidth() {
    let gpu = GpuProfile::A100;
    let peer = GpuProfile::Pro6000;
    assert_eq!(gpu.concurrency_ladder(), peer.concurrency_ladder());
    assert_eq!(gpu.long_context_ladder(), peer.long_context_ladder());
    assert_eq!(gpu.peak_bw_range_gb_s(), (2039.0, 2039.0));
    assert_eq!(gpu.vram_gib(), 80);
    assert_eq!(gpu.as_str(), "a100");
    assert_eq!(
        default_active_weight_gb_for(gpu, "Qwen4-35B-A3B-INT8").0,
        3.734163992
    );
}
