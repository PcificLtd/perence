use pcific_bench::adapter::{
    build_chat_request_body, check_self_determinism, CancelMode, DeterminismCheck,
    OpenAiHttpAdapter, RealtimeConnectOutcome, RealtimeDialect, RealtimeTextAdapter,
};
use pcific_bench::config::{CategoryId, Lane, Profile, PUBLIC_SEED};
use pcific_bench::loadgen::{
    execute_run, generate_gamma_bursty_schedule, generate_poisson_schedule,
    generate_poisson_schedule_min_n, run_multiturn_session, run_open_loop_wave, LagMonitor,
    RunConfig,
};
use pcific_bench::metrics::{
    append_ledger_entry_with_all_digests, sha256_file_hex, ArtifactDigests, RequestOutcome,
};
use pcific_bench::parity::{
    single_host_parity_report, CategorySamplingConfig, FieldValue, HostRuntimeSnapshot,
    IdleBaselineProbe, ParityCheckPolicy, RuntimeParitySnapshot, SamplingParityConfig,
    WarmupProcedure, WorkloadParityConfig,
};
use pcific_bench::report::{audit_directory, regenerate_report};
use pcific_bench::telemetry::{
    check_process_allowlist, compare_hw_equiv, redact_string, run_hw_equiv_local,
    summarize_telemetry, tost_median_equivalence, HardwareErrorAudit, RichTelemetrySample,
    TelemetrySummaryInputs, ThrottleReading, ThrottleReasons,
};
use pcific_bench::workloads::{generate_h1_prefix_item, generate_item};

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use http_body_util::{BodyExt, Full};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use std::net::SocketAddr;
use std::process::Command;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

struct MockHttpState {
    seen_headers: Mutex<Vec<Vec<(String, String)>>>,
    seen_bodies: Mutex<Vec<serde_json::Value>>,
    seen_paths: Mutex<Vec<String>>,
    request_count: AtomicUsize,
    mode: String,
    delay_ms: u64,
}

async fn start_mock_http_server_with_delay(
    mode: &str,
    delay_ms: u64,
) -> (SocketAddr, Arc<MockHttpState>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(MockHttpState {
        seen_headers: Mutex::new(Vec::new()),
        seen_bodies: Mutex::new(Vec::new()),
        seen_paths: Mutex::new(Vec::new()),
        request_count: AtomicUsize::new(0),
        mode: mode.to_string(),
        delay_ms,
    });
    let st_clone = Arc::clone(&state);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let st = Arc::clone(&st_clone);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let st = Arc::clone(&st);
                    async move {
                        let path = req.uri().path().to_string();
                        let method = req.method().as_str().to_string();
                        st.seen_paths.lock().unwrap().push(path.clone());
                        let hdrs: Vec<(String, String)> = req
                            .headers()
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.as_str().to_ascii_lowercase(),
                                    v.to_str().unwrap_or("").to_string(),
                                )
                            })
                            .collect();
                        let body_bytes = req
                            .into_body()
                            .collect()
                            .await
                            .map(|c| c.to_bytes())
                            .unwrap_or_default();

                        if st.mode == "unhealthy" && (path == "/health" || path == "/ping" || path == "/v1/models") {
                            return Ok::<_, hyper::Error>(
                                Response::builder()
                                    .status(StatusCode::SERVICE_UNAVAILABLE)
                                    .header("connection", "close")
                                    .body(Full::new(Bytes::from(r#"{"status":"loading"}"#)))
                                    .unwrap(),
                            );
                        }
                        if path == "/ping" {
                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "application/json")
                                .header("connection", "close")
                                .body(Full::new(Bytes::from(r#"{"status":"healthy"}"#)))
                                .unwrap());
                        }
                        if path == "/debug/ecu" {
                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "application/json")
                                .header("connection", "close")
                                .body(Full::new(Bytes::from(
                                    r#"{"sched_mode":"ecu-adaptive","pressure_state":"green","spec_mode_switches":0,"avail_mib":98000}"#,
                                )))
                                .unwrap());
                        }
                        if path == "/health" {
                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "application/json")
                                .header("connection", "close")
                                .body(Full::new(Bytes::from(
                                    r#"{"status":"healthy","model":"mock-qwen4","max_seq_len":131072,"max_concurrent_slots":32}"#,
                                )))
                                .unwrap());
                        }
                        if path == "/v1/realtime" || path == "/v1/ws" {
                            let status = if st.mode == "ws_500" {
                                StatusCode::INTERNAL_SERVER_ERROR
                            } else {
                                StatusCode::NOT_FOUND
                            };
                            return Ok(Response::builder()
                                .status(status)
                                .header("connection", "close")
                                .body(Full::new(Bytes::from("status")))
                                .unwrap());
                        }
                        if method == "POST" && path == "/v1/chat/completions" {
                            if st.delay_ms > 0 {
                                tokio::time::sleep(Duration::from_millis(st.delay_ms)).await;
                            }
                            st.request_count.fetch_add(1, Ordering::Relaxed);
                            st.seen_headers.lock().unwrap().push(hdrs);
                            let parsed_body =
                                serde_json::from_slice::<serde_json::Value>(&body_bytes).ok();
                            let has_tool_msg = parsed_body
                                .as_ref()
                                .and_then(|v| v.get("messages"))
                                .and_then(|m| m.as_array())
                                .is_some_and(|arr| {
                                    arr.iter()
                                        .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"))
                                });
                            let wants_json_schema = parsed_body
                                .as_ref()
                                .and_then(|v| v.get("response_format"))
                                .is_some();
                            let prompt_text = parsed_body
                                .as_ref()
                                .and_then(|v| v.get("messages"))
                                .and_then(|m| m.as_array())
                                .and_then(|arr| arr.last())
                                .and_then(|m| m.get("content"))
                                .and_then(|c| c.as_str())
                                .unwrap_or("")
                                .to_string();
                            let echoed_sku = prompt_text
                                .rfind("SKU-AX-")
                                .and_then(|idx| prompt_text.get(idx..idx + 10))
                                .unwrap_or("SKU-AX-100")
                                .to_string();
                            if let Some(v) = parsed_body {
                                st.seen_bodies.lock().unwrap().push(v);
                            }

                            let sse = match st.mode.as_str() {
                                "sse_error" => concat!(
                                    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                                    "data: {\"error\":{\"message\":\"invalid tool schema\",\"type\":\"invalid_request_error\"}}\n\n",
                                    "data: [DONE]\n\n"
                                )
                                .to_string(),
                                "null_error_orphan_think" => concat!(
                                    "data: {\"error\":null,\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                                    "data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"hidden template thought\"}}]}\n\n",
                                    "data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"</think>\\n\"}}]}\n\n",
                                    "data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"Operational priority summary for SKU-AX-100 with twenty clear words describing regional logistics hub schedules warehouse allocation inspection steps and compliance verification notes.\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":90,\"completion_tokens\":25,\"total_tokens\":115}}\n\n",
                                    "data: [DONE]\n\n"
                                )
                                .to_string(),
                                "multiline_data" => concat!(
                                    "data: {\"choices\":[{\"delta\":\n",
                                    "data: {\"content\":\"Operational priority summary for SKU-AX-100 with twenty clear words describing regional logistics hub schedules warehouse allocation inspection steps and compliance notes.\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                                    "data: [DONE]\n\n"
                                )
                                .to_string(),
                                "truncated" => concat!(
                                    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"content\":\"partial answer\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
                                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":2,\"total_tokens\":66}}\n\n",
                                    "data: [DONE]\n\n"
                                )
                                .to_string(),
                                "tool_loop" => {
                                    if !has_tool_msg {
                                        concat!(
                                            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                                            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"lookup_inventory\",\"arguments\":\"{\\\"sku\\\":\\\"SKU-AX-100\\\",\\\"warehouse\\\":\\\"WH-01\\\"}\"}}]}}]}\n\n",
                                            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                                            "data: [DONE]\n\n"
                                        )
                                        .to_string()
                                    } else {
                                        concat!(
                                            "data: {\"choices\":[{\"delta\":{\"content\":\"Grounded summary using warehouse inventory tool output.\"}}]}\n\n",
                                            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                                            "data: [DONE]\n\n"
                                        )
                                        .to_string()
                                    }
                                }
                                "inline_think" => concat!(
                                    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"content\":\"<think>hidden reasoning steps</think>\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"content\":\"   \"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{\"content\":\"Visible business reply for SKU-AX-100 with twenty clear words describing operational priorities shipment schedule warehouse capacity inspection steps and compliance verification notes.\"}}]}\n\n",
                                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":30,\"total_tokens\":130,\"completion_tokens_details\":{\"reasoning_tokens\":5}}}\n\n",
                                    "data: [DONE]\n\n"
                                )
                                .to_string(),
                                _ => {
                                    if wants_json_schema {
                                        let payload = serde_json::json!({
                                            "order_code": "ORG-4082",
                                            "sku": echoed_sku,
                                            "quantity": 25,
                                            "unit_price_usd": 49.5,
                                            "ship_date": "2026-09-15",
                                            "contact_email": "ops@example.test",
                                            "priority": "expedited"
                                        })
                                        .to_string();
                                        let chunk = serde_json::json!({
                                            "choices": [{ "delta": { "content": payload } }]
                                        });
                                        format!(
                                            "data: {{\"choices\":[{{\"delta\":{{\"role\":\"assistant\"}}}}]}}\n\ndata: {chunk}\n\ndata: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":128,\"completion_tokens\":28,\"total_tokens\":156}}}}\n\ndata: [DONE]\n\n"
                                        )
                                    } else {
                                        format!(
                                            "data: {{\"choices\":[{{\"delta\":{{\"role\":\"assistant\"}}}}]}}\n\ndata: {{\"choices\":[{{\"delta\":{{\"reasoning_content\":\"checking policy\"}}}}]}}\n\ndata: {{\"choices\":[{{\"delta\":{{\"content\":\"Operational priority summary for {echoed_sku} covering shipment dispatch, inventory balance, regional logistics hub verification, lead time tracking, supplier compliance audit, and warehouse allocation steps.\"}}}}]}}\n\ndata: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":128,\"completion_tokens\":28,\"total_tokens\":156,\"prompt_tokens_details\":{{\"cached_tokens\":64}},\"completion_tokens_details\":{{\"reasoning_tokens\":4}}}}}}\n\ndata: [DONE]\n\n"
                                        )
                                    }
                                }
                            };

                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "text/event-stream")
                                .header("connection", "close")
                                .body(Full::new(Bytes::from(sse)))
                                .unwrap());
                        }

                        Ok(Response::builder()
                            .status(StatusCode::NOT_FOUND)
                            .header("connection", "close")
                            .body(Full::new(Bytes::from("Not Found")))
                            .unwrap())
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, state)
}

async fn start_mock_http_server(mode: &str) -> (SocketAddr, Arc<MockHttpState>) {
    start_mock_http_server_with_delay(mode, 0).await
}

async fn start_mock_realtime_ws_server(drop_on_create: bool) -> (SocketAddr, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_events = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen_events);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let seen = Arc::clone(&seen_c);
            tokio::spawn(async move {
                let mut peek_buf = [0u8; 512];
                let Ok(n) = stream.peek(&mut peek_buf).await else {
                    return;
                };
                let head = String::from_utf8_lossy(&peek_buf[..n]).to_ascii_lowercase();
                if !head.contains("upgrade: websocket") {
                    use tokio::io::AsyncWriteExt;
                    let body = b"{\"status\":\"ok\",\"max_seq_len\":131072}";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let mut s = stream;
                    let _ = s.write_all(resp.as_bytes()).await;
                    let _ = s.write_all(body).await;
                    let _ = s.shutdown().await;
                    return;
                }
                let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await else {
                    return;
                };
                let created = serde_json::json!({
                    "event_id": "evt_1",
                    "seq": 1,
                    "type": "session.created",
                    "session_id": "sess_mock_1",
                    "capabilities": ["live_typing", "resume", "reasoning"]
                });
                let _ = ws.send(Message::Text(created.to_string().into())).await;

                let mut seq = 2u64;
                let mut draft_len = 0usize;

                while let Some(Ok(msg)) = ws.next().await {
                    let Message::Text(txt) = msg else { continue };
                    let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) else {
                        continue;
                    };
                    let ev_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    seen.lock().unwrap().push(ev_type.to_string());

                    match ev_type {
                        "session.update" => {
                            let resp = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "session.updated",
                                "session": val.get("session").cloned().unwrap_or(serde_json::json!({}))
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(resp.to_string().into())).await;
                        }
                        "input_buffer.append" | "input_text_buffer.append" => {
                            draft_len += val
                                .get("delta")
                                .and_then(|v| v.as_str())
                                .map(str::len)
                                .unwrap_or(0);
                        }
                        "input_buffer.set" => {
                            draft_len = val
                                .get("text")
                                .and_then(|v| v.as_str())
                                .map(str::len)
                                .unwrap_or(0);
                        }
                        "input_buffer.clear" => {
                            let cleared = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "input_buffer.cleared",
                                "discarded_prefill_tokens": (draft_len / 4).max(1),
                                "scrubbed": true
                            });
                            draft_len = 0;
                            seq += 1;
                            let _ = ws.send(Message::Text(cleared.to_string().into())).await;
                        }
                        "input_buffer.commit" => {
                            let committed = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "input_buffer.committed",
                                "item_id": "item_u1",
                                "prompt_tokens": (draft_len / 4).max(8),
                                "speculative_hit_tokens": (draft_len / 8),
                                "wasted_prefill_tokens": 4
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(committed.to_string().into())).await;
                        }
                        "response.create" => {
                            if drop_on_create {
                                // Emit 1 content delta, then abruptly drop socket mid-stream!
                                // P2-1: failed/dropped turn MUST still have ttft_from_commit_ms = None!
                                let t_delta = serde_json::json!({
                                    "event_id": format!("evt_{seq}"),
                                    "seq": seq,
                                    "type": "response.output_text.delta",
                                    "response_id": "resp_drop",
                                    "item_id": "item_drop",
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": "partial text before drop"
                                });
                                let _ = ws.send(Message::Text(t_delta.to_string().into())).await;
                                let _ = ws.close(None).await;
                                break;
                            }
                            let resp_id = format!("resp_{seq}");
                            let created = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "response.created",
                                "response": { "id": resp_id, "object": "realtime.response", "status": "in_progress" }
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(created.to_string().into())).await;

                            // Briefly check if client sends mid-stream response.cancel right after response.created!
                            let cancelled_mid_stream = match tokio::time::timeout(
                                Duration::from_millis(60),
                                ws.next(),
                            )
                            .await
                            {
                                Ok(Some(Ok(Message::Text(cancel_txt)))) => {
                                    if let Ok(cv) =
                                        serde_json::from_str::<serde_json::Value>(&cancel_txt)
                                    {
                                        let ct = cv.get("type").and_then(|v| v.as_str()).unwrap_or("");
                                        seen.lock().unwrap().push(ct.to_string());
                                        ct == "response.cancel"
                                            && cv.get("response_id").and_then(|v| v.as_str())
                                                == Some(resp_id.as_str())
                                    } else {
                                        false
                                    }
                                }
                                _ => false,
                            };

                            if cancelled_mid_stream {
                                let done = serde_json::json!({
                                    "event_id": format!("evt_{seq}"),
                                    "seq": seq,
                                    "type": "response.done",
                                    "response": {
                                        "id": resp_id,
                                        "object": "realtime.response",
                                        "status": "cancelled",
                                        "status_details": { "reason": "client_cancelled" },
                                        "output": [],
                                        "usage": { "prompt_tokens": 32, "completion_tokens": 0 }
                                    }
                                });
                                seq += 1;
                                let _ = ws.send(Message::Text(done.to_string().into())).await;
                                continue;
                            }

                            let out_item = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "response.output_item.added",
                                "response_id": resp_id,
                                "output_index": 0,
                                "item": { "id": "item_a1", "role": "assistant" }
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(out_item.to_string().into())).await;

                            let part_added = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "response.content_part.added",
                                "response_id": resp_id,
                                "item_id": "item_a1",
                                "output_index": 0,
                                "content_index": 0
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(part_added.to_string().into())).await;

                            let r_delta = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "response.reasoning_text.delta",
                                "response_id": resp_id,
                                "item_id": "item_a1",
                                "output_index": 0,
                                "content_index": 0,
                                "delta": "brief check"
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(r_delta.to_string().into())).await;

                            let t_delta = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "response.output_text.delta",
                                "response_id": resp_id,
                                "item_id": "item_a1",
                                "output_index": 0,
                                "content_index": 0,
                                "delta": "Realtime reply confirmed."
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(t_delta.to_string().into())).await;

                            let done = serde_json::json!({
                                "event_id": format!("evt_{seq}"),
                                "seq": seq,
                                "type": "response.done",
                                "response": {
                                    "id": resp_id,
                                    "object": "realtime.response",
                                    "status": "completed",
                                    "status_details": null,
                                    "output": [],
                                    "usage": {
                                        "prompt_tokens": 32,
                                        "completion_tokens": 8,
                                        "reasoning_tokens": 2,
                                        "cached_tokens": 16
                                    }
                                }
                            });
                            seq += 1;
                            let _ = ws.send(Message::Text(done.to_string().into())).await;
                        }
                        _ => {}
                    }
                }
            });
        }
    });

    (addr, seen_events)
}

#[tokio::test]
async fn p0a_open_loop_spawns_concurrently_with_low_dispatch_lag_on_slow_mock() {
    // 150ms slow mock server with 25ms inter-arrival schedule (8 requests = 175ms arrival window)
    let (addr, _state) = start_mock_http_server_with_delay("ok", 150).await;
    let adapter = OpenAiHttpAdapter::new(
        format!("http://{addr}"),
        "mock-qwen4".into(),
        Lane::DefaultNeutral,
    );
    let schedule_ns: Vec<u64> = (0..8).map(|i| i * 25_000_000).collect();
    let items: Vec<_> = (0..8)
        .map(|i| {
            generate_item(PUBLIC_SEED, "B2_slow", CategoryId::Cat01BusinessChat, i, Some(128), true)
                .unwrap()
        })
        .collect();

    let lag_mon = LagMonitor::start();
    let run_start = Instant::now();
    let (recs, dispatch_lags_ns) = run_open_loop_wave(&adapter, items, &schedule_ns, run_start)
        .await
        .unwrap();
    let lag_report = lag_mon.stop_and_summarize(&dispatch_lags_ns).await;

    assert_eq!(recs.len(), 8);
    assert!(
        lag_report.dispatch_lag_p99_ms < 5.0,
        "concurrent open-loop dispatch lag must stay < 5.0ms even with 150ms server latency; got {:.2}ms",
        lag_report.dispatch_lag_p99_ms
    );
    assert!(
        lag_report.valid,
        "run must stay valid under slow server: {:?}",
        lag_report
    );
}

#[tokio::test]
async fn http_adapter_enforces_neutral_headers_explicit_reasoning_orphan_think_multiline_and_tools() {
    let (addr, state) = start_mock_http_server("inline_think").await;
    let adapter = OpenAiHttpAdapter::new(
        format!("http://{addr}"),
        "mock-qwen4".into(),
        Lane::DefaultNeutral,
    );
    let item = generate_item(PUBLIC_SEED, "H1", CategoryId::Cat01BusinessChat, 0, Some(128), true)
        .unwrap();

    let body = build_chat_request_body("mock-qwen4", &item, Lane::DefaultNeutral, false);
    assert_eq!(body["reasoning_effort"], serde_json::json!("low"));
    assert!(body.get("user").is_none());
    assert!(body.get("prompt_cache_key").is_none());

    let rec = adapter
        .send_item(&item, Instant::now(), 0, CancelMode::None, None)
        .await
        .expect("send_item should succeed");
    assert!(rec.reasoning_tokens_client > 0);
    assert!(rec.content_tokens_client > 0);
    assert!(rec.ttft_content_ms.is_some());

    {
        let headers = state.seen_headers.lock().unwrap();
        assert_eq!(headers.len(), 1);
        for (k, _) in &headers[0] {
            assert!(!k.starts_with("x-perence-"));
        }
    }

    // P1-9 + P2: orphan </think> + `"error": null` MUST NOT trigger SseErrorEvent
    let (orphan_addr, _) = start_mock_http_server("null_error_orphan_think").await;
    let orphan_ad = OpenAiHttpAdapter::new(
        format!("http://{orphan_addr}"),
        "mock-qwen4".into(),
        Lane::DefaultNeutral,
    );
    let rec_orphan = orphan_ad
        .send_item(&item, Instant::now(), 0, CancelMode::None, None)
        .await
        .unwrap();
    assert_ne!(rec_orphan.outcome, RequestOutcome::SseErrorEvent);
    assert!(
        rec_orphan.reasoning_tokens_client > 0,
        "orphan </think> pre-tag text must count as reasoning"
    );
    assert!(rec_orphan.content_tokens_client > 0);

    // P2: multi-line `data:` SSE joining
    let (ml_addr, _) = start_mock_http_server("multiline_data").await;
    let ml_ad = OpenAiHttpAdapter::new(
        format!("http://{ml_addr}"),
        "mock-qwen4".into(),
        Lane::DefaultNeutral,
    );
    let rec_ml = ml_ad
        .send_item(&item, Instant::now(), 0, CancelMode::None, None)
        .await
        .unwrap();
    assert!(rec_ml.content_tokens_client >= 15);

    // P1-10: real multi-turn tool-call loop sends role="tool" back on Turn 1
    let (tool_addr, tool_state) = start_mock_http_server("tool_loop").await;
    let tool_ad = OpenAiHttpAdapter::new(
        format!("http://{tool_addr}"),
        "mock-qwen4".into(),
        Lane::DefaultNeutral,
    );
    let tool_item =
        generate_item(PUBLIC_SEED, "H3", CategoryId::Cat06MultiturnTools, 0, None, false).unwrap();
    let recs = run_multiturn_session(&tool_ad, &tool_item, Instant::now(), "s1".into(), None)
        .await
        .unwrap();
    assert_eq!(recs.len(), 2, "tool-call turn + grounded final turn");
    {
        let bodies = tool_state.seen_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2);
        let msgs = bodies[1]["messages"].as_array().unwrap();
        assert!(msgs.iter().any(|m| m["role"] == "tool"));
    }

    // sse_error_event & truncated_length & SO_LINGER(1,0) RST
    let (err_addr, _) = start_mock_http_server("sse_error").await;
    let err_ad = OpenAiHttpAdapter::new(
        format!("http://{err_addr}"),
        "mock-qwen4".into(),
        Lane::DefaultNeutral,
    );
    assert_eq!(
        err_ad
            .send_item(&item, Instant::now(), 0, CancelMode::None, None)
            .await
            .unwrap()
            .outcome,
        RequestOutcome::SseErrorEvent
    );

    let (trunc_addr, _) = start_mock_http_server("truncated").await;
    let trunc_ad = OpenAiHttpAdapter::new(
        format!("http://{trunc_addr}"),
        "mock-qwen4".into(),
        Lane::DefaultNeutral,
    );
    assert_eq!(
        trunc_ad
            .send_item(&item, Instant::now(), 0, CancelMode::None, None)
            .await
            .unwrap()
            .outcome,
        RequestOutcome::TruncatedLength
    );

    let rec_rst = adapter
        .send_item(
            &item,
            Instant::now(),
            0,
            CancelMode::AfterTokens {
                tokens: 1,
                tcp_rst: true,
            },
            None,
        )
        .await
        .unwrap();
    assert_eq!(rec_rst.outcome, RequestOutcome::ClientCancelled);
}

#[tokio::test]
async fn realtime_ws_adapter_midstream_cancel_drop_failure_404_fallback_and_500_error() {
    // 1. Live WebSocket server: real mid-stream response.create -> response.created -> response.cancel
    let (ws_addr, seen_events) = start_mock_realtime_ws_server(false).await;
    let mut rt = RealtimeTextAdapter::new(
        format!("http://{ws_addr}"),
        "mock-qwen4".into(),
        None,
        None,
        RealtimeDialect::default(),
    );
    let outcome = rt.connect_or_fallback().await.unwrap();
    assert!(matches!(outcome, RealtimeConnectOutcome::Connected { .. }));

    let item = generate_item(PUBLIC_SEED, "W5", CategoryId::Cat01BusinessChat, 1, Some(128), false)
        .unwrap();
    let w5 = rt
        .run_live_typing_turn(&item, Instant::now(), true, true)
        .await
        .unwrap();
    assert_eq!(w5.status, "completed");
    assert!(w5.ttft_from_commit_ms.is_some());
    assert_eq!(w5.server_reported_wasted_prefill_tokens, Some(4));
    assert!(w5.visible_text.contains("Realtime reply confirmed."));

    let cancelled = rt.run_cancelled_turn(&item, Instant::now()).await.unwrap();
    assert_eq!(cancelled.status, "cancelled");
    assert!(cancelled.ttft_from_commit_ms.is_none());
    {
        let evs = seen_events.lock().unwrap();
        let create_pos = evs.iter().rposition(|e| e == "response.create").unwrap();
        let cancel_pos = evs.iter().rposition(|e| e == "response.cancel").unwrap();
        assert!(
            cancel_pos > create_pos,
            "response.cancel MUST be sent AFTER response.create mid-stream"
        );
    }

    // 2. P1-8: Unexpected socket close MUST NOT return "completed" or 0.0ms TTFT
    let (drop_addr, _) = start_mock_realtime_ws_server(true).await;
    let mut rt_drop = RealtimeTextAdapter::new(
        format!("http://{drop_addr}"),
        "mock-qwen4".into(),
        None,
        None,
        RealtimeDialect::default(),
    );
    rt_drop.connect_or_fallback().await.unwrap();
    let dropped = rt_drop
        .run_live_typing_turn(&item, Instant::now(), false, false)
        .await
        .unwrap();
    assert_ne!(dropped.status, "completed");
    assert!(dropped.ttft_from_commit_ms.is_none());

    // 3. HTTP 404 -> clean HTTP/SSE fallback
    let (http_addr, _) = start_mock_http_server("ok").await;
    let mut rt_fallback = RealtimeTextAdapter::new(
        format!("http://{http_addr}"),
        "mock-qwen4".into(),
        None,
        None,
        RealtimeDialect::default(),
    );
    let fb = rt_fallback.connect_or_fallback().await.unwrap();
    assert!(matches!(fb, RealtimeConnectOutcome::FallbackHttpSse { .. }));

    // 4. P1-8: HTTP 500 MUST return Err (NEVER silently fall back!)
    let (err500_addr, _) = start_mock_http_server("ws_500").await;
    let mut rt_500 = RealtimeTextAdapter::new(
        format!("http://{err500_addr}"),
        "mock-qwen4".into(),
        None,
        None,
        RealtimeDialect::default(),
    );
    assert!(
        rt_500.connect_or_fallback().await.is_err(),
        "HTTP 500 on WS upgrade must NOT silently fall back to HTTP/SSE"
    );
}

#[test]
fn p1_4_poisson_200_seeds_never_fall_back_to_uniform_and_match_cv_1() {
    let mut all_dts = Vec::new();
    for seed in 1..=200u64 {
        let sched = generate_poisson_schedule_min_n(30.0, 0.25, 20, seed);
        assert!(sched.len() >= 20, "seed {seed} must have >= 20 arrivals");
        let dts: Vec<f64> = sched
            .windows(2)
            .map(|w| ((w[1] - w[0]) as f64) / 1e9)
            .collect();
        let min_dt = dts.iter().copied().fold(f64::INFINITY, f64::min);
        let max_dt = dts.iter().copied().fold(0.0f64, f64::max);
        assert!(
            (max_dt - min_dt) > 1e-4,
            "seed {seed} must never fall back to constant uniform spacing"
        );
        all_dts.extend(dts);
    }
    let n = all_dts.len() as f64;
    let mean = all_dts.iter().sum::<f64>() / n;
    let var = all_dts.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let cv = var.sqrt() / mean;
    assert!(
        (0.85..=1.15).contains(&cv),
        "Pooled Poisson inter-arrival CV across 200 seeds must be near 1.0, got {cv:.3}"
    );
}

#[tokio::test]
async fn p1_5_s_suite_and_w_suite_record_real_requests_and_telemetry() {
    // 1. S1..S5 with /debug/ecu polling in perence-tuned lane
    let (http_addr, http_state) = start_mock_http_server("ok").await;
    let tmp = tempdir().unwrap();
    let s_run = execute_run(&RunConfig {
        base_url: format!("http://{http_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-s".into(),
        profile: Profile::Quick,
        lane: Lane::PerenceTuned,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: None,
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec!["S1".into(), "S2".into(), "S4".into(), "S5".into()],
        out_dir: tmp.path().join("runs_s"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    {
        let paths = http_state.seen_paths.lock().unwrap();
        assert!(paths.iter().any(|p| p == "/debug/ecu"));
    }
    let s_reqs = std::fs::read_to_string(s_run.join("requests.jsonl")).unwrap();
    assert!(s_reqs.contains("S1_tide_c1"));
    assert!(s_reqs.contains("S2_burst_short"));
    assert!(s_reqs.contains("S4_S5_plateau"));

    // 2. W1..W5 against real mock WS server -> records every turn into requests.jsonl (never discarded!)
    // Use a combined server? Start mock WS directly and verify Realtime turns recorded via execute_run
    // Note: execute_run probes /health first; our mock WS server handles WS only, so test WS adapter
    // turns + HTTP fallback recording cleanly on http_addr with lane=Realtime!
    let w_fb_run = execute_run(&RunConfig {
        base_url: format!("http://{http_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-w".into(),
        profile: Profile::Quick,
        lane: Lane::Realtime,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: None,
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec!["W1".into(), "W4".into(), "W5".into()],
        out_dir: tmp.path().join("runs_w"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    let w_card: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(w_fb_run.join("method_card.json")).unwrap())
            .unwrap();
    assert!(w_card["w_turns_attempted"].as_u64().unwrap() >= 1);
    assert_eq!(w_card["w_turns_succeeded"], w_card["w_turns_attempted"]);
    let w_reqs = std::fs::read_to_string(w_fb_run.join("requests.jsonl")).unwrap();
    assert!(w_reqs.contains("W_realtime"));
}

#[tokio::test]
async fn p0b_p0c_p1_2_p1_4_p1_5_full_run_warm_prefix_coverage_comparability_and_health_gate() {
    // P1-2: Verify H1 warm prefix items share byte-identical system_prompt across priming + trials
    let h1_prime = generate_h1_prefix_item(PUBLIC_SEED, 8192, 0, false).unwrap();
    let h1_trial = generate_h1_prefix_item(PUBLIC_SEED, 8192, 1, false).unwrap();
    let h1_cold = generate_h1_prefix_item(PUBLIC_SEED, 8192, 1, true).unwrap();
    assert_eq!(h1_prime.system_prompt, h1_trial.system_prompt);
    assert_ne!(h1_prime.user_prompt, h1_trial.user_prompt);
    assert_ne!(h1_prime.system_prompt, h1_cold.system_prompt);

    // Full quick run (excluding huge N128K payload for fast unit test, tested separately via --scenarios)
    let (addr, state) = start_mock_http_server("ok").await;
    let tmp = tempdir().unwrap();
    let run_a = execute_run(&RunConfig {
        base_url: format!("http://{addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-a<script>".into(), // tests HTML/SVG escaping too!
        profile: Profile::Quick,
        lane: Lane::DefaultNeutral,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: None,
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec![
            "H1".into(),
            "H2".into(),
            "H3".into(),
            "H4".into(),
            "B2".into(),
            "B3".into(),
            "B4".into(),
            "B5".into(),
            "B6".into(),
            "B7".into(),
        ],
        out_dir: tmp.path().join("runs"),
        ..RunConfig::default()
    })
    .await
    .unwrap();

    // P2: Neutral-lane purity -> ZERO WebSocket probe requests hit server during default-neutral!
    {
        let paths = state.seen_paths.lock().unwrap();
        assert!(
            !paths.iter().any(|p| p == "/v1/realtime" || p == "/v1/ws"),
            "default-neutral lane must NEVER probe WebSocket endpoints"
        );
    }

    assert!(audit_directory(&run_a).unwrap().is_empty());

    // P1-1, P1-2, P1-3: Verify attach-mode H2 is N/A, wave_summaries have >=3 waves for H3_c8/H3_c16/B2,
    // B6 recovery pass rate recorded, and Holm family transparency line is printed!
    let report_dir = tmp.path().join("report");
    regenerate_report(std::slice::from_ref(&run_a), &report_dir).unwrap();
    let md = std::fs::read_to_string(report_dir.join("scoreboard.md")).unwrap();
    let html = std::fs::read_to_string(report_dir.join("scoreboard.html")).unwrap();
    let svg = std::fs::read_to_string(report_dir.join("pareto_h3.svg")).unwrap();
    assert!(md.contains("Holm-Bonferroni primary family: tested="));
    assert!(md.contains("N/A (attach mode: no --boot-cmd)"));
    assert!(md.contains("tok/s (waves=3)"));
    assert!(md.contains("req/s (waves=3)"));
    assert!(md.contains("recovery pass"));
    for primary_id in [
        "H1_warm_8k_ttft_p50",
        "H1_cold_8k_ttft_p50",
        "H2_cold_boot_ready_ms",
        "H3_c8_aggregate_goodput_tok_s",
        "H3_c16_aggregate_goodput_tok_s",
        "H4_c1_1k_prose_tpot_p50",
        "H4_c1_1k_json_tpot_p50",
        "B2_standard_slo_goodput_req_s",
    ] {
        let line = md
            .lines()
            .find(|l| l.contains(primary_id))
            .unwrap_or_else(|| panic!("missing primary row {primary_id}"));
        assert!(
            !line.contains("INSUFFICIENT_N"),
            "Primary row {primary_id} must not be INSUFFICIENT_N, got: {line}"
        );
    }

    // Head-to-head fast vs slow mock produces genuine Holm-adjusted WIN on BOTH H1 latency AND wave goodput!
    let (slow_addr, _) = start_mock_http_server_with_delay("ok", 18).await;
    let run_slow = execute_run(&RunConfig {
        base_url: format!("http://{slow_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-b".into(),
        profile: Profile::Quick,
        lane: Lane::DefaultNeutral,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: None,
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec![
            "H1".into(),
            "H2".into(),
            "H3".into(),
            "H4".into(),
            "B2".into(),
            "B3".into(),
            "B4".into(),
            "B5".into(),
            "B6".into(),
            "B7".into(),
        ],
        out_dir: tmp.path().join("runs"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    // Head-to-head fast vs slow mock produces genuine Holm-adjusted WIN on BOTH H1 latency AND wave goodput
    // once both runs carry valid comparable GPU telemetry and matching host parity snapshots!
    let make_comparable_run = |src: &std::path::Path, dest_root: &std::path::Path, run_id: &str| {
        let dest = dest_root.join(run_id);
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::copy(src.join("requests.jsonl"), dest.join("requests.jsonl")).unwrap();
        std::fs::copy(
            src.join("thermal_telemetry.csv"),
            dest.join("thermal_telemetry.csv"),
        )
        .unwrap();

        let samples: Vec<RichTelemetrySample> = (0..5)
            .map(|i| RichTelemetrySample {
                timestamp_unix_ms: 1_750_000_000_000 + (i as u64) * 1000,
                elapsed_s: i as f64,
                gpu_temp_c: Some(60.0),
                sm_clock_mhz: Some(2400),
                power_draw_w: Some(80.0),
                total_on_device_power_w: Some(95.0),
                gpu_util_pct: Some(90.0),
                throttle_reading: ThrottleReading::Parsed(ThrottleReasons {
                    raw_bitmask: "0x0000000000000000".into(),
                    ..ThrottleReasons::default()
                }),
                cpu_temp_mean_c: Some(50.0),
                cpu_temp_max_c: Some(54.0),
                cpu_temp_sensor_source: "cpu_sensors".into(),
                ..RichTelemetrySample::default()
            })
            .collect();
        let ts = summarize_telemetry(
            &samples,
            &TelemetrySummaryInputs {
                interval_s: 1.0,
                aggregate_output_tok_s: 200.0,
                room_temp_c: Some(22.0),
                hw_errors: HardwareErrorAudit {
                    xid_source: "dmesg".into(),
                    xid_probe_accessible: Some(true),
                    ..HardwareErrorAudit::default()
                },
            },
        );
        std::fs::write(
            dest.join("thermal_summary.json"),
            serde_json::to_string_pretty(&ts).unwrap(),
        )
        .unwrap();

        let mut per_cat = std::collections::BTreeMap::new();
        let mut eff_cat = std::collections::BTreeMap::new();
        let mut max_tok = std::collections::BTreeMap::new();
        for (cat, tpl) in pcific_bench::config::default_category_templates() {
            let k = cat.as_str().to_string();
            per_cat.insert(
                k.clone(),
                CategorySamplingConfig {
                    temperature: tpl.temperature,
                    top_p: tpl.top_p,
                    top_k: None,
                },
            );
            eff_cat.insert(k.clone(), tpl.reasoning_effort.as_str().to_string());
            max_tok.insert(k, tpl.max_completion_tokens);
        }
        let snap = RuntimeParitySnapshot {
            host: HostRuntimeSnapshot {
                schema_version: "2.0.0".into(),
                captured_at_unix_ms: 1_750_000_000_000,
                host_label: run_id.into(),
                kernel_version: FieldValue::Present("6.11.0-nvidia".into()),
                nvidia_driver_version: FieldValue::Present("570.124.06".into()),
                cuda_driver_version: FieldValue::Present("12.8".into()),
                cuda_toolkit_version: FieldValue::Present("12.8".into()),
                gpu_name: FieldValue::Present("NVIDIA GB10".into()),
                vbios_version: FieldValue::Present("97.00.1A.00.01".into()),
                gpu_clocks_max_sm_mhz: FieldValue::Present(2415),
                gpu_clocks_max_mem_mhz: FieldValue::NotSupportedByHardware,
                gpu_app_clocks_sm_mhz: FieldValue::Present(2415),
                gpu_app_clocks_mem_mhz: FieldValue::NotSupportedByHardware,
                power_limit_w: FieldValue::Present(100.0),
                power_default_limit_w: FieldValue::Present(100.0),
                power_min_limit_w: FieldValue::Present(40.0),
                power_max_limit_w: FieldValue::Present(120.0),
                persistence_mode: FieldValue::Present("Enabled".into()),
                ecc_mode_current: FieldValue::NotSupportedByHardware,
                ecc_mode_pending: FieldValue::NotSupportedByHardware,
                cpu_governors: FieldValue::Present(vec!["performance".into()]),
                thp_enabled: FieldValue::Present("madvise".into()),
                thp_defrag: FieldValue::Present("madvise".into()),
                hugepages_total: FieldValue::Present(0),
                hugepages_size_kb: FieldValue::Present(2048),
                mem_total_mib: FieldValue::Present(128_000.0),
                mem_available_mib: FieldValue::Present(120_000.0),
                swap_total_mib: FieldValue::Present(8192.0),
                swap_used_mib: FieldValue::Present(0.0),
                room_temp_c: Some(22.0),
            },
            workload: WorkloadParityConfig {
                weights_sha256: "aaaa1111bbbb2222cccc3333dddd4444eeee5555ffff66667777888899990000"
                    .into(),
                quantization: "NVFP4".into(),
                tokenizer_sha256:
                    "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff".into(),
                context_lengths: vec![256, 1024, 2048, 8192],
                concurrency_levels: vec![1, 4, 8, 16],
                sampling_settings: SamplingParityConfig {
                    per_category: per_cat,
                    seed: PUBLIC_SEED,
                    seed_formula: "(seed ^ item_id) & 0x7FFF_FFFF".into(),
                },
                reasoning_effort_override: None,
                reasoning_effort_by_category: eff_cat,
                max_tokens: max_tok,
                workload_manifest_sha256:
                    "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".into(),
                warmup_procedure: WarmupProcedure {
                    request_count: 3,
                    prompt_tokens: 256,
                    max_tokens: 64,
                },
            },
            idle_baseline: IdleBaselineProbe {
                duration_secs: 0,
                sample_count: 1,
                idle_temp_start_c: FieldValue::Present(40.0),
                idle_temp_mean_c: FieldValue::Present(40.0),
                idle_temp_peak_c: FieldValue::Present(40.0),
                compute_apps_probe_ok: true,
                compute_apps_probe_error: None,
                background_gpu_processes: Vec::new(),
            },
        };
        let pr = single_host_parity_report(&snap, &ParityCheckPolicy::default());
        std::fs::write(
            dest.join("runtime_parity_report.json"),
            serde_json::to_string_pretty(&pr).unwrap(),
        )
        .unwrap();

        let req_sha = sha256_file_hex(&dest.join("requests.jsonl")).unwrap();
        let ts_sha = sha256_file_hex(&dest.join("thermal_summary.json")).unwrap();
        let csv_sha = sha256_file_hex(&dest.join("thermal_telemetry.csv")).unwrap();
        let pr_sha = sha256_file_hex(&dest.join("runtime_parity_report.json")).unwrap();

        let mut card: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(src.join("method_card.json")).unwrap())
                .unwrap();
        card["run_id"] = serde_json::json!(run_id);
        card["thermal_comparable"] = serde_json::json!(true);
        card["thermal_summary_sha256"] = serde_json::json!(ts_sha);
        card["thermal_telemetry_csv_sha256"] = serde_json::json!(csv_sha);
        card["runtime_parity_report_sha256"] = serde_json::json!(pr_sha);
        std::fs::write(
            dest.join("method_card.json"),
            serde_json::to_string_pretty(&card).unwrap(),
        )
        .unwrap();
        let card_sha = sha256_file_hex(&dest.join("method_card.json")).unwrap();
        append_ledger_entry_with_all_digests(
            &dest_root.join("ledger.jsonl"),
            run_id,
            card["engine_label"].as_str().unwrap_or("engine"),
            "default-neutral",
            true,
            "comparable-test",
            &ArtifactDigests {
                requests_sha256: req_sha,
                method_card_sha256: card_sha,
                thermal_summary_sha256: ts_sha,
                thermal_telemetry_csv_sha256: csv_sha,
                runtime_parity_report_sha256: pr_sha,
            },
        )
        .unwrap();
        dest
    };

    let win_runs_root = tmp.path().join("runs_win");
    let win_a = make_comparable_run(&run_a, &win_runs_root, "run_fast");
    let win_b = make_comparable_run(&run_slow, &win_runs_root, "run_slow");
    let win_dir = tmp.path().join("win_report");
    regenerate_report(&[win_a, win_b], &win_dir).unwrap();
    let win_md = std::fs::read_to_string(win_dir.join("scoreboard.md")).unwrap();
    assert!(
        win_md.contains("WIN (primary, Holm-adjusted)"),
        "Fast vs slow primary comparison must yield real Holm-adjusted WIN:\n{win_md}"
    );
    // P2: HTML/SVG escaping neutralized <script>
    assert!(!html.contains("<script>"));
    assert!(html.contains("&lt;script&gt;"));
    assert!(!svg.contains("<script>"));

    // P1-4: ISOLATION_BREACH and FAIL must NEVER be tallied as passed!
    // Also P2-3 & P1-7: copy all artifacts and write a valid ledger.jsonl for runs_breach.
    let breach_root = tmp.path().join("runs_breach");
    let breach_dir = breach_root.join("run_breach");
    std::fs::create_dir_all(&breach_dir).unwrap();
    for fname in [
        "requests.jsonl",
        "thermal_summary.json",
        "thermal_telemetry.csv",
        "runtime_parity_report.json",
    ] {
        std::fs::copy(run_a.join(fname), breach_dir.join(fname)).unwrap();
    }
    let mut card: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run_a.join("method_card.json")).unwrap())
            .unwrap();
    card["b4_isolation_status"] = serde_json::json!("ISOLATION_BREACH");
    card["n128k_status"] = serde_json::json!("FAIL (0/3)");
    std::fs::write(
        breach_dir.join("method_card.json"),
        serde_json::to_string_pretty(&card).unwrap(),
    )
    .unwrap();
    let b_req_sha = sha256_file_hex(&breach_dir.join("requests.jsonl")).unwrap();
    let b_card_sha = sha256_file_hex(&breach_dir.join("method_card.json")).unwrap();
    let b_ts_sha = sha256_file_hex(&breach_dir.join("thermal_summary.json")).unwrap();
    let b_csv_sha = sha256_file_hex(&breach_dir.join("thermal_telemetry.csv")).unwrap();
    let b_pr_sha = sha256_file_hex(&breach_dir.join("runtime_parity_report.json")).unwrap();
    append_ledger_entry_with_all_digests(
        &breach_root.join("ledger.jsonl"),
        "run_breach",
        "engine-a",
        "default-neutral",
        true,
        "breach-test",
        &ArtifactDigests {
            requests_sha256: b_req_sha,
            method_card_sha256: b_card_sha,
            thermal_summary_sha256: b_ts_sha,
            thermal_telemetry_csv_sha256: b_csv_sha,
            runtime_parity_report_sha256: b_pr_sha,
        },
    )
    .unwrap();
    let breach_rep = tmp.path().join("breach_report");
    regenerate_report(std::slice::from_ref(&breach_dir), &breach_rep).unwrap();
    let breach_md = std::fs::read_to_string(breach_rep.join("scoreboard.md")).unwrap();
    let parse_cov = |doc: &str, key: &str| -> usize {
        doc.lines()
            .find(|l| l.starts_with("Coverage:"))
            .and_then(|l| l.split(&format!("{key}=")).nth(1))
            .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|num| num.parse::<usize>().ok())
            .unwrap()
    };
    assert_eq!(
        parse_cov(&breach_md, "passed"),
        parse_cov(&md, "passed"),
        "ISOLATION_BREACH and FAIL must NEVER increment passed:\n{breach_md}"
    );
    assert_eq!(
        parse_cov(&breach_md, "failed"),
        parse_cov(&md, "failed") + 2,
        "ISOLATION_BREACH and FAIL must increment failed by +2:\n{breach_md}"
    );

    // P2-3: Tampering requests.jsonl on disk WITHOUT editing ledger.jsonl MUST FAIL!
    let mut tampered_reqs = std::fs::read_to_string(breach_dir.join("requests.jsonl")).unwrap();
    tampered_reqs.push('\n');
    std::fs::write(breach_dir.join("requests.jsonl"), tampered_reqs).unwrap();
    assert!(
        regenerate_report(std::slice::from_ref(&breach_dir), &tmp.path().join("file_tamper")).is_err(),
        "tampering requests.jsonl on disk must fail ledger digest verification"
    );

    // P1-5 & P2-4: Comparing two runs with different seeds/models MUST produce NO CONTEST (INCOMPARABLE)
    let diff_root = tmp.path().join("runs_diff");
    let diff_seed_dir = diff_root.join("run_diff");
    std::fs::create_dir_all(&diff_seed_dir).unwrap();
    for fname in [
        "requests.jsonl",
        "thermal_summary.json",
        "thermal_telemetry.csv",
        "runtime_parity_report.json",
    ] {
        std::fs::copy(run_a.join(fname), diff_seed_dir.join(fname)).unwrap();
    }
    let mut card_diff: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run_a.join("method_card.json")).unwrap())
            .unwrap();
    card_diff["seed"] = serde_json::json!(99999999u64);
    card_diff["model"] = serde_json::json!("other-model");
    std::fs::write(
        diff_seed_dir.join("method_card.json"),
        serde_json::to_string_pretty(&card_diff).unwrap(),
    )
    .unwrap();
    let d_req_sha = sha256_file_hex(&diff_seed_dir.join("requests.jsonl")).unwrap();
    let d_card_sha = sha256_file_hex(&diff_seed_dir.join("method_card.json")).unwrap();
    let d_ts_sha = sha256_file_hex(&diff_seed_dir.join("thermal_summary.json")).unwrap();
    let d_csv_sha = sha256_file_hex(&diff_seed_dir.join("thermal_telemetry.csv")).unwrap();
    let d_pr_sha = sha256_file_hex(&diff_seed_dir.join("runtime_parity_report.json")).unwrap();
    append_ledger_entry_with_all_digests(
        &diff_root.join("ledger.jsonl"),
        "run_diff",
        "engine-b",
        "default-neutral",
        true,
        "diff-test",
        &ArtifactDigests {
            requests_sha256: d_req_sha,
            method_card_sha256: d_card_sha,
            thermal_summary_sha256: d_ts_sha,
            thermal_telemetry_csv_sha256: d_csv_sha,
            runtime_parity_report_sha256: d_pr_sha,
        },
    )
    .unwrap();
    let cmp_diff_dir = tmp.path().join("cmp_diff");
    regenerate_report(&[run_a.clone(), diff_seed_dir], &cmp_diff_dir).unwrap();
    let cmp_diff_md = std::fs::read_to_string(cmp_diff_dir.join("scoreboard.md")).unwrap();
    assert!(cmp_diff_md.contains("COMPARABILITY WARNING"));
    assert!(cmp_diff_md.contains("model mismatch"));
    assert!(cmp_diff_md.contains("NO CONTEST (INCOMPARABLE)"));

    // P2-3: Missing ledger.jsonl MUST FAIL!
    let no_ledger_dir = tmp.path().join("runs_no_ledger").join("run_orphan");
    std::fs::create_dir_all(&no_ledger_dir).unwrap();
    std::fs::copy(run_a.join("requests.jsonl"), no_ledger_dir.join("requests.jsonl")).unwrap();
    std::fs::copy(run_a.join("method_card.json"), no_ledger_dir.join("method_card.json")).unwrap();
    assert!(
        regenerate_report(std::slice::from_ref(&no_ledger_dir), &tmp.path().join("no_led_rep")).is_err(),
        "missing ledger.jsonl must fail report regeneration"
    );

    // P1-5: Tampered ledger.jsonl MUST fail regenerate_report!
    let ledger_path = tmp.path().join("runs").join("ledger.jsonl");
    let tampered = std::fs::read_to_string(&ledger_path)
        .unwrap()
        .replace("engine-a", "engine-tampered");
    std::fs::write(&ledger_path, tampered).unwrap();
    assert!(
        regenerate_report(std::slice::from_ref(&run_a), &tmp.path().join("tamper_rep")).is_err(),
        "tampered ledger.jsonl must fail report regeneration"
    );

    // P2: Unhealthy server MUST mark run INVALID (ENGINE_UNHEALTHY)
    let (bad_addr, _) = start_mock_http_server("unhealthy").await;
    let bad_run = execute_run(&RunConfig {
        base_url: format!("http://{bad_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-down".into(),
        profile: Profile::Quick,
        lane: Lane::DefaultNeutral,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: None,
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec!["H2".into()],
        out_dir: tmp.path().join("runs_unhealthy"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    let bad_card: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(bad_run.join("method_card.json")).unwrap())
            .unwrap();
    assert_eq!(bad_card["valid"], serde_json::json!(false));
    assert_eq!(bad_card["invalid_reason"], serde_json::json!("ENGINE_UNHEALTHY"));

    // P1-6 + redaction + schedules + determinism
    let pois = generate_poisson_schedule(2.0, 30.0, PUBLIC_SEED);
    assert!(!pois.is_empty() && pois.windows(2).all(|w| w[1] >= w[0]));
    let gamma = generate_gamma_bursty_schedule(2.0, 30.0, PUBLIC_SEED);
    assert!(!gamma.is_empty() && gamma.windows(2).all(|w| w[1] >= w[0]));

    let fake_uuid = format!(
        "GPU-{}-{}-{}-{}-{}",
        "12345678", "1234", "1234", "1234", "123456789abc"
    );
    let redacted = redact_string(&format!("path=/Users/alice/work uuid={fake_uuid}"));
    assert!(!redacted.contains("alice") && !redacted.contains("12345678-1234"));

    let (ok_procs, flagged_ok) = check_process_allowlist(&["sshd".into(), "systemd".into()]);
    assert!(ok_procs && flagged_ok.is_empty());
    let (bad_procs, flagged_bad) = check_process_allowlist(&["sshd".into(), "stress-ng".into()]);
    assert!(!bad_procs && flagged_bad == vec!["stress-ng"]);

    let eq = tost_median_equivalence(&[100.0; 30], &[100.5; 30], 0.97, 1.03, PUBLIC_SEED);
    assert!(eq.equivalent);
    let local_hw = run_hw_equiv_local().unwrap();
    assert_eq!(local_hw.stream_triad_samples_gb_s.len(), 12);
    let mut diverged_hw = local_hw.clone();
    diverged_hw.stream_triad_samples_gb_s =
        diverged_hw.stream_triad_samples_gb_s.iter().map(|v| v * 1.25).collect();
    assert!(!compare_hw_equiv(&local_hw, &diverged_hw).passed);

    assert_eq!(
        check_self_determinism("alpha beta gamma", "alpha beta gamma"),
        DeterminismCheck::Deterministic
    );
    assert_eq!(
        check_self_determinism("alpha beta gamma", "alpha delta gamma"),
        DeterminismCheck::Nondeterministic { first_diff_tok: 1 }
    );
}

#[test]
fn cli_plan_holdout_commit_audit_and_missing_preregistration_work() {
    let bin = env!("CARGO_BIN_EXE_pcific-bench");
    let out = Command::new(bin)
        .args(["plan", "--profile", "quick", "--lane", "default-neutral"])
        .output()
        .expect("run pcific-bench plan");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("PCIFIC Benchmark Plan") && stdout.contains("TOTAL:"));

    // P2: holdout-commit generates CSPRNG seed file + 64-hex SHA-256 commit digest
    let tmp = tempdir().unwrap();
    let seed_file = tmp.path().join("holdout_seed.txt");
    let hc = Command::new(bin)
        .args(["holdout-commit", "--out-seed-file", seed_file.to_str().unwrap()])
        .output()
        .expect("run holdout-commit");
    assert!(hc.status.success());
    let hc_out = String::from_utf8_lossy(&hc.stdout);
    assert!(hc_out.contains("HOLDOUT_COMMIT_SHA256="));
    assert!(seed_file.exists());

    // P2: report MUST FAIL when --preregistration points to a missing file
    let bad_rep = Command::new(bin)
        .args([
            "report",
            "--runs",
            tmp.path().to_str().unwrap(),
            "--preregistration",
            tmp.path().join("does_not_exist.json").to_str().unwrap(),
            "--out",
            tmp.path().join("out").to_str().unwrap(),
        ])
        .output()
        .expect("run report with missing preregistration");
    assert!(
        !bad_rep.status.success(),
        "report must fail when preregistration.json is missing"
    );

    let crate_root = env!("CARGO_MANIFEST_DIR");
    let audit = Command::new(bin)
        .args(["audit-artifacts", crate_root])
        .output()
        .expect("run pcific-bench audit-artifacts");
    assert!(
        audit.status.success(),
        "audit-artifacts failed: {}",
        String::from_utf8_lossy(&audit.stderr)
    );
}

#[tokio::test]
async fn h2_boot_cmd_measures_cold_boots_kills_process_group_and_keeps_last_alive() {
    let tmp = tempdir().unwrap();

    // 1) Running --boot-cmd when a server is ALREADY serving on the port must FAIL cleanly.
    let (live_addr, _) = start_mock_http_server("normal").await;
    let already_up = execute_run(&RunConfig {
        base_url: format!("http://{live_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-already-up".into(),
        profile: Profile::Quick,
        lane: Lane::DefaultNeutral,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: None,
        ws_subprotocol: None,
        boot_cmd: Some("sleep 30".into()),
        scenarios: vec!["H2".into()],
        out_dir: tmp.path().join("runs_up"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    let up_card: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(already_up.join("method_card.json")).unwrap(),
    )
    .unwrap();
    assert!(
        up_card["h2_status"]
            .as_str()
            .unwrap()
            .contains("already serving"),
        "expected already-serving failure, got {}",
        up_card["h2_status"]
    );

    // 2) Real --boot-cmd on a free port: spawns python3 mock server, measures 3 cold boots with
    //    req1+req2, kills process group between boots, keeps the 3rd boot alive so B3 runs after!
    let free_port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let srv_script = tmp.path().join("mock_boot_srv.py");
    std::fs::write(
        &srv_script,
        r#"import http.server, json, re, sys
port = int(sys.argv[1])
class S(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        body = b'{"status":"healthy","model":"mock-qwen4","max_seq_len":131072,"max_concurrent_slots":32}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n).decode("utf-8", "replace") if n else ""
        ms = re.findall(r"SKU-AX-[0-9]+", raw)
        sku = ms[-1] if ms else "SKU-AX-0001"
        txt = f"Operational priority summary for {sku} covering shipment dispatch, inventory balance, regional logistics hub verification, lead time tracking, supplier compliance audit, and warehouse allocation steps."
        c1 = json.dumps({"choices": [{"delta": {"content": txt}}]})
        body = (
            'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            f'data: {c1}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":64,"completion_tokens":28,"total_tokens":92}}\n\n'
            'data: [DONE]\n\n'
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
S(("127.0.0.1", port), H).serve_forever()
"#,
    )
    .unwrap();

    let boot_cmd = format!("python3 {} {}", srv_script.display(), free_port);
    let run_dir = execute_run(&RunConfig {
        base_url: format!("http://127.0.0.1:{free_port}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-boot".into(),
        profile: Profile::Quick,
        lane: Lane::DefaultNeutral,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: None,
        ws_subprotocol: None,
        boot_cmd: Some(boot_cmd),
        scenarios: vec!["H2".into(), "B3".into()],
        out_dir: tmp.path().join("runs_boot"),
        ..RunConfig::default()
    })
    .await
    .unwrap();

    let card: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(run_dir.join("method_card.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(card["valid"], serde_json::json!(true));
    assert_eq!(card["h2_boot_samples_ms"].as_array().unwrap().len(), 3);
    let reqs = std::fs::read_to_string(run_dir.join("requests.jsonl")).unwrap();
    assert!(reqs.contains("\"H2_req1\""), "expected H2_req1 in requests.jsonl");
    assert!(reqs.contains("\"H2_req2\""), "expected H2_req2 in requests.jsonl");
    assert!(reqs.contains("\"B3_peer\""), "expected B3_peer to run after H2 kept last server alive");
}

#[tokio::test]
async fn w_suite_records_errors_runs_w2_multiturn_w6_idle_sockets_and_skips_w3_only() {
    let tmp = tempdir().unwrap();

    // 1) Healthy WS mock: W2 runs 3 turns, W6 opens 16 idle sockets + 2 active turns.
    let (ws_addr, _) = start_mock_realtime_ws_server(false).await;
    let run_ok = execute_run(&RunConfig {
        base_url: format!("http://{ws_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-ws-ok".into(),
        profile: Profile::Quick,
        lane: Lane::Realtime,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: Some("/v1/realtime".into()),
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec!["W2".into(), "W6".into()],
        out_dir: tmp.path().join("runs_ws_ok"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    let ok_card: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(run_ok.join("method_card.json")).unwrap(),
    )
    .unwrap();
    assert!(
        ok_card["w_turns_succeeded"].as_u64().unwrap() >= 5,
        "expected >=5 W2(3)+W6(2) succeeded turns, got {}",
        ok_card["w_turns_succeeded"]
    );
    let ok_reqs = std::fs::read_to_string(run_ok.join("requests.jsonl")).unwrap();
    assert!(ok_reqs.contains("W2_multiturn_t1") && ok_reqs.contains("W2_multiturn_t3"));
    assert!(ok_reqs.contains("W6_idle_sockets"));

    // 2) W3-only filter must NOT push empty W1_W6 into scenarios_executed.
    let run_w3 = execute_run(&RunConfig {
        base_url: format!("http://{ws_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-ws-w3".into(),
        profile: Profile::Quick,
        lane: Lane::Realtime,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: Some("/v1/realtime".into()),
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec!["W3".into()],
        out_dir: tmp.path().join("runs_ws_w3"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    let w3_card: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(run_w3.join("method_card.json")).unwrap(),
    )
    .unwrap();
    assert!(
        !w3_card["scenarios_executed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "W1_W6"),
        "W3-only must not push W1_W6 into scenarios_executed"
    );

    // 3) Mid-stream drop WS mock: failed turns MUST be written to requests.jsonl (never dropped!).
    let (drop_addr, _) = start_mock_realtime_ws_server(true).await;
    let run_drop = execute_run(&RunConfig {
        base_url: format!("http://{drop_addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-ws-drop".into(),
        profile: Profile::Quick,
        lane: Lane::Realtime,
        seed: PUBLIC_SEED,
        is_holdout: false,
        include_vision: false,
        soak_mins: Some(0),
        ws_path: Some("/v1/realtime".into()),
        ws_subprotocol: None,
        boot_cmd: None,
        scenarios: vec!["W5".into()],
        out_dir: tmp.path().join("runs_ws_drop"),
        ..RunConfig::default()
    })
    .await
    .unwrap();
    let drop_reqs = std::fs::read_to_string(run_drop.join("requests.jsonl")).unwrap();
    assert!(
        drop_reqs.contains("W5_live_typing_off") && drop_reqs.contains("W5_live_typing_on"),
        "failed WS turns must still be recorded in requests.jsonl: {drop_reqs}"
    );
}
