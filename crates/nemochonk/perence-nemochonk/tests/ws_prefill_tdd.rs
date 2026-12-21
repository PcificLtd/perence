use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use perence_nemochonk::scheduler::SchedulerHandle;
use perence_nemochonk::server::{NemoChonkServer, bind_and_serve};
use perence_nemochonk::tokenizer::TekkenTokenizer;

async fn start_mock_server(fallback: bool) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let state = NemoChonkServer {
        served_model_name: "mock-nc".to_string(),
        tokenizer: Arc::new(TekkenTokenizer::synthetic_for_test()),
        scheduler: SchedulerHandle::spawn_mock_with_warm_fallback(fallback),
        vision: None,
    };
    let srv = tokio::spawn(async move {
        let _ = bind_and_serve(addr, state).await;
    });
    for _ in 0..50 {
        if TcpStream::connect(addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    (addr, srv)
}

async fn ws_connect(addr: std::net::SocketAddr, path: &str) -> TcpStream {
    let mut sock = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    sock.write_all(req.as_bytes()).await.unwrap();
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        sock.read_exact(&mut b).await.unwrap();
        head.push(b[0]);
    }
    let head_s = String::from_utf8(head).unwrap();
    assert!(head_s.starts_with("HTTP/1.1 101 Switching Protocols\r\n"), "{head_s}");
    assert!(head_s.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n"));
    sock
}

async fn ws_send(sock: &mut TcpStream, val: &Value) {
    let payload = serde_json::to_vec(val).unwrap();
    let mut frame = Vec::with_capacity(10 + payload.len());
    frame.push(0x81);
    if payload.len() < 126 {
        frame.push(0x80 | payload.len() as u8);
    } else if payload.len() <= 65_535 {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        frame.push(0x80 | 127);
        frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    frame.extend_from_slice(&mask);
    for (i, b) in payload.iter().enumerate() {
        frame.push(b ^ mask[i & 3]);
    }
    sock.write_all(&frame).await.unwrap();
    sock.flush().await.unwrap();
}

async fn ws_recv_json(sock: &mut TcpStream) -> Value {
    let mut h = [0u8; 2];
    sock.read_exact(&mut h).await.unwrap();
    let opcode = h[0] & 0x0F;
    assert_eq!(opcode, 0x1, "expected text frame");
    let masked = (h[1] & 0x80) != 0;
    assert!(!masked, "server frames must not be masked");
    let mut len = (h[1] & 0x7F) as usize;
    if len == 126 {
        let mut ext = [0u8; 2];
        sock.read_exact(&mut ext).await.unwrap();
        len = u16::from_be_bytes(ext) as usize;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        sock.read_exact(&mut ext).await.unwrap();
        len = u64::from_be_bytes(ext) as usize;
    }
    let mut payload = vec![0u8; len];
    sock.read_exact(&mut payload).await.unwrap();
    serde_json::from_slice(&payload).unwrap()
}

async fn http_post(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
    let mut sock = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    sock.write_all(req.as_bytes()).await.unwrap();
    let mut resp = Vec::new();
    sock.read_to_end(&mut resp).await.unwrap();
    String::from_utf8(resp).unwrap()
}

#[tokio::test]
async fn ws_prefill_handshake_system_draft_ping_reset_acks() {
    let (addr, srv) = start_mock_server(false).await;
    for path in ["/v1/ws/prefill", "/v1/ws", "/v1/ws/session"] {
        let mut sock = ws_connect(addr, path).await;
        let ready = ws_recv_json(&mut sock).await;
        assert_eq!(ready["type"], "ready");
        assert_eq!(ready["model"], "mock-nc");
        assert_eq!(ready["protocol"], "perence-ws-prefill-v2");
        assert!(ready["max_seq_len"].as_u64().unwrap() > 0);

        ws_send(
            &mut sock,
            &json!({
                "type": "ping",
            }),
        )
        .await;
        let pong = ws_recv_json(&mut sock).await;
        assert_eq!(pong["type"], "pong");

        ws_send(
            &mut sock,
            &json!({
                "type": "system",
                "session_id": "sess-1",
                "messages": [{"role": "system", "content": "You are a coding assistant."}],
                "tools": [{"type": "function", "function": {"name": "read", "description": "read file", "parameters": {"type": "object", "properties": {}}}}],
                "reasoning_effort": "high",
                "enable_thinking": true,
                "tool_choice": "auto"
            }),
        )
        .await;
        let ack = ws_recv_json(&mut sock).await;
        assert_eq!(ack["type"], "prefill_ack");
        assert_eq!(ack["stage"], "system");
        assert_eq!(ack["session_id"], "sess-1");
        let total = ack["total_tokens"].as_u64().unwrap();
        assert!(total > 0, "system render produced tokens: {ack}");
        assert_eq!(ack["reused_tokens"], 0);
        assert_eq!(ack["prefilled_tokens"], total);
        assert_eq!(ack["cached_snapshot"], true);
        assert_eq!(ack["used_live_vram"], false);
        assert!(ack["prefill_ms"].is_number());
        assert!(ack["restore_ms"].is_number());

        ws_send(
            &mut sock,
            &json!({"type": "draft", "session_id": "sess-1", "text": "hello world ", "min_delta_tokens": 4}),
        )
        .await;
        let d1 = ws_recv_json(&mut sock).await;
        assert_eq!(d1["type"], "prefill_ack");
        assert_eq!(d1["stage"], "draft");
        let d1_total = d1["total_tokens"].as_u64().unwrap();
        let d1_reused = d1["reused_tokens"].as_u64().unwrap();
        let d1_prefilled = d1["prefilled_tokens"].as_u64().unwrap();
        assert!(d1_total > total);
        assert_eq!(d1_reused, total, "draft reuses warmed system prefix");
        assert_eq!(d1_reused + d1_prefilled, d1_total);
        assert_eq!(d1["cached_snapshot"], false);
        assert_eq!(d1["used_live_vram"], false);

        ws_send(
            &mut sock,
            &json!({"type": "draft", "session_id": "sess-1", "text": "hello world again and again ", "min_delta_tokens": 4}),
        )
        .await;
        let d2 = ws_recv_json(&mut sock).await;
        assert_eq!(d2["stage"], "draft");
        let d2_total = d2["total_tokens"].as_u64().unwrap();
        assert!(d2_total > d1_total);
        let d2_reused = d2["reused_tokens"].as_u64().unwrap();
        assert!(
            d2_reused >= total,
            "draft always reuses at least the warmed system prefix: {d2}"
        );
        assert_eq!(d2_reused + d2["prefilled_tokens"].as_u64().unwrap(), d2_total);

        ws_send(&mut sock, &json!({"type": "reset", "session_id": "sess-1"})).await;
        let reset_ack = ws_recv_json(&mut sock).await;
        assert_eq!(reset_ack["type"], "reset_ack");
        assert_eq!(reset_ack["session_id"], "sess-1");
        drop(sock);
    }
    srv.abort();
}

#[tokio::test]
async fn ws_prefill_busy_fallback_ack_is_plugin_compatible() {
    let (addr, srv) = start_mock_server(true).await;
    let mut sock = ws_connect(addr, "/v1/ws/prefill").await;
    let ready = ws_recv_json(&mut sock).await;
    assert_eq!(ready["type"], "ready");
    ws_send(
        &mut sock,
        &json!({
            "type": "system",
            "session_id": "busy-sess",
            "messages": [{"role": "system", "content": "system prompt"}]
        }),
    )
    .await;
    let ack = ws_recv_json(&mut sock).await;
    assert_eq!(ack["type"], "prefill_ack");
    assert_eq!(ack["stage"], "system");
    assert_eq!(ack["session_id"], "busy-sess");
    assert!(ack["total_tokens"].as_u64().unwrap() > 0);
    assert_eq!(ack["reused_tokens"], 0);
    assert_eq!(ack["prefilled_tokens"], 0);
    assert_eq!(ack["cached_snapshot"], false);
    assert_eq!(ack["used_live_vram"], false);
    assert_eq!(ack["fallback"], true);
    assert!(ack["prefill_ms"].is_number());
    assert!(ack["restore_ms"].is_number());

    ws_send(
        &mut sock,
        &json!({"type": "draft", "session_id": "busy-sess", "text": "draft text ", "min_delta_tokens": 4}),
    )
    .await;
    let d = ws_recv_json(&mut sock).await;
    assert_eq!(d["stage"], "draft");
    assert_eq!(d["prefilled_tokens"], 0);
    assert_eq!(d["fallback"], true);
    drop(sock);
    srv.abort();
}

fn assert_telemetry_headers(resp: &str) {
    let head = resp.split("\r\n\r\n").next().unwrap();
    assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
    assert!(head.contains("x-perence-ttft-ms: "), "{head}");
    assert!(head.contains("x-perence-cached-tokens: "), "{head}");
    assert!(head.contains("x-perence-prefix-reused: "), "{head}");
    assert!(head.contains("x-perence-state-restore-ms: "), "{head}");
    for key in [
        "x-perence-ttft-ms: ",
        "x-perence-cached-tokens: ",
        "x-perence-prefix-reused: ",
        "x-perence-state-restore-ms: ",
    ] {
        let line = head
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .unwrap_or_else(|| panic!("missing {key} in {head}"));
        let val: f64 = line.trim().parse().unwrap();
        assert!(val >= 0.0, "{key}{line}");
    }
    let cached = head
        .lines()
        .find_map(|l| l.strip_prefix("x-perence-cached-tokens: "))
        .unwrap()
        .trim();
    let reused = head
        .lines()
        .find_map(|l| l.strip_prefix("x-perence-prefix-reused: "))
        .unwrap()
        .trim();
    assert_eq!(cached, reused);
}

#[tokio::test]
async fn chat_and_completion_emit_perence_telemetry_headers() {
    let (addr, srv) = start_mock_server(false).await;

    let chat_body = r#"{"model":"mock-nc","messages":[{"role":"user","content":"hi"}],"max_tokens":5}"#;
    let resp = http_post(addr, "/v1/chat/completions", chat_body).await;
    assert_telemetry_headers(&resp);
    let body = resp.split("\r\n\r\n").nth(1).unwrap();
    let v: Value = serde_json::from_str(body).unwrap();
    assert_eq!(v["usage"]["completion_tokens"], 5);

    let chat_stream = r#"{"model":"mock-nc","messages":[{"role":"user","content":"hi"}],"max_tokens":5,"stream":true}"#;
    let resp = http_post(addr, "/v1/chat/completions", chat_stream).await;
    assert_telemetry_headers(&resp);
    assert!(resp.contains("data: [DONE]\n\n"));

    let cmpl_body = r#"{"model":"mock-nc","prompt":"hi","max_tokens":4}"#;
    let resp = http_post(addr, "/v1/completions", cmpl_body).await;
    assert_telemetry_headers(&resp);
    let body = resp.split("\r\n\r\n").nth(1).unwrap();
    let v: Value = serde_json::from_str(body).unwrap();
    assert_eq!(v["usage"]["completion_tokens"], 4);

    let cmpl_stream = r#"{"model":"mock-nc","prompt":"hi","max_tokens":4,"stream":true}"#;
    let resp = http_post(addr, "/v1/completions", cmpl_stream).await;
    assert_telemetry_headers(&resp);
    assert!(resp.contains("data: [DONE]\n\n"));

    srv.abort();
}

#[tokio::test]
async fn ws_prefill_captures_system_tools_and_effort_into_token_prefix() {
    let (addr, srv) = start_mock_server(false).await;

    let mut plain = ws_connect(addr, "/v1/ws/prefill").await;
    let _ = ws_recv_json(&mut plain).await;
    ws_send(
        &mut plain,
        &json!({
            "type": "system",
            "messages": [{"role": "system", "content": "You are helpful."}],
            "reasoning_effort": "none",
            "enable_thinking": false
        }),
    )
    .await;
    let plain_ack = ws_recv_json(&mut plain).await;
    let plain_total = plain_ack["total_tokens"].as_u64().unwrap();

    let mut tooled = ws_connect(addr, "/v1/ws/prefill").await;
    let _ = ws_recv_json(&mut tooled).await;
    ws_send(
        &mut tooled,
        &json!({
            "type": "system",
            "messages": [{"role": "system", "content": "You are helpful."}],
            "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a file from disk", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
            "reasoning_effort": "high",
            "enable_thinking": true,
            "tool_choice": "auto"
        }),
    )
    .await;
    let tooled_ack = ws_recv_json(&mut tooled).await;
    let tooled_total = tooled_ack["total_tokens"].as_u64().unwrap();
    assert!(
        tooled_total > plain_total + 10,
        "tools and reasoning settings must be captured into the rendered token prefix (plain={plain_total}, tooled={tooled_total})"
    );
    assert_eq!(tooled_ack["cached_snapshot"], true);
    drop(plain);
    drop(tooled);
    srv.abort();
}

#[tokio::test]
async fn concurrent_streaming_requests_leave_server_healthy_for_followup() {
    let (addr, srv) = start_mock_server(false).await;
    for round in 0..5 {
        let stream_a = r#"{"model":"mock-nc","messages":[{"role":"user","content":"title"}],"max_tokens":8,"temperature":0.2,"stream":true}"#;
        let stream_b = r#"{"model":"mock-nc","messages":[{"role":"user","content":"long cached primary request"}],"max_tokens":12,"temperature":0.2,"stream":true}"#;
        let (a, b) = tokio::join!(
            http_post(addr, "/v1/chat/completions", stream_a),
            http_post(addr, "/v1/chat/completions", stream_b),
        );
        for (name, resp) in [("A", &a), ("B", &b)] {
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{name} round {round}: {resp}");
            assert!(resp.contains("data: [DONE]\n\n"), "{name} round {round} missing DONE");
            assert_telemetry_headers(resp);
        }
        let follow = r#"{"model":"mock-nc","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"stream":false}"#;
        let resp = http_post(addr, "/v1/chat/completions", follow).await;
        assert_telemetry_headers(&resp);
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "followup round {round}: {resp}");
        let body = resp.split("\r\n\r\n").nth(1).unwrap();
        let v: Value = serde_json::from_str(body).unwrap();
        assert_eq!(v["usage"]["completion_tokens"], 4);
    }
    srv.abort();
}

#[tokio::test]
async fn ws_prefill_close_frees_connection_and_server_stays_healthy() {
    let (addr, srv) = start_mock_server(false).await;
    let mut sock = ws_connect(addr, "/v1/ws/prefill").await;
    let _ready = ws_recv_json(&mut sock).await;
    ws_send(
        &mut sock,
        &json!({"type": "system", "messages": [{"role": "system", "content": "capture test"}]}),
    )
    .await;
    let ack = ws_recv_json(&mut sock).await;
    assert_eq!(ack["type"], "prefill_ack");
    drop(sock);
    tokio::time::sleep(Duration::from_millis(30)).await;

    let resp = http_post(
        addr,
        "/v1/chat/completions",
        r#"{"model":"mock-nc","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#,
    )
    .await;
    assert_telemetry_headers(&resp);
    srv.abort();
}

#[tokio::test]
async fn concurrent_c64_burst_with_ws_prefill_keeps_server_healthy() {
    let (addr, srv) = start_mock_server(false).await;
    let mut ws = ws_connect(addr, "/v1/ws/prefill").await;
    let _ready = ws_recv_json(&mut ws).await;
    ws_send(
        &mut ws,
        &json!({
            "type": "system",
            "session_id": "opencode-c64",
            "messages": [{"role": "system", "content": "Shared coding system prompt."}],
            "reasoning_effort": "none",
            "enable_thinking": false
        }),
    )
    .await;
    let ack = ws_recv_json(&mut ws).await;
    assert_eq!(ack["type"], "prefill_ack");
    assert_eq!(ack["cached_snapshot"], true);

    let mut handles = Vec::with_capacity(64);
    for i in 0..64 {
        let effort = match i % 5 {
            0 => "none",
            1 => "minimal",
            2 => "low",
            3 => "medium",
            _ => "max",
        };
        let body = json!({
            "model": "mock-nc",
            "messages": [{"role": "user", "content": format!("req {i}")}],
            "max_tokens": 4,
            "stream": i % 2 == 0,
            "reasoning_effort": effort,
        })
        .to_string();
        handles.push(tokio::spawn(async move {
            http_post(addr, "/v1/chat/completions", &body).await
        }));
    }
    for h in handles {
        let resp = h.await.unwrap();
        assert_telemetry_headers(&resp);
        if resp.contains("text/event-stream") {
            assert!(resp.contains("data: [DONE]\n\n"));
        } else {
            let body = resp.split("\r\n\r\n").nth(1).unwrap();
            let v: Value = serde_json::from_str(body).unwrap();
            assert_eq!(v["usage"]["completion_tokens"], 4);
        }
    }
    drop(ws);
    srv.abort();
}

#[tokio::test]
async fn ws_prefill_incremental_draft_matches_effort_none_and_user_tail() {
    let (addr, srv) = start_mock_server(false).await;
    let tok = TekkenTokenizer::synthetic_for_test();
    let mut ws = ws_connect(addr, "/v1/ws/prefill").await;
    let _ready = ws_recv_json(&mut ws).await;

    let base_msgs = vec![
        perence_nemochonk::chat_template::ChatMessage {
            role: "system".into(),
            content: Some(Value::String("Coding system prompt.".into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        perence_nemochonk::chat_template::ChatMessage {
            role: "user".into(),
            content: Some(Value::String("Previous user turn.".into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ];
    let base_toks = perence_nemochonk::chat_template::render_chat_tokens(
        &tok,
        &base_msgs,
        None,
        nemochonk_core::ReasoningEffort::None,
    );
    ws_send(
        &mut ws,
        &json!({
            "type": "system",
            "session_id": "inc-draft",
            "messages": [
                {"role": "system", "content": "Coding system prompt."},
                {"role": "user", "content": "Previous user turn."}
            ],
            "reasoning_effort": "none",
            "enable_thinking": false
        }),
    )
    .await;
    let sys_ack = ws_recv_json(&mut ws).await;
    assert_eq!(sys_ack["total_tokens"], base_toks.len() as u64);

    let mut full_msgs = base_msgs;
    full_msgs.push(perence_nemochonk::chat_template::ChatMessage {
        role: "user".into(),
        content: Some(Value::String("next draft prompt".into())),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    let expected_toks = perence_nemochonk::chat_template::render_chat_tokens(
        &tok,
        &full_msgs,
        None,
        nemochonk_core::ReasoningEffort::None,
    );
    ws_send(
        &mut ws,
        &json!({
            "type": "draft",
            "session_id": "inc-draft",
            "text": "next draft prompt ",
            "min_delta_tokens": 1
        }),
    )
    .await;
    let d_ack = ws_recv_json(&mut ws).await;
    assert_eq!(d_ack["total_tokens"], expected_toks.len() as u64);
    assert_eq!(d_ack["reused_tokens"], (base_toks.len() - 2) as u64);
    drop(ws);
    srv.abort();
}

#[tokio::test]
async fn chat_completions_rejects_image_url_when_vision_disabled_and_health_reports_flag() {
    let (addr, srv) = start_mock_server(false).await;

    let mut sock = TcpStream::connect(addr).await.unwrap();
    sock.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut raw = Vec::new();
    sock.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8(raw).unwrap();
    let health: Value = serde_json::from_str(text.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(health["vision_enabled"], false);

    let body = json!({
        "model": "mock-nc",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}}
            ]
        }],
        "max_tokens": 4
    })
    .to_string();
    let resp = http_post(addr, "/v1/chat/completions", &body).await;
    assert!(resp.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{resp}");
    assert!(resp.contains("vision encoder is not enabled"), "{resp}");
    srv.abort();
}
