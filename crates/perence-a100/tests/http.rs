use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
    response::Response,
};
use perence_a100::http::{Action, Event, Job, router};
use qwen4_server::qwen4_tokenizer::{
    IM_END_ID, IM_START_ID, IMAGE_PAD_ID, Qwen4Tokenizer, VISION_END_ID, VISION_START_ID,
};
use serde_json::{Value, json};
use std::{collections::HashMap, sync::Arc, time::Duration};
use tokio::{sync::mpsc, time::timeout};
use tower::ServiceExt;

fn tokenizer() -> Arc<Qwen4Tokenizer> {
    let bytes = (0u8..=255).map(|c| (vec![c], i32::from(c))).collect();
    let specials = HashMap::from([
        (IM_START_ID, "<|im_start|>".to_string()),
        (IM_END_ID, "<|im_end|>".to_string()),
        (VISION_START_ID, "<|vision_start|>".to_string()),
        (VISION_END_ID, "<|vision_end|>".to_string()),
        (IMAGE_PAD_ID, "<|image_pad|>".to_string()),
        (300, "<think>".to_string()),
        (301, "</think>".to_string()),
    ]);
    Arc::new(Qwen4Tokenizer::from_in_memory(bytes, specials).unwrap())
}

fn server() -> (Router, mpsc::Receiver<Job>) {
    let (tx, rx) = mpsc::channel(8);
    (
        router(
            tokenizer(),
            tx,
            65536,
            16,
            std::net::Ipv4Addr::LOCALHOST.into(),
        ),
        rx,
    )
}

fn chat(mut data: Value, headers: &[(&str, &str)]) -> Request<Body> {
    if data.get("messages").is_none() {
        data["messages"] = json!([{"role":"user","content":"Which day follows Thursday?"}]);
    }
    let mut b = Request::post("/v1/chat/completions").header("content-type", "application/json");
    for &(name, value) in headers {
        b = b.header(name, value);
    }
    b.body(Body::from(data.to_string())).unwrap()
}

async fn submit(
    app: &Router,
    rx: &mut mpsc::Receiver<Job>,
    request: Request<Body>,
) -> (Job, tokio::task::JoinHandle<Response>) {
    let router = app.clone();
    let task = tokio::spawn(async move { router.oneshot(request).await.unwrap() });
    let job = timeout(Duration::from_secs(3), rx.recv())
        .await
        .unwrap()
        .unwrap();
    (job, task)
}

async fn body(response: Response) -> String {
    let raw = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    String::from_utf8(raw.to_vec()).unwrap()
}

fn tokens(job: &Job, content: &str) {
    for id in tokenizer().tokenize_segment(content, true) {
        job.response.send(Event::Token(id)).unwrap();
    }
}

fn done(job: &Job, cached_tokens: usize) {
    job.response
        .send(Event::Done {
            reason: "stop".into(),
            cached_tokens,
        })
        .unwrap();
}

#[tokio::test]
async fn actual_limits_and_sampling_are_forwarded() {
    let (app, mut rx) = server();
    let health = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let health: Value = serde_json::from_str(&body(health).await).unwrap();
    assert_eq!(health["max_seq_len"], 65536);
    assert_eq!(health["max_concurrent_slots"], 16);
    let req = chat(
        json!({"seed":41,"max_tokens":2,"max_completion_tokens":512,"reasoning_effort":"low",
        "temperature":0.2,"top_k":32,"top_p":0.9,"min_p":0.05,"presence_penalty":0.5,
        "repetition_penalty":1.1,"frequency_penalty":0.1,"logit_bias":{"32":1.5}}),
        &[("x-perence-thinking-budget", "64")],
    );
    let (job, response) = submit(&app, &mut rx, req).await;
    assert_eq!(job.action, Action::Generate);
    assert_eq!(job.max_tokens, 512);
    assert_eq!(job.sampling.seed, 41);
    assert_eq!(job.sampling.temperature, 0.2);
    assert_eq!(job.sampling.top_p, 0.9);
    assert_eq!(job.sampling.top_k, 32);
    assert_eq!(job.sampling.min_p, 0.05);
    assert_eq!(job.sampling.logit_bias, vec![(32, 1.5)]);
    assert_eq!(job.thinking.unwrap().hard_tokens, 64);
    assert!(job.thinking_open);
    assert!(
        tokenizer()
            .decode(&job.tokens)
            .contains("Which day follows Thursday?")
    );
    tokens(&job, "Plan</think>Friday");
    done(&job, 12);
    let data: Value = serde_json::from_str(&body(response.await.unwrap()).await).unwrap();
    assert_eq!(data["choices"][0]["message"]["content"], "Friday");
    assert_eq!(data["choices"][0]["message"]["reasoning_content"], "Plan");
    assert_eq!(data["usage"]["prompt_tokens"], job.tokens.len());
    assert_eq!(data["usage"]["prompt_tokens_details"]["cached_tokens"], 12);
    assert_eq!(data["usage"]["completion_tokens"], 11);
    assert!(
        data["usage"]["ttft_ms"]
            .as_f64()
            .is_some_and(|ms| ms >= 0.0)
    );
    assert!(
        data["usage"]["decode_tps"]
            .as_f64()
            .is_some_and(|rate| rate.is_finite() && rate > 0.0)
    );
}

#[tokio::test]
async fn stream_handles_utf8_split_stops_and_cache_headers() {
    let (app, mut rx) = server();
    let req = chat(
        json!({"stream":true,"stream_options":{"include_usage":true},"stop":["<STOP>"],"reasoning_effort":"none"}),
        &[],
    );
    let (job, response) = submit(&app, &mut rx, req).await;
    assert!(!job.thinking_open);
    job.response.send(Event::Cached(5)).unwrap();
    let response = response.await.unwrap();
    assert_eq!(response.headers()["x-perence-cached-tokens"], "5");
    tokens(&job, "£€<STOP>discard");
    let data = timeout(Duration::from_secs(1), body(response))
        .await
        .unwrap();
    let chunks: Vec<Value> = data
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|s| *s != "[DONE]")
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let text: String = chunks
        .iter()
        .filter_map(|item| item["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "£€");
    assert!(data.ends_with("data: [DONE]\n\n"));
    assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], 11);
    assert!(job.response.is_closed());
}

#[tokio::test]
async fn dropped_body_and_waiting_request_cancel_work() {
    let (app, mut rx) = server();
    for stream in [true, false] {
        let (job, response) = submit(&app, &mut rx, chat(json!({"stream":stream}), &[])).await;
        if stream {
            job.response.send(Event::Cached(0)).unwrap();
            drop(response.await.unwrap());
        } else {
            response.abort();
        }
        timeout(Duration::from_secs(1), job.response.closed())
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn scopes_are_isolated_and_deletion_blocks_reuse() {
    let (app, mut rx) = server();
    let mut scopes = vec![];
    for (tenant, run) in [("a", "bc"), ("ab", "c"), ("a", "bc")] {
        let (job, response) = submit(
            &app,
            &mut rx,
            chat(
                json!({}),
                &[("x-perence-tenant-id", tenant), ("x-perence-run-id", run)],
            ),
        )
        .await;
        assert!(job.cache_write);
        scopes.push(job.scope.clone().unwrap());
        response.abort();
    }
    assert_ne!(scopes[0], scopes[1]);
    assert_eq!(scopes[0], scopes[2]);
    let req = Request::delete("/v1/cache/run/bc")
        .header("x-perence-tenant-id", "a")
        .body(Body::empty())
        .unwrap();
    let (job, response) = submit(&app, &mut rx, req).await;
    assert_eq!(job.action, Action::Delete);
    assert_eq!(job.scope.as_ref(), Some(&scopes[0]));
    done(&job, 0);
    assert_eq!(response.await.unwrap().status(), StatusCode::NO_CONTENT);
    for (data, headers) in [
        (
            json!({}),
            vec![("x-perence-tenant-id", "a"), ("x-perence-run-id", "bc")],
        ),
        (json!({"store":false}), vec![]),
        (json!({}), vec![("x-perence-zdr", "true")]),
        (json!({}), vec![("x-perence-cache-ttl-sec", "0")]),
    ] {
        let (job, response) = submit(&app, &mut rx, chat(data, &headers)).await;
        assert!(job.scope.is_none());
        assert!(!job.cache_write);
        response.abort();
    }
}

#[tokio::test]
async fn schema_and_tools_are_model_driven() {
    let (app, mut rx) = server();
    let req = chat(
        json!({"reasoning_effort":"none","response_format":{"type":"json_schema","json_schema":{"name":"location","strict":true,
        "schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}}),
        &[],
    );
    let (job, response) = submit(&app, &mut rx, req).await;
    assert!(job.grammar.is_some());
    assert!(tokenizer().decode(&job.tokens).contains("city"));
    assert!(!response.is_finished());
    tokens(&job, r#"{"city":"Oslo"}"#);
    done(&job, 0);
    let result: Value = serde_json::from_str(&body(response.await.unwrap()).await).unwrap();
    assert_eq!(
        result["choices"][0]["message"]["content"],
        r#"{"city":"Oslo"}"#
    );
    let req = chat(
        json!({"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"lookup","description":"look up a word","parameters":{"type":"object","properties":{"word":{"type":"string"}}}}}]}),
        &[],
    );
    let (job, response) = submit(&app, &mut rx, req).await;
    assert!(tokenizer().decode(&job.tokens).contains("lookup"));
    tokens(
        &job,
        "<tool_call>\n<function=lookup>\n<parameter=word>kelp</parameter>\n</function>\n</tool_call>",
    );
    done(&job, 0);
    let data: Value = serde_json::from_str(&body(response.await.unwrap()).await).unwrap();
    assert_eq!(data["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        data["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
}

#[tokio::test]
async fn unsupported_requests_are_not_dispatched() {
    let (app, mut rx) = server();
    for data in [
        json!({"messages":[]}),
        json!({"max_tokens":0}),
        json!({"top_p":1.8}),
        json!({"response_format":{"type":"json_schema"}}),
        json!({"repetition_penalty":0}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///etc/hostname"}}]}]}),
    ] {
        let response = timeout(Duration::from_secs(1), app.clone().oneshot(chat(data, &[])))
            .await
            .unwrap()
            .unwrap();
        assert!(response.status().is_client_error());
        assert!(rx.try_recv().is_err());
    }
}

struct InMemory(Option<tokio::io::DuplexStream>);

impl axum::serve::Listener for InMemory {
    type Io = tokio::io::DuplexStream;
    type Addr = ();
    async fn accept(&mut self) -> (Self::Io, ()) {
        match self.0.take() {
            Some(stream) => (stream, ()),
            None => std::future::pending().await,
        }
    }
    fn local_addr(&self) -> std::io::Result<()> {
        Ok(())
    }
}

fn connection() -> (tokio::io::DuplexStream, mpsc::Receiver<Job>) {
    let (app, rx) = server();
    let (a, b) = tokio::io::duplex(1 << 16);
    tokio::spawn(async move { axum::serve(InMemory(Some(b)), app).await.unwrap() });
    (a, rx)
}

#[tokio::test]
async fn peer_disconnect_closes_channel_before_first_token() {
    use tokio::io::AsyncWriteExt;
    for stream in [false, true] {
        let (mut client, mut rx) = connection();
        let req=json!({"messages":[{"role":"user","content":"How are glass bottles made?"}],"stream":stream}).to_string();
        client.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{req}",req.len()).as_bytes()).await.unwrap();
        let job = timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        drop(client);
        timeout(Duration::from_secs(1), job.response.closed())
            .await
            .unwrap();
        assert!(job.response.send(Event::Cached(0)).is_err());
    }
}

type Socket = tokio_tungstenite::WebSocketStream<tokio::io::DuplexStream>;

async fn realtime() -> (Socket, mpsc::Receiver<Job>) {
    let (client, rx) = connection();
    let (mut ws, _) = tokio_tungstenite::client_async("ws://localhost/v1/realtime", client)
        .await
        .unwrap();
    assert_eq!(frame(&mut ws).await["type"], "session.created");
    (ws, rx)
}

async fn send(ws: &mut Socket, msg: Value) {
    use futures_util::SinkExt;
    ws.send(tokio_tungstenite::tungstenite::Message::Text(
        msg.to_string().into(),
    ))
    .await
    .unwrap();
}

async fn frame(ws: &mut Socket) -> Value {
    use futures_util::StreamExt;
    let msg = timeout(Duration::from_secs(2), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    serde_json::from_str(msg.to_text().unwrap()).unwrap()
}

#[tokio::test]
async fn realtime_prefix_and_cancellation_reach_the_worker() {
    let (mut ws, mut rx) = realtime().await;
    send(&mut ws,json!({"type":"session.update","session":{"instructions":"Answer clearly.","max_output_tokens":96,"reasoning_effort":"none","live_typing":{"enabled":true}}})).await;
    assert_eq!(frame(&mut ws).await["type"], "session.updated");
    send(&mut ws,json!({"type":"input_buffer.append","revision":1,"delta":"Describe the mechanism of eclipse prediction in simple wor"})).await;
    let draft = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(draft.action, Action::Prewarm);
    assert!(!tokenizer().decode(&draft.tokens).contains("wor"));
    done(&draft, 0);
    send(&mut ws,json!({"type":"input_buffer.set","revision":2,"text":"Describe the mechanism of eclipse prediction in simple words."})).await;
    send(&mut ws, json!({"type":"input_buffer.commit","revision":3})).await;
    send(
        &mut ws,
        json!({"type":"response.create","response":{"temperature":0.2}}),
    )
    .await;
    let rid = loop {
        let item = frame(&mut ws).await;
        if item["type"] == "response.created" {
            break item["response"]["id"].clone();
        }
    };
    let job = timeout(Duration::from_secs(1), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(job.action, Action::Generate);
    assert_eq!(job.scope, draft.scope);
    assert!(job.tokens.starts_with(&draft.tokens));
    assert_eq!(job.max_tokens, 96);
    assert_eq!(job.sampling.temperature, 0.2);
    assert!(tokenizer().decode(&job.tokens).contains("simple words."));
    tokens(&job, "A");
    let delta = frame(&mut ws).await;
    assert_eq!(delta["type"], "response.output_text.delta");
    assert_eq!(delta["delta"], "A");
    send(&mut ws, json!({"type":"response.cancel","response_id":rid})).await;
    let ack = frame(&mut ws).await;
    assert_eq!(ack["type"], "response.done");
    assert_eq!(ack["response"]["status"], "cancelled");
    assert!(job.response.is_closed());
    assert!(job.response.send(Event::Token(67)).is_err());
}

#[tokio::test]
async fn realtime_keeps_history_and_tool_result_messages() {
    let (mut ws, mut rx) = realtime().await;
    send(&mut ws,json!({"type":"session.update","session":{"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"word":{"type":"string"}}}}}]}})).await;
    send(
        &mut ws,
        json!({"type":"input_text_buffer.commit","text":"Define kelp"}),
    )
    .await;
    send(&mut ws, json!({"type":"response.create"})).await;
    let job = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    tokens(
        &job,
        "<tool_call>\n<function=lookup>\n<parameter=word>kelp</parameter>\n</function>\n</tool_call>",
    );
    done(&job, 0);
    let mut id = Value::Null;
    loop {
        let out = frame(&mut ws).await;
        if out["type"] == "response.function_call_arguments.done" {
            assert_eq!(out["name"], "lookup");
            id = out["call_id"].clone();
        }
        if out["type"] == "response.done" {
            assert_eq!(out["response"]["status"], "completed");
            break;
        }
    }
    assert!(!id.is_null());
    send(&mut ws,json!({"type":"conversation.item.create","item":{"role":"tool","name":"lookup","tool_call_id":id,"content":"large brown seaweed"}})).await;
    send(&mut ws, json!({"type":"response.create"})).await;
    let job = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    let prompt = tokenizer().decode(&job.tokens);
    assert!(prompt.contains("large brown seaweed"));
    assert!(prompt.contains("Define kelp"));
    assert!(prompt.contains("<function=lookup>"));
    drop(ws);
    timeout(Duration::from_secs(1), job.response.closed())
        .await
        .unwrap();
}

#[tokio::test]
async fn account_headers_and_user_names_do_not_alias() {
    let (app, mut rx) = server();
    let mut scopes = Vec::new();
    for (data, headers) in [
        (json!({}), vec![]),
        (json!({"user":"studio"}), vec![]),
        (json!({}), vec![("x-perence-tenant-id", "studio")]),
        (json!({}), vec![("authorization", "Bearer first")]),
        (json!({}), vec![("authorization", "Bearer second")]),
        (
            json!({}),
            vec![
                ("x-perence-tenant-id", "studio"),
                ("authorization", "Bearer first"),
            ],
        ),
    ] {
        let (job, response) = submit(&app, &mut rx, chat(data, &headers)).await;
        let bucket = job.scope.clone().unwrap();
        assert!(!bucket.contains("studio"));
        assert!(!scopes.contains(&bucket));
        scopes.push(bucket);
        response.abort();
    }
}

#[tokio::test]
async fn explicit_read_only_does_not_write_and_zdr_cannot_prewarm() {
    let (app, mut rx) = server();
    let (job, response) = submit(
        &app,
        &mut rx,
        chat(json!({}), &[("x-perence-cache-write", "false")]),
    )
    .await;
    assert!(job.scope.is_some());
    assert!(!job.cache_write);
    assert!(job.ttl.is_none());
    response.abort();
    let req = Request::post("/v1/prewarm")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"messages":[{"role":"system","content":"Private report"}],"zdr":true})
                .to_string(),
        ))
        .unwrap();
    let task = tokio::spawn(async move { app.oneshot(req).await.unwrap() });
    tokio::select! {
        result=task=>assert_eq!(result.unwrap().status(),StatusCode::BAD_REQUEST),
        job=rx.recv()=>assert!(job.is_none(),"ZDR reached the worker for prewarming"),
    }
}

#[tokio::test]
async fn malformed_privacy_headers_must_fail_closed() {
    let (app, mut rx) = server();
    for headers in [
        vec![("x-perence-tenant-id", "")],
        vec![
            ("x-perence-tenant-id", "first"),
            ("x-perence-tenant-id", "second"),
        ],
        vec![("x-perence-zdr", "true"), ("x-perence-zdr", "false")],
        vec![("x-perence-cache-ttl-sec", "invalid")],
        vec![("x-perence-zdr", "invalid")],
    ] {
        let req = chat(json!({}), &headers);
        let result = tokio::select! {
            r=app.clone().oneshot(req)=>r.unwrap(),
            _=rx.recv()=>panic!("ambiguous privacy reached the worker"),
        };
        assert_eq!(result.status(), StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn pcific_stream_usage_reflects_reasoning_reuse_and_speculation() {
    let (app, mut rx) = server();
    let req = chat(
        json!({"stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"low","max_completion_tokens":512}),
        &[],
    );
    let (job, response) = submit(&app, &mut rx, req).await;
    job.response.send(Event::Cached(20)).unwrap();
    tokens(&job, "abc</think>four");
    job.response
        .send(Event::Stats {
            drafted: 7,
            checked: 5,
            accepted: 4,
        })
        .unwrap();
    done(&job, 20);
    let data = body(response.await.unwrap()).await;
    let usage = data
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        .find_map(|v| v.get("usage").cloned())
        .unwrap();
    assert_eq!(usage["prompt_tokens"], job.tokens.len());
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 20);
    assert_eq!(usage["completion_tokens"], 8);
    assert!(usage["ttft_ms"].as_f64().is_some_and(|ms| ms >= 0.0));
    let detail = &usage["completion_tokens_details"];
    assert_eq!(detail["reasoning_tokens"], 3);
    assert_eq!(detail["accepted_prediction_tokens"], 4);
    assert_eq!(detail["checked_prediction_tokens"], 5);
    assert_eq!(detail["rejected_prediction_tokens"], 3);
}

#[tokio::test]
async fn disconnected_partial_stream_is_cancelled_at_transport() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (mut client, mut rx) = connection();
    let req=json!({"messages":[{"role":"user","content":"Explain the moon."}],"stream":true,"reasoning_effort":"none"}).to_string();
    client.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req}",req.len()).as_bytes()).await.unwrap();
    let job = timeout(Duration::from_secs(1), rx.recv())
        .await
        .unwrap()
        .unwrap();
    job.response.send(Event::Cached(0)).unwrap();
    tokens(&job, "a");
    timeout(Duration::from_secs(1), async {
        let mut out = Vec::new();
        while !String::from_utf8_lossy(&out).contains("\"content\":\"a\"") {
            let n = client.read_buf(&mut out).await.unwrap();
            assert!(n > 0);
        }
    })
    .await
    .unwrap();
    drop(client);
    timeout(Duration::from_secs(1), job.response.closed())
        .await
        .unwrap();
}

#[tokio::test]
async fn realtime_done_reports_actual_usage() {
    let (mut ws, mut rx) = realtime().await;
    send(&mut ws,json!({"type":"session.update","session":{"reasoning_effort":"none","instructions":"Explain."}})).await;
    send(
        &mut ws,
        json!({"type":"input_buffer.commit","text":"Describe a rock"}),
    )
    .await;
    send(&mut ws, json!({"type":"response.create"})).await;
    let job = timeout(Duration::from_secs(1), rx.recv())
        .await
        .unwrap()
        .unwrap();
    job.response.send(Event::Cached(7)).unwrap();
    tokens(&job, "stone");
    done(&job, 7);
    let done = loop {
        let out = frame(&mut ws).await;
        if out["type"] == "response.done" {
            break out;
        }
    };
    let usage = &done["response"]["usage"];
    assert_eq!(usage["total_tokens"], job.tokens.len() + 5);
    assert_eq!(usage["input_tokens"], job.tokens.len());
    assert_eq!(usage["output_tokens"], 5);
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], 7);
}

#[tokio::test]
async fn prewarm_reuses_generated_scope_and_never_overrides_no_store() {
    let (app, mut rx) = server();
    let req = |extra: Value| {
        let mut data = json!({"messages":[{"role":"system","content":"Explain astronomical concepts."}],"tenant_id":"store-a"});
        data.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        Request::post("/v1/prewarm")
            .body(Body::from(data.to_string()))
            .unwrap()
    };
    let (warm, response) = submit(&app, &mut rx, req(json!({}))).await;
    assert_eq!(warm.action, Action::Prewarm);
    assert_eq!(warm.max_tokens, 0);
    done(&warm, 0);
    assert_eq!(response.await.unwrap().status(), StatusCode::OK);
    let (job, response) = submit(
        &app,
        &mut rx,
        chat(json!({}), &[("x-perence-tenant-id", "store-a")]),
    )
    .await;
    assert_eq!(warm.scope, job.scope);
    response.abort();
    tokio::select! {
        result=app.oneshot(req(json!({"prompt_cache_retention":"none"})))=>assert_eq!(result.unwrap().status(),StatusCode::BAD_REQUEST),
        job=rx.recv()=>assert!(job.is_none(),"no-store prewarm was dispatched"),
    };
}

#[tokio::test]
async fn no_store_wins_over_reuse_and_is_returned_on_all_responses() {
    let (app, mut rx) = server();
    for (body, headers) in [
        (
            json!({}),
            vec![
                ("cache-control", "public"),
                ("cache-control", "max-age=90, No-Store"),
            ],
        ),
        (
            json!({"prompt_cache_retention":"0s"}),
            vec![("x-perence-cache-ttl-sec", "7200")],
        ),
        (
            json!({"store":false}),
            vec![("x-perence-cache-write", "true")],
        ),
    ] {
        let (job, response) = submit(&app, &mut rx, chat(body, &headers)).await;
        assert!(!job.cache_write);
        assert!(job.scope.is_none() && job.ttl.is_none());
        done(&job, 0);
        let result = response.await.unwrap();
        assert_eq!(result.headers()["cache-control"], "no-store");
    }
    for invalid in [
        json!({"prompt_cache_retention":"unknown"}),
        json!({"prompt_cache_retention":"é"}),
        json!({"prompt_cache_key":42}),
        json!({"prompt_cache_key":""}),
    ] {
        tokio::select! {
            result=app.clone().oneshot(chat(invalid,&[]))=>{
                let response=result.unwrap();
                assert_eq!(response.status(),StatusCode::BAD_REQUEST);
                assert_eq!(response.headers()["cache-control"],"no-store");
            },
            _=rx.recv()=>panic!("invalid retention reached the worker")
        }
    }
}

fn schema_chat(headers: &[(&str, &str)]) -> Request<Body> {
    chat(
        json!({"reasoning_effort":"none","response_format":{"type":"json_schema","json_schema":{
            "schema":{"type":"object","properties":{"age":{"type":"integer"}}}
        }}}),
        headers,
    )
}

fn mask(job: &Job) -> Arc<[u32]> {
    let vocab = qwen4_server::json_grammar::GrammarVocab::build(
        vec!["{".into(), "}".into(), " ".into()],
        vec![],
    );
    job.grammar.as_ref().unwrap().build_token_mask(&vocab)
}

#[tokio::test]
async fn schema_masks_obey_scope_and_expire_even_when_idle() {
    let (app, mut rx) = server();
    let mut masks = vec![];
    for extra in [
        ("x-perence-run-id", "same"),
        ("x-perence-run-id", "same"),
        ("x-perence-run-id", "other"),
        ("x-perence-zdr", "true"),
        ("x-perence-cache-write", "false"),
        ("cache-control", "no-store"),
    ] {
        let mut headers = vec![
            ("x-perence-tenant-id", "tea"),
            ("x-perence-cache-ttl-sec", "1"),
            extra,
        ];
        if extra.0 != "x-perence-run-id" {
            headers.push(("x-perence-run-id", "same"));
        }
        let (job, reply) = submit(&app, &mut rx, schema_chat(&headers)).await;
        masks.push(mask(&job));
        drop(job);
        reply.abort();
        let _ = reply.await;
    }
    assert!(Arc::ptr_eq(&masks[0], &masks[1]));
    let isolated = masks[2..]
        .iter()
        .all(|other| !Arc::ptr_eq(&masks[0], other));
    let cached = Arc::downgrade(&masks[0]);
    masks.clear();
    assert!(cached.upgrade().is_some());
    timeout(Duration::from_secs(3), async {
        while cached.upgrade().is_some() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("stale schema mask outlived the requested TTL");
    assert!(isolated);
}

#[tokio::test]
async fn queued_delete_blocks_later_admission_and_ends_schema_sharing() {
    let (tx, mut rx) = mpsc::channel(1);
    let app = router(
        tokenizer(),
        tx,
        65536,
        1,
        std::net::Ipv4Addr::LOCALHOST.into(),
    );
    let headers = [("x-perence-tenant-id", "iris"), ("x-perence-run-id", "q")];
    let (active, reply) = submit(&app, &mut rx, schema_chat(&headers)).await;
    let first = mask(&active);
    let pending = tokio::spawn(app.clone().oneshot(chat(json!({}), &headers)));
    timeout(Duration::from_secs(2), async {
        while rx.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let del = Request::delete("/v1/cache/run/q")
        .header("x-perence-tenant-id", "iris")
        .body(Body::empty())
        .unwrap();
    let mut deleting = Box::pin(app.clone().oneshot(del));
    assert!(futures_util::poll!(&mut deleting).is_pending());
    let later = tokio::spawn(app.oneshot(schema_chat(&headers)));
    let earlier = rx.recv().await.unwrap();
    let deletion = tokio::spawn(deleting);
    let tombstone = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(tombstone.action, Action::Delete);
    assert_eq!(earlier.scope, tombstone.scope);
    done(&tombstone, 0);
    assert_eq!(
        deletion.await.unwrap().unwrap().status(),
        StatusCode::NO_CONTENT
    );
    let late = timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(!late.cache_write && late.scope.is_none() && late.ttl.is_none());
    assert!(!Arc::ptr_eq(&first, &mask(&late)));
    done(&active, 0);
    done(&earlier, 0);
    done(&late, 0);
    for res in [
        reply.await.unwrap(),
        pending.await.unwrap().unwrap(),
        later.await.unwrap().unwrap(),
    ] {
        assert!(res.status().is_success());
    }
}

#[tokio::test]
async fn stalled_stream_cancels_without_blocking_peers_or_reporting_success() {
    let (app, mut rx) = server();
    let (stalled, reply) = submit(
        &app,
        &mut rx,
        chat(
            json!({"stream":true,"max_tokens":8192,
        "reasoning_effort":"none"}),
            &[],
        ),
    )
    .await;
    stalled.response.send(Event::Cached(0)).unwrap();
    let response = reply.await.unwrap();
    let peer = stalled.response.clone();
    let overflow = (0..4096).find(|_| stalled.response.send(Event::Token(65)).is_err());
    assert!(overflow.is_some(), "unbounded response queue");
    assert!(peer.is_closed());
    assert!(
        peer.send(Event::Done {
            reason: "stop".into(),
            cached_tokens: 0
        })
        .is_err()
    );
    let (other, reply) = submit(&app, &mut rx, chat(json!({"reasoning_effort":"none"}), &[])).await;
    tokens(&other, "Friday");
    done(&other, 0);
    assert!(body(reply.await.unwrap()).await.contains("Friday"));
    let stream = timeout(Duration::from_secs(1), body(response))
        .await
        .unwrap();
    assert!(stream.contains("\"error\""));
    assert!(!stream.contains("\"finish_reason\":\"stop\""));
    assert!(stream.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn realtime_privacy_change_ends_an_inflight_prewarm() {
    let (mut ws, mut rx) = realtime().await;
    send(
        &mut ws,
        json!({"type":"session.update","session":{"live_typing":{"enabled":true}}}),
    )
    .await;
    assert_eq!(frame(&mut ws).await["type"], "session.updated");
    send(&mut ws,json!({"type":"input_buffer.set","text":"Explain the difference between a grant and a loan."})).await;
    assert_eq!(frame(&mut ws).await["type"], "input_buffer.ack");
    let warm = timeout(Duration::from_secs(1), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(warm.action, Action::Prewarm);
    send(
        &mut ws,
        json!({"type":"session.update","session":{"store":false}}),
    )
    .await;
    assert_eq!(frame(&mut ws).await["type"], "session.updated");
    assert!(warm.response.is_closed());
    send(&mut ws, json!({"type":"input_buffer.commit"})).await;
    assert_eq!(frame(&mut ws).await["type"], "input_buffer.committed");
    send(
        &mut ws,
        json!({"type":"response.create","response":{"store":true}}),
    )
    .await;
    assert_eq!(frame(&mut ws).await["type"], "response.created");
    let live = timeout(Duration::from_secs(1), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(live.scope.is_none() && !live.cache_write);
    assert!(
        tokenizer()
            .decode(&live.tokens)
            .contains("grant and a loan.")
    );
    drop(ws);
    timeout(Duration::from_secs(1), live.response.closed())
        .await
        .unwrap();
}

#[tokio::test]
async fn releasing_vision_buffers_preserves_text_and_cancellation() {
    let (app, mut rx) = server();
    let (mut job, reply) = submit(&app, &mut rx, chat(json!({"store":false}), &[])).await;
    let n = job.tokens.len();
    job.images.push(perence_a100::resize::Frame {
        grid_thw: (1, 2, 2),
        rgb: image::RgbImage::new(32, 32),
    });
    job.clear_images();
    assert!(job.images.is_empty());
    assert_eq!(job.tokens.len(), n);
    reply.abort();
    timeout(Duration::from_secs(1), job.response.closed())
        .await
        .unwrap();
    assert!(job.response.is_closed());
}

#[tokio::test]
async fn realtime_malformed_cancel_is_ignored_and_stalled_reader_can_cancel() {
    let (app, mut rx) = server();
    let (client, server) = tokio::io::duplex(1024);
    tokio::spawn(async move { axum::serve(InMemory(Some(server)), app).await.unwrap() });
    let (mut ws, _) = tokio_tungstenite::client_async("ws://localhost/v1/realtime", client)
        .await
        .unwrap();
    assert_eq!(frame(&mut ws).await["type"], "session.created");
    send(
        &mut ws,
        json!({"type":"input_buffer.commit","text":"Describe the Arctic tundra."}),
    )
    .await;
    assert_eq!(frame(&mut ws).await["type"], "input_buffer.committed");
    send(&mut ws,json!({"type":"response.create","response":{"reasoning_effort":"none","max_output_tokens":1000}})).await;
    let id = frame(&mut ws).await["response"]["id"].clone();
    let job = timeout(Duration::from_secs(1), rx.recv())
        .await
        .unwrap()
        .unwrap();
    for stale in [json!(42), json!({"other":true}), json!("other")] {
        send(
            &mut ws,
            json!({"type":"response.cancel","response_id":stale}),
        )
        .await;
    }
    tokio::task::yield_now().await;
    assert!(!job.response.is_closed());
    tokens(&job, "T");
    assert_eq!(frame(&mut ws).await["delta"], "T");
    for _ in 0..128 {
        job.response.send(Event::Token(65)).unwrap();
    }
    done(&job, 0);
    tokio::task::yield_now().await;
    assert!(
        !job.response.is_closed(),
        "the test transport did not stall"
    );
    send(&mut ws, json!({"type":"response.cancel","response_id":id})).await;
    timeout(Duration::from_secs(1), job.response.closed())
        .await
        .unwrap();
    loop {
        let msg = frame(&mut ws).await;
        if msg["type"] == "response.done" {
            assert_eq!(msg["response"]["status"], "cancelled");
            break;
        }
    }
    send(&mut ws, json!({"type":"input_buffer.clear"})).await;
    assert_eq!(frame(&mut ws).await["type"], "input_buffer.cleared");
}

#[tokio::test]
async fn network_listeners_do_not_share_an_untrusted_prefix() {
    for addr in ["0.0.0.0", "::", "10.0.0.1"] {
        let (tx, mut rx) = mpsc::channel(2);
        let app = router(tokenizer(), tx, 65536, 16, addr.parse().unwrap());
        for headers in [
            vec![],
            vec![
                ("x-perence-tenant-id", "customer"),
                ("x-perence-cache-write", "true"),
                ("authorization", "Bearer self-asserted"),
            ],
        ] {
            let (job, result) = submit(&app, &mut rx, chat(json!({"store":true}), &headers)).await;
            assert!(job.scope.is_none() && job.ttl.is_none() && !job.cache_write);
            done(&job, 0);
            assert_eq!(result.await.unwrap().status(), StatusCode::OK);
        }
    }
}

#[test]
fn queued_preparation_reserves_one_admission_and_disconnect_releases_it() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let (app, rx) = server();
        let (release, hold) = std::sync::mpsc::channel();
        let occupied = tokio::task::spawn_blocking(move || hold.recv());
        let before = rx.capacity();
        let mut request = Box::pin(app.oneshot(chat(json!({"model":"Qwen4-35B-A3B-INT8"}), &[])));
        assert!(futures_util::poll!(&mut request).is_pending());
        assert_eq!(rx.len(), 0);
        assert_eq!(rx.capacity(), before - 1);
        drop(request);
        assert_eq!(rx.capacity(), before);
        release.send(()).unwrap();
        occupied.await.unwrap().unwrap();
        assert_eq!(rx.len(), 0);
    });
}

#[tokio::test]
async fn hopper_service_advertises_the_loaded_format_in_every_response() {
    use perence_a100::{http::router_for, weights::Format};
    let (tx, mut rx) = mpsc::channel(8);
    let app = router_for(
        tokenizer(),
        tx,
        65536,
        16,
        std::net::Ipv4Addr::LOCALHOST.into(),
        Format::Fp8,
    );
    for endpoint in ["/health", "/v1/models"] {
        let request = Request::get(endpoint).body(Body::empty()).unwrap();
        let reply = body(app.clone().oneshot(request).await.unwrap()).await;
        assert!(reply.contains("Qwen4-35B-A3B-FP8"), "{reply}");
    }
    for stream in [true, false] {
        let (job, client) = submit(&app, &mut rx, chat(json!({"stream":stream}), &[])).await;
        tokens(&job, "Friday");
        done(&job, 0);
        let reply = body(client.await.unwrap()).await;
        assert!(
            reply.contains("Qwen4-35B-A3B-FP8") && !reply.contains("INT8"),
            "{reply}"
        );
    }
}

#[tokio::test]
async fn stream_waits_for_generation_before_emitting_a_role() {
    use futures_util::StreamExt;
    let (app, mut rx) = server();
    let req = chat(json!({"stream":true,"reasoning_effort":"none"}), &[]);
    let (job, response) = submit(&app, &mut rx, req).await;
    job.response.send(Event::Cached(4)).unwrap();
    let mut stream = response.await.unwrap().into_body().into_data_stream();
    assert!(futures_util::poll!(stream.next()).is_pending());
    tokens(&job, "Thursday");
    done(&job, 4);
    let first = stream.next().await.unwrap().unwrap();
    let text = std::str::from_utf8(&first).unwrap();
    assert!(text.contains("\"role\":\"assistant\""));
    assert!(text.contains("\"content\":\"T\""));
}

#[tokio::test]
async fn visual_identity_distinguishes_order_and_honors_bypass() {
    use base64::Engine;
    use std::io::Cursor;
    let (app, mut rx) = server();
    let image = |c| {
        let mut buf = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(64, 64, image::Rgb(c))
            .write_to(&mut buf, image::ImageFormat::Png)
            .unwrap();
        let data = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
        json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{data}")}})
    };
    let a = image([255, 0, 0]);
    let b = image([0, 0, 255]);
    let mut keys = Vec::new();
    for (first, second, bypass) in [
        (&a, &b, false),
        (&b, &a, false),
        (&a, &b, true),
        (&a, &b, false),
    ] {
        let req = chat(
            json!({"messages":[{"role":"user","content":[first,second,{"type":"text","text":"Compare the colours."}]}]}),
            &[
                ("x-perence-tenant-id", "iris"),
                ("x-perence-zdr", if bypass { "true" } else { "false" }),
            ],
        );
        let (job, reply) = submit(&app, &mut rx, req).await;
        assert_eq!(job.cache_write, !bypass);
        assert_eq!(job.visual.is_none(), bypass);
        keys.push(job.visual);
        reply.abort();
    }
    assert_ne!(keys[0], keys[1]);
    assert_eq!(keys[0], keys[3]);
}
