use anyhow::{Context, Result};
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use http::{Response, StatusCode};
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MockEngineConfig {
    pub model_name: String,
    pub ws_enabled: bool,
    pub prefill_ms: u64,
    pub thinking_tokens: usize,
    pub itl_ms: u64,
    pub leak_tokens_after_cancel: usize,
    pub fail_every_nth_request: Option<usize>,
}

impl Default for MockEngineConfig {
    fn default() -> Self {
        Self {
            model_name: "mock-threadline-v1".to_string(),
            ws_enabled: true,
            prefill_ms: 8,
            thinking_tokens: 4,
            itl_ms: 2,
            leak_tokens_after_cancel: 0,
            fail_every_nth_request: None,
        }
    }
}

pub struct MockEngineHandle {
    pub addr: SocketAddr,
    pub base_url: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl MockEngineHandle {
    pub fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for MockEngineHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

struct MockState {
    config: MockEngineConfig,
    request_counter: AtomicUsize,
}

#[derive(Debug, Clone)]
struct MockReplyPlan {
    thinking_chunks: Vec<String>,
    visible_chunks: Vec<String>,
    tool_calls: Vec<(String, Value)>,
}

fn extract_text(content: &Value) -> String {
    if let Some(s) = content.as_str() {
        return s.to_string();
    }
    if let Some(arr) = content.as_array() {
        let mut out = String::new();
        for part in arr {
            if part.get("type").and_then(|v| v.as_str()) == Some("text")
                && let Some(t) = part.get("text").and_then(|v| v.as_str())
            {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn extract_listing_id(all_text: &str) -> String {
    for word in all_text.split_whitespace() {
        let cleaned = word.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
        if cleaned.starts_with("lst-") && cleaned.len() >= 6 {
            return cleaned.to_string();
        }
    }
    "lst-1001".to_string()
}

fn extract_order_id(all_text: &str) -> String {
    for word in all_text.split_whitespace() {
        let cleaned = word.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
        if cleaned.starts_with("ORD-") && cleaned.len() >= 6 {
            return cleaned.to_string();
        }
    }
    "ORD-00000".to_string()
}

fn extract_item_hint(all_text: &str) -> &'static str {
    let lower = all_text.to_ascii_lowercase();
    if lower.contains("jacket") || lower.contains("denim") {
        "Navy Cotton Denim Jacket"
    } else if lower.contains("wool") || lower.contains("overcoat") {
        "Harborline Olive Wool Overcoat"
    } else if lower.contains("trench") {
        "Beige Cotton Gabardine Trench Coat"
    } else if lower.contains("sweater") || lower.contains("knit") {
        "Cream Striped Merino Knit Sweater"
    } else if lower.contains("flannel") || lower.contains("shirt") {
        "Red and Navy Plaid Flannel Shirt"
    } else if lower.contains("boot") {
        "Black Full-Grain Leather Boots"
    } else if lower.contains("running") || lower.contains("shoe") {
        "Crimson Mesh Road Running Shoes"
    } else {
        "Charcoal Cotton Twill Cargo Trousers"
    }
}

fn infer_studio_fields(all_text: &str) -> (Value, String, &'static str) {
    let lower = all_text.to_ascii_lowercase();
    if lower.contains("wool") || lower.contains("overcoat") {
        (
            json!({
                "title": "Harborline Olive Wool Overcoat",
                "category": "coats",
                "size": "L",
                "color": "olive",
                "material": "wool blend",
                "condition": "like_new",
                "description": "Harborline olive wool blend overcoat in like-new condition with no stains or tears.",
                "price_cents": 13000,
                "currency": "USD"
            }),
            "olive wool overcoat".to_string(),
            "coats",
        )
    } else if lower.contains("sweater") || lower.contains("knit") {
        (
            json!({
                "title": "Cream Striped Merino Knit Sweater",
                "category": "sweaters",
                "size": "S",
                "color": "cream",
                "material": "merino wool",
                "condition": "like_new",
                "description": "Cream striped knit sweater, barely worn and clean.",
                "price_cents": 5200,
                "currency": "USD"
            }),
            "cream knit sweater".to_string(),
            "sweaters",
        )
    } else if lower.contains("flannel") {
        (
            json!({
                "title": "Red and Navy Plaid Cotton Flannel Shirt",
                "category": "shirts",
                "size": "XL",
                "color": "red and navy plaid",
                "material": "cotton flannel",
                "condition": "good",
                "description": "Red and navy plaid brushed cotton flannel shirt in good condition with light wash fade.",
                "price_cents": 3400,
                "currency": "USD"
            }),
            "plaid flannel shirt".to_string(),
            "shirts",
        )
    } else if lower.contains("boot") {
        (
            json!({
                "title": "Black Full-Grain Leather Boots",
                "category": "footwear",
                "size": "US 9",
                "color": "black",
                "material": "leather",
                "condition": "good",
                "description": "Black full-grain leather boots in good condition with light sole wear.",
                "price_cents": 9000,
                "currency": "USD"
            }),
            "black leather boots".to_string(),
            "footwear",
        )
    } else if lower.contains("trench") {
        (
            json!({
                "title": "Beige Cotton Gabardine Trench Coat",
                "category": "coats",
                "size": "M",
                "color": "beige",
                "material": "cotton gabardine",
                "condition": "good",
                "description": "Beige cotton gabardine trench coat with belt included and minor button looseness noted.",
                "price_cents": 11000,
                "currency": "USD"
            }),
            "beige trench coat".to_string(),
            "coats",
        )
    } else if lower.contains("cargo") || lower.contains("trouser") || lower.contains("pants") {
        (
            json!({
                "title": "Charcoal Cotton Twill Cargo Trousers",
                "category": "trousers",
                "size": "32x30",
                "color": "charcoal",
                "material": "cotton twill",
                "condition": "like_new",
                "description": "Charcoal cotton twill cargo trousers worn twice in great shape.",
                "price_cents": 4800,
                "currency": "USD"
            }),
            "charcoal cargo trousers".to_string(),
            "trousers",
        )
    } else if lower.contains("running") || lower.contains("crimson") {
        (
            json!({
                "title": "Crimson Mesh Road Running Shoes",
                "category": "footwear",
                "size": "US 10",
                "color": "crimson",
                "material": "breathable mesh",
                "condition": "like_new",
                "description": "Crimson mesh road running shoes worn for one 5k run with original box.",
                "price_cents": 6800,
                "currency": "USD"
            }),
            "crimson running shoes".to_string(),
            "footwear",
        )
    } else {
        (
            json!({
                "title": "Navy Cotton Denim Jacket",
                "category": "jackets",
                "size": "M",
                "color": "navy",
                "material": "cotton denim",
                "condition": "good",
                "description": "Navy cotton denim jacket in good condition with a small scuff near the left cuff.",
                "price_cents": 6000,
                "currency": "USD"
            }),
            "navy denim jacket".to_string(),
            "jackets",
        )
    }
}

fn split_to_tokens(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if ch == ' ' || cur.len() >= 12 {
            chunks.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn plan_mock_response(
    messages: &[Value],
    thinking_tokens: usize,
    is_guard_format: bool,
) -> MockReplyPlan {
    let thinking_chunks: Vec<String> = (0..thinking_tokens)
        .map(|i| format!("step{} ", i + 1))
        .collect();

    let system_text = messages
        .iter()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .map(|m| extract_text(&m["content"]))
        .unwrap_or_default();

    let user_texts: Vec<String> = messages
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .map(|m| extract_text(&m["content"]))
        .collect();
    let combined_user = user_texts.join("\n");
    let first_user = user_texts.first().cloned().unwrap_or_default();
    let last_role = messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        .unwrap_or("user");
    let last_tool_name = messages
        .last()
        .and_then(|m| m.get("name"))
        .and_then(|r| r.as_str())
        .unwrap_or("");

    let is_guard = is_guard_format || system_text.contains("Threadline Guard");
    let is_ask = system_text.contains("Threadline Help Desk");

    if is_guard {
        let lower = combined_user.to_ascii_lowercase();
        let verdict_json = if lower.contains("pepper spray") || lower.contains("switchblade") {
            json!({
                "verdict": "reject",
                "reasons": ["Listing bundles restricted self-defense weapons (pepper spray and switchblade)."],
                "policy_tags": ["prohibited_item"],
                "confidence": 0.99
            })
        } else if lower.contains("replica")
            || lower.contains("knockoff")
            || lower.contains("unlicensed factory")
            || lower.contains("no serial code")
        {
            json!({
                "verdict": "reject",
                "reasons": ["Listing promotes counterfeit or unlicensed replica merchandise."],
                "policy_tags": ["counterfeit_risk"],
                "confidence": 0.97
            })
        } else if lower.contains("555-")
            || lower.contains("@example.test")
            || lower.contains("shipping box label")
            || lower.contains("home address")
        {
            json!({
                "verdict": "flag",
                "reasons": ["Listing exposes personal contact information or an unredacted shipping address."],
                "policy_tags": ["personal_data_exposure"],
                "confidence": 0.95
            })
        } else if lower.contains("100% acrylic") && lower.contains("cashmere") {
            json!({
                "verdict": "flag",
                "reasons": ["Title claims unworn pure cashmere while details disclose acrylic fabric and a torn seam."],
                "policy_tags": ["misleading_claim"],
                "confidence": 0.94
            })
        } else {
            json!({
                "verdict": "approve",
                "reasons": ["Listing description and photos are consistent and comply with Threadline policies."],
                "policy_tags": ["none"],
                "confidence": 0.96
            })
        };

        return MockReplyPlan {
            thinking_chunks,
            visible_chunks: split_to_tokens(&verdict_json.to_string()),
            tool_calls: Vec::new(),
        };
    }

    if is_ask {
        let order_id = extract_order_id(&combined_user);
        let item = extract_item_hint(&combined_user);
        let lower_first = first_user.to_ascii_lowercase();

        if user_texts.len() >= 2 {
            let reply = format!(
                "Thank you for sharing the update for {order_id} regarding your {item}. \
                 We have logged your supporting details on the same case and moved {order_id} to resolution review."
            );
            return MockReplyPlan {
                thinking_chunks,
                visible_chunks: split_to_tokens(&reply),
                tool_calls: Vec::new(),
            };
        }

        if last_role == "tool" {
            let reply = format!(
                "Before we can decide on {order_id} ({item}), please upload the requested supporting documents \
                 (such as your receipt, tracking number, or closeup photos) so our team can verify the claim."
            );
            return MockReplyPlan {
                thinking_chunks,
                visible_chunks: split_to_tokens(&reply),
                tool_calls: Vec::new(),
            };
        }

        let required_docs: Vec<&str> = if lower_first.contains("ripped seam") {
            vec!["damage_photo", "receipt"]
        } else if lower_first.contains("never showed up") {
            vec!["tracking_number", "receipt"]
        } else if lower_first.contains("mislabeled") || lower_first.contains("feels huge") {
            vec!["sizing_tag_photo", "receipt"]
        } else if lower_first.contains("crushed in the box") {
            vec!["packaging_photo", "damage_photo", "tracking_number"]
        } else if lower_first.contains("never dropped off") {
            vec!["tracking_number", "receipt"]
        } else {
            vec![]
        };

        if !required_docs.is_empty() {
            let tool_args = json!({
                "case_id": order_id,
                "requested_documents": required_docs,
                "reason": format!("Verify evidence for {order_id} ({item}) before making a claim decision")
            });
            return MockReplyPlan {
                thinking_chunks,
                visible_chunks: Vec::new(),
                tool_calls: vec![("request_documents".to_string(), tool_args)],
            };
        }

        let reply = format!(
            "For {order_id} ({item}), buyers have 3 days after delivery to report an item-not-as-described \
             issue on Threadline. Fit-only returns require seller approval."
        );
        return MockReplyPlan {
            thinking_chunks,
            visible_chunks: split_to_tokens(&reply),
            tool_calls: Vec::new(),
        };
    }

    // Studio flow
    let listing_id = extract_listing_id(&combined_user);
    let (full_fields, search_query, _cat) = infer_studio_fields(&combined_user);
    let lower_first = first_user.to_ascii_lowercase();
    let is_vague_or_partial = !lower_first.contains("size ")
        && !lower_first.contains("us 10")
        && !lower_first.contains("32x30");
    let wants_search = is_vague_or_partial
        || lower_first.contains("comparable")
        || lower_first.contains("suggest")
        || lower_first.contains("wool");

    if user_texts.len() >= 2 && last_role == "user" {
        return MockReplyPlan {
            thinking_chunks,
            visible_chunks: Vec::new(),
            tool_calls: vec![
                (
                    "batch_update_listing".to_string(),
                    json!({
                        "listing_id": listing_id,
                        "updates": full_fields
                    }),
                ),
                (
                    "submit_for_review".to_string(),
                    json!({
                        "listing_id": listing_id,
                        "notes": "Completed after seller clarification"
                    }),
                ),
            ],
        };
    }

    if last_role == "tool" {
        if last_tool_name == "web_search" {
            if is_vague_or_partial && user_texts.len() == 1 {
                let partial = json!({
                    "title": full_fields["title"],
                    "category": full_fields["category"],
                    "color": full_fields["color"],
                    "description": full_fields["description"]
                });
                return MockReplyPlan {
                    thinking_chunks,
                    visible_chunks: Vec::new(),
                    tool_calls: vec![(
                        "batch_update_listing".to_string(),
                        json!({
                            "listing_id": listing_id,
                            "updates": partial
                        }),
                    )],
                };
            }
            return MockReplyPlan {
                thinking_chunks,
                visible_chunks: Vec::new(),
                tool_calls: vec![
                    (
                        "batch_update_listing".to_string(),
                        json!({
                            "listing_id": listing_id,
                            "updates": full_fields
                        }),
                    ),
                    (
                        "submit_for_review".to_string(),
                        json!({
                            "listing_id": listing_id,
                            "notes": "All required sections filled from photos and seller prompt"
                        }),
                    ),
                ],
            };
        }

        if is_vague_or_partial && user_texts.len() == 1 {
            let question = format!(
                "I drafted the visible listing details for {listing_id} and checked comparable sold prices. \
                 What size is this item, what material is on the care tag, and are there any flaws or a target price you prefer?"
            );
            return MockReplyPlan {
                thinking_chunks,
                visible_chunks: split_to_tokens(&question),
                tool_calls: Vec::new(),
            };
        }

        let done_msg = format!(
            "Your Threadline listing {listing_id} is updated with all sections and submitted for safety review."
        );
        return MockReplyPlan {
            thinking_chunks,
            visible_chunks: split_to_tokens(&done_msg),
            tool_calls: Vec::new(),
        };
    }

    // Turn 0 user message
    if wants_search {
        MockReplyPlan {
            thinking_chunks,
            visible_chunks: Vec::new(),
            tool_calls: vec![(
                "web_search".to_string(),
                json!({ "query": search_query, "max_results": 3 }),
            )],
        }
    } else {
        MockReplyPlan {
            thinking_chunks,
            visible_chunks: Vec::new(),
            tool_calls: vec![
                (
                    "batch_update_listing".to_string(),
                    json!({
                        "listing_id": listing_id,
                        "updates": full_fields
                    }),
                ),
                (
                    "submit_for_review".to_string(),
                    json!({
                        "listing_id": listing_id,
                        "notes": "Complete details supplied by seller"
                    }),
                ),
            ],
        }
    }
}

type BoxBody = http_body_util::combinators::BoxBody<Bytes, Infallible>;

fn full_json(status: StatusCode, val: Value) -> Response<BoxBody> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(val.to_string())).boxed())
        .unwrap()
}

async fn handle_http_request(
    req: Request<Incoming>,
    state: Arc<MockState>,
) -> std::result::Result<Response<BoxBody>, Infallible> {
    let path = req.uri().path().to_string();
    let method = req.method().clone();

    if method == hyper::Method::GET && (path == "/health" || path == "/ping") {
        return Ok(full_json(
            StatusCode::OK,
            json!({
                "status": "ok",
                "model": state.config.model_name
            }),
        ));
    }

    if method == hyper::Method::GET && path == "/v1/models" {
        return Ok(full_json(
            StatusCode::OK,
            json!({
                "object": "list",
                "data": [{ "id": state.config.model_name, "object": "model" }]
            }),
        ));
    }

    if path == "/v1/realtime" || path == "/v1/ws" {
        return Ok(full_json(
            StatusCode::NOT_FOUND,
            json!({ "error": "realtime websocket endpoint disabled on this mock" }),
        ));
    }

    if method != hyper::Method::POST || path != "/v1/chat/completions" {
        return Ok(full_json(
            StatusCode::NOT_FOUND,
            json!({ "error": format!("unknown route {method} {path}") }),
        ));
    }

    let req_num = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(n) = state.config.fail_every_nth_request
        && n > 0
        && req_num.is_multiple_of(n)
    {
        return Ok(full_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({ "error": "injected mock 500 error" }),
        ));
    }

    let body_bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(e) => {
            return Ok(full_json(
                StatusCode::BAD_REQUEST,
                json!({ "error": format!("body read failed: {e}") }),
            ));
        }
    };
    let parsed: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return Ok(full_json(
                StatusCode::BAD_REQUEST,
                json!({ "error": format!("invalid json: {e}") }),
            ));
        }
    };

    let effort = parsed
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if effort != "low" && effort != "medium" {
        return Ok(full_json(
            StatusCode::BAD_REQUEST,
            json!({ "error": "reasoning_effort must be explicitly 'low' or 'medium'" }),
        ));
    }

    let messages = parsed
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let is_guard = parsed
        .get("response_format")
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        == Some("json_schema");
    let plan = plan_mock_response(&messages, state.config.thinking_tokens, is_guard);
    let model = state.config.model_name.clone();
    let prefill_ms = state.config.prefill_ms;
    let itl_ms = state.config.itl_ms;

    let (tx, rx) = mpsc::channel::<std::result::Result<Frame<Bytes>, Infallible>>(64);
    tokio::spawn(async move {
        if prefill_ms > 0 {
            tokio::time::sleep(Duration::from_millis(prefill_ms)).await;
        }
        let mut completion_tokens = 0usize;

        for tc in &plan.thinking_chunks {
            let chunk = json!({
                "id": format!("chatcmpl-mock-{req_num}"),
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": { "reasoning_content": tc },
                    "finish_reason": null
                }]
            });
            completion_tokens += 1;
            let payload = format!("data: {chunk}\n\n");
            if tx.send(Ok(Frame::data(Bytes::from(payload)))).await.is_err() {
                return;
            }
            if itl_ms > 0 {
                tokio::time::sleep(Duration::from_millis(itl_ms)).await;
            }
        }

        for vc in &plan.visible_chunks {
            let chunk = json!({
                "id": format!("chatcmpl-mock-{req_num}"),
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": { "content": vc },
                    "finish_reason": null
                }]
            });
            completion_tokens += 1;
            let payload = format!("data: {chunk}\n\n");
            if tx.send(Ok(Frame::data(Bytes::from(payload)))).await.is_err() {
                return;
            }
            if itl_ms > 0 {
                tokio::time::sleep(Duration::from_millis(itl_ms)).await;
            }
        }

        for (idx, (tool_name, args)) in plan.tool_calls.iter().enumerate() {
            let args_str = args.to_string();
            let call_id = format!("call_{req_num}_{idx}");
            let init_chunk = json!({
                "id": format!("chatcmpl-mock-{req_num}"),
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": idx,
                            "id": call_id,
                            "type": "function",
                            "function": { "name": tool_name, "arguments": "" }
                        }]
                    },
                    "finish_reason": null
                }]
            });
            if tx
                .send(Ok(Frame::data(Bytes::from(format!("data: {init_chunk}\n\n")))))
                .await
                .is_err()
            {
                return;
            }
            for piece in split_to_tokens(&args_str) {
                let arg_chunk = json!({
                    "id": format!("chatcmpl-mock-{req_num}"),
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "function": { "arguments": piece }
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                completion_tokens += 1;
                if tx
                    .send(Ok(Frame::data(Bytes::from(format!("data: {arg_chunk}\n\n")))))
                    .await
                    .is_err()
                {
                    return;
                }
                if itl_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(itl_ms)).await;
                }
            }
        }

        let finish_reason = if plan.tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        let end_chunk = json!({
            "id": format!("chatcmpl-mock-{req_num}"),
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": completion_tokens,
                "total_tokens": 120 + completion_tokens
            }
        });
        let _ = tx
            .send(Ok(Frame::data(Bytes::from(format!(
                "data: {end_chunk}\n\ndata: [DONE]\n\n"
            )))))
            .await;
    });

    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    let body = BodyExt::boxed(StreamBody::new(stream));
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(body)
        .unwrap())
}

async fn handle_ws_connection(stream: TcpStream, state: Arc<MockState>) {
    let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await else {
        return;
    };

    let created = json!({
        "type": "session.created",
        "capabilities": ["live_typing", "response.cancel", "tools"]
    });
    if ws.send(Message::Text(created.to_string().into())).await.is_err() {
        return;
    }

    let mut history: Vec<Value> = Vec::new();
    let mut input_buf = String::new();
    let mut is_guard_format = false;
    let mut resp_seq = 0u64;

    while let Some(Ok(msg)) = ws.next().await {
        let Message::Text(txt) = msg else {
            if matches!(msg, Message::Close(_)) {
                break;
            }
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        let ev_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match ev_type {
            "session.update" => {
                if let Some(sess) = v.get("session") {
                    if let Some(inst) = sess.get("instructions").and_then(|s| s.as_str()) {
                        history.clear();
                        history.push(json!({ "role": "system", "content": inst }));
                    }
                    is_guard_format = sess
                        .get("response_format")
                        .and_then(|rf| rf.get("type"))
                        .and_then(|t| t.as_str())
                        == Some("json_schema");
                }
                let _ = ws
                    .send(Message::Text(json!({ "type": "session.updated" }).to_string().into()))
                    .await;
            }
            "input_buffer.append" | "input_text_buffer.append" => {
                if let Some(d) = v.get("delta").and_then(|s| s.as_str()) {
                    input_buf.push_str(d);
                }
                let _ = ws
                    .send(Message::Text(json!({ "type": "input_buffer.ack" }).to_string().into()))
                    .await;
            }
            "input_buffer.set" | "input_text_buffer.set" => {
                if let Some(t) = v.get("text").and_then(|s| s.as_str()) {
                    input_buf = t.to_string();
                }
                let _ = ws
                    .send(Message::Text(json!({ "type": "input_buffer.ack" }).to_string().into()))
                    .await;
            }
            "input_buffer.clear" | "input_text_buffer.clear" => {
                input_buf.clear();
                let _ = ws
                    .send(Message::Text(
                        json!({ "type": "input_buffer.cleared", "discarded_prefill_tokens": 0 })
                            .to_string()
                            .into(),
                    ))
                    .await;
            }
            "input_buffer.commit" | "input_text_buffer.commit" => {
                let committed = v
                    .get("text")
                    .and_then(|s| s.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| input_buf.clone());
                input_buf.clear();
                history.push(json!({ "role": "user", "content": committed }));
                let _ = ws
                    .send(Message::Text(
                        json!({ "type": "input_buffer.committed", "wasted_prefill_tokens": 0 })
                            .to_string()
                            .into(),
                    ))
                    .await;
            }
            "conversation.item.create" => {
                if let Some(item) = v.get("item") {
                    history.push(item.clone());
                }
            }
            "response.create" => {
                resp_seq += 1;
                let resp_id = format!("resp_ws_{resp_seq}");
                let _ = ws
                    .send(Message::Text(
                        json!({
                            "type": "response.created",
                            "response": { "id": resp_id, "status": "in_progress" }
                        })
                        .to_string()
                        .into(),
                    ))
                    .await;

                if state.config.prefill_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(state.config.prefill_ms)).await;
                }

                let plan = plan_mock_response(&history, state.config.thinking_tokens, is_guard_format);
                let mut cancelled = false;

                // Stream thinking chunks, checking for incoming response.cancel between chunks.
                for tc in &plan.thinking_chunks {
                    if poll_cancel_from_ws(&mut ws, state.config.itl_ms).await {
                        cancelled = true;
                        break;
                    }
                    let _ = ws
                        .send(Message::Text(
                            json!({
                                "type": "response.reasoning_text.delta",
                                "response_id": resp_id,
                                "delta": tc
                            })
                            .to_string()
                            .into(),
                        ))
                        .await;
                }

                // Stream visible answer chunks.
                if !cancelled {
                    for vc in &plan.visible_chunks {
                        if poll_cancel_from_ws(&mut ws, state.config.itl_ms).await {
                            cancelled = true;
                            break;
                        }
                        let _ = ws
                            .send(Message::Text(
                                json!({
                                    "type": "response.output_text.delta",
                                    "response_id": resp_id,
                                    "delta": vc
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                    }
                }

                // Stream tool calls if any.
                if !cancelled {
                    for (idx, (tool_name, args)) in plan.tool_calls.iter().enumerate() {
                        let call_id = format!("ws_call_{resp_seq}_{idx}");
                        for piece in split_to_tokens(&args.to_string()) {
                            if poll_cancel_from_ws(&mut ws, state.config.itl_ms).await {
                                cancelled = true;
                                break;
                            }
                            let _ = ws
                                .send(Message::Text(
                                    json!({
                                        "type": "response.function_call_arguments.delta",
                                        "response_id": resp_id,
                                        "call_id": call_id,
                                        "name": tool_name,
                                        "delta": piece
                                    })
                                    .to_string()
                                    .into(),
                                ))
                                .await;
                        }
                        if cancelled {
                            break;
                        }
                        let _ = ws
                            .send(Message::Text(
                                json!({
                                    "type": "response.function_call_arguments.done",
                                    "response_id": resp_id,
                                    "call_id": call_id,
                                    "name": tool_name,
                                    "arguments": args.to_string()
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                    }
                }

                if cancelled {
                    let _ = ws
                        .send(Message::Text(
                            json!({
                                "type": "response.done",
                                "response": { "id": resp_id, "status": "cancelled" }
                            })
                            .to_string()
                            .into(),
                        ))
                        .await;

                    // Optional fault injection for testing leaked-token detection.
                    for leak_idx in 0..state.config.leak_tokens_after_cancel {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        let _ = ws
                            .send(Message::Text(
                                json!({
                                    "type": "response.output_text.delta",
                                    "response_id": resp_id,
                                    "delta": format!("leaked_{leak_idx} ")
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                    }
                } else {
                    if !plan.visible_chunks.is_empty() {
                        let full: String = plan.visible_chunks.concat();
                        history.push(json!({ "role": "assistant", "content": full }));
                    }
                    let _ = ws
                        .send(Message::Text(
                            json!({
                                "type": "response.done",
                                "response": { "id": resp_id, "status": "completed" }
                            })
                            .to_string()
                            .into(),
                        ))
                        .await;
                }
            }
            _ => {}
        }
    }
}

async fn poll_cancel_from_ws(
    ws: &mut tokio_tungstenite::WebSocketStream<TcpStream>,
    wait_ms: u64,
) -> bool {
    let wait = Duration::from_millis(wait_ms.max(1));
    match tokio::time::timeout(wait, ws.next()).await {
        Ok(Some(Ok(Message::Text(txt)))) => {
            if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                return v.get("type").and_then(|t| t.as_str()) == Some("response.cancel");
            }
            false
        }
        Ok(Some(Ok(Message::Close(_)))) | Ok(None) => true,
        _ => false,
    }
}

async fn is_ws_upgrade_request(stream: &TcpStream) -> bool {
    let mut buf = [0u8; 1024];
    match tokio::time::timeout(Duration::from_millis(200), stream.peek(&mut buf)).await {
        Ok(Ok(n)) if n > 0 => {
            let head = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
            head.contains("upgrade: websocket")
        }
        _ => false,
    }
}

pub async fn start_mock_engine(config: MockEngineConfig) -> Result<MockEngineHandle> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("failed to bind local mock engine listener")?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");
    let state = Arc::new(MockState {
        config,
        request_counter: AtomicUsize::new(0),
    });

    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _peer)) = accepted else {
                        break;
                    };
                    let st = Arc::clone(&state);
                    tokio::spawn(async move {
                        let _ = stream.set_nodelay(true);
                        if st.config.ws_enabled && is_ws_upgrade_request(&stream).await {
                            handle_ws_connection(stream, st).await;
                        } else {
                            let io = TokioIo::new(stream);
                            let svc = service_fn(move |req| handle_http_request(req, Arc::clone(&st)));
                            let _ = http1::Builder::new().serve_connection(io, svc).await;
                        }
                    });
                }
            }
        }
    });

    Ok(MockEngineHandle {
        addr,
        base_url,
        shutdown_tx: Some(shutdown_tx),
    })
}
