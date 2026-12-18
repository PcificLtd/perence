use std::path::Path;

use nemochunk_nano_pb6000::cpu_ref::{
    CauchySubspaceIndex, GpuSamplingConfig, cpu_gpu_sample_topp_minp_ref,
    cpu_lmhead_fp8_cauchy_exact_ref, wide_residual_read, wide_residual_write,
};
use nemochunk_nano_pb6000::live_gpu_ffi::{
    MistralStreamChunk, MistralV15OutputParser, StopStringFilter, Utf8StreamDecoder,
    VisionImageSpan, extract_openai_image_urls, hash_tenant_prefix,
    render_multimodal_tokens_mistral_v15, render_openai_messages_mistral_v15,
    rolling_tenant_prefix_hashes_64,
};
use nemochunk_nano_pb6000::long_context_watchdog::{LiveLoopGuard, LoopAction};
use nemochunk_nano_pb6000::model_config::{
    ARGS_TOKEN_ID, CALL_ID_TOKEN_ID, EOS_TOKEN_ID, KvCacheDType, MISTRAL_RECOMMENDED_MIN_P,
    MISTRAL_RECOMMENDED_TEMPERATURE, MISTRAL_RECOMMENDED_TOP_P, ReasoningEffort,
    SYSTEM_PROMPT_END_ID, SYSTEM_PROMPT_START_ID, THINK_END_TOKEN_ID, THINK_START_TOKEN_ID,
    TOOL_CALLS_TOKEN_ID, TOOL_RESULTS_END_ID, TOOL_RESULTS_START_ID,
};
use nemochunk_nano_pb6000::ncbin_loader::TekkenTokenizer;
use nemochunk_nano_pb6000::server::{ServerConfig, build_router_and_handle_http, run_server};
use nemochunk_nano_pb6000::vram_planner::{
    ContextPreset, Pro6000VramRequest, gdp_state_bytes_per_slot, plan_pro6000_vram,
};
use nemochunk_nano_pb6000::ws_wire::{WsOpcode, decode_client_frame};
use nemochunk_nano_pb6000::PRO6000_TOTAL_VRAM_BYTES;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn tiny_test_tokenizer() -> TekkenTokenizer {
    let vocab: Vec<serde_json::Value> = (0u8..128)
        .map(|b| {
            use base64::Engine as _;
            json!({
                "rank": b as usize,
                "token_bytes": base64::engine::general_purpose::STANDARD.encode([b]),
            })
        })
        .collect();
    let doc = json!({
        "config": {
            "pattern": "[^\\s]+",
            "default_num_special_tokens": 1000,
            "default_vocab_size": 1128
        },
        "vocab": vocab,
        "special_tokens": []
    });
    TekkenTokenizer::from_json_str(&doc.to_string()).unwrap()
}

#[test]
fn tdd_vram_plan_and_mistral_official_sampling_defaults() {
    assert!((MISTRAL_RECOMMENDED_TEMPERATURE - 1.0).abs() < 1e-6);
    assert!((MISTRAL_RECOMMENDED_TOP_P - 1.0).abs() < 1e-6);
    assert!((MISTRAL_RECOMMENDED_MIN_P - 0.005).abs() < 1e-6);

    let gdp_slot = gdp_state_bytes_per_slot();
    assert_eq!(gdp_slot, 32 * (24 * 128 * 64 * 4 + 3 * 16_896 * 2));

    let plan = plan_pro6000_vram(Pro6000VramRequest {
        total_vram_bytes: PRO6000_TOTAL_VRAM_BYTES,
        model_weights_bytes: 54 * 1024 * 1024 * 1024,
        max_seq_len: ContextPreset::Ctx1M.tokens(),
        max_concurrent_slots: 64,
        kv_dtype: KvCacheDType::Fp8E4M3,
        enable_mtp: true,
        enable_vision: true,
    })
    .unwrap();
    assert!(plan.unified_paged_kv_only);
    assert_eq!(plan.duplicate_single_stream_kv_bytes, 0);
    assert_eq!(plan.dsa_covered_tokens, 1_048_576);
}

#[test]
fn tdd_streaming_utf8_stop_strings_top_p_and_tenant_isolation() {
    let mut dec = Utf8StreamDecoder::default();
    assert_eq!(dec.push_bytes(&[0xF0, 0x9F]), "");
    assert_eq!(dec.push_bytes(&[0x98, 0x80]), "😀");
    assert_eq!(dec.push_bytes(&[0xE4]), "");
    assert_eq!(dec.push_bytes(&[0xB8]), "");
    assert_eq!(dec.push_bytes(&[0xAD]), "中");

    let mut filter = StopStringFilter::new(vec!["STOP!".to_string()]);
    let (e1, s1) = filter.push("Hello ST");
    assert!(!s1);
    assert_eq!(e1, "Hell");
    let (e2, s2) = filter.push("OP! trailing");
    assert!(s2);
    assert_eq!(e2, "o ");
    assert!(filter.is_triggered());
    assert_eq!(filter.flush(), "");

    let mut parser = MistralV15OutputParser::new();
    assert_eq!(parser.push_token(THINK_START_TOKEN_ID, ""), MistralStreamChunk::None);
    assert_eq!(
        parser.push_token(1200, "plan"),
        MistralStreamChunk::Reasoning("plan".to_string())
    );
    assert_eq!(parser.push_token(THINK_END_TOKEN_ID, ""), MistralStreamChunk::None);
    assert_eq!(
        parser.push_token(1201, "answer"),
        MistralStreamChunk::Content("answer".to_string())
    );
    parser.mark_stopped();
    let parsed = parser.finish();
    assert_eq!(parsed.finish_reason, "stop");
    assert_eq!(parsed.reasoning_tokens, 1);
    assert_ne!(EOS_TOKEN_ID, 0);

    let mut logits = vec![-100.0f32; 256];
    logits[5] = 0.0;
    logits[150] = (0.85f32 / 0.15f32).ln();
    for seed in 0..32u64 {
        let tok = cpu_gpu_sample_topp_minp_ref(
            &logits,
            GpuSamplingConfig {
                temperature: 1.0,
                top_p: 0.80,
                min_p: 0.005,
                seed,
            },
        );
        assert_eq!(tok, 150);
    }

    let toks = vec![1u32, 17, 1000, 1001, 18, 3, 1002, 4];
    assert_ne!(
        hash_tenant_prefix("tenant-a", &toks),
        hash_tenant_prefix("tenant-b", &toks)
    );
    let long_toks: Vec<u32> = (0..192u32).map(|i| i + 100).collect();
    let rolling = rolling_tenant_prefix_hashes_64("tenant-x", &long_toks);
    assert_eq!(rolling.len(), 3);
    for (len, h) in rolling {
        assert_eq!(h, hash_tenant_prefix("tenant-x", &long_toks[..len]));
    }

    let bad_rsv = [0xC1u8, 0x80, 0, 0, 0, 0];
    assert!(decode_client_frame(&bad_rsv).is_err());

    let mut huge_hdr = vec![0x81u8, 0xFF];
    huge_hdr.extend_from_slice(&(32u64 * 1024 * 1024).to_be_bytes());
    huge_hdr.extend_from_slice(&[0u8; 4]);
    assert!(decode_client_frame(&huge_hdr).is_err());
}

#[test]
fn tdd_exact_wide_residual_and_cauchy_math() {
    let streams = vec![
        vec![1.0f32, -2.0, 0.5, 4.0],
        vec![-0.5, 1.5, 2.0, -1.0],
        vec![0.25, 0.75, -1.25, 3.0],
    ];
    let read_logits = [0.2f32, -0.4, 0.8];
    let write_logits = [-0.1f32, 0.6, 0.3];
    let retention_logits = [0.5f32, 0.2, -0.3];
    let h = wide_residual_read(&streams, &read_logits);
    let mut out = streams;
    wide_residual_write(&mut out, &h, &write_logits, &retention_logits, 0.2);
    assert_eq!(out[0].len(), 4);

    let vocab = 128;
    let dim = 64;
    let mut x = vec![0.0f32; dim];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i as f32) * 0.37).sin();
    }
    let mut w = vec![0.0f32; vocab * dim];
    for r in 0..vocab {
        for c in 0..dim {
            w[r * dim + c] = if r == 7 {
                x[c] * 2.5
            } else {
                (((r * 17 + c * 11) % 29) as f32 - 14.0) * 0.04
            };
        }
    }
    let idx = CauchySubspaceIndex::build_from_fp8_ue8m0_weights(&w, vocab, dim, 4);
    let res = cpu_lmhead_fp8_cauchy_exact_ref(&x, &w, &idx, 8);
    assert_eq!(res.best_token, 7);
    assert!(res.rows_pruned > 0);
}

#[test]
fn tdd_multimodal_pixtral_vision_and_assistant_history() {
    let tok = tiny_test_tokenizer();
    let msgs = vec![
        json!({
            "role": "system",
            "content": [
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,IGNORED" } },
                { "type": "text", "text": "You are helpful." }
            ]
        }),
        json!({
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAA" } },
                { "type": "text", "text": "Inspect image" }
            ]
        }),
        json!({
            "role": "assistant",
            "reasoning_content": "I see a red box",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": { "name": "log_color", "arguments": "{\"color\":\"red\"}" }
            }]
        }),
        json!({ "role": "tool", "tool_call_id": "call_1", "content": "logged" }),
    ];
    let urls = extract_openai_image_urls(&msgs);
    assert_eq!(urls, vec!["data:image/png;base64,AAA".to_string()]);
    let (ids, img_pos) = render_multimodal_tokens_mistral_v15(
        &tok,
        &msgs,
        None,
        ReasoningEffort::High,
        &[VisionImageSpan { merged_h: 2, merged_w: 2 }],
    );
    assert_eq!(img_pos.len(), 4);
    assert!(ids.contains(&THINK_START_TOKEN_ID));
    assert!(ids.contains(&THINK_END_TOKEN_ID));
    assert!(ids.contains(&TOOL_CALLS_TOKEN_ID));
}

#[tokio::test]
async fn tdd_standard_http_and_realtime_ws_pipelined_frames() {
    let cfg = ServerConfig::tiny_test();
    let ping = build_router_and_handle_http(&cfg, "GET /ping HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    assert!(ping.starts_with("HTTP/1.1 200 OK"));

    let health = build_router_and_handle_http(&cfg, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let body = health.split("\r\n\r\n").nth(1).unwrap();
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    assert!(v["max_seq_len"].as_u64().unwrap() >= 4096);
    assert!(v["max_concurrent_slots"].as_u64().unwrap() >= 1);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let mut srv_cfg = ServerConfig::tiny_test();
    srv_cfg.host = "127.0.0.1".to_string();
    srv_cfg.port = port;
    let handle = tokio::spawn(async move {
        let _ = run_server(srv_cfg).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;

    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let req = format!(
        "GET /v1/realtime?model=NemoChonk-Nano-5-NVFP4 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut hdr_buf = vec![0u8; 4096];
    let n = stream.read(&mut hdr_buf).await.unwrap();
    let hdr_str = String::from_utf8_lossy(&hdr_buf[..n]);
    assert!(hdr_str.contains("101 Switching Protocols"));

    let mask_frame = |text: &str| -> Vec<u8> {
        let payload = text.as_bytes();
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        let mut out = vec![0x81u8];
        if payload.len() < 126 {
            out.push(0x80 | (payload.len() as u8));
        } else {
            out.push(0x80 | 126);
            out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        }
        out.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            out.push(b ^ mask[i & 3]);
        }
        out
    };
    let mut coalesced = Vec::new();
    coalesced.extend(mask_frame(&json!({"type": "session.update", "session": {"instructions": "Be concise."}}).to_string()));
    coalesced.extend(mask_frame(&json!({"type": "input_text.delta", "delta": "Hello world"}).to_string()));
    coalesced.extend(mask_frame(&json!({"type": "response.create", "response": {"max_output_tokens": 8}}).to_string()));
    stream.write_all(&coalesced).await.unwrap();

    let mut received = Vec::<serde_json::Value>::new();
    let mut raw = Vec::<u8>::new();
    if let Some(pos) = hdr_buf[..n].windows(4).position(|w| w == b"\r\n\r\n") {
        raw.extend_from_slice(&hdr_buf[pos + 4..n]);
    }
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        while let Ok((f, used)) = decode_client_frame(&raw) {
            raw.drain(..used);
            if f.opcode == WsOpcode::Text
                && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&f.payload)
            {
                received.push(v);
            }
        }
        if received.iter().any(|v| v["type"] == "response.done") || tokio::time::Instant::now() >= deadline {
            break;
        }
        let mut tmp = [0u8; 4096];
        match tokio::time::timeout(std::time::Duration::from_millis(200), stream.read(&mut tmp)).await {
            Ok(Ok(k)) if k > 0 => raw.extend_from_slice(&tmp[..k]),
            _ => break,
        }
    }
    let types: Vec<&str> = received.iter().filter_map(|v| v["type"].as_str()).collect();
    assert!(types.contains(&"session.created"), "got {types:?}");
    assert!(types.contains(&"session.updated"), "got {types:?}");
    assert!(types.contains(&"response.created"), "got {types:?}");
    assert!(types.contains(&"response.done"), "got {types:?}");
    handle.abort();
}

#[test]
fn tdd_pure_sm120a_zero_dead_code_and_pixtral_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu")).unwrap();
    let sm_cu = std::fs::read_to_string(manifest.join("kernels/sm120a/nemochonk_pro6000_sm120a.cu")).unwrap();
    let vis_py = std::fs::read_to_string(manifest.join("scripts/vision_encoder_worker.py")).unwrap();

    for src in [&live_cu, &sm_cu] {
        let lower = src.to_ascii_lowercase();
        assert!(!lower.contains("sm_121") && !lower.contains("gb10"));
    }
    for sym in [
        "launch_pdl",
        "pro6000_gemm_w4a16_reg_bn_sm120a",
        "pro6000_gemm_w4a16_tc8_splitk4_sm120a",
        "pro6000_gemm_w4a16_tc16_sm120a",
        "pro6000_quant_fp16_to_nvfp4_kernel",
        "pro6000_gemm_w4a4_nvfp4_tc_sm120a",
        "pro6000_moe_grouped_w2_reg6_sm120a",
        "cublasLtMatmul",
        "pro6000_quant_fp16_to_nvfp4_swz_kernel",
        "swz128",
        "mtp_accept_hist6",
        "pro6000_dsa_indexer_score_batched_f16_kernel",
        "pro6000_dsa_topk2048_f16_kernel",
        "pro6000_dsa_topk_f16_hist_pass_kernel",
        "pro6000_dsa_topk_f16_select_bin_kernel",
        "pro6000_dsa_topk_f16_scatter_gt_kernel",
        "pro6000_dsa_topk_f16_scatter_eq_kernel",
        "pro6000_argmax_f32_stage1_kernel",
        "pro6000_gemm_bf16_tc_sm120a",
        "pro6000_gdp_conv1d_prefill_parallel_kernel",
        "pro6000_moe_router_topk10_parallel_sm120a",
        "pro6000_moe_group_gpu_kernel",
        "pro6000_gdp_fused_conv_prep_h3_norm_c1_kernel",
        "pro6000_gdp_conv1d_shift_c1_kernel",
        "pro6000_dsa_mqa_c1_short_fp8_kernel",
        "pro6000_gdp_h3_batch_decode_kernel",
        "pro6000_dsa_mqa_flash_decode_fp8_kernel",
        "pro6000_dsa_mqa_flash_prefill_fp8_kernel",
        "pro6000_lmhead_exact_fp8_fp32acc_sm120a",
        "pro6000_sample_exact_fp32_parallel_kernel",
        "pro6000_engine_is_poisoned",
        "cudaStreamBeginCapture",
        "pro6000_engine_release_slot",
        "pro6000_engine_prefill_chunk",
        "pro6000_engine_decode_mtp_step",
        "pro6000_engine_decode_batch_step",
        "pro6000_engine_prefill_with_embeds",
        "pro6000_engine_clear_prefix_cache",
        "refresh_mtp_kv_c1_on",
        "mtp_accept_hist",
    ] {
        assert!(live_cu.contains(sym), "missing live CUDA symbol {sym}");
    }
    assert!(!live_cu.contains("pro6000_moe_grouped_w2_reg4_sm120a"));
    assert!(!live_cu.contains("pro6000_dsa_indexer_score_batched_kernel"));
    assert!(!live_cu.contains("pro6000_dsa_topk2048_parallel_kernel"));
    assert!(!live_cu.contains("pro6000_dsa_mqa_fused16_splitkv_fp8_kernel"));
    assert!(!live_cu.contains("pro6000_dsa_topk2048_gpu_kernel"));
    assert!(!live_cu.contains("pro6000_lmhead_nvfp4_ub_pass1_c1_sm120a"));
    assert!(!live_cu.contains("pro6000_lmhead_compact_ub_cands_kernel"));
    assert!(!live_cu.contains("pro6000_lmhead_verify_fp8_cands_kernel"));
    assert!(!live_cu.contains("pro6000_sample_verified_parallel_kernel"));
    assert!(!live_cu.contains("h_page_id_pinned"));

    assert!(!sm_cu.contains("nemochonk_mxf4nvf4_gemm_prefill_sm120a"));
    for sym in [
        "nemochonk_wide_res_read_rmsnorm_gemv_nvfp4_sm120a",
        "nemochonk_gemv_nvfp4_wide_write_bf16_sm120a",
        "nemochonk_moe_prologue_dual_input_sm120a",
        "nemochonk_moe_epilogue_reduce10_latent_up_wide_write_sm120a",
        "nemochonk_gemv_nvfp4_k1536_onorm_wide_write_bf16_sm120a",
        "nemochonk_moe_w1_c1_sm120a",
        "nemochonk_moe_w2_c1_sm120a",
    ] {
        assert!(sm_cu.contains(sym), "missing fused sm_120a kernel {sym}");
    }

    assert!(vis_py.contains("F.unfold"));
    assert!(vis_py.contains("encoder.warmup()"));
    assert!(vis_py.contains("PIXTRAL_VISION_READY:"));
    assert!(vis_py.contains("is_private"));
    assert!(vis_py.contains("_NoRedirectHandler"));
    assert!(vis_py.contains("exif_transpose"));
    assert!(vis_py.contains("MAX_DOWNLOAD_BYTES"));
    assert!(vis_py.contains("MAX_DECODED_PIXELS"));
}

#[test]
fn tdd_unique_tool_call_ids_and_live_loop_guard() {
    let mut p1 = MistralV15OutputParser::new();
    assert_eq!(p1.push_token(TOOL_CALLS_TOKEN_ID, ""), MistralStreamChunk::None);
    assert_eq!(p1.push_token(1200, "read"), MistralStreamChunk::None);
    let id1 = match p1.push_token(ARGS_TOKEN_ID, "") {
        MistralStreamChunk::ToolCallStart { id, name, .. } => {
            assert_eq!(name, "read");
            id
        }
        other => panic!("expected ToolCallStart, got {other:?}"),
    };
    assert_eq!(p1.push_token(ARGS_TOKEN_ID, ""), MistralStreamChunk::None);
    assert_eq!(
        p1.push_token(1201, r#"{"path":"a"}"#),
        MistralStreamChunk::ToolCallArgsDelta {
            index: 0,
            delta: r#"{"path":"a"}"#.to_string(),
        }
    );
    let out1 = p1.finish();
    assert_eq!(out1.tool_calls.len(), 1);
    assert_eq!(out1.tool_calls[0].id, id1);

    let mut p2 = MistralV15OutputParser::new();
    assert_eq!(p2.push_token(TOOL_CALLS_TOKEN_ID, ""), MistralStreamChunk::None);
    assert_eq!(p2.push_token(1200, "write"), MistralStreamChunk::None);
    let id2 = match p2.push_token(ARGS_TOKEN_ID, "") {
        MistralStreamChunk::ToolCallStart { id, name, .. } => {
            assert_eq!(name, "write");
            id
        }
        other => panic!("expected ToolCallStart, got {other:?}"),
    };
    let out2 = p2.finish();
    assert_eq!(out2.tool_calls.len(), 1);
    assert_eq!(out2.tool_calls[0].id, id2);
    assert_ne!(id1, id2);

    let mut guard = LiveLoopGuard::new();
    for tok in 1000..1120u32 {
        assert_eq!(guard.push(tok), LoopAction::Continue);
    }
    for _ in 0..16 {
        assert_eq!(guard.push(2000), LoopAction::Continue);
    }

    let mut periodic_guard = LiveLoopGuard::new();
    let cycle: Vec<u32> = (3000..3020u32).collect();
    let mut saw_soft = false;
    let mut saw_hard = false;
    for _ in 0..6 {
        for &t in &cycle {
            match periodic_guard.push(t) {
                LoopAction::Continue => {}
                LoopAction::SoftBreak => saw_soft = true,
                LoopAction::HardStop => saw_hard = true,
            }
        }
    }
    assert!(saw_soft);
    assert!(saw_hard);

    let mut stutter_guard = LiveLoopGuard::new();
    let mut stutter_soft = false;
    let mut stutter_hard = false;
    for _ in 0..52 {
        match stutter_guard.push(4242) {
            LoopAction::Continue => {}
            LoopAction::SoftBreak => stutter_soft = true,
            LoopAction::HardStop => stutter_hard = true,
        }
    }
    assert!(stutter_soft);
    assert!(stutter_hard);
}

#[test]
fn tdd_official_mistral_v15_tool_encoding_no_call_id_or_tool_content() {
    let tok = tiny_test_tokenizer();
    let msgs = vec![
        json!({ "role": "system", "content": "Be helpful." }),
        json!({ "role": "user", "content": "Check pwd" }),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_nc_99999_1_0",
                "type": "function",
                "function": { "name": "bash", "arguments": "{\"cmd\":\"pwd\"}" }
            }]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "call_nc_99999_1_0",
            "content": "/tmp/ok"
        }),
        json!({ "role": "developer", "content": "Reminder" }),
    ];
    let ids = render_openai_messages_mistral_v15(&tok, &msgs, None, ReasoningEffort::High, false);
    assert!(ids.contains(&TOOL_CALLS_TOKEN_ID));
    assert!(ids.contains(&ARGS_TOKEN_ID));
    assert!(ids.contains(&TOOL_RESULTS_START_ID));
    assert!(ids.contains(&TOOL_RESULTS_END_ID));
    assert!(!ids.contains(&CALL_ID_TOKEN_ID));
    assert!(!ids.contains(&19u32));
    let call_id_toks = tok.encode("call_nc_99999_1_0");
    assert!(!ids.windows(call_id_toks.len()).any(|w| w == call_id_toks.as_slice()));
    let sys_starts = ids.iter().filter(|&&t| t == SYSTEM_PROMPT_START_ID).count();
    let sys_ends = ids.iter().filter(|&&t| t == SYSTEM_PROMPT_END_ID).count();
    assert_eq!(sys_starts, 2);
    assert_eq!(sys_ends, 2);

    let (mm_ids, _) = render_multimodal_tokens_mistral_v15(
        &tok,
        &msgs,
        None,
        ReasoningEffort::High,
        &[],
    );
    assert_eq!(mm_ids, ids);

    let mm_msgs = vec![
        json!({
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAA" } },
                { "type": "text", "text": "Inspect" }
            ]
        }),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_nc_888_1_0",
                "type": "function",
                "function": { "name": "bash", "arguments": "{}" }
            }]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "call_nc_888_1_0",
            "content": "done"
        }),
    ];
    let (mm_vis_ids, _) = render_multimodal_tokens_mistral_v15(
        &tok,
        &mm_msgs,
        None,
        ReasoningEffort::High,
        &[VisionImageSpan { merged_h: 1, merged_w: 1 }],
    );
    assert!(!mm_vis_ids.contains(&CALL_ID_TOKEN_ID));
    assert!(!mm_vis_ids.contains(&19u32));

    let tools_a = vec![json!({
        "type": "function",
        "function": { "name": "bash", "description": "run", "parameters": { "b": 2, "a": 1 } }
    })];
    let tools_b = vec![json!({
        "function": { "parameters": { "a": 1, "b": 2 }, "description": "run", "name": "bash" },
        "type": "function"
    })];
    let simple = vec![json!({ "role": "user", "content": "hi" })];
    assert_eq!(
        render_openai_messages_mistral_v15(&tok, &simple, Some(&tools_a), ReasoningEffort::High, false),
        render_openai_messages_mistral_v15(&tok, &simple, Some(&tools_b), ReasoningEffort::High, false),
    );

    let obj_arg_msgs = vec![
        json!({ "role": "user", "content": "hi" }),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_obj",
                "type": "function",
                "function": { "name": "read", "arguments": { "z": 1, "a": 2 } }
            }]
        }),
    ];
    let obj_ids = render_openai_messages_mistral_v15(&tok, &obj_arg_msgs, None, ReasoningEffort::High, false);
    let expected_arg = tok.encode(r#"{"a":2,"z":1}"#);
    assert!(obj_ids.windows(expected_arg.len()).any(|w| w == expected_arg.as_slice()));

    let long_run = "a".repeat(2000);
    let encoded_long = tok.encode(&long_run);
    assert_eq!(tok.decode(&encoded_long), long_run);
}

#[test]
fn test_rolling_prefix_hashes_vision_isolation_and_reuse() {
    use nemochunk_nano_pb6000::live_gpu_ffi::{
        rolling_tenant_prefix_hashes_64, rolling_tenant_prefix_hashes_64_vision,
    };

    let mut turn1: Vec<u32> = (100..228).collect();
    turn1[80] = 10;
    turn1[81] = 10;
    let mut turn2 = turn1.clone();
    turn2.extend(300..428);

    let plain = rolling_tenant_prefix_hashes_64("tenant-a", &turn1);
    let no_img = rolling_tenant_prefix_hashes_64_vision("tenant-a", &turn1, &[], &[]);
    assert_eq!(plain.len(), no_img.len());
    for ((l1, h1), (l2, h2, vd)) in plain.iter().zip(no_img.iter()) {
        assert_eq!(l1, l2);
        assert_eq!(h1, h2);
        assert_eq!(*vd, 0);
    }

    let img_pos = vec![80usize, 81usize];
    let img_a: Vec<u16> = vec![0x3c00; 2 * 3072];
    let img_b: Vec<u16> = vec![0x4000; 2 * 3072];

    let r_t1_a = rolling_tenant_prefix_hashes_64_vision("tenant-a", &turn1, &img_pos, &img_a);
    let r_t2_a = rolling_tenant_prefix_hashes_64_vision("tenant-a", &turn2, &img_pos, &img_a);
    let r_t1_b = rolling_tenant_prefix_hashes_64_vision("tenant-a", &turn1, &img_pos, &img_b);

    assert_eq!(r_t1_a[0], r_t1_b[0]);
    assert_eq!(r_t1_a[0].2, 0);
    assert_eq!(r_t1_a[1], r_t2_a[1]);
    assert_ne!(r_t1_a[1].2, 0);
    assert_ne!(r_t1_a[1].1, r_t1_b[1].1);
    assert_ne!(r_t1_a[1].2, r_t1_b[1].2);
    assert_ne!(r_t1_a[1].1, plain[1].1);
}

#[test]
fn test_vision_embed_lru_cache_hits_and_evicts() {
    use nemochunk_nano_pb6000::live_gpu_ffi::{
        EncodedVisionImage, VisionEmbedLruCache, VisionImageSpan,
    };

    let mut cache = VisionEmbedLruCache::new(2);
    let mk = |tag: u16| EncodedVisionImage {
        span: VisionImageSpan {
            merged_h: 2,
            merged_w: 2,
        },
        embeds_bf16_u16: vec![tag; 4],
    };

    assert!(cache.get("data:image/png;base64,AAA").is_none());
    cache.insert("data:image/png;base64,AAA", mk(1));
    cache.insert("data:image/png;base64,BBB", mk(2));
    assert_eq!(
        cache.get("data:image/png;base64,AAA").unwrap().embeds_bf16_u16[0],
        1
    );
    cache.insert("data:image/png;base64,CCC", mk(3));
    assert!(cache.get("data:image/png;base64,BBB").is_none());
    assert_eq!(
        cache.get("data:image/png;base64,AAA").unwrap().embeds_bf16_u16[0],
        1
    );
    assert_eq!(
        cache.get("data:image/png;base64,CCC").unwrap().embeds_bf16_u16[0],
        3
    );
}

#[test]
fn tdd_adaptive_prefill_scheduler_and_tc_indexer_symbol() {
    use nemochunk_nano_pb6000::live_gpu_ffi::{
        adaptive_prefill_chunk_cap, adaptive_prefill_chunk_cap_at_pos,
        adaptive_prefill_tick_budget,
    };

    assert_eq!(adaptive_prefill_chunk_cap(0, 27_400), 4096);
    assert_eq!(adaptive_prefill_chunk_cap(0, 2048), 2048);
    assert_eq!(adaptive_prefill_chunk_cap(0, 1024), 1024);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 27_400, 0), 4096);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 27_400, 185_904), 4096);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 27_400, 185_905), 2048);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 27_400, 377_952), 2048);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 27_400, 377_953), 1024);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 27_400, 758_976), 1024);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 27_400, 758_977), 512);
    assert_eq!(adaptive_prefill_tick_budget(0, 4096), 8192);
    assert_eq!(adaptive_prefill_tick_budget(0, 2048), 8192);
    assert_eq!(adaptive_prefill_tick_budget(0, 1024), 8192);
    assert_eq!(adaptive_prefill_chunk_cap(1, 27_400), 512);
    assert_eq!(adaptive_prefill_chunk_cap(2, 2048), 512);
    assert_eq!(adaptive_prefill_chunk_cap(2, 1024), 256);
    assert_eq!(adaptive_prefill_chunk_cap(6, 16_384), 256);
    assert_eq!(adaptive_prefill_chunk_cap(12, 16_384), 128);
    assert_eq!(adaptive_prefill_tick_budget(12, 128), 128);

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();
    assert!(live_cu.contains("pro6000_dsa_indexer_score_tc_prefill_kernel"));
}

#[test]
fn tdd_prefix_cache_mode_and_zerocopy_invariants() {
    use nemochunk_nano_pb6000::live_gpu_ffi::{
        PrefixCacheMode, adaptive_prefill_tick_budget_at_pos,
    };

    assert_eq!(PrefixCacheMode::default(), PrefixCacheMode::Gpu);
    assert_eq!(PrefixCacheMode::parse_str("gpu"), Some(PrefixCacheMode::Gpu));
    assert_eq!(
        PrefixCacheMode::parse_str("ZEROCOPY"),
        Some(PrefixCacheMode::Gpu)
    );
    assert_eq!(
        PrefixCacheMode::parse_str("host"),
        Some(PrefixCacheMode::Host)
    );
    assert_eq!(PrefixCacheMode::parse_str("off"), Some(PrefixCacheMode::Off));
    assert_eq!(
        PrefixCacheMode::parse_str("none"),
        Some(PrefixCacheMode::Off)
    );
    assert_eq!(
        PrefixCacheMode::parse_str("disabled"),
        Some(PrefixCacheMode::Off)
    );
    assert_eq!(PrefixCacheMode::parse_str("invalid"), None);
    assert_eq!(PrefixCacheMode::Gpu.as_str(), "gpu");
    assert_eq!(PrefixCacheMode::Host.as_str(), "host");
    assert_eq!(PrefixCacheMode::Off.as_str(), "off");
    assert_eq!(PrefixCacheMode::Gpu.to_ffi_i32(), 0);
    assert_eq!(PrefixCacheMode::Host.to_ffi_i32(), 1);
    assert_eq!(PrefixCacheMode::Off.to_ffi_i32(), 2);

    assert_eq!(adaptive_prefill_tick_budget_at_pos(0, 1024, 16_384), 8192);
    assert_eq!(adaptive_prefill_tick_budget_at_pos(0, 1024, 128_000), 2048);
    assert_eq!(adaptive_prefill_tick_budget_at_pos(0, 1024, 300_000), 1024);
    assert_eq!(adaptive_prefill_tick_budget_at_pos(4, 256, 300_000), 256);

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();
    assert!(live_cu.contains("pro6000_engine_set_prefix_cache_mode"));
    assert!(live_cu.contains("kv_page_active_refs"));
    assert!(live_cu.contains("kv_page_cache_refs"));
    assert!(live_cu.contains("evict_gpu_snapshots_locked"));
    assert!(live_cu.contains("kPfIdxScoresSlabBytes"));
    assert!(!live_cu.contains("alloc_pf_idx_scores"));
    assert!(!live_cu.contains("alloc_batch_idx_scores"));
    assert!(live_cu.contains("std::min(188, (pos0 + m_tok + 31) / 32)"));
}

#[tokio::test]
async fn tdd_health_exposes_prefix_cache_mode() {
    use nemochunk_nano_pb6000::live_gpu_ffi::PrefixCacheMode;

    let mut cfg = ServerConfig::tiny_test();
    assert_eq!(cfg.prefix_cache_mode, PrefixCacheMode::Gpu);
    let resp = build_router_and_handle_http(&cfg, "GET /health HTTP/1.1\r\n\r\n")
        .await
        .unwrap();
    assert!(resp.contains(r#""prefix_cache_mode":"gpu""#), "got: {resp}");

    cfg.prefix_cache_mode = PrefixCacheMode::Off;
    let resp_off = build_router_and_handle_http(&cfg, "GET /health HTTP/1.1\r\n\r\n")
        .await
        .unwrap();
    assert!(
        resp_off.contains(r#""prefix_cache_mode":"off""#),
        "got: {resp_off}"
    );
}

#[test]
fn tdd_green_ctx_async_dma_and_dynamic_chunk_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();
    let ffi_rs = std::fs::read_to_string(manifest.join("src/live_gpu_ffi.rs")).unwrap();
    let build_rs = std::fs::read_to_string(manifest.join("build.rs")).unwrap();

    assert!(build_rs.contains(r#"cargo:rustc-link-lib=dylib=cuda"#));
    assert!(build_rs.contains(r#"cargo:rustc-link-lib=dylib=cublasLt"#));

    for sym in [
        "kMaxChunkM = 4096",
        "kMaxMtpVerify = 6",
        "cuDeviceGetDevResource",
        "cuDevSmResourceSplitByCount",
        "cuDevResourceGenerateDesc",
        "cuGreenCtxCreate",
        "cuGreenCtxStreamCreate",
        "pro6000_engine_set_green_profile",
        "pro6000_engine_snapshot_prefix_on",
        "snap_stream",
        "d_snap_bounce",
        "ev_bounce_staged",
        "ev_bounce_done",
        "ready_ev",
        "d_c1_gout",
        "d_pf_logits_b",
        "pf_mu",
        "dec_mu",
        "meta_mu",
    ] {
        assert!(live_cu.contains(sym), "missing CUDA symbol {sym}");
    }
    assert!(!live_cu.contains("snapshot_gpu_sync"));
    assert!(!live_cu.contains("mtp_tail_kv_host"));
    assert!(!live_cu.contains("mtp_tail_ik_host"));
    assert!(!live_cu.contains("pro6000_moe_grouped_w1_tile8_sm120a"));
    assert!(!live_cu.contains("pro6000_moe_grouped_w2_tile8_sm120a"));
    assert!(!live_cu.contains("int pro6000_engine_snapshot_prefix("));

    for sym in [
        "pro6000_gemm_w4a4_128x128_nvfp4_tc_sm120a",
        "pro6000_moe_grouped_w1_db64_sm120a",
        "pro6000_moe_grouped_w2_db64_sm120a",
        "pro6000_gdp_wy_prep_bf16_kernel",
        "pro6000_gdp_wy_scan_bf16_v8_kernel",
        "d_pf_wy_chunks",
        "d_pf_wy_gend",
    ] {
        assert!(live_cu.contains(sym), "missing max-perf CUDA symbol {sym}");
    }

    assert!(ffi_rs.contains("GreenCtxSchedulerBank"));
    assert!(ffi_rs.contains("set_green_profile"));
    assert!(ffi_rs.contains("snapshot_prefix_on"));
    assert!(ffi_rs.contains("depth.clamp(0, 5)"));
    assert!(ffi_rs.contains("let mut out = [EOS_TOKEN_ID; 6];"));
    assert!(ffi_rs.contains("(emitted as usize).clamp(1, 6)"));
}

#[test]
fn tdd_universal_ws_prefix_warm_helpers_and_chunked_invariants() {
    use nemochunk_nano_pb6000::live_gpu_ffi::WarmPrefixAck;
    use nemochunk_nano_pb6000::server::{format_prefix_warmed_frame, parse_universal_warm_payload};

    let payload = json!({
        "type": "prefix.warm",
        "system": "You are a sharp coding assistant.",
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "prompt": "Check main.rs",
        "reasoning_effort": "none"
    });
    let (msgs, tools, eff) =
        parse_universal_warm_payload(&payload, ReasoningEffort::High).unwrap();
    assert_eq!(eff, ReasoningEffort::None);
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[1]["role"], "user");
    assert_eq!(tools.unwrap().len(), 1);

    let cache_alias = json!({
        "type": "cache.warm",
        "instructions": "Repo context here."
    });
    let (m2, _, eff2) =
        parse_universal_warm_payload(&cache_alias, ReasoningEffort::Low).unwrap();
    assert_eq!(eff2, ReasoningEffort::Low);
    assert_eq!(m2[0]["content"], "Repo context here.");

    assert!(parse_universal_warm_payload(&json!({"type": "other"}), ReasoningEffort::High).is_none());

    let frame = format_prefix_warmed_frame(&WarmPrefixAck {
        status: "cached",
        prefix_tokens: 1050,
        aligned_tokens: 1024,
        cached_tokens: 512,
        cache_hit: true,
        elapsed_ms: 12.5,
    });
    let v: serde_json::Value = serde_json::from_str(&frame).unwrap();
    assert_eq!(v["type"], "prefix.warmed");
    assert_eq!(v["status"], "cached");
    assert_eq!(v["aligned_tokens"], 1024);
    assert_eq!(v["cached_tokens"], 512);
    assert_eq!(v["cache_hit"], true);

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ffi_rs = std::fs::read_to_string(manifest.join("src/live_gpu_ffi.rs")).unwrap();
    let srv_rs = std::fs::read_to_string(manifest.join("src/server.rs")).unwrap();
    assert!(ffi_rs.contains("push_warm_dedup"));
    assert!(ffi_rs.contains("is_warm_only"));
    assert!(ffi_rs.contains("warm_prefix_with_ack"));
    assert!(ffi_rs.contains("let exact = engine.restore_prefix(slot, end_h, end_vd, &toks);"));
    assert!(srv_rs.contains("spawn_ws_warm_ack"));
    assert!(srv_rs.contains(r#""prefix.warm" | "cache.warm""#));
    assert!(!srv_rs.contains(".warm_prefix("));
}

#[test]
fn tdd_phase1_prefill_kernel_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();

    // 1. WY scan VT=8 ping-pong (33 KiB SMEM, 2-3 CTAs/SM on sm_120a, 8*24 = 192 CTAs, 4 warps/CTA) and drops v16.
    assert!(
        live_cu.contains("pro6000_gdp_wy_scan_bf16_v8_kernel"),
        "missing VT=8 WY scan kernel"
    );
    assert!(
        !live_cu.contains("pro6000_gdp_wy_scan_bf16_v16_kernel"),
        "dead v16 WY scan kernel should be removed"
    );
    assert!(
        !live_cu.contains("s_wk[2]") && live_cu.contains("issue_p1(") && live_cu.contains("issue_p2("),
        "WY scan VT=8 should use 33 KiB phase ping-pong SMEM to fit 2+ CTAs/SM inside sm_120a's 100 KiB limit"
    );
    assert!(
        live_cu.contains("dim3(8, 24, 1), dim3(128, 1, 1)"),
        "expected WY scan launch grid dim3(8, 24, 1) x 128 threads"
    );

    // 2. Vectorized quant_fp16x16_to_nvfp4 reused by swz kernel.
    let quant_start = live_cu.find("quant_fp16x16_to_nvfp4(").unwrap();
    let quant_slice = &live_cu[quant_start..quant_start + 1200];
    assert!(
        quant_slice.contains("uint4"),
        "quant_fp16x16_to_nvfp4 should use uint4 vectorized loads"
    );
    let swz_start = live_cu
        .find("pro6000_quant_fp16_to_nvfp4_swz_kernel(")
        .unwrap();
    let swz_slice = &live_cu[swz_start..swz_start + 1100];
    assert!(
        swz_slice.contains("quant_fp16x16_to_nvfp4("),
        "swz quant kernel should reuse quant_fp16x16_to_nvfp4"
    );

    // 3. Vectorized wide_write_chunk kernels with hoisted sigmoid & dim3(3, m_tok, 1) x 128.
    let ww_start = live_cu.find("pro6000_wide_write_chunk_kernel(").unwrap();
    let ww_slice = &live_cu[ww_start..ww_start + 2400];
    assert!(
        ww_slice.contains("uint4"),
        "wide_write_chunk kernels should use uint4 vectorized loads/stores"
    );
    assert!(
        !live_cu.contains("dim3(kDim / 256, m_tok, 1), dim3(256, 1, 1),\n                pro6000_wide_write_chunk_kernel")
            && !live_cu.contains("dim3(kDim / 256, m_tok, 1), dim3(256, 1, 1),\n                    pro6000_wide_write_chunk_kernel")
            && !live_cu.contains("dim3(kDim / 256, m_tok, 1), dim3(256, 1, 1),\n                    pro6000_add_wide_write_chunk_kernel")
            && !live_cu.contains("dim3(kDim / 256, bucket_b, 1), dim3(256, 1, 1),\n                        pro6000_wide_write_chunk_kernel"),
        "old 256-thread scalar wide_write launch grid should be replaced"
    );
    assert!(
        live_cu.contains("dim3(kDim / 1024, m_tok, 1), dim3(128, 1, 1)"),
        "expected wide_write launch grid dim3(kDim / 1024, m_tok, 1) x 128"
    );

    // 4. Alignment-safe uint4 vectorized topk2048_f16 passes.
    let tk_start = live_cu.find("pro6000_dsa_topk2048_f16_kernel(").unwrap();
    let tk_end = live_cu[tk_start..]
        .find("pro6000_dsa_topk_reset_kernel")
        .unwrap();
    let tk_slice = &live_cu[tk_start..tk_start + tk_end];
    assert!(
        tk_slice.contains("reinterpret_cast<const uint4*>")
            && tk_slice.matches("scores_u4[vi]").count() >= 3,
        "topk2048_f16 should use uint4 vectorized loads across histogram and gather passes"
    );

    // 5. Barrier-free warp-parallel gdp_prep_batched with uint2/float4.
    let gp_start = live_cu.find("pro6000_gdp_prep_batched_kernel(").unwrap();
    let gp_end = live_cu[gp_start..]
        .find("pro6000_gdp_group64_rmsnorm_batched_kernel")
        .unwrap();
    let gp_slice = &live_cu[gp_start..gp_start + gp_end];
    assert!(
        !gp_slice.contains("__syncthreads()"),
        "gdp_prep_batched should have zero __syncthreads()"
    );
    assert!(
        gp_slice.contains("float4") && gp_slice.contains("uint2"),
        "gdp_prep_batched should use uint2 BF16 loads and float4 FP32 stores"
    );
}

#[test]
fn tdd_phase2_decode_kernel_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();

    // 1. argmax_f32_stage1 always runs (no temp > 1e-5f early exit) so sample_exact skips scalar scan.
    let am_start = live_cu.find("pro6000_argmax_f32_stage1_kernel(").unwrap();
    let am_end = live_cu[am_start..]
        .find("pro6000_sample_exact_fp32_parallel_kernel")
        .unwrap();
    let am_slice = &live_cu[am_start..am_start + am_end];
    assert!(
        !am_slice.contains("if (temp > 1e-5f)"),
        "argmax_f32_stage1 should run for all temperatures"
    );

    // 2. sample_exact reuses argmax_p_val/idx for all temperatures and vectorizes T=1.0 top_p=1.0 sum-exp with float4.
    let sp_start = live_cu
        .find("pro6000_sample_exact_fp32_parallel_kernel(")
        .unwrap();
    let sp_slice = &live_cu[sp_start..sp_start + 5600];
    assert!(
        sp_slice.contains("const float4* fl4 = reinterpret_cast<const float4*>(fl);"),
        "sample_exact tp >= 0.9999f sum-exp loop should use float4 vectorized loads"
    );
    assert!(
        sp_slice.contains("if (argmax_p_val != nullptr && argmax_p_idx != nullptr)"),
        "sample_exact should reduce parallel stage1 argmax for all temperatures"
    );

    // 3. refresh_mtp_kv_locked uses mtp_refresh_graphs[5] (destroyed on engine destroy).
    assert!(
        live_cu.contains("cudaGraphExec_t mtp_refresh_graphs[5]"),
        "missing mtp_refresh_graphs[5] field"
    );
    assert!(
        live_cu.contains("cudaGraphExecDestroy(eng->mtp_refresh_graphs[d])"),
        "mtp_refresh_graphs must be destroyed in pro6000_engine_destroy"
    );
    assert!(
        live_cu.contains("h_mtp_ref_pinned"),
        "missing pinned host staging struct for mtp_refresh_graphs"
    );
}

#[test]
fn tdd_phase3_universal_cpu_ram_boot_invariants() {
    use nemochunk_nano_pb6000::live_gpu_ffi::{
        adaptive_token_cache_bytes, fast_hash_bytes_runtime,
    };
    use nemochunk_nano_pb6000::ncbin_loader::{TekkenTokenizer, adaptive_tokenize_workers};

    // 1. Adaptive CPU/RAM sizing works for weak 2-4 core / 8 GiB hosts and big 128-core / 2 TiB hosts.
    assert_eq!(adaptive_tokenize_workers(1024, 128), 1);
    assert_eq!(adaptive_tokenize_workers(128 * 1024, 2), 1);
    assert_eq!(adaptive_tokenize_workers(128 * 1024, 4), 2);
    assert_eq!(adaptive_tokenize_workers(256 * 1024, 256), 32);

    let gib = 1024u64 * 1024 * 1024;
    assert_eq!(adaptive_token_cache_bytes(4 * gib), 64 * 1024 * 1024);
    assert_eq!(adaptive_token_cache_bytes(32 * gib), 256 * 1024 * 1024);
    assert_eq!(adaptive_token_cache_bytes(2048 * gib), 2 * 1024 * 1024 * 1024);

    // 2. Runtime fast hash determinism & collision resistance on short and AVX2-sized buffers.
    let buf_a = vec![b'A'; 512];
    let mut buf_b = buf_a.clone();
    buf_b[511] = b'B';
    assert_eq!(fast_hash_bytes_runtime(&buf_a), fast_hash_bytes_runtime(&buf_a));
    assert_ne!(fast_hash_bytes_runtime(&buf_a), fast_hash_bytes_runtime(&buf_b));
    assert_ne!(fast_hash_bytes_runtime(b"hello"), fast_hash_bytes_runtime(b"hellp"));

    // 3. Contiguous vocab arena + zero-alloc BPE + parallel vs single-thread exact parity.
    use base64::Engine as _;
    let mut vocab = Vec::new();
    let mut rank = 0u32;
    for b in 0u8..=255u8 {
        vocab.push(json!({
            "rank": rank,
            "token_bytes": base64::engine::general_purpose::STANDARD.encode([b])
        }));
        rank += 1;
    }
    for s in [
        "th", "the", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or",
        " The", " quick", " brown", " fox", " jumps", " over", " lazy", " dog", "12", "34", "56",
        "\n\n", ". ",
    ] {
        vocab.push(json!({
            "rank": rank,
            "token_bytes": base64::engine::general_purpose::STANDARD.encode(s.as_bytes())
        }));
        rank += 1;
    }
    let tekken_json = json!({
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "default_vocab_size": 2000,
            "default_num_special_tokens": 1000
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>"},
            {"rank": 1, "token_str": "<s>"},
            {"rank": 2, "token_str": "</s>"}
        ]
    })
    .to_string();
    let tok = TekkenTokenizer::from_json_str(&tekken_json).unwrap();
    let sample = "The quick brown fox jumps over the lazy dog 123456.\n\n".repeat(1600);
    assert!(sample.len() > 64 * 1024);
    let single = tok.encode_single(&sample);
    let parallel = tok.encode(&sample);
    assert_eq!(single, parallel, "parallel tokenization must match single-threaded exactly");
    assert_eq!(tok.decode(&parallel), sample);

    // 4. Static invariants across loader, FFI, server, and CUDA engine.
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let loader_rs = std::fs::read_to_string(manifest.join("src/ncbin_loader.rs")).unwrap();
    let ffi_rs = std::fs::read_to_string(manifest.join("src/live_gpu_ffi.rs")).unwrap();
    let srv_rs = std::fs::read_to_string(manifest.join("src/server.rs")).unwrap();
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();

    assert!(loader_rs.contains("vocab_arena"));
    assert!(loader_rs.contains("adaptive_tokenize_workers"));
    assert!(loader_rs.contains("byte_ranks"));
    assert!(!loader_rs.contains("let mut parts: Vec<Vec<u8>>"));

    assert!(ffi_rs.contains("Arc<[u32]>"));
    assert!(ffi_rs.contains("RwLock<TokenChunkCache>"));
    assert!(ffi_rs.contains("precomputed_hashes"));
    assert!(ffi_rs.contains("decode_mtp_step_buf"));
    assert!(ffi_rs.contains("pin_current_thread_to_gpu_numa"));

    assert!(srv_rs.contains("staged_prefix_tokens"));
    assert!(srv_rs.contains("tokio::task::spawn_blocking"));
    assert!(srv_rs.contains("live_scheduler_metrics"));

    assert!(live_cu.contains("bool is_pinned = false;"));
    assert!(live_cu.contains("max_pinned_gpu_snaps"));
    assert!(live_cu.contains("TMPFS_MAGIC"));
    assert!(live_cu.contains("MADV_HUGEPAGE"));
    assert!(live_cu.contains("cudaHostRegister"));
    assert!(live_cu.contains("O_DIRECT"));
    assert!(live_cu.contains("PRO6000_BOOT_PROFILE:"));
    assert!(live_cu.contains("pro6000_engine_pin_current_thread_to_gpu_numa"));
}

#[test]
fn tdd_boot_ring_64thr_4buf_overlapped_malloc_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();

    assert!(
        live_cu.contains("std::min(64,"),
        "adaptive boot reader threads should scale up to 64 on high-core hosts"
    );
    assert!(
        live_cu.contains("stage_slots = "),
        "boot loader should adapt staging buffer count (2 vs 4) based on host RAM and cores"
    );
    assert!(
        live_cu.contains("stage_ms="),
        "boot profile should report staging buffer setup time separately"
    );
    assert!(
        live_cu.contains("std::thread alloc_thread"),
        "cudaMalloc should overlap concurrently with initial boot reads"
    );
    assert!(
        live_cu.contains("if (ring.state[old_s] == SLOT_DMA) ring.state[old_s] = SLOT_EMPTY;"),
        "boot ring reclaim must guard SLOT_DMA so SLOT_READY is never clobbered"
    );
}

#[test]
fn tdd_blackwell_batch_a_fp8x2_ldmatrix_redux_wideread_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();

    // 1. Hardware paired FP8 conversion replaces scalar clamps.
    assert!(
        live_cu.contains("__nv_cvt_float2_to_fp8x2("),
        "pack_fp8x2_f32 must use hardware cvt.rn.satfinite.e4m3x2.f32"
    );
    assert!(
        live_cu.contains("const uint16_t lo = pack_fp8x2_f32(v0, v1);")
            && live_cu.contains("const uint16_t hi = pack_fp8x2_f32(v2, v3);"),
        "pack_fp8x4_f32 must delegate to paired hardware FP8 conversion"
    );
    assert!(
        live_cu.contains("pack_fp8x2_f32(p0 * i0, p1 * i1)"),
        "dsa_mqa_flash_prefill_fp8 should pack p0/p1 via paired hardware FP8 conversion"
    );

    // 2. Native ldmatrix / ldmatrix.trans helpers wired into top 6 prefill TC kernels.
    assert!(
        live_cu.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"),
        "missing ldmatrix.m8n8.x4 helper"
    );
    assert!(
        live_cu.contains("ldmatrix.sync.aligned.m8n8.x2.shared.b16"),
        "missing ldmatrix.m8n8.x2 helper"
    );
    assert!(
        live_cu.contains("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16"),
        "missing ldmatrix.m8n8.x2.trans helper"
    );
    assert!(
        live_cu.matches("ldmatrix_m8n8_x4(").count() >= 10,
        "expected ldmatrix_m8n8_x4 wired across wy_prep, wy_scan, dsa_idx, dsa_mqa, and moe_db64"
    );
    assert!(
        live_cu.matches("ldmatrix_m8n8_x2_trans(").count() >= 3,
        "expected ldmatrix_m8n8_x2_trans wired for s_v and s_k transposes in wy_prep"
    );

    // 3. Hardware redux.sync helper + parallel moe_group_gpu scan (no serial 512 loop).
    assert!(
        live_cu.contains("redux.sync.add.u32"),
        "missing redux.sync.add.u32 helper"
    );
    let grp_start = live_cu.find("pro6000_moe_group_gpu_kernel(").unwrap();
    let grp_slice = &live_cu[grp_start..grp_start + 2200];
    assert!(
        !grp_slice.contains("for (int e = 0; e < 512; ++e)"),
        "moe_group_gpu_kernel must replace the serial 512-expert thread-0 loop with a parallel scan"
    );
    assert!(
        grp_slice.contains("__ballot_sync(") && grp_slice.contains("__popc("),
        "moe_group_gpu_kernel should use warp ballot + popc prefix scan"
    );

    // 4. wide_read_chunk_kernel vectorized with uint4 loads.
    let wr_start = live_cu.find("pro6000_wide_read_chunk_kernel(").unwrap();
    let wr_slice = &live_cu[wr_start..wr_start + 2600];
    assert!(
        wr_slice.contains("reinterpret_cast<const uint4*>")
            && wr_slice.contains("__shared__ __align__(16) float s_buf[kDim];"),
        "wide_read_chunk_kernel should vectorize stream reads with uint4 and 16B-align s_buf"
    );
}

#[test]
fn tdd_blackwell_batch_b_tma_mbarrier_and_cluster_multicast_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();
    let sm_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_sm120a.cu"),
    )
    .unwrap();

    // 1. Hardware TMA mbarrier fence + bulk 1D wired strictly for contiguous wy_scan DMA blocks.
    assert!(
        live_cu.contains("fence.proxy.async.shared::cta;"),
        "mbar_fence_init must emit fence.proxy.async.shared::cta before TMA uses mbarrier"
    );
    assert!(
        live_cu.matches("tma_load_bulk_1d(").count() >= 5,
        "expected tma_load_bulk_1d driving W, Qg, Kdec_T, and P in wy_scan_bf16_v8"
    );
    assert!(
        live_cu.matches("mbar_wait_parity(").count() >= 3,
        "expected mbar_wait_parity waiting on TMA completions in wy_scan_bf16_v8"
    );

    // 2. Scattered sparse gathers keep parallel 128-thread cp.async (never serialized tid==0 TMA).
    let mqa_s = live_cu.find("pro6000_dsa_mqa_flash_prefill_fp8_kernel(").unwrap();
    let mqa_slice = &live_cu[mqa_s..mqa_s + 7500];
    assert!(
        mqa_slice.contains("cp_async_16b_l2_256b(&s_kv[stage][kk][lane * 16]")
            && !mqa_slice.contains("tma_load_bulk_1d("),
        "dsa_mqa sparse gather must use parallel cp_async_16b_l2_256b instead of serialized tid==0 TMA"
    );
    assert!(
        mqa_slice.contains("uint8_t s_vt[256][32];") && mqa_slice.contains("__byte_perm("),
        "dsa_mqa should transpose s_vt[256][32] via __byte_perm into conflict-free uint32_t stores"
    );
    let idx_s = live_cu.find("pro6000_dsa_indexer_score_tc_prefill_kernel(").unwrap();
    let idx_slice = &live_cu[idx_s..idx_s + 3500];
    assert!(
        idx_slice.contains("cp_async_16b(&s_k_fp8[stage][k_sub][k_seg * 32]")
            && !idx_slice.contains("tma_load_bulk_1d("),
        "dsa_indexer sparse gather must use parallel cp_async_16b instead of serialized tid==0 TMA"
    );

    // 3. Replaced / unsupported dead code stays removed (no cluster multicast, no duplicate mbarrier helpers).
    assert!(!live_cu.contains("multicast::cluster"));
    assert!(!live_cu.contains("PRO6000_WY_MODE"));
    assert!(!live_cu.contains("reset_slot_locked"));
    assert!(!live_cu.contains("forward_prefill_chunk_locked"));
    assert!(!sm_cu.contains("tma_cp_async_bulk_global_to_smem"));
    assert!(!sm_cu.contains("mbarrier_init_cta"));
}

#[test]
fn tdd_blackwell_batch_c_conditional_graphs_and_l2_256b_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();

    // 1. Losing strided cuBLASLt MoE path removed cleanly (saves 6.1 GiB VRAM + beats strided on real text).
    assert!(!live_cu.contains("PRO6000_CUBLASLT_MOE"));
    assert!(!live_cu.contains("pro6000_swizzle_sf_batched_kernel"));
    assert!(!live_cu.contains("pro6000_moe_gather_strided_nvfp4_kernel"));
    assert!(live_cu.contains("cp.async.cg.shared.global.L2::256B"));

    // 2. CUDA 13.2 Conditional Graph IF node for GPU-side dense/sparse DSA dispatch.
    assert!(
        live_cu.contains("cudaGraphConditionalHandleCreate")
            && live_cu.contains("cudaGraphCondTypeIf")
            && live_cu.contains("cudaGraphSetConditional"),
        "missing CUDA conditional graph IF handle/node/device-setter"
    );
    assert!(
        live_cu.contains("mtp_cond_round_graphs[5]")
            && live_cu.contains("cudaGraphExecDestroy(eng->mtp_cond_round_graphs[d])"),
        "mtp_cond_round_graphs must be declared and destroyed in pro6000_engine_destroy"
    );
    assert!(
        live_cu.contains("PRO6000_COND_GRAPH"),
        "missing PRO6000_COND_GRAPH selector for conditional graphs"
    );
}

#[test]
fn tdd_blackwell_batch_d_decode_software_pipelining_invariants() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_cu = std::fs::read_to_string(
        manifest.join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();

    // Keep software pipelining only where silicon DEC_NODES proved a win (lmhead_exact_fp8 bn/c1)
    // and keep tight-occupancy w4a16_reg_bn / moe_w2_reg6 / draft_lmhead register-lean.
    let w4_s = live_cu.find("pro6000_gemm_w4a16_reg_bn_sm120a(").unwrap();
    let w4_slice = &live_cu[w4_s..w4_s + 2600];
    assert!(
        !w4_slice.contains("raw_next"),
        "gemm_w4a16_reg_bn must avoid extra live prefetch regs under 8-CTA/SM launch bounds"
    );

    let lc_s = live_cu.find("pro6000_lmhead_exact_fp8_fp32acc_c1_sm120a(").unwrap();
    let lc_slice = &live_cu[lc_s..lc_s + 2800];
    assert!(
        lc_slice.contains("f_next") && lc_slice.contains("sc_next") && lc_slice.contains("__ldg("),
        "lmhead_exact_fp8_c1 should keep f_next/sc_next + __ldg pipelining"
    );
    let lb_s = live_cu.find("pro6000_lmhead_exact_fp8_fp32acc_bn_sm120a(").unwrap();
    let lb_slice = &live_cu[lb_s..lb_s + 3000];
    assert!(
        lb_slice.contains("f_next") && lb_slice.contains("sc_next") && lb_slice.contains("__ldg("),
        "lmhead_exact_fp8_bn should keep f_next/sc_next + __ldg pipelining"
    );
}

#[test]
fn tdd_hybrid_prefill_snapshot_stride_hits_4k_and_scales_above_32k() {
    use nemochunk_nano_pb6000::live_gpu_ffi::should_snapshot_prefix_boundary;

    assert!(!should_snapshot_prefix_boundary(0));
    assert!(!should_snapshot_prefix_boundary(2048));
    assert!(should_snapshot_prefix_boundary(4096));
    assert!(should_snapshot_prefix_boundary(8192));
    assert!(should_snapshot_prefix_boundary(16_384));
    assert!(should_snapshot_prefix_boundary(32_768));
    assert!(!should_snapshot_prefix_boundary(36_864));
    assert!(should_snapshot_prefix_boundary(49_152));
    assert!(should_snapshot_prefix_boundary(65_536));

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ffi_rs = std::fs::read_to_string(manifest.join("src/live_gpu_ffi.rs")).unwrap();
    let uses = ffi_rs.matches("should_snapshot_prefix_boundary(plen)").count();
    assert!(
        uses >= 2,
        "should_snapshot_prefix_boundary must be wired into both live and warm-only admission (got {uses})"
    );
}
