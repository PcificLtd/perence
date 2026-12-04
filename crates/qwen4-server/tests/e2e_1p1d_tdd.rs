use std::net::SocketAddr;
use std::sync::{Arc, RwLock};

use qwen4_cache::draft_cache::DFlash2StreamCache;
use qwen4_cache::kv_pool::{KvPagePool, KvPoolConfig};
use qwen4_cache::radix::HybridRadixTree;
use qwen4_cache::ssm_pool::{SsmPoolConfig, SsmStatePool};
use qwen4_core::{DFlash2Config, EngineRole, KvCacheDType, Qwen4Config};
use qwen4_model::{
    DFlash2DraftModel, KvCacheStorage, Qwen4Model, VerifyPools, export_ssm_slot_to_buffer,
    import_ssm_slot_from_buffer,
};
use qwen4_rdma::queues::{DecodeReceiver, PrefillEngine, PrefillRequest};
use qwen4_rdma::transport::{LoopbackTransport, MemoryRegionId, TransferTag};
use qwen4_server::{CliArgs, OpenAiServer, Qwen4EngineBackend, Router, SchedulerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

fn tiny_1p1d_config() -> Qwen4Config {
    Qwen4Config {
        hidden_size: 32,
        num_hidden_layers: 8,
        full_attention_interval: 4,
        hc_count: 4,
        hc_lowrank: 8,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        indexer_budget: 64,
        indexer_compress_ratio: 4,
        indexer_head_dim: 8,
        indexer_n_heads: 2,
        indexer_kv_heads: 1,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_num_value_heads: 4,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        num_experts: 8,
        num_experts_per_tok: 2,
        moe_intermediate_size: 16,
        shared_expert_intermediate_size: 16,
        vocab_size: 260,
        ple_layer_ids: vec![2],
        ple_embed_dim: 32,
        ple_conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        max_context_tokens: 256,
        kv_cache_dtype: KvCacheDType::BF16,
    }
}

fn tiny_draft_config(cfg: &Qwen4Config) -> DFlash2Config {
    DFlash2Config {
        hidden_size: cfg.hidden_size,
        num_hidden_layers: 5,
        intermediate_size: 64,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        sliding_window: 2048,
        block_size: 8,
        mask_token_id: (cfg.vocab_size - 1) as u32,
        target_layer_ids: vec![1, 3, 4, 6, 7],
        selector_rank: 16,
        selector_top_k: 4,
    }
}

async fn http_exchange(addr: SocketAddr, raw_request: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(raw_request.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.unwrap();
    String::from_utf8(response).unwrap()
}

#[tokio::test]
async fn end_to_end_1p1d_layerwise_rdma_turn1_and_turn2_delta_prefix_handoff() {
    let cfg = tiny_1p1d_config();
    let draft_cfg = tiny_draft_config(&cfg);
    let page_size = 8;

    let spark1_model = Qwen4Model::new_synthetic(cfg.clone(), 777).unwrap();
    let spark2_model = Qwen4Model::new_synthetic(cfg.clone(), 777).unwrap();
    let spark2_draft = DFlash2DraftModel::new_synthetic(draft_cfg.clone(), cfg.vocab_size, 88).unwrap();

    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, page_size).unwrap();
    let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 8).unwrap();

    let transport = LoopbackTransport::new();
    let p_kv_buf = Arc::new(RwLock::new(vec![0u8; kv_cfg.total_memory_bytes()]));
    let p_ssm_buf = Arc::new(RwLock::new(vec![0u8; ssm_cfg.total_memory_bytes()]));
    let d_kv_buf = Arc::new(RwLock::new(vec![0u8; kv_cfg.total_memory_bytes()]));
    let d_ssm_buf = Arc::new(RwLock::new(vec![0u8; ssm_cfg.total_memory_bytes()]));

    transport
        .register_buffer(MemoryRegionId(1), Arc::clone(&p_kv_buf))
        .unwrap();
    transport
        .register_buffer(MemoryRegionId(2), Arc::clone(&p_ssm_buf))
        .unwrap();
    let d_kv_reg = transport
        .register_buffer(MemoryRegionId(3), Arc::clone(&d_kv_buf))
        .unwrap();
    let d_ssm_reg = transport
        .register_buffer(MemoryRegionId(4), Arc::clone(&d_ssm_buf))
        .unwrap();

    let mut prefill_engine = PrefillEngine::new(
        KvPagePool::new(kv_cfg.clone()).unwrap(),
        SsmStatePool::new(ssm_cfg.clone()).unwrap(),
        HybridRadixTree::new(page_size, 16).unwrap(),
        MemoryRegionId(1),
        MemoryRegionId(2),
    );
    let mut decode_receiver = DecodeReceiver::new(
        KvPagePool::new(kv_cfg.clone()).unwrap(),
        SsmStatePool::new(ssm_cfg.clone()).unwrap(),
        HybridRadixTree::new(page_size, 16).unwrap(),
        d_kv_reg,
        d_ssm_reg,
    );

    let mut p_kv_storage = KvCacheStorage::new(kv_cfg.clone())
        .unwrap()
        .with_rdma_mirror(Arc::clone(&p_kv_buf));
    let mut d_kv_storage = KvCacheStorage::new(kv_cfg.clone()).unwrap();

    // Turn 1: 16 tokens (2 full pages of 8 tokens)
    let turn1_prompt: Vec<u32> = (10..26).collect();
    let req1_id = qwen4_rdma::protocol::RequestId::new("turn-1");
    prefill_engine.submit_request(PrefillRequest {
        request_id: req1_id.clone(),
        bootstrap_room: 101,
        prompt_tokens: turn1_prompt.clone(),
    });
    let active1 = prefill_engine
        .bootstrap_next(&mut decode_receiver)
        .unwrap()
        .unwrap();
    assert_eq!(active1.bootstrap.negotiation.decode_matched_prefix_pages, 0);
    assert_eq!(active1.bootstrap.negotiation.delta_page_count, 2);

    // Run real Qwen4Model prefill on Spark-1 with layer-wise RDMA export
    let mut seq1 = spark1_model.sequence_from_allocated(
        active1.src_kv_page_ids.clone(),
        active1.src_ssm_slot_id,
    );
    let mut ready_layers = Vec::new();
    let prefill_out1 = spark1_model
        .prefill_tokens(
            &turn1_prompt,
            &mut seq1,
            &mut p_kv_storage,
            &mut prefill_engine.ssm_pool,
            &draft_cfg.target_layer_ids,
            |layer_idx, _pages| {
                ready_layers.push(layer_idx);
            },
        )
        .unwrap();

    assert_eq!(ready_layers, vec![3, 7]);
    for &layer_idx in &ready_layers {
        let pushed = prefill_engine
            .push_full_attention_layer(&req1_id, layer_idx, &transport)
            .await
            .unwrap();
        assert_eq!(pushed, 2);
    }

    // Export BF16 SSM + conv state into Spark-1's RDMA SSM buffer and push
    {
        let mut ssm_buf = p_ssm_buf.write().unwrap();
        export_ssm_slot_to_buffer(
            &prefill_engine.ssm_pool,
            active1.src_ssm_slot_id,
            &mut ssm_buf,
        )
        .unwrap();
    }
    prefill_engine
        .finish_prefill_and_enqueue_transfer(&req1_id, prefill_out1.first_token, &transport)
        .await
        .unwrap();
    let completions1 = prefill_engine.poll_transfers(&transport).await.unwrap();
    assert_eq!(completions1.len(), 1);

    // Spark-2 completes transfer, imports KV + SSM from its RDMA buffers, and decodes via DFlash2!
    let ready1 = decode_receiver
        .complete_transfer(completions1[0].clone())
        .unwrap();
    assert_eq!(ready1.reused_prefix_pages, 0);
    assert_eq!(ready1.transferred_kv_pages, 2);

    {
        let kv_buf = d_kv_buf.read().unwrap();
        for &layer_idx in &[3usize, 7usize] {
            for &pid in &ready1.full_kv_page_ids {
                d_kv_storage
                    .import_layer_page_bytes(layer_idx, pid, &kv_buf)
                    .unwrap();
            }
        }
        let ssm_buf = d_ssm_buf.read().unwrap();
        import_ssm_slot_from_buffer(&mut decode_receiver.ssm_pool, ready1.ssm_slot_id, &ssm_buf)
            .unwrap();
    }

    let mut d_seq1 = spark2_model.sequence_from_handoff(
        ready1.full_kv_page_ids.clone(),
        ready1.ssm_slot_id,
        &turn1_prompt,
        seq1.ple_conv_states.clone(),
    );
    let mut draft_cache1 = DFlash2StreamCache::new(draft_cfg.clone()).unwrap();
    draft_cache1.append_tokens(&turn1_prompt);
    let draft_block1 = spark2_draft
        .propose_block(
            ready1.first_token_id,
            &prefill_out1.tapped_hidden_states,
            &mut draft_cache1,
        )
        .unwrap();
    draft_cache1.rollback_to(turn1_prompt.len()).unwrap();
    let mut pools1 = VerifyPools {
        kv_storage: &mut d_kv_storage,
        ssm_pool: &mut decode_receiver.ssm_pool,
        draft_cache: &mut draft_cache1,
    };
    let verify1 = spark2_draft
        .verify_and_accept_block(
            &spark2_model,
            ready1.first_token_id,
            &draft_block1,
            &mut d_seq1,
            &mut pools1,
        )
        .unwrap();
    assert!(!verify1.accepted_tokens.is_empty());

    // Compare Spark-2's first decoded token against single-node local reference!
    let mut local_kv = KvCacheStorage::new(kv_cfg.clone()).unwrap();
    let mut local_ssm = SsmStatePool::new(ssm_cfg.clone()).unwrap();
    let mut local_seq = spark2_model
        .allocate_sequence(&mut local_kv, &mut local_ssm)
        .unwrap();
    let local_prefill = spark2_model
        .prefill_tokens(
            &turn1_prompt,
            &mut local_seq,
            &mut local_kv,
            &mut local_ssm,
            &[],
            |_, _| {},
        )
        .unwrap();
    assert_eq!(local_prefill.first_token, ready1.first_token_id);
    let local_step1 = spark2_model
        .decode_verify_block(
            &[local_prefill.first_token],
            &mut local_seq,
            &mut local_kv,
            &mut local_ssm,
            &[],
        )
        .unwrap();
    assert_eq!(
        verify1.accepted_tokens[0],
        Qwen4Model::argmax_token(&local_step1.token_logits[0]),
        "Spark-2 RDMA decoded token must match local single-node decode!"
    );

    decode_receiver.finish_decode_request(&ready1).unwrap();
    transport.clear_recorded_transfers();

    // Turn 2: Same 16-token prefix + 8 newly appended tokens = 24 tokens (3 pages; 2 reused, ONLY 1 delta transferred!)
    let mut turn2_prompt = turn1_prompt.clone();
    turn2_prompt.extend(100..108u32);
    let req2_id = qwen4_rdma::protocol::RequestId::new("turn-2");
    prefill_engine.submit_request(PrefillRequest {
        request_id: req2_id.clone(),
        bootstrap_room: 102,
        prompt_tokens: turn2_prompt.clone(),
    });
    let active2 = prefill_engine
        .bootstrap_next(&mut decode_receiver)
        .unwrap()
        .unwrap();
    assert_eq!(active2.bootstrap.negotiation.decode_matched_prefix_pages, 2);
    assert_eq!(active2.bootstrap.negotiation.delta_page_count, 1);

    let mut seq2 = spark1_model.sequence_from_allocated(
        active2.src_kv_page_ids.clone(),
        active2.src_ssm_slot_id,
    );
    let prefill_out2 = spark1_model
        .prefill_tokens(
            &turn2_prompt,
            &mut seq2,
            &mut p_kv_storage,
            &mut prefill_engine.ssm_pool,
            &[],
            |_, _| {},
        )
        .unwrap();

    for &layer_idx in &[3usize, 7usize] {
        let pushed = prefill_engine
            .push_full_attention_layer(&req2_id, layer_idx, &transport)
            .await
            .unwrap();
        // Delta-Prefix: ONLY the 1 new page is pushed per full-attention layer!
        assert_eq!(pushed, 1);
    }

    {
        let mut ssm_buf = p_ssm_buf.write().unwrap();
        export_ssm_slot_to_buffer(
            &prefill_engine.ssm_pool,
            active2.src_ssm_slot_id,
            &mut ssm_buf,
        )
        .unwrap();
    }
    prefill_engine
        .finish_prefill_and_enqueue_transfer(&req2_id, prefill_out2.first_token, &transport)
        .await
        .unwrap();
    let completions2 = prefill_engine.poll_transfers(&transport).await.unwrap();
    let ready2 = decode_receiver
        .complete_transfer(completions2[0].clone())
        .unwrap();
    assert_eq!(ready2.reused_prefix_pages, 2);
    assert_eq!(ready2.transferred_kv_pages, 1);

    // Verify Turn-2 RDMA wire transfers sent ONLY 2 KV layer writes (1 delta page * 2 full layers) + 2 SSM/conv writes
    let recorded = transport.recorded_transfers();
    let kv_writes = recorded
        .iter()
        .filter(|t| matches!(t.tag, TransferTag::KvLayer { .. }))
        .count();
    assert_eq!(kv_writes, 2);
}

#[tokio::test]
async fn live_openai_http_sse_server_runs_real_qwen4_engine_backend_with_turn2_delta_reuse() {
    let backend = Arc::new(
        Qwen4EngineBackend::demo_tiny(EngineRole::Hybrid, KvCacheDType::BF16, 8).unwrap(),
    );
    assert_eq!(
        backend.graph_capture_plan().decode_batch_sizes(),
        &[1, 2, 4, 8, 12, 16]
    );

    let router = Arc::new(Router::new(
        backend.clone(),
        EngineRole::Router,
        SchedulerConfig {
            role: EngineRole::Router,
            page_size: 8,
            ..Default::default()
        },
        Some("loopback://spark-2:7000".to_string()),
    ));

    let server = OpenAiServer::bind("127.0.0.1:0".parse().unwrap(), router)
        .await
        .unwrap();
    let addr = server.local_addr();
    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        server
            .serve_until(async {
                let _ = rx.await;
            })
            .await
            .unwrap();
    });

    // Turn 1 SSE streaming chat completion through real Qwen4Model + 1P1D RDMA + DFlash2!
    let shared_prefix = "Spark Qwen4 1P1D prefix context block.";
    let body1 = serde_json::json!({
        "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "stream": true,
        "max_tokens": 6,
        "messages": [
            {"role": "user", "content": format!("{shared_prefix} Turn 1?")}
        ]
    })
    .to_string();
    let req1 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body1.len(),
        body1
    );
    let resp1 = http_exchange(addr, &req1).await;
    assert!(resp1.starts_with("HTTP/1.1 200 OK"));
    assert!(resp1.contains("text/event-stream"));
    assert!(resp1.contains("data: [DONE]"));

    // Turn 2 multi-turn follow-up extending Turn 1's exact conversation prefix -> triggers Turn-2 Delta-Prefix reuse!
    let body2 = serde_json::json!({
        "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "stream": true,
        "max_tokens": 6,
        "messages": [
            {"role": "user", "content": format!("{shared_prefix} Turn 1?")},
            {"role": "assistant", "content": "Cached Turn 1 answer."},
            {"role": "user", "content": "Turn 2 follow-up question?"}
        ]
    })
    .to_string();
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body2.len(),
        body2
    );
    let resp2 = http_exchange(addr, &req2).await;
    assert!(resp2.starts_with("HTTP/1.1 200 OK"));
    assert!(resp2.contains("data: [DONE]"));

    let handoffs = backend.handoff_history();
    assert_eq!(handoffs.len(), 2);
    assert_eq!(handoffs[0].reused_prefix_pages, 0);
    assert!(handoffs[0].transferred_kv_pages > 0);
    assert!(
        handoffs[1].reused_prefix_pages > 0,
        "Turn 2 must reuse cached Turn 1 prefix pages via HybridRadixTree + Delta-Prefix negotiation"
    );

    // Verify --demo-tiny CLI flag parses cleanly
    let cli = CliArgs::parse_from(["--role", "hybrid", "--demo-tiny"]).unwrap();
    assert!(cli.demo_tiny);

    let _ = tx.send(());
    handle.await.unwrap();
}

#[tokio::test]
async fn repeated_non_aligned_requests_reclaim_backend_streams_and_kv_ssm_pools_without_leaks() {
    // max_concurrency = 2 => draft_cache_pool cap = 8 streams, ssm_pool cap = 16 slots.
    // Running 12 sequential non-page-aligned requests MUST NOT exhaust draft streams or KV/SSM pools!
    let backend = Arc::new(
        Qwen4EngineBackend::demo_tiny(EngineRole::Hybrid, KvCacheDType::BF16, 2).unwrap(),
    );
    let router = Router::new(
        backend,
        EngineRole::Router,
        SchedulerConfig {
            role: EngineRole::Router,
            page_size: 8,
            max_concurrency: 2,
            ..Default::default()
        },
        None,
    );

    for i in 0..12usize {
        // Non-page-aligned prompt lengths (11, 13, 15... not divisible by page_size=8)
        let prompt = format!("req-{i}-prompt-{}", "x".repeat(i % 7 + 1));
        let mut stream = router
            .submit_chat_stream(prompt, 4)
            .await
            .unwrap_or_else(|e| panic!("request {i} submit failed: {e}"));
        let mut count = 0usize;
        while let Some(item) = stream.rx.recv().await {
            let delta = item.unwrap_or_else(|e| panic!("request {i} decode failed: {e}"));
            assert!(!delta.text.is_empty());
            count += 1;
        }
        assert!(
            (1..=4).contains(&count),
            "request {i} produced {count} tokens, expected 1..=4"
        );
    }

    let metrics = router.metrics_snapshot();
    assert_eq!(metrics.active_requests, 0);
    assert_eq!(metrics.completed_requests, 12);
    assert_eq!(metrics.failed_requests, 0);
}
