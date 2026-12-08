// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

use std::sync::Arc;

use qwen4_server::{
    CliArgs, CliError, InferenceBackend, MockBackend, OpenAiServer, Qwen4EngineBackend, Router,
    SchedulerConfig,
};
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = match CliArgs::parse() {
        Ok(args) => args,
        Err(CliError::HelpRequested) => {
            println!("{}", CliArgs::usage());
            return Ok(());
        }
        Err(err) => {
            eprintln!("error: {err}\n\n{}", CliArgs::usage());
            std::process::exit(2);
        }
    };

    let mut scheduler_config = SchedulerConfig {
        role: args.role,
        chunk_size: args.chunk_size,
        max_concurrency: args.max_concurrency,
        max_context_tokens: args.max_context,
        ..Default::default()
    };

    let backend: Arc<dyn InferenceBackend> = if let Some(ref model_dir) = args.model_path {
        let engine = Qwen4EngineBackend::from_model_dir(
            model_dir,
            args.draft_model_path.as_deref(),
            args.role,
            args.kv_cache_dtype,
            args.max_concurrency,
        )?;
        info!(
            model_path = %model_dir.display(),
            decode_graphs = ?engine.graph_capture_plan().decode_batch_sizes(),
            prefill_graphs = ?engine.graph_capture_plan().prefill_chunk_sizes(),
            graph_memory_mb = format_args!("{:.1}", engine.graph_capture_plan().estimated_memory_mb()),
            "initialized Qwen4EngineBackend from model checkpoint"
        );
        Arc::new(engine)
    } else if args.demo_tiny {
        scheduler_config.page_size = 8;
        let engine =
            Qwen4EngineBackend::demo_tiny(args.role, args.kv_cache_dtype, args.max_concurrency)?;
        info!(
            decode_graphs = ?engine.graph_capture_plan().decode_batch_sizes(),
            prefill_graphs = ?engine.graph_capture_plan().prefill_chunk_sizes(),
            "initialized Qwen4EngineBackend (--demo-tiny synthetic Qwen4 + DFlash2 + 1P1D RDMA)"
        );
        Arc::new(engine)
    } else {
        Arc::new(MockBackend::default_qwen4())
    };

    let router = Arc::new(Router::new(
        backend,
        args.role,
        scheduler_config,
        args.peer_rdma_addr.clone(),
    ));

    let server = OpenAiServer::bind(args.bind, router).await?;
    info!(
        role = ?args.role,
        bind = %server.local_addr(),
        kv_cache_dtype = ?args.kv_cache_dtype,
        max_context = args.max_context,
        max_concurrency = args.max_concurrency,
        engram_mmap_budget_mb = args.engram_mmap_budget_mb,
        oom_guard_mb = args.oom_guard_mb,
        demo_tiny = args.demo_tiny,
        "spark-qwen4-1p1d server listening"
    );

    server
        .serve_until(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    Ok(())
}
