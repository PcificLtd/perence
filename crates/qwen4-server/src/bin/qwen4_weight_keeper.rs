// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Architecture F: Persistent VMM POSIX FD weight-keeper daemon for <0.25 s warm server restarts.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "qwen4_weight_keeper requires CUDA support.\n\
         Build with: cargo build --release --features cuda --bin qwen4_weight_keeper"
    );
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cache_image: Option<std::path::PathBuf> = std::env::var("CACHE_IMAGE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from);
    let mut socket = std::path::PathBuf::from(
        std::env::var(qwen4_server::weight_keeper::WEIGHT_KEEPER_SOCK_ENV)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| qwen4_server::weight_keeper::DEFAULT_WEIGHT_KEEPER_SOCK.to_string()),
    );

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cache-image" => {
                i += 1;
                cache_image = args.get(i).map(std::path::PathBuf::from);
            }
            "--socket" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    socket = std::path::PathBuf::from(v);
                }
            }
            "-h" | "--help" => {
                println!(
                    "Usage: qwen4_weight_keeper --cache-image <PATH.q4bin> [--socket <UNIX_SOCK>]"
                );
                return Ok(());
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
        i += 1;
    }

    let cache_path = cache_image
        .ok_or_else(|| anyhow::anyhow!("--cache-image <PATH.q4bin> (or CACHE_IMAGE) is required"))?;
    qwen4_server::weight_keeper::cuda_keeper::run_weight_keeper_daemon(&cache_path, &socket)
}
