// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Native async HTTP/1.1 OpenAI-compatible serving binary for `Qwen4-35B-A3B-NVFP4`.

const STARTUP_BANNER: &str = concat!(
    "  [#][#][#][ ]   PERENCE v",
    env!("CARGO_PKG_VERSION"),
    "\n",
    "  [#][ ][ ][+]   Native Rust + CUDA Inference Engine\n",
    "  [#][#][#][ ]   Qwen4-35B-A3B-NVFP4 + DFlash2 (Blackwell sm_120a / sm_121a)\n",
    "  [#][ ][ ][ ]   MIT License | https://github.com/PcificLtd/perence\n",
);

fn should_print_banner<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    !args.into_iter().any(|a| matches!(a.as_ref(), "-h" | "--help"))
}

#[cfg(not(feature = "cuda"))]
fn main() {
    if should_print_banner(std::env::args().skip(1)) {
        eprintln!("{STARTUP_BANNER}");
    }
    eprintln!(
        "qwen4_live_server requires CUDA support.\n\
         Build with: cargo build --release --features cuda --bin qwen4_live_server"
    );
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    if should_print_banner(std::env::args().skip(1)) {
        eprintln!("{STARTUP_BANNER}");
    }
    // Discover CPU topology before spawning Tokio workers so every Tokio worker and blocking
    // thread is kept off the dedicated GPU worker P-core (e.g. GB10 Cluster 1 cpu15).
    let service_cpus = qwen4_core::thread_affinity::host_topology()
        .service_cpus
        .clone();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .on_thread_start(move || {
            service_cpus.apply_to_current_thread();
        })
        .build()?;
    rt.block_on(qwen4_server::live_server::run())
}

#[cfg(test)]
mod tests {
    use super::{STARTUP_BANNER, should_print_banner};

    #[test]
    fn banner_is_ascii_and_suppressed_on_help() {
        assert!(STARTUP_BANNER.is_ascii());
        assert!(STARTUP_BANNER.contains("PERENCE"));
        assert!(should_print_banner(["--port", "8000"]));
        assert!(!should_print_banner(["--help"]));
        assert!(!should_print_banner(["-h"]));
    }
}
