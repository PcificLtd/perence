//! Native async HTTP/1.1 OpenAI-compatible serving binary for `Qwen4-35B-A3B-NVFP4`.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "qwen4_live_server requires CUDA support.\n\
         Build with: cargo build --release --features cuda --bin qwen4_live_server"
    );
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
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
