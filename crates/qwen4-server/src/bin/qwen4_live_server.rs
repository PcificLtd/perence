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
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    qwen4_server::live_server::run().await
}
