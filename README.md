# Perence

Native Rust + CUDA inference engine for `Qwen4-35B-A3B-NVFP4` with `DFlash2` block speculative decoding on NVIDIA Blackwell GPUs (`sm_120a` and `sm_121`).

## Highlights

- **Blackwell-native CUDA kernels (`crates/qwen4-kernels`):** Fused NVFP4 MoE, Gated Delta-Net (GDN), Qwen Sparse Attention (QSA), Hyper-Connections, and FP8 paged attention kernels compiled for `sm_120a` / `sm_121` with CPU reference tests.
- **Continuous batching with two-lane interactive scheduling (`crates/qwen4-server`):** Up to 32 concurrent slots with CUDA Graph capture caching, Copy-on-Write (CoW) shared prefix pinning, stall-budget admission, inline `/v1/prewarm`, and native `none`/`low`/`medium` thinking-budget enforcement.
- **Fast cold and warm boot (`crates/qwen4-weights`):** Pre-packed `.q4bin` flat weight image with multi-FD parallel readers and RAM-aware page-cache preservation (`~2.6 s` warm reload on RTX 5090).
- **Two-factor Blind Encrypted ZDR Cache (`crates/qwen4-cache`):** Lock-free parallel HKDF-SHA256 + AES-256-GCM RAM-only KV+SSM checkpoint caching bound to a caller-supplied `x-perence-cache-key`, with cryptographic erasure via `DELETE /v1/cache/run/{id}` and `Cache-Control: no-store`.
- **Generic JSON-Schema structural lookahead & extension hook (`crates/qwen4-server`):** Lossless structural drafting for OpenAI `tools` and `response_format: json_schema`, plus a zero-overhead `RequestExtension` trait for custom downstream headers and classifiers.

## Quick Start

```bash
# Run workspace tests (CPU reference + unit tests)
cargo test --workspace

# Build the CUDA serving binary on a Blackwell Linux host
cargo build --release --features cuda --bin qwen4_live_server
```

See [AGENTS.md](AGENTS.md) for crate layout and build targets.
