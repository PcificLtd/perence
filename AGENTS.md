# Perence

Native Rust + CUDA inference engine purpose-built for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on NVIDIA Blackwell GPUs (RTX 5090 `sm_120a`, RTX PRO 6000 `sm_120a`, and DGX Spark GB10 `sm_121`).

## Build and Verification Commands

- Test workspace: `cargo test --workspace`
- Lint workspace: `cargo clippy --workspace --all-targets -- -D warnings`
- Release build: `cargo build --release --workspace`
- CUDA build on Blackwell Linux hosts:
  `cargo build --release --workspace --features cuda`
- CUDA + RDMA build for dual-node 1P1D:
  `cargo build --release --workspace --features cuda,rdma`

## Crate Ownership

- `crates/qwen4-core`: `Qwen4-35B-A3B` and `DFlash2` config constants, dtype definitions (BF16, FP8 E4M3, NVFP4 E2M1 block-16), memory budget calculations, and engine roles.
- `crates/qwen4-weights`: Selective `safetensors` parser/loader, `.q4bin` pre-packed flat weight image with multi-FD RAM-aware fast boot, NVFP4 pre-packer, and SSD/RAM PLE/Engram n-gram table runtime.
- `crates/qwen4-kernels`: Native Rust CUDA backend (CUDA Driver API + `cuBLASLt` + Blackwell `sm_120a` / `sm_121` kernels), fused Qwen4 ops, and exact CPU reference implementations for numerical TDD.
- `crates/qwen4-cache`: Hybrid BF16/FP8 paged KV allocator, BF16 SSM slot pool, Copy-on-Write shared prefix pinning, DFlash2 sliding-window KV cache, Hybrid RadixAttention prefix tree, and lock-free two-factor blind encrypted RAM cache (HKDF-SHA256 + AES-256-GCM).
- `crates/qwen4-rdma`: 1P1D 3-queue transport (`Bootstrap -> Prefill -> Transfer`), layer-wise pipelined RDMA KV+SSM page transfers over RoCE v2 (`libibverbs`), delta-prefix negotiation, and loopback mock transport.
- `crates/qwen4-model`: Exact 40-layer `Qwen4-35B-A3B` forward pass (30 linear GDN + 10 QSA sparse full + Hyper-Connections + layer-2 PLE + 256-expert MoE + shared expert) and 5-layer `DFlash2` block verifier.
- `crates/qwen4-server`: Continuous-batching GPU engine, two-lane interactive scheduler, native `none`/`low`/`medium` thinking budgets, generic JSON-schema structural lookahead, `RequestExtension` plugin trait, and OpenAI-compatible HTTP/1.1 server (`qwen4_live_server`).
- `crates/perence-probe`: Lightweight `0 MiB` VRAM NVML + `/dev/shm/perence_telemetry.shm` telemetry & log probe for Linux/Blackwell hosts.
- `crates/perence-hub`: Local PerenceUI server (`http://127.0.0.1:7777`), SSH tunnel manager (supports `ssh://user@host[:ssh_port]`), live DVR replay store, and first-party `perence-hub bench` wrapper.

## PerenceUI & First-Party Benchmark Hookup

When asked to hook up to PerenceUI or run benchmarks with live UI logging:

1. **Discover a running hub (zero config):**
   `./target/release/perence-hub discover` (or `curl -s http://127.0.0.1:7777/api/discover`) returns connected node IDs, `default_node_id`, `/dev/shm/perence_telemetry.shm`, and the ready-to-run command template.
2. **Start PerenceUI for any Spark or RunPod GPU host (if not already running):**
   `PERENCE_NODE_ID=rtx-5090 PERENCE_USER=root PERENCE_HOST=<ip> PERENCE_SSH_PORT=<port> PERENCE_SSH_KEY=<key> ./scripts/start-perence-ui.sh`
3. **Run any benchmark through `perence-hub bench` (auto-detects node, phases, logs, DVR frames, and metrics):**
   `./target/release/perence-hub bench --name <run-name> --engine <perence|perence-5090|basalt> --model Qwen4-35B-A3B-NVFP4 -- <benchmark-command>`
   `perence-hub bench` automatically detects `[1/9]` / `--- [7/9] ... ---` / `=== ... ===` phase headers and extracts `PERENCE_METRICS_JSON:{...}`, `basalt-bench` tables, and `stage3_h2h_suite.py` concurrency lines straight into the live **Timeline & Logs** and **Benchmarks** A/B diff views.
4. **Live engine SHM & log tailing:** Publish `5 Hz` engine metrics via `perence_probe::shm::ShmTelemetryWriter` to `/dev/shm/perence_telemetry.shm` and pass `--log-file <server.log>` to `perence-probe` so the Live Inference Strip, L2 Persist Arena, SM X-Ray, and live logs populate automatically.

## Rules

- Strict TDD: write failing tests first, verify failure, then implement until green.
- Never disable or suppress clippy/rustc lints.
- Keep KV cache in FP8 E4M3 (default on Blackwell for continuous batching) or BF16 (opt-in); never quantize KV cache to 4-bit.
