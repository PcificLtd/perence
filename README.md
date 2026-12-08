# Perence

Running a modern 35-billion-parameter language model fast enough for live, concurrent users on a single GPU (graphics processing unit, the chip that runs neural-network math in parallel) usually fails for two reasons: the Python serving stack spends milliseconds per step in host overhead, and generic GPU kernels (small programs that run directly on the GPU) leave memory bandwidth unused when mixing short interactive chats with long documents. Perence is a native inference server (the software that loads a trained model and turns prompts into streamed replies) written from scratch in Rust and CUDA (NVIDIA's GPU programming interface). It replaces heavy Python runtimes and general-purpose serving layers with a single compiled binary purpose-built for `Qwen4-35B-A3B-NVFP4` and its `DFlash2` drafter on NVIDIA Blackwell GPUs. It works by loading pre-packed 4-bit weights directly from NVMe storage (high-speed solid-state drives), batching concurrent requests in a lock-free Rust scheduler, running custom Blackwell kernels for attention and sparse experts, and guessing several future tokens at once through speculative decoding (drafting candidate words ahead of time and checking them in a single pass). Every request stays fast because the host scheduling loop takes under a microsecond (`69-655 ns` measured across `exp-032` to `exp-040`, or `0.0003%` of a decode step in `exp-032`), keeping the GPU `93.8%-97.5%` busy (`exp-033`, `exp-035`) instead of waiting on the CPU.

<p align="center">
  <!-- Logo concept swap: replace "cart" with "monolith", "prism" or "lanes" below (see assets/README.md) -->
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/perence-cart-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/perence-cart-light.svg">
    <img alt="Perence" src="assets/perence-cart-light.svg" height="72">
  </picture>
</p>

---

## Highlights

- **Blackwell-native CUDA kernels (`crates/qwen4-kernels`):** Hand-tuned `sm_120a` and `sm_121a` kernels for NVFP4 (NVIDIA's 4-bit floating-point format with 16-element scaling blocks) Mixture-of-Experts (MoE, where only a few specialist sub-networks run per token), Gated Delta-Net (GDN, linear-time recurrence layers), Qwen Sparse Attention (QSA), Hyper-Connections, and BF16/FP8 paged attention, each backed by exact CPU reference tests.
- **Sub-4-second cold boot (`crates/qwen4-weights`):** Pre-packed `.q4bin` flat weight images with multi-file-descriptor parallel readers and `O_DIRECT` loading. Measured on DGX Spark GB10 after `drop_caches=3`: `3.12 s` to ready (`22.0 GB` loaded in `2.53 s` at `14.41 GB/s`), `3.37 s` to first generated token (`exp-033`); warm reload on RTX 5090 takes `~2.6 s`.
- **Continuous batching and interactive scheduling (`crates/qwen4-server`):** Up to 64 concurrent slots (auto-sized from available GPU memory: 64 slots at 48 GiB VRAM or more, 32 at 28 GiB or more, otherwise 16), CUDA Graph (recorded GPU command sequence replayed in one call) capture caching, Copy-on-Write (CoW, sharing unchanged memory pages until modified) prefix pinning, chunked prefill so long prompts do not stall active streams, and native `none`/`low`/`medium` thinking budgets.
- **Exact KV cache precision (`crates/qwen4-cache`):** Key-Value (KV, the attention memory of earlier tokens) cache stays in BF16 (16-bit brain float, default on unified memory) or FP8 E4M3 (8-bit float, default on discrete GPUs), never quantized to 4-bit.
- **Two-factor blind encrypted ZDR cache (`crates/qwen4-cache`):** Lock-free HKDF-SHA256 + AES-256-GCM RAM-only checkpoint cache bound to a caller-supplied `x-perence-cache-key`, with cryptographic erasure via `DELETE /v1/cache/run/{id}` and zero-retention bypass via `Cache-Control: no-store`.
- **Lossless JSON Schema lookahead and extension hook (`crates/qwen4-server`):** Grammar-constrained structured output for OpenAI `tools` and `response_format: json_schema` (`171/171`, `100%` valid across `C=1..32` in `exp-040`), plus a zero-overhead `RequestExtension` trait for downstream headers and routing without polluting the engine.
- **Optional 1P1D disaggregated serving (`crates/qwen4-rdma`):** Layer-wise pipelined KV and State-Space Model (SSM) transfers over RoCE v2 (`libibverbs`) for split prefill/decode deployments, with a loopback transport for local testing.

## Supported Hardware

Perence targets NVIDIA Blackwell GPUs (compute capability `12.x`) running Linux with CUDA 12.8+ / 13.x:

| Target GPU | CUDA Arch | SMs / L2 Cache | Memory | Default KV Cache | Default Context |
|---|---|---|---|---|---|
| **NVIDIA DGX Spark GB10** | `sm_121a` | 48 SMs / 24 MiB L2 | 128 GiB unified LPDDR5X | BF16 (FP8 opt-in) | 128K tokens |
| **NVIDIA GeForce RTX 5090** | `sm_120a` | 170 SMs / 96 MiB L2 | 32 GiB discrete GDDR7 | FP8 E4M3 | 64K tokens |
| **NVIDIA RTX PRO 6000 Blackwell** | `sm_120a` | 188 SMs / 128 MiB L2 | 96 GiB discrete GDDR7 | FP8 E4M3 | 128K tokens |

CPU-only hosts (including macOS and non-GPU Linux) can build and run the full workspace test suite (`cargo test --workspace`), which exercises all CPU numerical reference kernels, cache allocators, scheduler state machines, HTTP/OpenAI parsers, and RDMA loopback tests without a GPU.

## Quick Start

### 1. Run tests on any machine (no GPU required)

```bash
git clone https://github.com/PcificLtd/perence.git
cd perence

# Run all workspace unit, numerical reference, and integration tests
cargo test --workspace

# Run the strict linter across all targets
cargo clippy --workspace --all-targets -- -D warnings
```

### 2. Run the PCIFIC benchmark locally with no GPU (mock engine)

```bash
cd benchmarks/pcific-bench
cargo test --workspace

cargo run --release --bin scenario-bench -- run \
  --mock-engine \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207 \
  --repeats 2 \
  --time-scale 0.01 \
  --web-search-sleep-scale 0.0 \
  --out /tmp/threadline-mock-run
```

## Building with CUDA

On a Linux host with an NVIDIA Blackwell GPU, CUDA toolkit (`nvcc`), and Rust toolchain installed:

```bash
# Release build of the workspace with native Blackwell CUDA support
cargo build --release --workspace --features cuda

# Build only the live HTTP serving binary
cargo build --release --features cuda --bin qwen4_live_server

# Optional: build with RDMA (libibverbs / RoCE v2) for dual-node 1P1D serving
cargo build --release --workspace --features cuda,rdma
```

Compile the Blackwell device cubin for your target GPU before starting the server:

```bash
# For DGX Spark GB10 (sm_121a)
nvcc -cubin -arch=sm_121a -O3 \
  crates/qwen4-kernels/kernels/qwen4_sm121.cu \
  -o target/qwen4_sm121.cubin

# For RTX 5090 or RTX PRO 6000 Blackwell (sm_120a)
nvcc -cubin -arch=sm_120a -O3 \
  crates/qwen4-kernels/kernels/qwen4_sm120.cu \
  -o target/qwen4_sm120.cubin
```

## Running the Server

Start `qwen4_live_server` pointing at your local `Qwen4-35B-A3B-NVFP4` checkpoint directory (and optional `DFlash2` drafter directory):

```bash
./target/release/qwen4_live_server \
  --host 0.0.0.0 \
  --port 8000 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_sm121.cubin \
  --dflash2-dir /path/to/DFlash2 \
  --kv-dtype fp8 \
  --swizzle-nvfp4-scales \
  --nvfp4-lm-head
```

Key flags (run `qwen4_live_server --help` for the complete list):

- `--model-dir <PATH>` (env `MODEL_DIR`): path to the `Qwen4-35B-A3B-NVFP4` safetensors checkpoint directory.
- `--cache-image <PATH>` (env `CACHE_IMAGE`): optional path to the pre-packed `.q4bin` flat weight image for sub-4-second boots.
- `--cubin <PATH>` (env `CUBIN_PATH`): path to `qwen4_sm120.cubin` or `qwen4_sm121.cubin`.
- `--dflash2-dir <PATH>` (env `DFLASH2_DIR`): optional `DFlash2` block drafter checkpoint directory.
- `--kv-dtype <bf16|fp8>` (env `KV_DTYPE`): override KV cache precision (`bf16` or `fp8`).
- `--max-concurrent-slots <N>` (env `QWEN4_MAX_CONCURRENT_SLOTS`): cap concurrent request slots (`1..=64`).
- `--enable-ssd-engram` / `--no-ssd-engram`: toggle the Layer-1 SSD/RAM Engram table runtime (enabled by default).

Send a test request to the OpenAI-compatible API:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Explain how NVFP4 block scaling works in two sentences."}],
    "max_tokens": 128,
    "temperature": 0.2
  }'
```

## PCIFIC Benchmark

Perence ships with the MIT-licensed **PCIFIC benchmark** under [`benchmarks/pcific-bench/`](benchmarks/pcific-bench/) (see [`benchmarks/README.md`](benchmarks/README.md)). It has zero dependencies on Perence's internal crates so you can run the exact same binary against Perence, vLLM, SGLang, llama.cpp, or any OpenAI-compatible server.

The suite includes two harnesses:

1. **`pcific-bench`**: 11 deterministic clean-room synthetic business categories plus a 128K needle-in-a-haystack test (`N128K`), external Draft-7 / Draft 2020-12 JSON Schema validation, SQL AST verification, Realtime WebSocket probes, fail-closed runtime parity checks (streaming SHA-256 of weights and tokenizer), 1-second thermal/clock/power/NVMe telemetry, and anti-cherry-picking statistics (censored quantiles, 10,000-resample bootstrap confidence intervals, Holm-Bonferroni correction, and a hash-chained `ledger.jsonl`).
2. **`scenario-bench`**: end-to-end multi-turn session simulator for **Threadline**, a fictional secondhand clothing marketplace with fabricated tools (`batch_update_listing`, `get_listing`, `web_search`, `request_documents`, `submit_for_review`), CC0-1.0 product photos, human typing pauses and backspaces, mid-generation cancellations, and offline re-scoring.

### Reproducing a Benchmark Run

```bash
cd benchmarks/pcific-bench

# 1. Preview the exact wall-clock plan before running
cargo run --release --bin pcific-bench -- plan --profile quick

# 2. Run pcific-bench against a running OpenAI-compatible server (neutral lane)
cargo run --release --bin pcific-bench -- run \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --profile quick \
  --lane default-neutral \
  --out ./runs

# 3. Run the Threadline concurrent scenario benchmark
cargo run --release --bin scenario-bench -- run \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207 \
  --repeats 5 \
  --out ./runs/threadline

# 4. Generate Markdown and HTML scoreboards from raw run logs
cargo run --release --bin pcific-bench -- report \
  --runs ./runs/<run-id> \
  --preregistration preregistration.json \
  --out ./reports/latest
```

### V12 Benchmark Results

<!-- V12_RESULTS_PLACEHOLDER: Replace this table once V12 architecture branches merge and full paired PCIFIC benchmark runs finish. -->

> **Placeholder (V12 pending):** Full head-to-head V12 results (Perence V12 vs baseline engines on identical hardware with fail-closed parity gates) will be published here after the active architecture revamp merges and completes its paired PCIFIC benchmark sweep.

| Metric | Engine / Config | DGX Spark GB10 (`sm_121a`) | RTX 5090 (`sm_120a`) | Status |
|---|---|---|---|---|
| `pcific-bench` full suite (`default-neutral`) | Perence V12 | *TBD (V12 run pending)* | *TBD (V12 run pending)* | Pending |
| `scenario-bench` Threadline (`spark-default`, 5 reps) | Perence V12 | *TBD (V12 run pending)* | *TBD (V12 run pending)* | Pending |
| `N128K` 128K needle pass rate | Perence V12 | *TBD (V12 run pending)* | *TBD (V12 run pending)* | Pending |
| Cold boot to first token (`drop_caches=3`) | Perence V12 | *TBD (V12 run pending)* | *TBD (V12 run pending)* | Pending |

### Reference Measurements Already Recorded (Pre-V12 on DGX Spark GB10)

The numbers below are already measured on DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X) and logged in [`experiments/INDEX.md`](experiments/INDEX.md):

- **Cold boot (`exp-033`):** `3.12 s` server ready (`22.0 GB` `.q4bin` image read in `2.53 s` at `14.41 GB/s`), `213 ms` first-token latency, `3.37 s` cold total from `drop_caches=3`.
- **Prose throughput (`exp-040`, 3-repeat mean, 128 tokens):** `101.1 tok/s` at `C=1`, `290.2 tok/s` (`36.3 tok/s/req`) at `C=8`, `365.4 tok/s` (`22.8 tok/s/req`) at `C=16`, and `454.8 tok/s` (`14.2 tok/s/req`) at `C=32`. On 256-token runs (`exp-028`), `C=32` reached `502.2 tok/s` end-to-end.
- **Strict JSON correctness (`exp-040`):** `171/171` (`100%`) schema-valid outputs across `C=1..32` (`384` tokens x 3 repeats).
- **`pcific-bench` quick profile (`exp-043`, `default-neutral` lane):** `H4` prose time-per-output-token `7.77 ms` (`128.7 tok/s`), `H4` JSON `11.64 ms` (`20/20` valid), `N128K` `3/3 PASS`, `H3` wave throughput `173.9 tok/s` (`C=8`) and `231.3 tok/s` (`C=16`), `B5` Jain fairness `0.976`, `B6` overload recovery `100.0%`, on-device efficiency `3.18 tok/W` at `36.2 W` mean (measured on-device, not wall power).

## Architecture Overview

Perence is organized as a 7-crate Rust workspace plus a standalone benchmark workspace:

```text
crates/
  qwen4-core/      Model geometry, NVFP4/FP8/BF16 dtypes, hardware profiles, memory budgets
  qwen4-weights/   Safetensors loader, .q4bin pre-packer, NVFP4 swizzling, SSD/RAM Engram runtime
  qwen4-kernels/   CUDA Driver API, cuBLASLt, Blackwell sm_120a/sm_121a kernels, CPU reference tests
  qwen4-cache/     BF16/FP8 paged KV allocator, BF16 SSM pool, RadixAttention, blind encrypted ZDR cache
  qwen4-rdma/      1P1D 3-queue transport (Bootstrap -> Prefill -> Transfer) over RoCE v2 + loopback mock
  qwen4-model/     40-layer Qwen4-35B-A3B forward pass + 5-layer DFlash2 block speculative verifier
  qwen4-server/    Continuous-batching GPU engine, two-lane scheduler, JSON grammar lookahead, HTTP/1.1 API
benchmarks/
  pcific-bench/    Standalone MIT benchmark workspace (pcific-bench + Threadline scenario-bench)
```

## Engram Storage Note (SSD vs RAM)

`Qwen4-35B-A3B` includes a `20.48 GB` Per-Layer Embedding (PLE) / Engram n-gram lookup table accessed during token processing. Keeping 20.48 GB pinned in host memory can starve smaller hosts or memory-capped containers, so Perence selects between two explicit policies in `resolve_engram_cache_policy` (`crates/qwen4-server/src/gpu_engine.rs` and `EngramCachePolicy` in `crates/qwen4-weights`):

- **SSD path (`EngramCachePolicy::TrimHostRss`):** Used on all hosts with under 64 GiB of effective host RAM on discrete GPUs (including any host below 32 GB RAM and 48 GiB servers), all unified-memory hosts below 96 GiB of effective RAM, and any container whose Linux cgroup v2 limit falls below those thresholds. It maps the Engram shards with `MADV_RANDOM` and `POSIX_FADV_RANDOM` so small `128-byte` lookups do not trigger wasteful readahead, and trims resident pages with `DONTNEED` so OS page cache never crowds out GPU memory or causes OOM (out-of-memory) stalls.
- **RAM-resident path (`EngramCachePolicy::RetainInHostRam`):** Enabled only on big hosts with ample headroom: discrete-GPU hosts with at least `64 GiB` of effective host DDR5 RAM (for example, RTX 5090 / RTX PRO 6000 servers) and unified-memory hosts with at least `96 GiB` of effective RAM (for example, a stock 128 GiB DGX Spark GB10, where the engine also runs dynamic memory-pressure trimming if free memory tightens). Under this policy, Perence advises `MADV_HUGEPAGE` and `POSIX_FADV_WILLNEED` so the `20.48 GB` table warms into 2 MiB transparent hugepages with zero trim syscalls during steady-state decode.

## Project Status

Perence is **under active architectural overhaul** on its way to the V12 release. The core engine builds, passes its workspace test suite, and runs live on Blackwell hardware today, but four focused architecture streams (batching/streaming, caching/memory, Blackwell kernels, and unified-memory/CPU orchestration) are still landing fixes and tuning before V12 stabilizes. Expect flags, internal crate APIs, and kernel defaults to evolve until V12 is tagged.

## Contributing

Contributions, bug reports, and benchmark reproductions on Blackwell GPUs are welcome.

- Follow strict TDD (test-driven development): write a failing test first, verify it fails, then implement the fix until green.
- Keep `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo build --release --workspace` green (and the same commands inside `benchmarks/pcific-bench`).
- Do not silence or disable compiler or Clippy lints.
- Keep the KV cache in BF16 or FP8; never quantize KV cache to 4-bit.
- Never submit proprietary prompts, credentials, private hostnames/IPs, or personal machine paths in code, tests, or benchmark artifacts.

See [`AGENTS.md`](AGENTS.md) for crate ownership and build targets.

## License

Perence and the PCIFIC benchmark suite are licensed under the **MIT License**. See [`LICENSE`](LICENSE) for full text (`Copyright (c) 2026 Pcific Marketplaces Ltd`).
