# Building and running Perence

## Supported hardware

Perence targets NVIDIA Blackwell GPUs (compute capability `12.x`) running Linux with CUDA 12.8+ / 13.x:

| Target GPU | CUDA Arch | SMs / L2 Cache | Memory | Default KV Cache | Default Context |
|---|---|---|---|---|---|
| **NVIDIA DGX Spark GB10** | `sm_121a` | 48 SMs / 24 MiB L2 | 128 GiB unified LPDDR5X | BF16 (FP8 opt-in) | 128K tokens |
| **NVIDIA GeForce RTX 5090** | `sm_120a` | 170 SMs / 96 MiB L2 | 32 GiB discrete GDDR7 | FP8 E4M3 | 64K tokens |
| **NVIDIA RTX PRO 6000 Blackwell** | `sm_120a` | 188 SMs / 128 MiB L2 | 96 GiB discrete GDDR7 | FP8 E4M3 | 128K tokens |

CPU-only hosts (including macOS and non-GPU Linux) can build and run the full workspace test suite (`cargo test --workspace`), which exercises all CPU numerical reference kernels, cache allocators, scheduler state machines, HTTP/OpenAI parsers, and RDMA loopback tests without a GPU.

## Quick start (tests on any machine)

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

## Running the server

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
