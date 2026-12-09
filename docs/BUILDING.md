# Building and running Perence

## Supported hardware

Perence targets NVIDIA Blackwell GPUs (compute capability `12.x`) running Linux with CUDA 12.8+ / 13.x:

| Target GPU | CUDA Arch | SMs / L2 Cache | Memory | Default KV Cache | Default Prefill Chunk | Default Context / Slots |
|---|---|---|---|---|---|---|
| **NVIDIA DGX Spark GB10** | `sm_121a` | 48 SMs / 24 MiB L2 | 128 GiB unified LPDDR5X | FP8 E4M3 (`bf16` opt-in) | 2,048 tokens | 128K tokens / 64 slots |
| **NVIDIA GeForce RTX 5090** | `sm_120a` | 170 SMs / 96 MiB L2 | 32 GiB discrete GDDR7 | FP8 E4M3 (`bf16` opt-in) | 2,048 tokens | 64K tokens / 32 slots |
| **NVIDIA RTX PRO 6000 Blackwell** | `sm_120a` | 188 SMs / 128 MiB L2 | 96 GiB discrete GDDR7 | FP8 E4M3 (`bf16` opt-in) | 2,048 tokens | 128K tokens / 64 slots |

Smaller discrete GPUs (below `28 GiB` VRAM) default to `64K` context, `16` slots, and a `1,024`-token prefill chunk (`256` on GPUs with fewer than `96` SMs).

CPU-only hosts (including macOS and non-GPU Linux) can build and run the full workspace test suite (`cargo test --workspace`), which exercises all CPU numerical reference kernels, cache allocators, scheduler state machines, HTTP/OpenAI parsers, and RDMA loopback tests without a GPU.

## Quick start (tests on any machine)

### 1. Run tests and lint (no GPU required)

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

### Compiling the Blackwell device cubin

Both `sm_120a` and `sm_121a` compile from the unified kernel source `crates/qwen4-kernels/kernels/qwen4_sm120.cu` (which includes `qwen4_sm121.cu` and adds the full V7 through V34 Blackwell kernel suite). Do **not** compile the legacy `qwen4_sm121.cu` standalone: GB10 startup validates the V33 kernel ABI and rejects legacy `qwen4_sm121.cubin` builds.

```bash
# DGX Spark GB10 (sm_121a)
# Uses -gencode arch=compute_121a,code=sm_121a because CUDA 13.0 rejects -arch=sm_121a for mma.block_scale.
nvcc -O3 -gencode arch=compute_121a,code=sm_121a --use_fast_math -DQWEN4_ENABLE_PDL -cubin \
  crates/qwen4-kernels/kernels/qwen4_sm120.cu \
  -o target/qwen4_sm121a.cubin

# RTX 5090 or RTX PRO 6000 Blackwell (sm_120a)
nvcc -O3 -gencode arch=compute_120a,code=sm_120a --use_fast_math -DQWEN4_ENABLE_PDL -cubin \
  crates/qwen4-kernels/kernels/qwen4_sm120.cu \
  -o target/qwen4_sm120a.cubin
```

Why `-DQWEN4_ENABLE_PDL` is passed on both targets: Programmatic Dependent Launch (PDL, a Blackwell hardware feature that lets a dependent GPU kernel begin setup before the prior kernel finishes) is guarded in `qwen4_sm120.cu` with `__CUDA_ARCH__ != 1210` and enabled at runtime only on `sm_120a`, so `sm_120a` GPUs get PDL overlap while `sm_121a` (GB10) compiles it out cleanly.

When `--cubin` (`CUBIN_PATH`) is omitted, `qwen4_live_server` inspects the live GPU compute capability and probes `target/` (then the binary directory) for `qwen4_sm121a.cubin` first on GB10 and `qwen4_sm120a.cubin` first on RTX 5090 / RTX PRO 6000 before falling back to `qwen4_sm121.cubin` or `qwen4_sm120.cubin`.

## Running the server

### DGX Spark GB10 (`sm_121a`)

Use `--profile gb10` (which sets FP8 E4M3 KV cache and `--nvfp4-lm-head`), plus `--swizzle-nvfp4-scales` for `cuBLASLt` FP4 Tensor Core prefill and `--dflash2-dir` for speculative decoding:

```bash
./target/release/qwen4_live_server \
  --host 0.0.0.0 \
  --port 8000 \
  --profile gb10 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_sm121a.cubin \
  --dflash2-dir /path/to/DFlash2 \
  --swizzle-nvfp4-scales
```

### RTX 5090 / RTX PRO 6000 Blackwell (`sm_120a`)

Pass `--nvfp4-lm-head` and `--swizzle-nvfp4-scales` (FP8 E4M3 KV cache is already the Blackwell default):

```bash
./target/release/qwen4_live_server \
  --host 0.0.0.0 \
  --port 8000 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_sm120a.cubin \
  --dflash2-dir /path/to/DFlash2 \
  --nvfp4-lm-head \
  --swizzle-nvfp4-scales
```

For dedicated RTX 5090 deployments with static Green Context SM partitioning (`170/0`, `40/130`, `72/98`), a 96 MiB L2 / 60 MiB persisting arena, and 32 GiB VRAM planning, you can also build and run `perence-5090`:

```bash
cargo build --release --features cuda -p perence-5090
```

## Continuous batching, DFlash2, and single-stream fallback

Understanding what activates continuous batching and DFlash2 avoids silent single-stream fallback:

- **Continuous batching (`max_concurrent_slots > 1`) requires:**
  1. **FP8 E4M3 KV cache** (default on all Blackwell GPUs; passing `--kv-dtype bf16` on Blackwell disables continuous batching, CUDA decode graphs, and FP8 Tensor Core QSA attention, forcing `max_concurrent_slots = 1`).
  2. **`--nvfp4-lm-head`** (enabled automatically by `--profile gb10`, or via `NVFP4_LM_HEAD=1`). Quantizing `lm_head.weight` to NVFP4 saves ~223 MB of memory traffic per token and enables the fused NVFP4 `lm_head` + GPU Top-K kernels required by the concurrent batching pool. Omitting `--nvfp4-lm-head` keeps `lm_head` in BF16 and falls back to single-stream mode (`max_concurrent_slots = 1`).
  3. **A `qwen4_sm120.cu` cubin** containing the V13 multi-slot GDN and paged-attention kernels.
  4. **Prefill chunk >= 64 tokens** (the `2,048`-token default satisfies this) and enough free VRAM / unified memory for at least 2 concurrent slots.
- **DFlash2 speculative decoding (`--dflash2-dir <PATH>`) requires:**
  1. **`--nvfp4-lm-head`** (or `--profile gb10`) for the fused NVFP4 `lm_head` + GPU Top-K verification path.
  2. **A `qwen4_sm120.cu` cubin** containing the V15 DFlash2 kernel suite (and V25+ kernels for concurrent multi-slot DFlash2 speculation).
- **Single-stream fast path:** When continuous batching is enabled and only one request is active with no other requests queued, the engine automatically runs that request on the optimized single-stream path (CUDA Graph replay, L2-pinned SSM state on discrete GPUs, grammar lookahead, suffix drafting) and transitions seamlessly into the multi-slot pool when a second request arrives.

## Key server flags

Run `./target/release/qwen4_live_server --help` for the complete list:

- `--model-dir <PATH>` (env `MODEL_DIR`): path to the `Qwen4-35B-A3B-NVFP4` safetensors checkpoint directory.
- `--cache-image <PATH>` (env `CACHE_IMAGE`): optional path to the pre-packed `.q4bin` flat weight image for sub-4-second cold boots.
- `--cubin <PATH>` (env `CUBIN_PATH`): path to `qwen4_sm121a.cubin` or `qwen4_sm120a.cubin` (auto-detected by SM if omitted).
- `--profile <gb10>`: hardware preset for DGX Spark GB10 (sets `--kv-dtype fp8` and `--nvfp4-lm-head`, respecting explicit overrides).
- `--dflash2-dir <PATH>` (env `DFLASH2_DIR`): optional `DFlash2` block drafter checkpoint directory (`config.json` + `model.safetensors`).
- `--nvfp4-lm-head` / `--no-nvfp4-lm-head` (env `NVFP4_LM_HEAD`): quantize `lm_head.weight` to NVFP4 (~223 MB less traffic per token; required for continuous batching and DFlash2).
- `--swizzle-nvfp4-scales` / `--no-swizzle-nvfp4-scales` (env `SWIZZLE_NVFP4_SCALES`): store `128 x 4` swizzled NVFP4 scale factors in `.q4bin` for `cuBLASLt` FP4 Tensor Core prefill.
- `--kv-dtype <bf16|fp8>` (env `KV_DTYPE`): override KV cache precision. Defaults to `fp8` (`FP8E4M3`) on all Blackwell GPUs; `bf16` is opt-in and forces single-stream mode on Blackwell. 4-bit KV cache is never used.
- `--max-prefill-chunk <N>` (env `QWEN4_MAX_PREFILL_CHUNK`): override prefill chunk size. Defaults at runtime to `2048` on DGX Spark GB10, RTX 5090, and RTX PRO 6000 (`1024` on discrete GPUs below 28 GiB VRAM).
- `--max-seq-len <N>` (env `MAX_SEQ_LEN`): override maximum KV cache sequence length (`131072` on >= 48 GiB VRAM, else `65536`).
- `--max-concurrent-slots <N>` (env `QWEN4_MAX_CONCURRENT_SLOTS`): cap concurrent request slots (`1..=64`; defaults to `64` on >= 48 GiB VRAM, `32` on >= 28 GiB, else `16`).
- `--power-mode <full|auto|eco>` (env `QWEN4_POWER_MODE`): adaptive ECU power and thermal scheduling profile (default `auto`).
- `--load-mode <auto|direct|warm|network>` (env `LOAD_MODE`): `.q4bin` storage reader mode (`direct` uses NVMe `O_DIRECT`, `warm` uses OS page cache, `network` uses sequential streaming).
- `--enable-ssd-engram` / `--no-ssd-engram`: toggle the Layer-1 SSD/RAM PLE/Engram n-gram table runtime (enabled by default).
- `--enable-vision` / `--no-vision`: toggle the Qwen3-VL vision encoder (enabled by default).

## Sending a test request

Send a request to the OpenAI-compatible HTTP/1.1 API:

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

Operational endpoints exposed by `qwen4_live_server`:

- `GET /ping` and `GET /health`: readiness and liveness probes.
- `GET /v1/models`: lists the served model ID.
- `POST /v1/chat/completions`: OpenAI-compatible chat completions (streaming SSE and non-streaming, tool calling, `response_format: json_schema`, thinking budgets, multimodal vision inputs).
- `POST /v1/prewarm`: pre-warms cached prefixes without draining active decode slots.
- `DELETE /v1/cache/run/{id}`: cryptographic erasure of a run's entries in the two-factor blind encrypted RAM cache.
- `GET /debug/profile`, `GET /debug/ecu`, `GET /debug/kernel-coverage`, `GET /debug/traces/recent`: live hardware scaling, ECU state, kernel dispatch coverage, and device `%globaltimer` round traces.
