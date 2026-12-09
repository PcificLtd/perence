# Perence architecture

Running a large sparse language model fast enough for live, concurrent users on modern GPUs (graphics processing units, chips that run parallel matrix math) usually stalls in two places: a Python serving layer burns milliseconds per token in CPU scheduling overhead, and generic GPU kernels (small programs that execute directly on the GPU) waste memory bandwidth when short interactive chats collide with long document prefills. Perence is a native inference engine (the runtime that loads trained weights and turns prompts into streamed tokens) written from scratch in Rust and CUDA (NVIDIA's GPU programming interface) with zero Python runtime on the hot path. It targets NVIDIA Blackwell GPUs (`sm_120a` and `sm_121a`) and future hardware, starting with `Qwen4-35B-A3B-NVFP4` and its `DFlash2` drafter as its current flagship reference architecture.

Perence keeps GPU utilization high (`93.8%` to `97.5%` measured in `exp-033` and `exp-035`) by combining five subsystems in a single compiled binary:
1. Pre-packed 4-bit weight images (`.q4bin`) streamed straight from storage with multi-file-descriptor `O_DIRECT` readers.
2. Hand-tuned Blackwell `sm_120a`/`sm_121a` CUDA and PTX (Parallel Thread Execution, NVIDIA's low-level GPU assembly) kernels for end-to-end NVFP4 math, sparse Mixture-of-Experts, and paged FP8 attention.
3. A continuous-batching Rust GPU engine with sub-microsecond host scheduling (`69` to `655 ns` measured in `exp-032` to `exp-040`), mixed prefill/decode execution, and multi-slot `DFlash2` speculative verification.
4. Multi-tier prefix and state caching (Hybrid RadixAttention, Copy-on-Write pinning, `.q4state` frozen tool snapshots, and a two-factor blind encrypted RAM cache).
5. Hardware-aware control and observability through a two-tier adaptive Engine Control Unit (ECU), optional 1P1D RoCE v2 RDMA disaggregation, and zero-VRAM-overhead `PerenceUI` telemetry.

## Workspace layout

Perence is organized as a 10-crate Rust workspace plus a standalone MIT-licensed benchmark workspace:

```text
crates/
  qwen4-core/      Model geometry, NVFP4/FP8/BF16 dtypes, live CUDA HardwareProfile, memory budgets
  qwen4-weights/   Safetensors loader, .q4bin flat packer, NVFP4 128x4 swizzling, SSD/RAM Engram runtime
  qwen4-kernels/   CUDA Driver API, cuBLASLt, Blackwell sm_120a/sm_121a kernels (V7-V34), CPU reference tests
  qwen4-cache/     FP8/BF16 paged KV pool, BF16 SSM pool, RadixAttention, .q4state, blind encrypted ZDR cache
  qwen4-rdma/      1P1D 3-queue transport (Bootstrap -> Prefill -> Transfer) over RoCE v2 + loopback mock
  qwen4-model/     40-layer Qwen4-35B-A3B forward pass, CUDA graph planner, 5-layer DFlash2 block verifier
  qwen4-server/    Continuous-batching GPU engine, adaptive ECU, JSON grammar lookahead, vision, HTTP/1.1 API
  perence-5090/    Dedicated RTX 5090 runtime: Green Context SM partitions, L2 arena, 32 GiB VRAM planner, SHM
  perence-probe/   0 MiB VRAM Linux telemetry probe (NVML, sysfs, /dev/shm ring, log tailing over WebSocket)
  perence-hub/     Local PerenceUI server (127.0.0.1:7777), SSH tunnel manager, DVR store, benchmark runner
benchmarks/
  pcific-bench/    Standalone MIT benchmark workspace (pcific-bench + Threadline scenario-bench)
```

## Reference model pipeline (`Qwen4-35B-A3B-NVFP4` + `DFlash2`)

The current flagship target in `qwen4-core` and `qwen4-model` is `Qwen4-35B-A3B-NVFP4`, a 40-layer hybrid architecture (`hidden_size = 2048`, `vocab_size = 248,320`) pairing two layer families with sparse Mixture-of-Experts (MoE, where a router picks only a few specialist sub-networks per token):

- **30 Linear Attention layers (Gated Delta-Net, GDN):** Constant-memory recurrent layers (`16` key heads x `128`, `32` value heads x `128`, `conv1d` kernel width `4`) whose recurrent State-Space Model (SSM, fixed-size running memory per request) state lives in a dedicated BF16 slot pool (`crates/qwen4-cache/src/ssm_pool.rs`).
- **10 Full Attention layers (Qwen Sparse Attention, QSA):** Placed every 4th layer (`16` query heads, `2` KV heads, `head_dim = 256`, `0.25` partial RoPE) with a block-sparse indexer (`budget = 2,048` tokens, `4x` compression) and paged KV cache (`16` tokens per page).
- **Hyper-Connections and Layer-1 PLE/Engram:** 4-stream Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`) mix residual streams across layers, and zero-indexed layer 1 (`ple_layer_ids: [2]` in 1-indexed HuggingFace metadata) injects a `20.48 GB` Per-Layer Embedding (PLE) / Engram 3-gram lookup table (`8` heads per n-gram).
- **256-Expert Sparse MoE + Shared Expert:** Each token routes to `top-8` of `256` NVFP4 experts (`moe_intermediate_size = 512`) alongside a dense shared expert (`512`).
- **5-Layer `DFlash2` Speculative Drafter + Qwen3-VL Vision:** An optional 5-layer `DFlash2` drafter reads hidden-state taps from linear-attention layers to propose multi-token blocks verified in one target forward pass, and `qwen4_vision.rs` runs the Qwen3-VL vision encoder for multimodal requests.

## Blackwell kernel pipeline (`crates/qwen4-kernels`)

Rather than depending on PyTorch, Triton, or CUTLASS wrappers, `qwen4-kernels` talks directly to the NVIDIA CUDA Driver API (`libcuda`) and `cuBLASLt` from Rust, loading a single architecture-specific `.cubin` compiled from `crates/qwen4-kernels/kernels/qwen4_sm120.cu` (which includes `qwen4_sm121.cu` and versioned headers through `qwen4_sm120_v34.cuh`):

- **End-to-end NVFP4 E2M1 block-16 math:** Dense projections, routed MoE experts, and `lm_head` (when `--nvfp4-lm-head` or `--profile gb10` is enabled) run natively in NVFP4 (NVIDIA's 4-bit floating-point format with one FP8 E4M3 scale factor per 16 weights). Quantizing `lm_head.weight` removes roughly `223 MB` of memory traffic per decode token and activates the fused NVFP4 `lm_head` + GPU Top-K kernels.
- **Swizzled `cuBLASLt` FP4 prefill:** Passing `--swizzle-nvfp4-scales` stores `128 x 4` swizzled NVFP4 scale factors in `.q4bin` so large prefill chunks dispatch directly onto Blackwell FP4 Tensor Cores via `cuBLASLt`.
- **Fused Blackwell microkernels:** Custom kernels fuse Hyper-Connection injection with RMSNorm and down-projection, 4-way GDN input projection + causal `conv1d`, router scoring + shared-expert gate/up, multi-slot GDN recurrence and paged FP8 attention, and GPU-side Top-K softmax/filter/stochastic verify. Every kernel family is backed by an exact CPU reference implementation in `crates/qwen4-kernels/src/fused_ops.rs` for numerical test-driven development (TDD).
- **Hardware-specific Blackwell controls:**
  - **Programmatic Dependent Launch (PDL):** `cuLaunchKernelEx` PDL overlap (`griddepcontrol`) is enabled on `sm_120a` discrete GPUs (RTX 5090, RTX PRO 6000) and compiled out on GB10 (`__CUDA_ARCH__ != 1210`) where PDL regressed `C = 1` latency by `7.7%`.
  - **L2 cache persistence and eviction policies:** On discrete Blackwell GPUs with large L2 caches (96 MiB on RTX 5090 with 60 MiB persisting, 128 MiB on RTX PRO 6000 with 96 MiB persisting), single-stream decode pins the active SSM bank in L2 and releases it when switching to concurrent batches (`L2::evict_first`, `L2::evict_last`, `L2::evict_normal`).
  - **Tier-0 `%globaltimer` ring tracing:** A predicated-off device pointer (`g_perence_trace_ring`) stamps verify and draft timestamps on GPU with near-zero cost when tracing is disabled and exposes recent rounds via `GET /debug/traces/recent`.
  - **Startup ABI validation:** On GB10 unified memory, `validate_gb10_v33_cubin` enforces that the loaded cubin contains the V33 kernel ABI so legacy `qwen4_sm121.cubin` builds fail fast instead of silently degrading.

## Memory layout, KV cache precision, and boot pipeline

### Exact KV cache policy (`crates/qwen4-cache`)

Perence stores full-attention Key-Value (KV, the cached attention history of prior tokens) pages in `16`-token blocks and explicitly forbids 4-bit KV quantization (`CoreError::UnsupportedKvDtype` / `CacheError::UnsupportedKvDtype`):

- **Default on all Blackwell GPUs (`sm_120a` and `sm_121a`):** `FP8E4M3` (1 byte per element plus per-head FP32 scales). FP8 KV halves KV memory bandwidth compared to BF16 and is required for continuous batching, CUDA decode graphs, and FP8 Tensor Core QSA attention.
- **Opt-in `BF16` (`--kv-dtype bf16`):** Preserved for diagnostic and accuracy checks, but emits a startup warning on Blackwell because it forces single-stream mode (`max_concurrent_slots = 1`) and disables CUDA decode graphs and FP8 Tensor Core attention.
- **Dynamic VRAM capacity sizing (`vram_capacity_defaults`):**
  - `>= 48 GiB` VRAM or unified memory (DGX Spark GB10 128 GiB, RTX PRO 6000 96 GiB): `128K` context (`131,072` tokens), `64` concurrent slots, target `49,152` KV pages (`786,432` cached tokens, ~`7.6 GiB` in FP8).
  - `28..48 GiB` VRAM (RTX 5090 32 GiB): `64K` context (`65,536` tokens), `32` concurrent slots, target `20,000` KV pages (`320,000` cached tokens).
  - `< 28 GiB` VRAM: `64K` context, `16` concurrent slots, target `20,000` KV pages.
  - Default prefill chunk (`resolve_prefill_chunk`): `2,048` tokens on GB10, RTX 5090, and RTX PRO 6000 (`1,024` on discrete GPUs below `28 GiB` VRAM with `>= 96` SMs; `256` on smaller cards).

### Sub-4-second cold boot (`crates/qwen4-weights`)

Loading raw `safetensors` shards on every boot repeats packing, fusion, and page-cache churn. `qwen4-weights` pre-packs fused, quantized weights into a single `.q4bin` flat image with 4 KiB alignment and streams it with multi-file-descriptor readers (`direct` NVMe `O_DIRECT`, `warm` OS page cache, or `network` sequential ring). On DGX Spark GB10 from a cold OS cache (`drop_caches=3`), `exp-033` measured `3.12 s` to server ready (`22.0 GB` read in `2.53 s` at `14.41 GB/s`) and `3.37 s` to the first generated token. Startup overlaps `.q4bin` DMA streaming with `cuBLASLt` plan setup, tokenizer and 24K shortlist initialization, Engram mmap open, and `.q4state` preloading.

### Engram storage policy (SSD vs host RAM)

The Layer-1 PLE/Engram n-gram lookup table is `20.48 GB`, which can starve smaller hosts or memory-limited containers if pinned blindly. `resolve_engram_cache_policy` (`crates/qwen4-server/src/gpu_engine.rs`) picks between two policies using the minimum of `/proc/meminfo` `MemTotal` and any Linux cgroup v2 memory limit:

- **SSD path (`EngramCachePolicy::TrimHostRss`):** Enforced on every host with under `32 GiB` RAM, discrete-GPU hosts under `64 GiB` host RAM, unified-memory hosts under `96 GiB` effective RAM, and containers whose cgroup v2 limit falls below those thresholds. Maps Engram shards with `MADV_RANDOM` and `POSIX_FADV_RANDOM` so `128-byte` lookups avoid wasteful OS readahead, and trims resident pages with `MADV_DONTNEED` so OS page cache never crowds out GPU memory.
- **RAM-resident path (`EngramCachePolicy::RetainInHostRam`):** Enabled on discrete-GPU hosts with at least `64 GiB` host RAM and unified-memory hosts with at least `96 GiB` effective RAM (such as a 128 GiB DGX Spark GB10, where the adaptive ECU still triggers pressure-based trimming if free memory drops). Advises `MADV_HUGEPAGE` and `POSIX_FADV_WILLNEED` so the table warms into 2 MiB transparent hugepages without steady-state trim syscalls.

## Continuous batching, mixed prefill/decode, and DFlash2 verification

`crates/qwen4-server` pairs a single-stream fast path with a paged continuous-batching GPU pool (`ConcurrentGpuPool` + `ConcurrentScheduler`):

- **Single-stream fast path (`C = 1`):** When one request is active and no other job is queued, the engine executes on contiguous single-stream buffers with CUDA Graph decode replay, L2-pinned SSM state (on discrete Blackwell GPUs), suffix drafting, `DFlash2` or MTP speculative verification, and optimistic lazy JSON Schema grammar checking.
- **Seamless transition to continuous batching (`C = 2..64`):** When additional requests arrive, the engine transfers live single-stream state into a paged slot without recomputation and runs batched multi-slot decode steps alongside chunked prefills (`mixed prefill/decode`), admitting new arrivals and servicing control calls (`/v1/prewarm`, cache eviction) between steps without draining active slots. When concurrency drops back to a single long-running request, it promotes that straggler back onto the single-stream fast path.
- **Concurrent speculative decoding (`ConcurrentSpecPool`):** When `--dflash2-dir` and `--nvfp4-lm-head` are enabled and the V25+ kernel suite is loaded, the pool reserves a concurrent speculative slab so multiple slots can draft and verify `DFlash2` token blocks in parallel, with fast recurrent rollback (`gdn_replay_all30_multi_slot_v25_sm120`) on rejected draft tokens.
- **Structured output and thinking budgets:** Lossless JSON Schema structural lookahead (`json_grammar.rs`) constrains OpenAI `tools` and `response_format: json_schema` generation (`171/171`, `100%` schema-valid across `C = 1..32` in `exp-040`), alongside native `none`/`low`/`medium` thinking budgets and a zero-overhead `RequestExtension` trait for custom routing and header hooks.

## Prefix caching, ZDR security, and 1P1D RDMA

- **Hybrid RadixAttention, CoW pinning, and `.q4state` snapshots (`crates/qwen4-cache`):** Shared prompt prefixes reuse paged KV blocks via a radix tree and Copy-on-Write (CoW, sharing unchanged pages until a branch writes new tokens) pinning, while `--bake-state` / `--state-dir` pre-bake frozen `.q4state` tool-prefix snapshots with hardware CRC32C verification.
- **Two-factor blind encrypted ZDR cache (`ephemeral_blind_cache.rs`):** A lock-free RAM-only checkpoint cache using `HKDF-SHA256` key derivation and `AES-256-GCM` authenticated encryption bound to a caller-supplied `x-perence-cache-key`. Callers can cryptographically erase a run with `DELETE /v1/cache/run/{id}` (synchronized via `RunDeletionFence`) or bypass retention with `Cache-Control: no-store` (which also triggers stream-ordered VRAM scrubbing via `cuMemsetD8Async`).
- **Optional 1P1D disaggregated serving (`crates/qwen4-rdma`):** Built with `--features cuda,rdma`, implements a 3-queue lifecycle (`Bootstrap -> Prefill -> Transfer`) for layer-wise pipelined KV and SSM page transfers over ConnectX-7 RoCE v2 (`libibverbs`) with delta-prefix negotiation, plus an in-process loopback transport for local CI testing.

## Adaptive ECU, `perence-5090`, and PerenceUI observability

- **Two-tier adaptive ECU (`crates/qwen4-server/src/adaptive_ecu.rs`):** Derives thresholds parametrically from live `HardwareProfile` attributes (`sm_count`, `l2_cache_bytes`, `unified_memory`, `target_arch`) and supports three operating profiles via `--power-mode full|auto|eco`: `full` removes SM clock caps and thermal derating, `auto` (default) caps clocks near the memory-bandwidth knee at low concurrency while boosting immediately for prefill/high batch and smoothing thermals above 75 C, and `eco` prioritizes lowest power/temperature (65 C guard, capped draft depth, smaller chunks, 3 ms admission coalescing).
- **Dedicated RTX 5090 runtime (`crates/perence-5090`):** Pre-allocates static CUDA Green Context SM partitions (`170/0`, `40/130`, `72/98`) to isolate interactive decode SMs from prefill SMs on RTX 5090 (`170` SMs, `96 MiB` L2 / `60 MiB` persisting, `32 GiB` GDDR7), plans unified 32 GiB VRAM capacity (`64K` default, expandable with host swap), and publishes live engine metrics to `/dev/shm/perence_telemetry.shm`.
- **Zero-VRAM-overhead telemetry (`crates/perence-probe` + `crates/perence-hub` + `web/PerenceUI`):** `perence-probe` runs as a single-threaded Linux daemon consuming `0 MiB` of GPU VRAM, sampling NVML, sysfs, the 4 KiB `/dev/shm/perence_telemetry.shm` ring (`5 Hz`), and engine log files. `perence-hub` runs on your workstation (`http://127.0.0.1:7777`), manages SSH tunnels to remote GPU nodes, persists DVR replay timelines, exposes `/api/discover`, and wraps benchmark commands via `perence-hub bench` so phases, logs, and metrics stream directly into the live UI.
