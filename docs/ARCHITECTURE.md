# Perence architecture

Running a modern 35-billion-parameter language model fast enough for live, concurrent users on a single GPU (graphics processing unit, the chip that runs neural-network math in parallel) usually fails for two reasons: the Python serving stack spends milliseconds per step in host overhead, and generic GPU kernels (small programs that run directly on the GPU) leave memory bandwidth unused when mixing short interactive chats with long documents. Perence is a native inference server (the software that loads a trained model and turns prompts into streamed replies) written from scratch in Rust and CUDA (NVIDIA's GPU programming interface). It replaces heavy Python runtimes and general-purpose serving layers with a single compiled binary purpose-built for `Qwen4-35B-A3B-NVFP4` and its `DFlash2` drafter on NVIDIA Blackwell GPUs. It works by loading pre-packed 4-bit weights directly from NVMe storage (high-speed solid-state drives), batching concurrent requests in a lock-free Rust scheduler, running custom Blackwell kernels for attention and sparse experts, and guessing several future tokens at once through speculative decoding (drafting candidate words ahead of time and checking them in a single pass). Every request stays fast because the host scheduling loop takes under a microsecond (`69-655 ns` measured across `exp-032` to `exp-040`, or `0.0003%` of a decode step in `exp-032`), keeping the GPU `93.8%-97.5%` busy (`exp-033`, `exp-035`) instead of waiting on the CPU.

## Highlights

- **Blackwell-native CUDA kernels (`crates/qwen4-kernels`):** Hand-tuned `sm_120a` and `sm_121a` kernels for NVFP4 (NVIDIA's 4-bit floating-point format with 16-element scaling blocks) Mixture-of-Experts (MoE, where only a few specialist sub-networks run per token), Gated Delta-Net (GDN, linear-time recurrence layers), Qwen Sparse Attention (QSA), Hyper-Connections, and BF16/FP8 paged attention, each backed by exact CPU reference tests.
- **Sub-4-second cold boot (`crates/qwen4-weights`):** Pre-packed `.q4bin` flat weight images with multi-file-descriptor parallel readers and `O_DIRECT` loading. Measured on DGX Spark GB10 after `drop_caches=3`: `3.12 s` to ready (`22.0 GB` loaded in `2.53 s` at `14.41 GB/s`), `3.37 s` to first generated token (`exp-033`); warm reload on RTX 5090 takes `~2.6 s`.
- **Continuous batching and interactive scheduling (`crates/qwen4-server`):** Up to 64 concurrent slots (auto-sized from available GPU memory: 64 slots at 48 GiB VRAM or more, 32 at 28 GiB or more, otherwise 16), CUDA Graph (recorded GPU command sequence replayed in one call) capture caching, Copy-on-Write (CoW, sharing unchanged memory pages until modified) prefix pinning, chunked prefill so long prompts do not stall active streams, and native `none`/`low`/`medium` thinking budgets.
- **Exact KV cache precision (`crates/qwen4-cache`):** Key-Value (KV, the attention memory of earlier tokens) cache stays in BF16 (16-bit brain float, default on unified memory) or FP8 E4M3 (8-bit float, default on discrete GPUs), never quantized to 4-bit.
- **Two-factor blind encrypted ZDR cache (`crates/qwen4-cache`):** Lock-free HKDF-SHA256 + AES-256-GCM RAM-only checkpoint cache bound to a caller-supplied `x-perence-cache-key`, with cryptographic erasure via `DELETE /v1/cache/run/{id}` and zero-retention bypass via `Cache-Control: no-store`.
- **Lossless JSON Schema lookahead and extension hook (`crates/qwen4-server`):** Grammar-constrained structured output for OpenAI `tools` and `response_format: json_schema` (`171/171`, `100%` valid across `C=1..32` in `exp-040`), plus a zero-overhead `RequestExtension` trait for downstream headers and routing without polluting the engine.
- **Optional 1P1D disaggregated serving (`crates/qwen4-rdma`):** Layer-wise pipelined KV and State-Space Model (SSM) transfers over RoCE v2 (`libibverbs`) for split prefill/decode deployments, with a loopback transport for local testing.

## Workspace layout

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

## Engram storage (SSD vs RAM)

`Qwen4-35B-A3B` includes a `20.48 GB` Per-Layer Embedding (PLE) / Engram n-gram lookup table accessed during token processing. Keeping 20.48 GB pinned in host memory can starve smaller hosts or memory-capped containers, so Perence selects between two explicit policies in `resolve_engram_cache_policy` (`crates/qwen4-server/src/gpu_engine.rs` and `EngramCachePolicy` in `crates/qwen4-weights`):

- **SSD path (`EngramCachePolicy::TrimHostRss`):** Used on all hosts with under 64 GiB of effective host RAM on discrete GPUs (including any host below 32 GB RAM and 48 GiB servers), all unified-memory hosts below 96 GiB of effective RAM, and any container whose Linux cgroup v2 limit falls below those thresholds. It maps the Engram shards with `MADV_RANDOM` and `POSIX_FADV_RANDOM` so small `128-byte` lookups do not trigger wasteful readahead, and trims resident pages with `DONTNEED` so OS page cache never crowds out GPU memory or causes OOM (out-of-memory) stalls.
- **RAM-resident path (`EngramCachePolicy::RetainInHostRam`):** Enabled only on big hosts with ample headroom: discrete-GPU hosts with at least `64 GiB` of effective host DDR5 RAM (for example, RTX 5090 / RTX PRO 6000 servers) and unified-memory hosts with at least `96 GiB` of effective RAM (for example, a stock 128 GiB DGX Spark GB10, where the engine also runs dynamic memory-pressure trimming if free memory tightens). Under this policy, Perence advises `MADV_HUGEPAGE` and `POSIX_FADV_WILLNEED` so the `20.48 GB` table warms into 2 MiB transparent hugepages with zero trim syscalls during steady-state decode.

## Project status

Perence is **under active architectural overhaul** on its way to the V12 release. The core engine builds, passes its workspace test suite, and runs live on Blackwell hardware today, but four focused architecture streams (batching/streaming, caching/memory, Blackwell kernels, and unified-memory/CPU orchestration) are still landing fixes and tuning before V12 stabilizes. Expect flags, internal crate APIs, and kernel defaults to evolve until V12 is tagged.
