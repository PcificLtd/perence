# spark-qwen4-1p1d

Native Rust + CUDA 1P1D (Disaggregated Prefill / Decode) inference engine purpose-built for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on dual NVIDIA DGX Spark (GB10 `sm_121`, 121 GiB unified LPDDR5X, dual 200 Gbps ConnectX-7 RoCE v2).

## Build and Verification Commands

- Test workspace: `cargo test --workspace`
- Lint workspace: `cargo clippy --workspace --all-targets`
- Release build: `cargo build --release --workspace`
- CUDA + RDMA build on DGX Spark (`node-1` / `node-2`):
  `cargo build --release --workspace --features cuda,rdma`

## Crate Ownership

- `crates/qwen4-core`: Exact `Qwen4-35B-A3B` and `DFlash2` config constants, dtype definitions (BF16, FP8 E4M3, NVFP4 E2M1 block-16), memory budget calculations, and engine roles.
- `crates/qwen4-weights`: Selective `safetensors` parser/loader (skips `model.visual.*` and `mtp.*`), horizontal weight fusion (`QKV`, `gate+up`), NVFP4 pre-packer, and GB10 SSD-backed `mmap` PLE/Engram n-gram table with `posix_fadvise(WILLNEED)` prefetching and 1 GiB sliced `MADV_DONTNEED` trimming.
- `crates/qwen4-kernels`: Native Rust CUDA backend (`NVIDIA/cuda-rust` / CUDA Driver API + `cuBLASLt` + PTX/Tile kernels compiled for `sm_121` and `HIDDEN_SIZE = 2048`), 5 fused Qwen4 kernels, GB10 18 MiB L2 persistence helpers, and exact CPU reference implementations for numerical TDD.
- `crates/qwen4-cache`: Hybrid BF16/FP8 paged KV allocator (300K token pool), BF16 SSM slot pool (30 MiB/slot), DFlash2 2,048-token sliding-window KV cache, and Hybrid RadixAttention prefix tree.
- `crates/qwen4-rdma`: 1P1D 3-queue transport (`Bootstrap -> Prefill -> Transfer`), layer-wise pipelined RDMA KV+SSM page transfers over RoCE v2 (`libibverbs`), delta-prefix transfer negotiation, and local loopback mock transport for deterministic tests.
- `crates/qwen4-model`: Exact 40-layer `Qwen4-35B-A3B` forward pass (30 linear + 10 QSA sparse full + Hyper-Connections + layer-2 PLE + 256-expert MoE + shared expert) and 5-layer `DFlash2` block verifier.
- `crates/qwen4-server`: Async overlap scheduler, OpenAI-compatible HTTP server, and CLI binary supporting `--role prefill`, `--role decode`, `--role router`, and `--role hybrid`.

## Rules

- Strict TDD: write failing tests first, verify failure, then implement until green.
- Never disable or suppress clippy/rustc lints.
- Keep KV cache in BF16 (default) or FP8 (opt-in); never quantize KV cache to 4-bit.
