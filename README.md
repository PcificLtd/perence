<p align="center">
  <!-- Logo concept swap: replace "cart" with "monolith", "prism" or "lanes" below (see assets/README.md) -->
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/perence-cart-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/perence-cart-light.svg">
    <img alt="Perence" src="assets/perence-cart-light.svg" height="72">
  </picture>
</p>

<p align="center">
  <strong>Bare-metal LLM inference in Rust and CUDA for NVIDIA Blackwell and next-generation hardware.</strong><br>
  Built from scratch to push time to first token, prefill throughput, decode latency, high-concurrency stability, and memory efficiency to the silicon ceiling.
</p>

<p align="center">
  <a href="https://business.pcific.ai/perence"><strong>Perence Page</strong></a> &middot;
  <a href="https://business.pcific.ai/blogs/perence"><strong>V1 to V24 Engineering Blog</strong></a> &middot;
  <a href="https://business.pcific.ai/blogs/nvidia-inception"><strong>PCIFIC Joins NVIDIA Inception</strong></a> &middot;
  <a href="https://business.pcific.ai/"><strong>PCIFIC Business</strong></a>
</p>

<p align="center">
  <img src="assets/perence-ui-live.gif" alt="PerenceUI live RTX 5090 silicon telemetry showing 170 SMs transitioning between blue Decode and orange Prefill alongside tok/s, GDDR7 memory flow, and 60 MiB L2 persistence" width="100%">
  <br>
  <sub>Live <code>PerenceUI</code> silicon telemetry on an RTX 5090 (<code>0 MiB</code> VRAM overhead): 170-SM grid switching in real time between Decode (blue) and Prefill (orange), GDDR7 bus flow, <code>60.0 MiB</code> L2 Persist Arena, and live token throughput.</sub>
</p>

---

## Why Perence

Most inference stacks wrap GPU math inside a Python runtime, trading milliseconds of CPU scheduling overhead, memory fragmentation, and coarse kernel launches for convenience. When short interactive chats share a GPU with long document prefills, that overhead turns into stalled streams, tail-latency spikes, and wasted VRAM.

Perence is an open-source, MIT-licensed native inference engine built from the ground up in Rust and CUDA (NVIDIA's GPU programming interface) with zero Python on the serving path. It originated as **Pcific Inference** inside Pcific Marketplaces Ltd and was spun out and open-sourced to push open bare-metal LLM serving forward.

The mission is straightforward: build the fastest, most predictable inference engine for NVIDIA Blackwell GPUs and future silicon by taking advantage of every single piece of hardware available (Tensor Cores, memory bandwidth, L2 persistence, Green Contexts, unified memory, and host storage), engineered obsessively around five metrics:

- **TTFT (time to first token):** fast cold boot, chunked prefill, `cuBLASLt` FP4 Tensor Core ingestion, and multi-tier prefix reuse.
- **Prompt prefill throughput:** fused Blackwell attention and sparse MoE kernels that saturate tensor and memory pipelines.
- **Decode latency:** sub-microsecond Rust host scheduling, CUDA Graph replay, end-to-end NVFP4 traffic reduction, and multi-token speculative verification.
- **High-concurrency stability:** paged continuous batching (`1..=64` slots), mixed prefill/decode without starving active streams, and adaptive thermal/power control.
- **RAM and VRAM efficiency:** exact FP8 E4M3 / BF16 KV cache (never quantized to 4-bit), memory-aware SSD vs RAM offload, and zero-overhead observability.

**Current flagship target:** We are starting with `Qwen4-35B-A3B-NVFP4` (40-layer hybrid Gated Delta-Net + Qwen Sparse Attention + 256-expert MoE + Layer-1 PLE/Engram + Qwen3-VL vision) paired with `DFlash2` block speculative decoding to nail down the architecture and how we run inference end to end. This model exercises every hard system problem in modern serving (recurrent state + sparse attention + MoE routing + external lookup tables + speculative rollback). We plan to add more models as we get more compute and time.

> **Project maturity:** Perence is new, fast-moving bare-metal software under active development. Expect rough edges and bugs as kernels, hardware profiles, and model coverage evolve. Reproducible bug reports and benchmark regressions are very welcome in GitHub Issues, and you will be credited in the PR when we land the fix. If you want a feature, model, or GPU target added, let us know in [GitHub Discussions](https://github.com/PcificLtd/perence/discussions).

## Benchmarks: RTX PRO 6000 Blackwell (1M context x 64 slots) 4-way shootout

Measured sequentially on the **exact same RunPod Secure Cloud 94.97 GiB ECC NVIDIA RTX PRO 6000 Blackwell Server Edition** (`188 SMs`, `128 MiB` L2 / `80 MiB` lockable, `1,459.3 GB/s` measured GDDR7, `600 W` TDP, `0 MiB` VRAM verified between runs) running `Qwen4-35B-A3B-NVFP4` against **Basalt v0.7.2+**, **vLLM Nightly**, and **SGLang PR #55182** across Stage 3 H2H, Mixed, `64K` to `1M` Needle Ladder, PCIFIC-Bench, and Scenario Bench. Winning cells are highlighted; losses and PLE placement tradeoffs are shown honestly.

<p align="center">
  <a href="assets/benchmarks/pro6000-scorecard-dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/pro6000-scorecard-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/pro6000-scorecard-light.png">
      <img src="assets/benchmarks/pro6000-scorecard-dark.png" alt="RTX PRO 6000 4-Way Inference Scorecard comparing Perence-PRO6000 V4 and V1 against Basalt v0.7.2+, vLLM Nightly, and SGLang PR #55182 at 1M context and 64 slots" width="100%">
    </picture>
  </a>
</p>

**Headline results (`Perence-PRO6000 V4`, `18/18` live silicon watchdog PASS, `0.69%` eager ratio, `0` masked-eager steps):**

- **Cold boot to first token:** `8.38 s` (`O_DIRECT` `.q4bin` + VRAM PLE + graph prewarm) vs `24.50 s` Basalt (`2.9x`), `301.50 s` vLLM (`36.0x`), and `568.16 s` SGLang (`67.8x`).
- **#1 throughput AND #1 perf/W across every concurrency tier (`C = 1` through `C = 64`):** `C = 4`: `794 tok/s`, `C = 8`: `1,214 tok/s` (`+15%` vs vLLM), `C = 16`: `1,763 tok/s` (`5.86 tok/W`), `C = 32`: `2,673 tok/s` (`8.73 tok/W`), and `C = 64`: **`3,532.6 tok/s`** (`rep 2: 3,768.6 tok/s`) at **`10.95 tok/W`** vs `3,278.6 tok/s` vLLM (`8.87 tok/W`), `2,471.7 tok/s` SGLang (`6.54 tok/W`), and `1,650.7 tok/s` Basalt (`4.77 tok/W`).
- **#1 single-stream `T = 0.2` and cold TTFT (`2.4K / 9.6K / 40K`):** **`499.6 tok/s`** (`0.04 ms` ITL p50, `T = 0.0` peak `518.3 tok/s`) and **`73.8 / 244.0 / 1,013.0 ms`** cold TTFT (beating Basalt by `-85 ms` at `40K`, vLLM by `-266 ms`, and SGLang by `-626 ms`).
- **#1 mixed traffic (`4 decoders + 4x 8K prefills`) on BOTH decode smoothness and prefill speed:** **`65.4 ms`** max decode pause (`3.5x` better than vLLM `228.1 ms`, `8.3x` better than Basalt `542.9 ms`, `14.5x` better than SGLang `946.9 ms`) and **`656.1 ms`** `8K` TTFT (`160/28` Green Context SM ladder).
- **1,048,576-token native context (`5/5` needles + `N128K 3/3` PASS):** #1 `512K` prefill (`15.00 s`) and passing decode at `256K` (`391 tok/s`), `512K` (`390 tok/s`), and `1M` (`331 tok/s`; warm `1M` prefill **`37.83 s`**, certified at **`37.51 s / 349.0 tok/s`** after PR #7 kernel pruning). Sequential full-suite `256K` (`19.14 s`) and `1M` (`62.82 s`) hit transient ElasticVMM slab-growth stalls disclosed honestly in the report.
- **100% schema-valid agentic serving & lowest host RAM:** #1 Tool Calls `C = 1 / C = 8` (`482 / 974 tok/s`, peak `1,113`, `24/24` valid), #1 Strict JSON `C = 8` at 100% validity (`880` med / `1,059` peak, `24/24` valid), #1 Scenario Bench TTFT (`61.8 ms`) & PCIFIC H4 JSON (`1.26 ms`), WebSocket `/v1/realtime` `101` in `0.26 ms`, and **`4.79 GiB`** peak Host RAM (`7.6x` to `12.1x` lower than Basalt `36.5 GiB`, vLLM `41.0 GiB`, and SGLang `58.0 GiB`).
- **Where competitors win (full transparency):** Basalt leads raw `T = 0.0` single-stream median (`490` vs `452 tok/s`), Scenario Bench E2E (`476` vs `531 ms`), and idle VRAM (`23.3 GiB` vs Perence's `52.1 GiB`) because Basalt offloads 4-bit PLE (`10.7 GiB IQ4_NL`) to Host RAM (`36.5 GiB` RAM) while Perence keeps the full lossless `19.07 GiB` FP8 PLE dictionary in VRAM. Basalt also passed benign `256K/512K/1M` needles (`40.0 s` `1M` prefill) while failing `64K` and `128K`; on JSON `C = 8`, Basalt omits full schema prompt injection (`44` vs `180` tok) and failed `1/24`.

**View the architecture report here:** [Perence-PRO6000 Architectural Report (Dark PDF)](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Dark.pdf) · [Light PDF](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Light.pdf) (8 pages covering every V4 and PR #7 hardware, kernel, L2, Green Context, and host CPU decision). Standalone 1-page 4-way benchmark scorecard: [Dark PDF](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Dark.pdf) · [Light PDF](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Light.pdf).

## Benchmarks: RTX 5090 4-way inference shootout

Measured head-to-head on a single **32 GiB NVIDIA RTX 5090** running `Qwen4-35B-A3B-NVFP4` against **Basalt v0.7.2**, **SGLang PR #55182**, and **vLLM Nightly** (Stage 3 H2H, Mixed, and PCIFIC suites). Winning cells are highlighted; losses are shown honestly.

<p align="center">
  <a href="assets/benchmarks/rtx5090-02-scorecard.png">
    <img src="assets/benchmarks/rtx5090-02-scorecard.png" alt="RTX 5090 4-Way Inference Scorecard comparing Perence-5090 128K and 64K against Basalt v0.7.2, SGLang PR #55182, and vLLM Nightly" width="100%">
  </a>
</p>

**Key takeaways (even with a `-4.2%` GPU boost clock disadvantage on Perence's Pod #1: `2,835-2,880 MHz`, `575 W` TDP vs `2,962-3,000 MHz`, `600 W` TDP on Pod #2):**

- **Cold boot to first token:** `4.79 s` (128K + Vision + DFlash2 via `.q4bin` `O_DIRECT`) vs `18.17 s` Basalt (`3.8x`), `120.23 s` SGLang (`25.1x`), and `130.63 s` vLLM (`27.3x`).
- **Concurrency & efficiency (`C = 32`):** `2,124.0 tok/s` at `88 ms` TTFT and `314 W` (`6.77 tok/s/W`, `2.07x` perf/W over Basalt's `1,680.2 tok/s` at `1,195 ms` TTFT and `514 W`), while serving **2x context** (`128K x 32` slots, plus `210,635` live needle PASS on the `256K` profile) on 32 GiB VRAM.
- **Zero mid-stream decode freezes (`4 decoders + 4x 8K prefills`):** `41.3 ms` max inter-token pause (64K) / `49.7 ms` (128K) via CUDA Green Context Split-SM execution vs `1,123.7 ms` Basalt (`27.2x`) and `7,271.2 ms` SGLang (`176x`).
- **100% schema-valid agentic serving:** `633.7 / 874.0 tok/s` on Tool Calls (`C = 1 / C = 8`, `100%` valid) and `24/24` (`100%`) valid Strict JSON at `C = 8`.
- **Where competitors win:** Basalt leads raw single-stream decode (`535.0 / 577.1` vs `474.9 / 458.6 tok/s`), peak host RAM (`~11.2 GiB` vs `~21 GiB`), and slightly on full-suite B1 energy (`0.58` vs `0.62 J/tok`); SGLang peaks slightly higher in raw `C = 16` aggregate (`1,489.0` at `207 ms` TTFT vs Perence `1,459.1` at `61 ms` TTFT) before collapsing to `1,205.1` at `C = 32`.

<table>
  <tr>
    <td width="50%">
      <a href="assets/benchmarks/rtx5090-03-concurrency.png">
        <img src="assets/benchmarks/rtx5090-03-concurrency.png" alt="Throughput by concurrency C=1 to C=32 and perf per watt" width="100%">
      </a>
    </td>
    <td width="50%">
      <a href="assets/benchmarks/rtx5090-04-ttft.png">
        <img src="assets/benchmarks/rtx5090-04-ttft.png" alt="Time to first token across cold prompt lengths, multi-turn cache, and C=32 load" width="100%">
      </a>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <a href="assets/benchmarks/rtx5090-05-latency-soak-boot.png">
        <img src="assets/benchmarks/rtx5090-05-latency-soak-boot.png" alt="Mixed decode freeze latency, 180s sustained soak, and cold boot time" width="100%">
      </a>
    </td>
    <td width="50%">
      <a href="assets/benchmarks/rtx5090-06-structured-context-power.png">
        <img src="assets/benchmarks/rtx5090-06-structured-context-power.png" alt="Tool calls, strict JSON validity, proven context ceiling, and C=32 perf per watt" width="100%">
      </a>
    </td>
  </tr>
</table>

Reproducible benchmark methodology, raw run artifacts (`experiments/runs/rtx5090_4way_shootout/`), and DGX Spark GB10 head-to-head numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [benchmarks/README.md](benchmarks/README.md).

## Hardware support and roadmap

| Hardware | Architecture | Status | Notes |
| --- | --- | --- | --- |
| **NVIDIA DGX Spark (GB10)** | Blackwell `sm_121a` | **Production (optimized)** | Primary tuned target; unified memory (`128 GiB`), `--profile gb10`, continuous batching + `DFlash2` verified up to `C = 128`. |
| **NVIDIA RTX 5090** | Blackwell `sm_120a` | **Production (optimized)** | Primary tuned target; PDL kernel overlap, `60 MiB` L2 persistence, `perence-5090` Green Context SM partitions, adaptive ECU. |
| **NVIDIA RTX PRO 6000 Blackwell** | Blackwell `sm_120a` | **Production (optimized)** | `perence-pro6000`: `188 SMs`, `128 MiB` L2 (`60 MiB` `ssm-only` lock), `1M` context x `64` slots, `160/28` 8-SM Green Context ladder, on-GPU FP8 PLE (`4.79 GiB` Host RAM), `18/18` live watchdog PASS. |
| **NVIDIA B200 / GB200 & future architectures** | Blackwell `sm_100a`+ | **Roadmap** | Datacenter Blackwell (`sm_100a`), multi-node tensor/pipeline scaling, and additional model families beyond `Qwen4-35B-A3B` as compute and time allow. |
| **NVIDIA Hopper & Ada Lovelace (H100 / H200 / RTX 4090 / L40S)** | `sm_90` / `sm_89` | **Exploring** | We may also optimize for previous NVIDIA generations where feasible and as we get access to the compute needed to tune and verify them. |

## Engineering highlights

- **Pure Rust + CUDA Driver API (`qwen4-kernels`, `qwen4-server`):** Talks directly to `libcuda` and `cuBLASLt` with no Python interpreter, PyTorch runtime, or framework tax. Every custom kernel family has an exact CPU numerical reference in `qwen4-kernels` so the full test suite runs on any laptop or CI runner without a GPU.
- **Custom Blackwell `sm_120a` / `sm_121a` CUDA and PTX kernels:** Pruned `216`-kernel domain suite (`crates/qwen4-kernels/kernels/sm120/*.cuh` + `crates/perence-5090/kernels/wide_sm120a.cuh`, `5.54 MiB` `sm_120a` cubin) with Programmatic Dependent Launch (PDL), `256B` L2 prefetching, `cluster4` DSMEM split-K GEMVs, custom small-N W4A4 & fused shared-expert kernels, always-deferred single-bank GDN replay, zero-atomic static grid-stride MoE M16, parallel 32-lane bitonic top-32 head, chunk-64 GDN & 1-pass FP8 QSA prefill, and single-launch ascending QSA decode sort.
- **Portable multi-core host CPU tokenization & zero-bubble staging:** Parallel bit-exact BPE tokenizer (`available_parallelism().min(16)` across any x86 or ARM multi-core host CPU) plus a 16-frame page-locked pinned host staging ring (`cuMemHostAlloc`) and ElasticVMM idle slab retention on `>= 48 GiB` GPUs.
- **End-to-end NVFP4 E2M1 (block-16) math + exact FP8/BF16 KV cache:** Dense layers, 256 routed MoE experts, and `lm_head` (`--nvfp4-lm-head`, cutting ~223 MB of memory traffic per token) run in NVFP4 with optional `128 x 4` swizzled scales (`--swizzle-nvfp4-scales`) for `cuBLASLt` FP4 Tensor Core prefill. KV cache defaults to `FP8E4M3` on all Blackwell GPUs (`bf16` opt-in; 4-bit KV is forbidden).
- **Continuous batching + `DFlash2` speculative decoding:** Seamless switching between a CUDA-graphed single-stream fast path (`C = 1`) and a paged multi-slot pool (`C = 2..64`) with mixed prefill/decode, concurrent `DFlash2` block drafting and recurrent rollback, lossless JSON Schema structural lookahead for OpenAI `tools` / `response_format: json_schema`, and native `none`/`low`/`medium` thinking budgets.
- **Fast cold boot and memory-aware Engram storage (`qwen4-weights`):** Pre-packed `.q4bin` flat weight images stream over multi-FD `O_DIRECT` readers, paired with an automatic SSD vs RAM policy (`TrimHostRss` vs `RetainInHostRam`) for the 20.48 GB PLE/Engram n-gram table that respects both host RAM and Linux cgroup v2 limits.
- **Multi-tier prefix caching and ZDR security (`qwen4-cache`, work in progress):** Hybrid RadixAttention prefix tree with Copy-on-Write (CoW) page pinning, pre-baked `.q4state` tool snapshots, and a lock-free two-factor blind encrypted RAM cache (`HKDF-SHA256` + `AES-256-GCM`) bound to `x-perence-cache-key` with cryptographic erasure (`DELETE /v1/cache/run/{id}`) and `Cache-Control: no-store` VRAM scrubbing.
- **Optional 1P1D RoCE v2 RDMA disaggregation (`qwen4-rdma`, work in progress):** 3-queue (`Bootstrap -> Prefill -> Transfer`) layer-wise pipelined KV and SSM page transfers over `libibverbs`, plus a loopback transport for local testing.
- **Dedicated wide-SM Green Context runtimes (`perence-pro6000` & `perence-5090`):** Partitions the RTX PRO 6000's 188 SMs into a scheduler-owned 8-SM Green Context ladder up to `160/28` prefill/decode SMs (and RTX 5090's 170 SMs into `170/0`, `40/130`, `72/98`) so heavy prefill bursts cannot starve active decode streams, paired with an adaptive thermal/power ECU (`--power-mode full|auto|eco`).
- **Zero-VRAM-overhead silicon telemetry (`PerenceUI`):** `perence-probe` + `perence-hub` stream live SM, L2 cache, and decode metrics over `/dev/shm` with `0 MiB` GPU memory overhead.

Want to see how the kernels were actually built? Browse our full [experiment log](experiments/INDEX.md), including the ideas that beat our roofline targets and the failed experiments we threw away along the way.

<p align="center">
  <a href="assets/benchmarks/rtx5090-01-architecture.png">
    <img src="assets/benchmarks/rtx5090-01-architecture.png" alt="Perence-5090 Hardware Architecture showing 170-SM Split-SM Green Contexts, Dynamic 60 MiB Persisting L2 Arena, Elastic 2 MiB VMM KV Pool, and Native Rust .q4bin boot" width="100%">
  </a>
</p>

## Quick start (5 minutes on Blackwell)

### Option A: One-command setup script (Linux Blackwell host, CUDA 12.8+ / 13.x)

`scripts/quickstart.sh` detects your GPU (`sm_121a` DGX Spark GB10 or `sm_120a` RTX 5090 / RTX PRO 6000), builds `qwen4_live_server` with CUDA, compiles the matching `qwen4_sm120.cu` cubin, downloads `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` if needed, and starts a continuous-batching OpenAI-compatible server:

```bash
git clone https://github.com/PcificLtd/perence.git
cd perence

# Auto-detect GPU, build binary + cubin, fetch checkpoints, and start serving:
./scripts/quickstart.sh

# Or point at checkpoints you already downloaded:
./scripts/quickstart.sh \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash2-dir /path/to/DFlash2
```

Run `./scripts/quickstart.sh --help` for `--dry-run`, `--build-only`, `--gpu gb10|sm120`, and `--no-dflash2` flags.

### Option B: Manual build and run

**1. Test and lint on any machine (no GPU required):**

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

**2. Build binary and Blackwell cubin:**

```bash
cargo build --release --workspace --features cuda

# DGX Spark GB10 (sm_121a)
nvcc -O3 -gencode arch=compute_121a,code=sm_121a --use_fast_math -DQWEN4_ENABLE_PDL -cubin \
  crates/qwen4-kernels/kernels/qwen4_sm120.cu \
  -o target/qwen4_sm121a.cubin

# RTX 5090 (sm_120a)
nvcc -O3 -gencode arch=compute_120a,code=sm_120a --use_fast_math -DQWEN4_ENABLE_PDL -cubin \
  crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu \
  -o target/qwen4_rtx5090_sm120a.cubin

# RTX PRO 6000 Blackwell Server Edition (sm_120a + 128 MiB wide-L2)
nvcc -O3 -gencode arch=compute_120a,code=sm_120a --use_fast_math -DQWEN4_WIDE_L2_SM120A -DQWEN4_ENABLE_PDL -cubin \
  crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu \
  -o target/qwen4_sm120a.cubin
```

**3. Launch the server (continuous batching + DFlash2 enabled):**

```bash
# RTX PRO 6000 Blackwell Server Edition (1M context x 64 slots)
./target/release/perence-pro6000 \
  --bind 0.0.0.0:8000 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_sm120a.cubin \
  --dflash2-dir /path/to/DFlash2 \
  --max-seq-len 1048576 --max-concurrent-slots 64 --l2-arena-mode ssm-only

# RTX 5090 (sm_120a)
./target/release/perence-5090 \
  --bind 0.0.0.0:8000 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_rtx5090_sm120a.cubin \
  --dflash2-dir /path/to/DFlash2

# DGX Spark GB10 (sm_121a)
./target/release/qwen4_live_server \
  --host 0.0.0.0 --port 8000 \
  --profile gb10 --swizzle-nvfp4-scales \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_sm121a.cubin \
  --dflash2-dir /path/to/DFlash2
```

Both commands launch with FP8 E4M3 KV cache (the Blackwell default), a `2,048`-token prefill chunk, NVFP4 `lm_head` (required for continuous batching and DFlash2), and `128 x 4` swizzled scales for `cuBLASLt` FP4 Tensor Core prefill. Omit `--dflash2-dir` if you are running without a DFlash2 drafter checkpoint.

Full build options, hardware defaults, single-stream fallback rules, and API endpoints: [docs/BUILDING.md](docs/BUILDING.md).

## PerenceUI (live silicon dashboard)

`PerenceUI` (`web/PerenceUI` + `crates/perence-probe` + `crates/perence-hub`) runs a local dashboard hub on your workstation (`http://127.0.0.1:7777`) and connects over SSH to a lightweight Linux probe (`0 MiB` GPU VRAM, single-threaded Rust daemon) reading NVML, sysfs, `/dev/shm/perence_telemetry.shm`, and server logs:

```bash
# Optional: point at a remote Blackwell GPU host over SSH
PERENCE_NODE_ID=rtx-5090 PERENCE_USER=root PERENCE_HOST=<ip> PERENCE_SSH_PORT=<port> PERENCE_SSH_KEY=<key> \
  ./scripts/start-perence-ui.sh
```

Wrap any benchmark with `./target/release/perence-hub bench --name <run> -- <command>` to stream live phase markers, logs, DVR frames, and metrics straight into the UI.

## Deep docs and experiments

- **Public pages and announcements:** [Perence overview](https://business.pcific.ai/perence) · [V1 to V24 engineering blog](https://business.pcific.ai/blogs/perence) · [PCIFIC joins NVIDIA Inception](https://business.pcific.ai/blogs/nvidia-inception) · [PCIFIC Business](https://business.pcific.ai/)
- **RTX PRO 6000 Architectural Report (8 pages):** [Dark PDF](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Dark.pdf) · [Light PDF](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Light.pdf) · [4-Way Scorecard Dark PDF](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Dark.pdf) · [Light PDF](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Light.pdf)
- [Architecture](docs/ARCHITECTURE.md): crate layout, Blackwell kernel pipeline, memory budgets, continuous batching + `DFlash2` rollback, and ZDR prefix caching.
- [Building and running](docs/BUILDING.md): CUDA cubin builds, hardware profiles, KV/prefill defaults, `perence-5090` Green Contexts, and HTTP endpoints.
- [Benchmarks](docs/BENCHMARKS.md) and [PCIFIC benchmark suite](benchmarks/README.md): reproducible methodology and `perence-hub bench` workflows.
- [Experiment log](experiments/INDEX.md): engineering notes, kernel experiments, roofline sweeps, and lessons learned along the way.

## Contributing and feature requests

PRs, bug reports, and feature requests are welcome. Open an issue for bugs or benchmark regressions (you will be credited in the PR when we land the fix), or drop feature, model, and hardware requests in [GitHub Discussions](https://github.com/PcificLtd/perence/discussions). See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

Perence and the PCIFIC benchmark suite are licensed under the **MIT License**. See [LICENSE](LICENSE) for full text (Copyright (c) 2026 Pcific Marketplaces Ltd).
