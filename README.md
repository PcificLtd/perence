<p align="center">
  <!-- Logo concept swap: replace "cart" with "monolith", "prism" or "lanes" below (see assets/README.md) -->
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/perence-cart-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/perence-cart-light.svg">
    <img alt="Perence" src="assets/perence-cart-light.svg" height="72">
  </picture>
</p>

<p align="center">
  <strong>Bare-metal LLM inference in Rust and CUDA for NVIDIA Blackwell GPUs.</strong><br>
  <strong>0.89 s</strong> cold boot &middot; <strong>1,252 tok/s</strong> C=1 decode &middot; <strong>4,129 tok/s</strong> batch &middot; <strong>99.11%</strong> coding cache hit &middot; <strong>1M</strong> token needles &middot; <strong>0 MiB</strong> telemetry overhead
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

Perence is an open-source, MIT-licensed native inference engine built from scratch in Rust and CUDA (`libcuda` + `cuBLASLt`) with zero Python on the serving hot path. It originated as **Pcific Inference** inside Pcific Marketplaces Ltd and was spun out and open-sourced to squeeze every ounce of Tensor Core throughput, memory bandwidth, L2 persistence, Green Context SM isolation, RoCE v2 RDMA, and NVMe `O_DIRECT` I/O out of NVIDIA Blackwell hardware.

> **Project maturity:** Perence is fast-moving bare-metal software under active development. Expect rough edges as kernels, hardware profiles, and model coverage evolve. Reproducible bug reports and benchmark regressions are welcome in GitHub Issues (credited in the fix PR), and feature/model requests live in [GitHub Discussions](https://github.com/PcificLtd/perence/discussions).

---

## Model & Hardware Matrix

| Model | GPU Target | Crate | Cold Boot | Headline Speed | Context & Features |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Muse Glimmer 1.5 30B** (`NVFP4`) | 1x RTX 5090 (`sm_120a`, 32 GiB) | [`crates/muse-glimmer-5090`](crates/muse-glimmer-5090) | **890 ms** (`0.89 s`, from `2.44 s`) | **1,252 tok/s** `C=1` / **1,013 tok/s** `C=32` | `512K x 32`, `DFlash-2`, ViT-G/14 vision (`44 ms` TTFT), `97.33%` coding cache, WebSockets |
| **NemoChonk 5 Nano 95B-A7B** (`NVFP4`) | 2x DGX Spark GB10 (`sm_121a`, `TP=2`) | [`crates/nemochonk`](crates/nemochonk) | **3.63 s** (`3.66 s` w/ parallel vision) | **189.84 tok/s** `C=1` MTP (`102.96` plain) / **2,593 tok/s** `C=64`* | `2x 321.5K` active (`1M` prefix cap), RoCE v2 RDMA, Pixtral 30L vision, WS prefill v2 |
| **NemoChonk 5 Nano 95B-A7B** (`NVFP4`) | 1x RTX PRO 6000 (`sm_120a`, 96 GiB) | [`crates/NemoChunk-Nano-PB6000`](crates/NemoChunk-Nano-PB6000) | **2.30 s** (`53.85 GiB` + vision) | **361.9 tok/s** `C=1` / **793.0 tok/s** peak goodput | `1M` capable, `3.84 s` `N128K` prefill, Pixtral 30L vision, stochastic MTP, `1.24 J/tok` |
| **Qwen4-35B-A3B** (`NVFP4` + `DFlash2`) | 1x RTX PRO 6000 SE (`sm_120a`, 96 GiB) | [`crates/perence-pro6000`](crates/perence-pro6000) / [`-v51`](crates/perence-pro6000-v51) | **3.41 s** (from `7.94 s`) | **583.3 tok/s** `C=1` / **4,129.1 tok/s** `C=64` sweep | `1M x 64` slots (`1,000,053t` needle in `35.88 s`), `99.11%` coding cache, **`0.489 J/tok`** |
| **Qwen4-35B-A3B** (`NVFP4` + `DFlash2`) | 1x RTX 5090 (`sm_120a`, 32 GiB) | [`crates/perence-5090`](crates/perence-5090) | **0.88 s** load (`1.37 s` ready) | **655.9 tok/s** `C=1` / **3,205.0 tok/s** `C=32` sweep | `128K x 32` (`262K` needles 3/3), `99.11%` coding cache, `1,041.3 tok/s` strict JSON |

*\*`2,108.3 tok/s` at exact `FP32` GDP state default; `2,593.0 tok/s` with opt-in `BF16` GDP state. All targets run `NVFP4` weights with `FP8 E4M3` default KV cache (`BF16` opt-in; never 4-bit KV).*

---

## Benchmarks by Target

### 1. Muse Glimmer 1.5 30B on RTX 5090 (`PR #15`, `sm_120a`, CUDA 13.2)

52-layer dense + 39-layer staged `SWA-2048` + `DFlash-2` + 50-layer ViT-G/14 vision + native WebSockets (`crates/muse-glimmer-5090`).

<p align="center">
  <a href="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/muse-glimmer-5090-scorecard-light.png">
      <img src="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png" alt="Muse Glimmer 1.5 30B RTX 5090 scorecard" width="100%">
    </picture>
  </a>
  <br>
  <sub>Baseline scorecard image from PR #14; latest PR #15 v4 Blackwell and CUDA 13.2 verified numbers are summarized below.</sub>
</p>

- **Cold boot:** **`890 ms` (`0.89 s`)**, cut **2.74x** from `2,435 ms`, plus **`1.34 GB`** smaller packed image after dropping duplicate scales in `pack_mgbin.py`.
- **Single-stream & speculative speed:** **`1,252 tok/s`** `C=1` (`1,245.2 tok/s` in final CUDA 13.2 re-validation), **`1,245 tok/s`** `spec_tps` (`1,238.2` CUDA 13.2), **`1,013 tok/s`** at `C=32`, and mixed prefill/decode stall cut from `152 ms` to **`64 ms`**.
- **Coding cache, JSON & vision:** **`97.33%`** coding prefix cache hit rate (`effort_toggle=97.59%`, `rf_suffix=94.89%`, warm TTFT **`45.39 ms`**), **`100%`** JSON validity at **`860.2 tok/s`**, and **`100%`** vision accuracy with TTFT cut from `112 ms` to **`44 ms`** (`62.33 ms` in final CUDA 13.2 run).
- **Long-context needles:** **3/3 PASS** (`32K` `1.24 s / 223.6 tok/s`, `131K` `6.42 s / 206.7 tok/s`, `262K` `16.49 s / 188.0 tok/s`, **`+45.9%`** at `262K`).
- **Kernel hygiene:** Switched `nvcc` to `-std=c++17` for CUDA 13.2 (`V13.2.86`); `HMMA` `616 -> 792`, `LDGSTS` `2 -> 68`, `STL/LDL` `224/232 -> 11/11`, `fp8_tc<16>` **`0B/0B` spill** (`fp8_tc<8>` down to `8B/8B` from `28B/28B`), zero `kDfBlock` warnings.

### 2. NemoChonk 5 Nano (95B-A7B NVFP4) on 2x DGX Spark GB10 `TP=2` (`PR #16`, `sm_121a`)

Dual-Spark tensor-parallel build (`crates/nemochonk`, `r15_aff256_wf`) over dual-rail PCIe Gen5 x4 ConnectX-7 RoCE v2 RDMA (`27.76 GiB` weights per rank, `S=128`-striped `V/2` vocab-parallel LM head, column-sharded `moe.latent_up`, FP8 block-32 prefill all-reduce, WebSocket prefill v2, and live **Pixtral 30L** vision).

- **Cold boot:** **`3.63 s`** (`weights=3.15 s`, `tp_connect_ms=0.0`, vs `8.44 s` on 1x Spark) and **`3.66 s`** with Pixtral 30L vision loading in parallel (`0 s` added boot wait).
- **Decode & prefill:** **`102.96 tok/s`** `C=1` plain (`105.49` sweep peak) and **`189.84 tok/s`** with MTP `d=3` (`LOSSLESS_EXACT_MATCH=true`, `rust_code d=3` `162.03 tok/s`); `PF2K` prefill in **`368.8 ms`** (**`5,553.5 tok/s`**, **3.42x** vs 1x Spark).
- **Concurrency (`C=64`):** Engine **`2,108.3 tok/s`** at exact `FP32` GDP state default (**`2,593.0 tok/s`** opt-in `BF16` GDP state); live HTTP SSE **`1,044.5 tok/s`** (`T=1.0`, `55.1 ms` ITL) and **`1,051.9 tok/s`** (`T=0.0`, `52.0 ms` ITL).
- **Dual-rail RDMA:** **`24.51 GB/s`** (`196.1 Gb/s`) raw ceiling, **`3.18 us`** `6 KiB` half-RTT, **`43.78 GB/s`** effective fused FP8 block-32 `f32_to_bf16` wire path (`nc_f32_to_bf16: 88 -> 0` calls), `14,000`-op stress test with `0` mismatches.
- **Long-context & prefix caching:** `123,034` tokens **3/3 verbatim** in **`31.76 s`** (`3.63x` vs initial `115.2 s`), `160,864` tokens **3/3 verbatim** in **`44.04 s`**, concurrent **`2x 321.5K`** (**`643,078` active tokens**, `0` OOM) with turn-2 hit `cached_tokens=245,760` (`restore=6.56 / 5.78 ms`, **`5.8x` faster** than cold).
- **Live Pixtral 30L vision, tools & WS prefill:** Rank-0 encodes once (32-image LRU cache, SSRF guard) and syncs BF16 rows only on image chunks (`OP_PREFILL_RAGGED_WITH_IMAGES`, zero text-only overhead). Live HTTP checks over tunnel passed solid red (`462.78 ms` TTFT), blue immediately after with identical text (`97.11 ms`, `cached=0`, zero collision), OCR `'HELLO 7391'` (`112.79 ms`), split `1280x720` PNG (`941.00 ms`, `1,263` prompt tokens), tool calling (`get_weather`), and WS prefill v2 (`20.98 / 22.51 ms` warm TTFT).
- **Silicon hygiene:** All 3 `sm_121a` cubins hit **`ZERO_SPILLS_OK`** (`STACK:0` everywhere including `nc_override_embed_streams` at `REG:14`), **`0` `nvcc` warnings**, and **`ZERO_PDL_OK`** (`ACQBULK=0`, `PREEXIT=0`, `GRIDDEP=0`).

### 3. NemoChonk 5 Nano on RTX PRO 6000 Blackwell (`sm_120a`, 94.97 GiB ECC)

Full **PCIFIC-Bench** `default-neutral` (HTTP/SSE) and `realtime` (WebSocket `/v1/realtime`) suites on `crates/NemoChunk-Nano-PB6000` (with PR #16's prefix-cache, disconnect-cancellation, watchdog, and PDL-guard ports applied).

<p align="center">
  <a href="assets/benchmarks/nemochonk-nano-pro6000-scorecard-dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/nemochonk-nano-pro6000-scorecard-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/nemochonk-nano-pro6000-scorecard-light.png">
      <img src="assets/benchmarks/nemochonk-nano-pro6000-scorecard-dark.png" alt="NemoChonk 5 Nano (NVFP4) on RTX PRO 6000 Blackwell PCIFIC-Bench Scorecard" width="100%">
    </picture>
  </a>
</p>

- **Cold boot:** **`2.30 s`** (`2.24 s` on `8c2a415b`) serving `53.85 GiB` NVFP4 + Pixtral 30L vision via 64-thread `O_DIRECT` streaming.
- **Single-user (`C=1`) decode:** **`361.9 tok/s`** HTTP (`2.76 ms` TPOT) / **`342.8 tok/s`** WS (`H3 cat05`), **`304.5 tok/s`** WS / **`297.6 tok/s`** HTTP strict JSON (`H4`), **`295.5 to 311.3 tok/s`** live HTML+JS (`27.2 ms` TTFT).
- **Prefix caching & long context:** **`27.6 ms`** HTTP / **`26.5 ms`** WS warm `1K` TTFT, **`63.0 ms`** WS warm `8K` TTFT, **`35.3 ms`** warm `17.4K` TTFT (**`27.5x` faster** than cold), **`3.84 s`** `N128K` cold prefill (**`5.0x` faster**, **6/6** needles).
- **Goodput & efficiency:** Peak **`793.0 tok/s`** `B2 C=12` HTTP / **`744.6 tok/s`** WS, **`1.24 J/tok`** combined (**`$0.38 / 1M`** valid tokens; HTTP alone **`1.15 J/tok`**, **`$0.36 / 1M`**), **`0`** KV page leaks, **`0`** ECC errors, **`0`** stream stalls.

### 4. Qwen4-35B-A3B-NVFP4 + DFlash2 (`PR #18`, PRO 6000 SE, RTX 5090 & DGX Spark)

- **RTX PRO 6000 SE (`perence-pro6000` + `perence-pro6000-v51`, 188 SMs, 128 MiB L2):**
  - Cold boot **`3.407 s`** (down **2.33x** from `7.944 s`), coding prefix cache **`99.11%`** (**`28.36 ms`** warm TTFT on CUDA 13.2).
  - **`583.3 tok/s`** `C=1` (`0.023 ms` ITL p50), **`4,081.2 tok/s`** `C=64` (sweep best **`4,129.1 tok/s`**, **`+16.9%`** vs prior `3,532.6`), mixed max stall **`30.66 ms`**.
  - **`4/4` fresh-prefix needles** up to **`1,000,053` tokens in `35.88 s`** (`128K` `3.43 s`, `256K` `7.54 s`, `512K` `14.74 s`), `262K` decode **`623.9 tok/s`**.
  - **`100.0%` Happy Share** on `scenario-bench` (`1,837 ms` E2E), **`0.489 J/tok`** (**`2.05 tok/W`**, **`$0.16 / 1M`** valid tokens), **`100%`** JSON at **`841.8 tok/s`** (`922.5` sweep), **`0` spills** (`STL/LDL 0/0`).
- **RTX 5090 (`perence-5090`, 32 GiB GDDR7, 170 SMs, 96 MiB L2):**
  - `.q4bin` load **`0.88 s`** (`24.81 GB/s`), ready **`1.37 s`**, cold first token **`849.22 -> 17.50 ms`**.
  - **`655.9 tok/s`** `C=1` (**`87.9%` GDDR7**, `1,574.3 GB/s` on `c4k`; `582.1` standard, `574.4` CUDA 13.2 sectors), **`3,095.0 tok/s`** `C=32` (sweep best **`3,205.0 tok/s`**, **`+106%`** vs baseline, **`+51%`** vs prior `2,124`).
  - **`99.11%`** coding cache (**`27.47 ms`** warm TTFT), **`100%`** JSON at **`1,041.3 tok/s`** (`16.75 ms` TTFT), **`100%`** vision, **3/3 needles** (`131K` `1.95 s / 799.2 tok/s`, `262K` `4.14 s / 618.9 tok/s`), **`0` spills** (`STL/LDL 0/0`).
- **DGX Spark GB10 (`sm_121a`):** **`0` spills**, `STL=0`, `LDL=0`, **`0` PDL** (`ACQBULK=0`, `PREEXIT=0`, `LDGSTS.BYPASS=0`).

<p align="center">
  <a href="assets/benchmarks/rtx5090-02-scorecard.png">
    <img src="assets/benchmarks/rtx5090-02-scorecard.png" alt="RTX 5090 4-Way Inference Scorecard comparing Perence-5090 against Basalt v0.7.2, SGLang PR #55182, and vLLM Nightly" width="100%">
  </a>
  <br>
  <sub>Earlier RTX 5090 4-way baseline vs Basalt v0.7.2, SGLang, and vLLM (before PR #18 lifted <code>C=32</code> from <code>2,124</code> to <code>3,095 to 3,205 tok/s</code> and <code>C=1</code> to <code>655.9 tok/s</code>).</sub>
</p>

<p align="center">
  <a href="assets/benchmarks/rtx5090-01-architecture.png">
    <img src="assets/benchmarks/rtx5090-01-architecture.png" alt="Perence-5090 Hardware Architecture" width="100%">
  </a>
</p>

---

## Quick Start by GPU

### RTX 5090 (`sm_120a`, 32 GiB)

```bash
# Muse Glimmer 1.5 30B (0.89 s cold boot, DFlash-2 + ViT-G/14 vision + WebSockets)
cargo build --manifest-path crates/muse-glimmer-5090/Cargo.toml --release --features cuda
python3 crates/muse-glimmer-5090/scripts/pack_mgbin.py --help
./crates/muse-glimmer-5090/target/release/muse-glimmer-5090 \
  --mgbin /path/to/muse_glimmer.mgbin \
  --tokenizer /path/to/tokenizer.json \
  --host 0.0.0.0 --port 8020 --context 524288 --slots 32

# Qwen4-35B-A3B-NVFP4 + DFlash2 (auto-detects GPU, builds cubin, downloads weights)
./scripts/quickstart.sh
```

### RTX PRO 6000 Blackwell (`sm_120a`, 96 GiB)

```bash
# NemoChonk 5 Nano (one-command build + Pixtral 30L vision + HTTP/WS on :8000)
./crates/NemoChunk-Nano-PB6000/scripts/quickstart-pro6000.sh

# Qwen4-35B-A3B-NVFP4 + DFlash2 (1M context x 64 slots)
cargo build --release --workspace --features cuda
nvcc -O3 -gencode arch=compute_120a,code=sm_120a --use_fast_math -DQWEN4_WIDE_L2_SM120A -DQWEN4_ENABLE_PDL -cubin \
  crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu -o target/qwen4_sm120a.cubin
./target/release/perence-pro6000 \
  --bind 0.0.0.0:8000 --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_sm120a.cubin --dflash2-dir /path/to/DFlash2 \
  --max-seq-len 1048576 --max-concurrent-slots 64 --l2-arena-mode ssm-only
```

### 1x & 2x DGX Spark GB10 (`sm_121a`, 128 GiB UMA)

```bash
# Build NemoChonk sm_121a cubins (0 spills, 0 PDL) + release binary on both Sparks
cd crates/nemochonk
./nemochonk-model/kernels/build_tp2.sh
./nemochonk-rdma/csrc/build_cubin.sh
cargo build --release --features cuda,tp2 -p perence-nemochonk

# Rank 1 follower (spark-0799, 10.10.2.2)
PERENCE_TP_AR_CHUNK_KIB=8192 PERENCE_GDP_AFFINE_MIN_T=256 \
./target/release/perence-nemochonk \
  --tp-size 2 --tp-rank 1 --tp-ip 10.10.2.2 --tp-peer 10.10.2.1 --tp-port 18765 \
  --tp-rdma-dev auto --tp-cubin target/tp_allreduce_sm121a.cubin --tp-follower \
  --ncbin /path/to/tp2-full-sharded/rank1.ncbin \
  --cubin target/nemochonk_sm121a_tp2.cubin \
  --tekken /path/to/tekken.json --max-concurrent-slots 64 --max-prefill-chunk 2048

# Rank 0 leader (spark-1990, 10.10.2.1) with Pixtral 30L vision + WS prefill v2
PERENCE_TP_AR_CHUNK_KIB=8192 PERENCE_GDP_AFFINE_MIN_T=256 \
PERENCE_VISION_PYTHON=/path/to/cuda-python3 \
./target/release/perence-nemochonk \
  --tp-size 2 --tp-rank 0 --tp-ip 10.10.2.1 --tp-peer 10.10.2.2 --tp-port 18765 \
  --tp-rdma-dev auto --tp-cubin target/tp_allreduce_sm121a.cubin \
  --ncbin /path/to/tp2-full-sharded/rank0.ncbin \
  --cubin target/nemochonk_sm121a_tp2.cubin \
  --tekken /path/to/tekken.json --bind 0.0.0.0:18605 \
  --served-model-name NemoChonk-Nano-95B-A7B-NVFP4 \
  --max-concurrent-slots 64 --max-prefill-chunk 2048
```

For **OpenCode** setup (tools, WebSocket prefill v2, and live image input), see [`crates/nemochonk/scripts/OPENCODE_TP2_USAGE.md`](crates/nemochonk/scripts/OPENCODE_TP2_USAGE.md). For single-Spark `Qwen4-35B-A3B-NVFP4`, run `./scripts/quickstart.sh --gpu gb10`.

### CPU Tests & Lint (no GPU required)

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --manifest-path crates/nemochonk/Cargo.toml --workspace
cargo test --manifest-path crates/muse-glimmer-5090/Cargo.toml
cargo test --manifest-path benchmarks/pcific-bench/Cargo.toml --workspace
```

---

## Key Defaults & Silicon Policy

- **KV cache precision:** We run **`FP8 E4M3`** KV cache by default on Blackwell (`--kv-dtype fp8`) for 2x capacity and lower memory bandwidth. If you ever notice quality degradation on sensitive workloads, opt in to **`BF16`** (`--kv-dtype bf16` on Qwen4/NemoChonk, `--kv-bf16` on Muse Glimmer). **4-bit KV cache is never used or permitted.**
- **Weights & sampling:** All flagship engines run **`NVFP4`** E2M1 block-16 weights. NemoChonk keeps Mistral's official sampling defaults (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`) and exact `FP32` GDP state (`BF16` GDP state opt-in only).
- **Blackwell `sm_120a` vs `sm_121a` rules:** Discrete Blackwell (`sm_120a`) uses Programmatic Dependent Launch (PDL) and wide L2 arenas; DGX Spark GB10 (`sm_121a`) strictly disables PDL (`__CUDA_ARCH__ != 1210`) and enforces zero register spills (`STACK:0`).
- **Prefix caching & privacy:** Multi-turn prefix snapshots and WebSocket prefill (`/v1/ws/prefill`, `/v1/realtime`) cut coding warm TTFT to `21 to 45 ms`; NemoChonk clamps caching strictly before the first image token so different screenshots never collide. Qwen4 additionally ships an encrypted blind RAM cache (`HKDF-SHA256` + `AES-256-GCM`) with cryptographic erasure.

---

## Repository Map

```text
crates/
  nemochonk/              # Standalone 5-crate DGX Spark GB10 (sm_121a) NemoChonk TP=2 + RDMA + Pixtral 30L workspace
  NemoChunk-Nano-PB6000/  # RTX PRO 6000 NemoChonk 5 Nano (sm_120a, Pixtral 30L, stochastic MTP)
  muse-glimmer-5090/      # RTX 5090 Muse Glimmer 1.5 30B (sm_120a, DFlash-2, ViT-G/14, 0.89 s boot)
  qwen4-core/             # Qwen4-35B-A3B & DFlash2 configs, dtypes, memory budgets
  qwen4-weights/          # .q4bin O_DIRECT loader, NVFP4 pre-packer, SSD/RAM Engram runtime
  qwen4-kernels/          # Native Rust CUDA backend, sm_120a/sm_121a kernels, CPU reference ops
  qwen4-cache/            # Hybrid FP8/BF16 paged KV, RadixAttention, encrypted blind RAM cache
  qwen4-rdma/             # Optional 1P1D RoCE v2 RDMA transport
  qwen4-model/            # 40-layer Qwen4 forward pass & 5-layer DFlash2 verifier
  qwen4-server/           # Continuous-batching scheduler, OpenAI HTTP/SSE & WS server
  perence-5090/           # RTX 5090 Green Context runtime for Qwen4 (170 SMs, 60 MiB L2)
  perence-pro6000/        # RTX PRO 6000 Green Context runtime for Qwen4 (188 SMs, 128 MiB L2)
  perence-pro6000-v51/    # Experimental PRO 6000 v51 profile
  perence-probe/          # 0 MiB VRAM NVML + fan/PCIe + /dev/shm telemetry daemon
  perence-hub/            # Local PerenceUI backend & `perence-hub bench` wrapper
benchmarks/pcific-bench/  # PCIFIC-Bench + 7-sector stress suite (PR #17)
docs/                     # Architecture, building, benchmarks, PRO 6000 PDF reports
experiments/              # Kernel experiment logs & roofline sweeps
scripts/                  # Quickstart, watchdogs (SM121 PDL/L2 guards), PerenceUI launcher
web/                      # PerenceUI frontend
```

---

## PerenceUI (live silicon dashboard)

`PerenceUI` (`web/PerenceUI` + `crates/perence-probe` + `crates/perence-hub`) runs a local dashboard hub (`http://127.0.0.1:7777`) and connects over SSH to the `0 MiB`-VRAM probe reading NVML, fan RPM, PCIe throughput, `/dev/shm/perence_telemetry.shm`, and server logs:

```bash
PERENCE_NODE_ID=rtx-5090 PERENCE_USER=root PERENCE_HOST=<ip> PERENCE_SSH_PORT=<port> PERENCE_SSH_KEY=<key> \
  ./scripts/start-perence-ui.sh
```

Wrap any benchmark with `./target/release/perence-hub bench --name <run> -- <command>` to stream live phase markers, logs, DVR frames, and metrics straight into the UI.

## Deep Docs & Reports

- **Public pages:** [Perence overview](https://business.pcific.ai/perence) &middot; [V1 to V24 engineering blog](https://business.pcific.ai/blogs/perence) &middot; [PCIFIC joins NVIDIA Inception](https://business.pcific.ai/blogs/nvidia-inception) &middot; [PCIFIC Business](https://business.pcific.ai/)
- **RTX PRO 6000 reports:** [Architecture Dark PDF](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Dark.pdf) &middot; [Light PDF](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Light.pdf) &middot; [4-Way Scorecard Dark PDF](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Dark.pdf) &middot; [Light PDF](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Light.pdf)
- **Guides:** [Architecture](docs/ARCHITECTURE.md) &middot; [Building & running](docs/BUILDING.md) &middot; [Benchmarks](docs/BENCHMARKS.md) &middot; [PCIFIC benchmark suite](benchmarks/README.md) &middot; [Experiment log](experiments/INDEX.md) &middot; [OpenCode TP=2 guide](crates/nemochonk/scripts/OPENCODE_TP2_USAGE.md)

## Contributing & License

PRs, bug reports, and feature requests are welcome. Open an issue for bugs or benchmark regressions (credited in the fix PR), or post feature, model, and GPU requests in [GitHub Discussions](https://github.com/PcificLtd/perence/discussions). See [CONTRIBUTING.md](CONTRIBUTING.md).

Perence and the PCIFIC benchmark suite are licensed under the **MIT License**. See [LICENSE](LICENSE) (Copyright (c) 2026 Pcific Marketplaces Ltd).
