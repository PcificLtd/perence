<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/perence-cart-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/perence-cart-light.svg">
    <img alt="Perence" src="assets/perence-cart-light.svg" height="72">
  </picture>
</p>

<p align="center">
  <a href="#hardware-optimised"><strong>NVIDIA Ampere, Hopper and Blackwell &middot; Google TPU v6e</strong></a><br>
  <a href="#5-qwen4-on-one-h100-sxm">Qwen4 on one H100 SXM</a> &middot; <strong>591.4 tokens/s</strong> writing one reply &middot; <strong>5,271.7 tokens/s</strong> across 64 requests, including reasoning<br>
  <a href="#6-gemma-4-on-google-tpu-v6e">Gemma 4 31B on one Google TPU v6e</a> &middot; <strong>109.25 tokens/s</strong> writing one reply &middot; <strong>55 ms</strong> to the first token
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

Perence runs language models on NVIDIA graphics cards and Google TPUs (Tensor Processing Units, Google’s chips for machine learning). Each engine targets a specific model and chip. For example, the Trillium engine keeps recent conversation history on the chip and moves older history to the host computer so a single chip can handle longer documents.

Perence started as **Pcific Inference** at Pcific Marketplaces Ltd. It is open source under the MIT licence. The NVIDIA engines use Rust and CUDA (NVIDIA’s toolkit for graphics cards). The Mistral 5 Flash engine also uses Python to convert text into tokens (pieces of text). The Google engine uses Python and C with JAX (a library that compiles numerical calculations for the chip).

> **Project maturity:** Perence is fast-moving bare-metal software under active development. Expect rough edges as kernels, hardware profiles, and model coverage evolve. Reproducible bug reports and benchmark regressions are welcome in GitHub Issues (credited in the fix PR), and feature/model requests live in [GitHub Discussions](https://github.com/PcificLtd/perence/discussions).

> **Honest benchmark policy:** Single-user (`C=1`) decode speed is always bounded by GPU memory bandwidth divided by active weights per token, unless speculative drafting (`DFlash-2` / `MTP`) gets lucky on repetitive text. Below, we separate **realistic diverse / official-sampling runs** (`PCIFIC-Bench v6`, plain no-drafter decode, `T=1.0`) from **synthetic `pcific-bench sectors` runs** (`T=0.0` over a 6-sentence repeating boilerplate generator `make_prose` with drafting enabled). We do not headline inflated `C=1` numbers.

---

## Hardware optimised

- **NVIDIA Ampere** runs Qwen4 on [one A100 SXM4](crates/perence-a100/README.md).
- **NVIDIA Hopper** runs Qwen4 on [one H100 SXM](crates/perence-h100/README.md) or Mistral 5 Flash on [two H200 SXM cards](#hopper--two-h200-sxm-cards).
- **NVIDIA Blackwell** supports [RTX 5090](#rtx-5090-sm_120a-32-gib), [RTX PRO 6000](#rtx-pro-6000-blackwell-sm_120a-96-gib) and [DGX Spark](#1x--2x-dgx-spark-gb10-sm_121a-128-gib-uma).
- **Google TPU** (Tensor Processing Unit) runs [Gemma 4 31B](#6-gemma-4-on-google-tpu-v6e) on [one sixth-generation Trillium chip](crates/perence-trillium/README.md).

### Model & Hardware Matrix

| Model | Hardware | Engine | Startup | Single reply | Combined performance | Context & features |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mistral 5 Flash** | Hopper, 2x H200 SXM (`sm_90a`) | [`mistral-5-flash-2x-h200`](crates/mistral-5-flash-2x-h200) | Unpublished | Unpublished | Unpublished | Two-card serving, vision, selectable cache precision, [hardware checks](https://github.com/PcificLtd/perence/pull/21) |
| **Qwen4-35B-A3B** (`FP8` + `DFlash2`) | Hopper, 1x H100 SXM 80 GB (`sm_90a`) | [`perence-h100`](crates/perence-h100) | **1.364 s** ready with the prepared model in host memory | **591.4 tok/s** generation, **530.5 tok/s** including input time in the load test | [**5,271.7 tok/s** total at 64 requests](#5-qwen4-on-one-h100-sxm) | 1,048,576 shared token positions, FP8 or BF16 attention history, vision |
| **Qwen4-35B-A3B** (`INT8` + `DFlash2`) | Ampere, 1x A100 SXM4 80 GB (`sm_80`) | [`perence-a100`](crates/perence-a100) | **9.54 s** ready after clearing the host file cache, **1.90 s** on repeat | **370.1 tok/s** generation, **367.3 tok/s** end to end (one request) | **1,204.4 validated tok/s** pooled across PCIFIC Quick groups | 1,048,576 tokens shared across up to 64 requests, vision, [results and limitations](https://github.com/PcificLtd/perence/pull/22) |
| **Gemma 4 31B** (FP8) | One Google TPU v6e (Trillium) | [`perence-trillium`](crates/perence-trillium) | **7.51 s** to first text on restart with prepared weights and compiled programs | **109.25 tok/s** during generation | [**367.52 tok/s** across 64 long replies](#6-gemma-4-on-google-tpu-v6e) | 262,144 token limit, vision and structured replies |
| **Muse Glimmer 1.5 30B** (`NVFP4`, ~16 GB dense) | 1x RTX 5090 (`sm_120a`, `1,792 GB/s`) | [`crates/muse-glimmer-5090`](crates/muse-glimmer-5090) | **`0.89 s`** engine boot (PR #15; `2.18 s` H2 first token on v6) | **`203.5 tok/s` wall / `211.1` dec** (`DFlash-2`, Meta `T=1.0`, `1.65` acc/round; plain ceiling ~`110 tok/s`) | **`1,092.6 tok/s`** `C=8`, **`1,652.2`** `C=16` wall (`v6` Meta defaults); `424.9` agg valid HTTP | `512K x 32`, `DFlash-2`, ViT-G/14 vision, `97.33%` coding cache, `6.29 s` `N128K` prefill, WebSockets |
| **NemoChonk 5 Nano 95B-A7B** (`NVFP4`, ~4.6 GB active) | 2x DGX Spark GB10 (`sm_121a`, `TP=2`) | [`crates/nemochonk`](crates/nemochonk) | **`3.63 s`** (`3.66 s` w/ parallel vision, vs `8.44 s` 1x) | **`102.96 tok/s`** plain (`C=1`); **`110.7 to 126.3`** B-tree prose MTP `d=3..1` (`162.0` Rust code) | **`2,108.3 tok/s`** `C=64` engine FP32 (`2,593.0` opt-in BF16); **`1,044.5`** live HTTP SSE (`T=1.0`) | `2x 321.5K` active (`1M` prefix cap), RoCE v2 RDMA, Pixtral 30L vision, WS prefill v2 |
| **NemoChonk 5 Nano 95B-A7B** (`NVFP4`, ~4.6 GB active) | 1x RTX PRO 6000 (`sm_120a`, `1,792 GB/s`) | [`crates/NemoChunk-Nano-PB6000`](crates/NemoChunk-Nano-PB6000) | **`2.30 s`** (`53.85 GiB` + Pixtral 30L vision) | **`258.1 tok/s`** prose (`H4`), **`295.5 to 311.3`** HTML+JS (`T=1.0`), **`297.6 / 304.5`** JSON (`MTP`, `1.41` acc/step) | **`793.0 tok/s`** `B2 C=12` HTTP / **`744.6`** WS valid goodput; **`281.8`** agg valid HTTP | `1M` capable, `3.84 s` `N128K` cold prefill, Pixtral 30L vision, `1.24 J/tok` |
| **Qwen4-35B-A3B** (`NVFP4` + `DFlash2`, ~2.4 GB active) | 1x RTX PRO 6000 SE (`sm_120a`, `1,792 GB/s`) | [`crates/perence-pro6000`](crates/perence-pro6000) / [`-v51`](crates/perence-pro6000-v51) | **`3.41 s`** READY (`/dev/shm` + `O_DIRECT`, from `7.94 s`) | **`388.2 tok/s`** (`final_r2` `sectors` `C=1`, plain ceiling ~`746 tok/s`) | **`991.5 tok/s`** `pcific-bench quick` agg wave; **`2,904.5`** `C=32`, **`4,081.2`** `C=64` | `1M x 64` slots (`1,000,053t` needle in `35.88 s`), `99.11%` coding cache, `0.489 J/tok` |
| **Qwen4-35B-A3B** (`NVFP4` + `DFlash2`, ~2.4 GB active) | 1x RTX 5090 (`sm_120a`, `1,792 GB/s`) | [`crates/perence-5090`](crates/perence-5090) | **`0.88 s`** `.q4bin` load (`1.37 s` ready; `4.79 s` 4-way full boot) | **`458.0 tok/s`** (`sectors` `C=1`, `T=0`, plain ceiling ~`746 tok/s`) | **`2,124 tok/s`** 4-way `C=32` (`3,095` `sectors` `C=32` w/ `DFlash2`) | `128K x 32` (`262K` needles 3/3), `99.11%` coding cache, `100%` JSON & vision |

The A100 uses INT8 (signed eight-bit integers) and keeps attention history in BF16 (16-bit floating point). The A100 load test counts generated tokens (pieces of text), including thinking. With profiling enabled, 10 of 127 visible replies changed at 32 or 64 simultaneous requests. PCIFIC Bench declined to rank the different hardware configurations.

*The Blackwell targets above use `NVFP4` weights with `FP8 E4M3` default KV cache (`BF16` opt-in; never 4-bit KV). On Blackwell Qwen4, `~2.4 GB`/token active weights gives a theoretical plain `C=1` ceiling of `~746 tok/s` on `1,792 GB/s` GDDR7; on NemoChonk (`~4.6 GB`/token), `~390 tok/s` on 1x PRO 6000 and `~118 tok/s` across 2x GB10 Sparks; on dense Muse Glimmer 30B (`~16 GB`/token), only `~110 tok/s` without speculative drafting.*

---

## Benchmarks by Target

### 1. Muse Glimmer 1.5 30B on RTX 5090 (`sm_120a`, CUDA 13.2)

52-layer dense (`29.6B`, `~16 GB` NVFP4 per forward pass) + 39-layer staged `SWA-2048` + `DFlash-2` block-16 drafter + 50-layer ViT-G/14 vision + native WebSockets (`crates/muse-glimmer-5090`).

<p align="center">
  <a href="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/muse-glimmer-5090-scorecard-light.png">
      <img src="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png" alt="Muse Glimmer 1.5 30B (NVFP4) on RTX 5090 PCIFIC-Bench v6 Scorecard" width="100%">
    </picture>
  </a>
  <br>
  <sub>Updated <code>PCIFIC-Bench v6</code> (PR #14) + PR #15 scorecard: separates engine boot (port ready: <code>1.20 s</code> v6 / <code>0.89 s</code> PR #15) from <code>H2</code> exec-to-first-token (<code>2.18 s</code> v6) and excludes synthetic repeating-prompt <code>1,252 tok/s</code> <code>C=1</code> inflation.</sub>
</p>

- **Realistic `C=1..16` (Meta defaults `T=1.0, top_p=0.95, top_k=64`, `v6` standalone 4-prompt sweep):** **`203.5 tok/s`** wall / `211.1` decode (`31.5 ms` TTFT, **`1.65` acc/round**) at `C=1`, **`1,092.6 tok/s`** wall at `C=8`, and **`1,652.2 tok/s`** wall at `C=16` (`2,020.2` avg decode, `2,038.8` max-stream decode, `275.5 ms` TTFT). Across the whole sweep, `DFlash-2` averaged `1.68` accepted tokens/round (`41,035/24,465` rounds); without drafting, a dense ~16 GB model is physically capped near `~110 tok/s` on RTX 5090 GDDR7.
- **Full `PCIFIC-Bench v6` suite (`603/603` valid, `0.984` HTTP / `0.986` WS fairness):** `424.9` valid tok/s aggregate HTTP (`413.5` WS), `H4` prose **`286.5 tok/s`**, `H4` structured JSON **`702.3 tok/s`** (JSON is highly predictable for `DFlash-2`, lifting full-suite acceptance to `2.79` HTTP / `2.78` WS across `6,833/6,851` HTTP graph hits), `H3 C=1` **`416.6 tok/s`**, `B2 C=12` **`1,337.5 tok/s`**, `H3 C=16` WS **`870.1 tok/s`**, **`0.890 valid tok/W`** (`1.124 J/tok` NVML GPU power).
- **Cold boot & storage (PR #15):** Engine boot (port ready) dropped **`2,435 ms -> 890 ms` (`0.89 s`)** (down from `1.20 s` on `v6`; `v6` `H2` exec-to-first-token median was `2.18 s`, and PR #15 has not yet been re-measured on `H2`). `pack_mgbin.py` removed **`1.34 GB`** of duplicate scales.
- **PR #15 CUDA 13.2 improvements (verified, noting synthetic `sectors.rs` caveat):**
  - Coding prefix cache: **`97.33%`** hit rate (`effort_toggle=97.59%`, `rf_suffix=94.89%`, warm TTFT `45.39 ms`).
  - Long-context needles: **`3/3` PASS** (`32K` `1.24 s / 223.6 tok/s`, `131K` `6.42 s / 206.7 tok/s`, `262K` `16.49 s / 188.0 tok/s`, `+45.9%` at `262K`; `v6` `N128K` cold prefill `6.29 s`).
  - Vision & JSON: `100%` vision accuracy (`44 ms` TTFT, `62.33 ms` in final CUDA 13.2 run), `100%` JSON validity (`860.2 tok/s` on `sectors`).
  - **Caveat on the PR #15 `sectors` `1,245 to 1,252 tok/s` reading:** Do **not** cite `1,252 tok/s` as real-world `C=1` decode. In [`benchmarks/pcific-bench/src/sectors.rs`](benchmarks/pcific-bench/src/sectors.rs), `make_prose` cycles 6 repeating boilerplate sentences at `T=0.0`, which lets `DFlash-2` block-16 drafting accept almost an entire block in one shot (`spec_tps` printed `1,238 to 1,245`, essentially identical to `c1_tps`). It is a synthetic speculative upper bound, not typical prompt throughput.
  - **Kernel hygiene:** CUDA 13.2 (`V13.2.86`, `-std=c++17`), `HMMA` `616 -> 792`, `LDGSTS` `2 -> 68`, `STL/LDL` `224/232 -> 11/11`, `fp8_tc<16>` `0B/0B` spill (`fp8_tc<8>` down to `8B/8B` from `28B/28B`).

### 2. NemoChonk 5 Nano (95B-A7B NVFP4) on 2x DGX Spark GB10 `TP=2` (`sm_121a`)

Dual-Spark tensor-parallel build (`crates/nemochonk`, `r15_aff256_wf`) over dual-rail PCIe Gen5 x4 ConnectX-7 RoCE v2 RDMA (`27.76 GiB`/rank, `S=128`-striped `V/2` vocab-parallel LM head, column-sharded `moe.latent_up`, FP8 block-32 prefill all-reduce, WebSocket prefill v2, and live **Pixtral 30L** vision).

<p align="center">
  <a href="assets/benchmarks/nemochonk-nano-2x-spark-tp2-scorecard-dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/nemochonk-nano-2x-spark-tp2-scorecard-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/nemochonk-nano-2x-spark-tp2-scorecard-light.png">
      <img src="assets/benchmarks/nemochonk-nano-2x-spark-tp2-scorecard-dark.png" alt="NemoChonk 5 Nano (NVFP4) on 2x DGX Spark GB10 TP=2 Scorecard" width="100%">
    </picture>
  </a>
  <br>
  <sub>Live 2x DGX Spark GB10 <code>TP=2</code> scorecard (<code>crates/nemochonk</code>, PR #16): plain non-speculative <code>C=1</code> (<code>102.96 tok/s</code>) separated from MTP prose vs code and FP32 default vs BF16 opt-in GDP state.</sub>
</p>

- **Cold boot:** **`3.63 s`** (`weights=3.15 s`, `tp_connect_ms=0.0`, vs `8.44 s` on 1x Spark) and **`3.66 s`** with Pixtral 30L vision loading in parallel (`0 s` added boot wait).
- **Plain vs MTP `C=1` decode (separated honestly):**
  - **Plain (no drafter):** **`102.96 tok/s`** (`105.49` sweep peak; `~87%` of the `~118 tok/s` combined 2x GB10 theoretical bandwidth ceiling for `~4.6 GB`/token active weights).
  - **MTP `d=3..1` on 256-tok B-tree prose:** **`110.66 tok/s`** (`d=3`), **`119.00 tok/s`** (`d=2`), **`126.26 tok/s`** (`d=1`).
  - **MTP `d=3` on structured/code prompts:** **`162.03 tok/s`** (`rust_code`), **`189.84 tok/s`** (`LOSSLESS_EXACT_MATCH=true` 64-tok prompt).
- **Prefill & `C=64` batch:** `PF2K` prefill **`368.8 ms`** (**`5,553.5 tok/s`**, `3.42x` vs 1x Spark); `C=64` engine **`2,108.3 tok/s`** FP32 default (`2,593.0 tok/s` opt-in BF16 GDP state); live HTTP SSE **`1,044.5 tok/s`** (`T=1.0`, `55.1 ms` ITL) and **`1,051.9 tok/s`** (`T=0.0`, `52.0 ms` ITL).
- **Dual-rail RDMA:** **`24.51 GB/s`** (`196.1 Gb/s`) unidirectional ceiling, **`3.18 us`** `6 KiB` half-RTT, **`43.78 GB/s`** effective fused FP8 block-32 `f32_to_bf16` wire path (`nc_f32_to_bf16: 88 -> 0` calls), `14,000`-op stress test with `0` mismatches.
- **Long-context & prefix caching:** `123,034` tokens **3/3 verbatim** in **`31.76 s`**, `160,864` tokens **3/3 verbatim** in **`44.04 s`**, concurrent **`2x 321.5K`** (`643,078` active tokens, `0` OOM) with turn-2 hit `cached_tokens=245,760` (`restore=6.56 / 5.78 ms`, `5.8x` faster than cold).
- **Live Pixtral 30L vision, tools & WS prefill:** Rank-0 encodes once (32-image LRU cache, SSRF guard) and syncs BF16 rows only on image chunks (`OP_PREFILL_RAGGED_WITH_IMAGES`). Live HTTP checks passed solid red (`462.78 ms` TTFT), blue immediately after with identical text (`97.11 ms`, `cached=0`, no cache collision), OCR `'HELLO 7391'` (`112.79 ms`), split `1280x720` PNG (`941.00 ms`, `1,263` prompt tokens), tool calling (`get_weather`), and WS prefill v2 (`20.98 / 22.51 ms` warm TTFT).
- **Silicon hygiene:** All 3 `sm_121a` cubins hit **`ZERO_SPILLS_OK`** (`STACK:0` everywhere including `nc_override_embed_streams` at `REG:14`), **`0` `nvcc` warnings**, and **`ZERO_PDL_OK`** (`ACQBULK=0`, `PREEXIT=0`, `GRIDDEP=0`).

### 3. NemoChonk 5 Nano on RTX PRO 6000 Blackwell (`sm_120a`, 94.97 GiB ECC)

Full **PCIFIC-Bench** `default-neutral` (HTTP/SSE) and `realtime` (WebSocket `/v1/realtime`) suites on `crates/NemoChunk-Nano-PB6000` (with PR #16's prefix-cache, disconnect-cancellation, watchdog, and PDL-guard ports).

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
- **Single-user (`C=1`) decode (with stochastic MTP, `1.41` acc/step):** **`258.1 tok/s`** HTTP / **`259.6 tok/s`** WS on prose (`H4`, `T=0`), **`295.5 to 311.3 tok/s`** live HTML+JS (`T=1.0`, `27.2 ms` TTFT), **`297.6 tok/s`** HTTP / **`304.5 tok/s`** WS on strict JSON (`H4`), and **`361.9 tok/s`** peak on `H3 cat05` HTTP (`342.8` WS).
- **Prefix caching & long context:** **`27.6 ms`** HTTP / **`26.5 ms`** WS warm `1K` TTFT, **`63.0 ms`** WS warm `8K` TTFT, **`35.3 ms`** warm `17.4K` TTFT (`27.5x` faster than cold), **`3.84 s`** `N128K` cold prefill (`6/6` needles).
- **Goodput & efficiency:** Peak **`793.0 tok/s`** `B2 C=12` HTTP / **`744.6 tok/s`** WS, **`281.8 tok/s`** agg valid HTTP (`244.8` WS), **`1.24 J/tok`** combined (`$0.38 / 1M` valid tokens), `0` KV page leaks, `0` ECC errors, `0` stream stalls.

### 4. Qwen4-35B-A3B-NVFP4 + DFlash2 (PRO 6000 SE, RTX 5090 & DGX Spark)

`~2.4 GB`/token active weights (`~746 tok/s` theoretical non-speculative ceiling on `1,792 GB/s` GDDR7). Numbers below separate real-suite runs (`pcific-bench quick` / `scenario-bench` / 4-way shootout) from synthetic `sectors` runs (`make_prose`, `T=0.0`, `DFlash2` on).

- **RTX PRO 6000 SE (`perence-pro6000` + `perence-pro6000-v51`, 188 SMs, 128 MiB L2):**
  - Cold boot **`3.407 s`** READY (`/dev/shm` + `O_DIRECT`, down from `7.944 s`), coding prefix cache **`99.11%`** (`28.36 ms` warm TTFT on CUDA 13.2).
  - Real suites: `pcific-bench quick` agg wave **`991.5 tok/s`**, **`0.489 J/tok`** (`2.05 tok/W`, `$0.16 / 1M` valid tokens), **`100.0%` Happy Share** on `scenario-bench` (`1,837 ms` E2E).
  - `sectors` (`T=0.0`, `DFlash2` ON): `final_r2` **`C=1: 388.2`**, `C=4: 754.4`, `C=16: 1,724.5`, `C=32: 2,904.5`, **`C=64: 4,081.2 tok/s`** (`4,129.1` sweep best; `s0`/CUDA 13.2 `C=1` hit `509.3 to 583.3 tok/s` on repeating `make_prose`), mixed max stall `30.66 ms`.
  - Long-context & quality: **`4/4` fresh-prefix needles** up to **`1,000,053` tokens in `35.88 s`** (`128K` `3.43 s`, `256K` `7.54 s`, `512K` `14.74 s`), `100%` JSON (`841.8 tok/s`), **`0` spills** (`STL/LDL 0/0`).
- **RTX 5090 (`perence-5090`, 32 GiB GDDR7, 170 SMs, 96 MiB L2):**
  - `.q4bin` load **`0.88 s`** (`24.81 GB/s`), ready **`1.37 s`** (4-way full cold boot w/ Vision+DFlash2: `4.79 s` vs `18.17 s` Basalt, `120.23 s` SGLang, `130.63 s` vLLM).
  - `C=1` & `C=32`: **`2,124.0 tok/s`** in the 4-way `C=32` shootout (`88 ms` TTFT, `314 W`). In PR #18 `sectors` (`T=0.0`, repeating `make_prose`, `DFlash2` ON): `C=1: 458.0` (`574.4` CUDA 13.2; `655.9` peak `c4k` sweep), `C=16: 2,164.2`, **`C=32: 3,095.0`** (`3,205.0` sweep best).
  - Cache, needles & quality: **`99.11%`** coding cache (`27.47 ms` warm TTFT), **`3/3` needles** (`131K` `1.95 s`, `262K` `4.14 s`), **`100%`** JSON (`989.4 to 1,041.3 tok/s`) and vision, **`0` spills** (`STL/LDL 0/0`).
- **DGX Spark GB10 (`sm_121a`):** **`0` spills**, `STL=0`, `LDL=0`, **`0` PDL** (`ACQBULK=0`, `PREEXIT=0`, `LDGSTS.BYPASS=0`).

<p align="center">
  <a href="assets/benchmarks/rtx5090-02-scorecard.png">
    <img src="assets/benchmarks/rtx5090-02-scorecard.png" alt="RTX 5090 4-Way Inference Scorecard comparing Perence-5090 against Basalt v0.7.2, SGLang PR #55182, and vLLM Nightly" width="100%">
  </a>
  <br>
  <sub>RTX 5090 4-way baseline vs Basalt v0.7.2, SGLang PR #55182, and vLLM Nightly (separate suite from PR #18 <code>sectors</code>).</sub>
</p>

<p align="center">
  <a href="assets/benchmarks/rtx5090-01-architecture.png">
    <img src="assets/benchmarks/rtx5090-01-architecture.png" alt="Perence-5090 Hardware Architecture" width="100%">
  </a>
</p>

---

### 5. Qwen4 on one H100 SXM

One H100 SXM finished **all 596 requests** across four runs. When writing a single reply, Qwen4 generated **591.4 tokens per second** on the H100 and **564.3** on the RTX PRO 6000 SE. Across 64 requests the H100 produced **44.2% more text per second**.

The table includes input time and counts generated tokens (pieces of text), including reasoning. Wait measures time to the first visible words. Power is the estimated average for the card alone. Each column shows the median (middle result) across runs.

| Requests at once | H100 tokens/s | RTX tokens/s | H100 wait (s) | RTX wait (s) | H100 watts | RTX watts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 530.5 | 519.6 | 1.53 | 1.46 | 404.9 | 323.5 |
| 2 | 668.7 | 436.3 | 0.80 | 0.71 | 412.1 | 289.7 |
| 4 | 1,016.7 | 611.1 | 0.45 | 0.83 | 436.1 | 292.0 |
| 8 | 1,567.5 | 994.5 | 1.71 | 1.84 | 466.3 | 321.5 |
| 16 | 2,724.7 | 1,620.5 | 3.66 | 4.40 | 514.6 | 292.1 |
| 32 | 3,393.0 | 2,404.9 | 3.55 | 3.23 | 542.6 | 309.3 |
| 64 | 5,271.7 | 3,655.3 | 5.82 | 4.66 | 573.5 | 333.7 |

#### PCIFIC Bench and Scenario Bench

PCIFIC Bench counts output in timed groups, including replies that hit a length limit. Scenario Bench measures typical time to completion. Both cards finished without technical errors or timeouts.

| Workload | H100 SXM | RTX PRO 6000 SE | Difference on H100 |
| --- | ---: | ---: | ---: |
| PCIFIC Quick | 1,985.2 tokens/s | 1,146.3 tokens/s | 73.2% more output per second |
| PCIFIC Standard | 2,153.2 tokens/s | 1,261.9 tokens/s | 70.6% more output per second |
| Scenario large-gpu | 0.757 s | 1.039 s | 27.2% less time |
| Scenario burst-stress | 0.546 s | 0.658 s | 17.0% less time |

The H100 passed **2,575 of 2,608** PCIFIC turns versus **2,523** on the RTX, but missed 18 turns the RTX passed. The RTX used less energy per answer in all four workloads. Both found the hidden text in a fresh 1,000,053-token document. The first token took 33.76 seconds on the H100 and 28.04 seconds on the RTX.

With the prepared model in host memory, startup took **1.364 seconds** on the H100 and **1.792 seconds** on the RTX. This excludes downloading, packing and the first disk read. The H100 used less card memory and kept a 41 GB lookup file on the host.

We tested the [H100 engine](https://github.com/PcificLtd/perence/pull/25) on top of the [RTX changes](https://github.com/PcificLtd/perence/pull/24). Both ran Qwen4-35B-A3B and DFlash2 on separate hosts with different number formats and power limits (700 W H100, 600 W RTX). PCIFIC could not verify every environment check, so these are unranked development results.

### 6. Gemma 4 on Google TPU v6e

One [Trillium chip](https://docs.cloud.google.com/tpu/docs/v6e) ran the full [Gemma 4 31B model](crates/perence-trillium/README.md). Across five independent questions, median generation was **109.25 tokens per second** and median time to first token was **55 milliseconds**. All 154 requests in the [full-answer test](https://github.com/PcificLtd/perence/pull/26) finished within the output limit.

At 64 simultaneous long replies, the chip generated **367.52 tokens per second** in total. The median wait for a reply to start was 42.4 seconds at that load. These results use a different model from the NVIDIA tests above.

---

## Quick Start by Hardware

### Hopper | One H100 SXM 80 GB

Follow the [H100 setup guide](crates/perence-h100/README.md) to pack the original high-precision Qwen4 weights as FP8 (eight-bit floating point) and verify them before serving. DFlash2 drafts several tokens for Qwen4 to check together. Attention history defaults to FP8 E4M3, with BF16 (16-bit floating point) available through `--kv-dtype bf16`.

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked -p perence-h100 --features hopper --bins
```

### Hopper | Two H200 SXM cards

Build the [Mistral 5 Flash runtime](crates/mistral-5-flash-2x-h200) on the two-card host. The commands below show the available packing and serving options. The [tokenizer bridge](crates/mistral-5-flash-2x-h200/scripts/official_tekken.py) requires Python and `mistral_common`.

```sh
cargo build --release --locked -p mistral-5-flash-2x-h200 --features cuda --bins
target/release/pack_h200 --help
target/release/mistral-5-flash-2x-h200 --help
```

### Ampere | One A100 SXM4 80 GB

Build on Linux with CUDA 12.8. Follow the [A100 setup guide](crates/perence-a100/README.md) to download the matching Qwen4 and DFlash2 weights, pack them and verify the resulting file before starting the server.

```sh
cargo build --release --locked -p perence-a100 --features ampere --bins
```

### Google Trillium | One v6e TPU

Use a single-chip Google Cloud worker (`ct6e-standard-1t`) with Python 3.12. The [Trillium setup guide](crates/perence-trillium/README.md#run-it) gives the exact Gemma 4 31B model and assistant versions, installation commands and a first request.

Allow about 63 GB of disk space for the original weights and another 34 GB for the packed model. The server checks that it can see exactly one v6e chip before it loads the model.

### RTX 5090 (`sm_120a`, 32 GiB)

```bash
# Muse Glimmer 1.5 30B (0.89 s engine boot, port ready; DFlash-2 + ViT-G/14 vision + WebSockets)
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

- **KV cache precision:** We run **`FP8 E4M3`** KV cache by default on Blackwell (`--kv-dtype fp8`) for 2x capacity and lower memory bandwidth. If you notice any quality degradation on sensitive workloads, opt in to **`BF16`** (`--kv-dtype bf16` on Qwen4/NemoChonk, `--kv-bf16` on Muse Glimmer). **4-bit KV cache is never used or permitted.**
- **Weights & sampling:** The Blackwell engines run **`NVFP4`** E2M1 block-16 weights. NemoChonk keeps Mistral's official sampling defaults (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`) and exact `FP32` GDP state (`BF16` GDP state opt-in only).
- **Blackwell `sm_120a` vs `sm_121a` rules:** Discrete Blackwell (`sm_120a`) uses Programmatic Dependent Launch (PDL) and wide L2 arenas; DGX Spark GB10 (`sm_121a`) strictly disables PDL (`__CUDA_ARCH__ != 1210`) and enforces zero register spills (`STACK:0`).
- **Prefix caching & privacy:** Multi-turn prefix snapshots and WebSocket prefill (`/v1/ws/prefill`, `/v1/realtime`) cut coding warm TTFT to `21 to 45 ms`; NemoChonk clamps caching strictly before the first image token so different screenshots never collide. Blackwell Qwen4 additionally ships an encrypted blind RAM cache (`HKDF-SHA256` + `AES-256-GCM`) with cryptographic erasure.

---

## Repository Map

```text
crates/
  nemochonk/              # Standalone 5-crate DGX Spark GB10 (sm_121a) NemoChonk TP=2 + RDMA + Pixtral 30L workspace
  NemoChunk-Nano-PB6000/  # RTX PRO 6000 NemoChonk 5 Nano (sm_120a, Pixtral 30L, stochastic MTP)
  muse-glimmer-5090/      # RTX 5090 Muse Glimmer 1.5 30B (sm_120a, DFlash-2, ViT-G/14, 0.89 s engine boot)
  qwen4-core/             # Qwen4-35B-A3B & DFlash2 configs, dtypes, memory budgets
  qwen4-weights/          # .q4bin O_DIRECT loader, NVFP4 pre-packer, SSD/RAM Engram runtime
  qwen4-kernels/          # Native Rust CUDA backend, sm_120a/sm_121a kernels, CPU reference ops
  qwen4-cache/            # Hybrid FP8/BF16 paged KV, RadixAttention, encrypted blind RAM cache
  qwen4-rdma/             # Optional 1P1D RoCE v2 RDMA transport
  qwen4-model/            # 40-layer Qwen4 forward pass & 5-layer DFlash2 verifier
  qwen4-server/           # Continuous-batching scheduler, OpenAI HTTP/SSE & WS server
  mistral-5-flash-2x-h200/ # Hopper, Mistral 5 Flash on two H200 SXM cards
  perence-a100/           # Ampere, Qwen4 INT8 and DFlash2 on one A100 SXM4
  perence-h100/           # Hopper, Qwen4 FP8 and DFlash2 on one H100 SXM
  perence-trillium/       # Google, Gemma 4 31B FP8 on one Trillium v6e TPU
  perence-5090/           # RTX 5090 Green Context runtime for Qwen4 (170 SMs, 60 MiB L2)
  perence-pro6000/        # RTX PRO 6000 Green Context runtime for Qwen4 (188 SMs, 128 MiB L2)
  perence-pro6000-v51/    # Experimental PRO 6000 v51 profile
  perence-probe/          # 0 MiB VRAM NVML + fan/PCIe + /dev/shm telemetry daemon
  perence-hub/            # Local PerenceUI backend & `perence-hub bench` wrapper
benchmarks/pcific-bench/  # PCIFIC-Bench + 7-sector suite (note: sectors uses repeating make_prose)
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
