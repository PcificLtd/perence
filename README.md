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

**Current flagship targets:** We ship **Muse Glimmer 1.5 30B** (`Muse-Glimmer-1.5-30B-NVFP4`) natively on a single NVIDIA RTX 5090 (`crates/muse-glimmer-5090`, 52-layer dense + 39-layer staged SWA-2048 + `DFlash-2` + 50-layer ViT-G/14 vision + native WebSockets) and **NemoChonk 5 Nano** (`NemoChonk-Nano-5-NVFP4`) on a single NVIDIA RTX PRO 6000 Blackwell (`crates/NemoChunk-Nano-PB6000`, 72-sublayer hybrid Gated Delta-Product + Dynamic Sparse Attention + 512-expert MoE + 30-layer Pixtral vision + exact Leviathan stochastic 3-token MTP + native WebSockets), with **NemoChonk 5 Small** coming soon for DGX Spark and additional GPUs. Perence also ships our full `Qwen4-35B-A3B-NVFP4` + `DFlash2` stack across RTX PRO 6000, RTX 5090, and DGX Spark GB10.

> **Project maturity:** Perence is new, fast-moving bare-metal software under active development. Expect rough edges and bugs as kernels, hardware profiles, and model coverage evolve. Reproducible bug reports and benchmark regressions are very welcome in GitHub Issues, and you will be credited in the PR when we land the fix. If you want a feature, model, or GPU target added, let us know in [GitHub Discussions](https://github.com/PcificLtd/perence/discussions).

## Benchmarks: NemoChonk 5 Nano (NVFP4) on RTX PRO 6000 Blackwell

Measured across the full **PCIFIC-Bench** `default-neutral` (HTTP/SSE) and `realtime` (WebSocket `/v1/realtime`) suites on a single **94.97 GiB ECC NVIDIA RTX PRO 6000 Blackwell** (developed and tested on the Server Edition: `188 SMs`, `128 MiB` L2, `600 W` TDP, Driver `595.112.07`, CUDA `13.2`) running `PCIFIC/NemoChonk-Nano-5-NVFP4` with native `sm_120a` kernels (TMA `cp.async.bulk` + `mbarrier` in `wy_scan_v8`, `ldmatrix`/`redux.sync`, `L2::256B` sparse gathers, conflict-free `PRMT` `s_vt` transpose, CUDA 13.2 conditional `IF` graphs, Green Contexts, 30-layer Pixtral vision, and exact Leviathan stochastic MTP). Full-suite totals are from commit `8c2a415b`, and `H1`, `H3`, `B5`, and `W` were re-verified on `229d7d66` after restoring a hybrid `4K`/`16K` prefix snapshot stride.

<p align="center">
  <a href="assets/benchmarks/nemochonk-nano-pro6000-scorecard-dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/nemochonk-nano-pro6000-scorecard-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/nemochonk-nano-pro6000-scorecard-light.png">
      <img src="assets/benchmarks/nemochonk-nano-pro6000-scorecard-dark.png" alt="NemoChonk 5 Nano (NVFP4) on RTX PRO 6000 Blackwell PCIFIC-Bench Scorecard showing 2.30s cold boot, 361.9 tok/s C=1 decode, 793.0 tok/s peak valid goodput, 63.0ms warm 8K and 35.3ms warm 17.4K TTFT, 3.84s N128K cold prefill, and 1.24 J/tok" width="100%">
    </picture>
  </a>
</p>

**Headline results (`crates/NemoChunk-Nano-PB6000`, `13m05s` active across both lanes, down `18.3%` from `16m01s` on `v3`; `0` KV page leaks across `32,767` pages):**

- **Cold boot to live traffic:** `2.30 s` on `229d7d66` (`2.24 s` on `8c2a415b`, vs `1.62 s` on `v3`) from disk to serving `53.85 GiB` NVFP4 + 30-layer Pixtral vision via 64-thread, 4-slot `O_DIRECT` pinned H2D streaming, with Green Contexts and conditional graphs initialized upfront.
- **Single-user (`C = 1`) decode:** **`361.9 tok/s`** (`2.76 ms` TPOT, `H3` HTTP `cat05`) and **`342.8 tok/s`** (`2.92 ms` TPOT, `H3` WS `cat05`) on `229d7d66`, with full-suite `H4` (`T = 0`, `n = 20` each) at **`297.6 tok/s`** HTTP / **`304.5 tok/s`** WS on strict JSON (`122.6 / 118.6 ms` TTFT, over `2.2x` faster than `v3`) and **`258.1 tok/s`** HTTP / **`259.6 tok/s`** WS on prose (`93.5 / 90.2 ms` TTFT, over `2.4x` faster than `v3`). Live `T = 1.0, top_p = 0.95` HTML+JS code generation runs at **`295.5 to 311.3 tok/s`** (`27.2 ms` TTFT), with live MTP telemetry recording `60,133` accepted tokens across `42,775` steps (`1.41` accepted/step, `0.937` average draft confidence).
- **Multi-turn prefix and vision caching (hybrid `4K`/`16K` stride):** **`27.6 ms`** HTTP / **`26.5 ms`** WS warm `1K` TTFT (`90.9%` cached), **`76.1 ms`** HTTP / **`63.0 ms`** WS warm `8K` TTFT (`86.4%` cached, `2.64x` to `2.73x` faster than `v3`'s `201.2 / 172.1 ms`; cold `8K` dropped `3.5x` from `954.5` to `271.6 ms` WS), and **`35.3 ms`** warm `17.4K` TTFT with a changed question tail (`17,344/17,405` cached, `27.5x` faster than `970.7 ms` cold and `2.4x` faster than `v3`'s `85.2 ms`).
- **Concurrency, energy efficiency, and zero freeze-ups:** Peak valid goodput of **`793.0 tok/s`** `B2 C = 12` HTTP (`+22.1%` vs `649.6` on `v3`), **`744.6 tok/s`** `B2 C = 12` WS (`+9.7%` vs `678.6`), **`695.8 tok/s`** `H3 C = 16` HTTP (`+22.8%` vs `566.7`), and **`641.9 tok/s`** `H3 C = 16` WS (`+14.8%` vs `559.3`). Overall full-suite valid output climbed to **`281.8 tok/s`** HTTP (`+23.4%`) and **`244.8 tok/s`** WS (`+12.5%`). Combined efficiency improved to **`1.24 J/tok`** (`$0.38 / 1M` valid tokens, down from `1.50 J/tok` / `$0.45`; HTTP alone hit **`1.15 J/tok`**, **`0.867 tok/W`**, and **`$0.36 / 1M`**) at lower power (`324 W` avg / `396 W` peak vs `334 / 414 W`), `51.1 C` avg / `55 C` peak, `0%` throttling, `12,481 MHz` GDDR7 (`0 MHz` drop), `0` ECC errors, and `0` stream stalls.
- **Long-context, reliability, and honest notes:** **`100%`** `N128K` needle retrieval (`6/6`) with cold prefill cut **`5.0x`** from `19.0 s` to **`3.84 s`** HTTP / **`3.81 s`** WS and decode up to **`342.5 tok/s`** HTTP / **`323.5 tok/s`** WS (`+18.8%` / `+14.8%`). Fairness reached **`0.986`** HTTP (`0.940` on `v3`) and **`0.996`** WS (`0.974` on `v3`), with **`100%`** `B6` overload recovery (`12/12`), **`100%`** strict JSON (`82/82` full suite, `42/42` re-run), and `79/80` tools on the full suite (`80/80` on the `229d7d66` re-run; `1` WS call hit the `1,280`-token length cap). On WebSockets, `W` passed `8/8` (`100%`) in `3/3` standalone checks and `1/1` warm-cache (`128` snapshot) check, while `W5_live_typing_on` returned an empty visible reply after native reasoning in `2` combined runs after `H1, H3, B5`. Remaining non-valid requests (`265/299` HTTP, `261/307` WS on `8c2a415b`) were mainly `H1`/`cat02` prompts hitting the `1,024`-token cap during native thinking, plus `1` `H3_c16` Turn-1 fact miss.
- **Previous RTX PRO 6000 `Qwen4-35B-A3B-NVFP4` 4-way shootout:** The 8-page architectural report and 4-way scorecard remain archived in [Dark PDF](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Dark.pdf) · [Light PDF](docs/reports/pro6000-architecture/out/Perence_PRO6000_Architecture_Report_Light.pdf) · [4-Way Scorecard Dark](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Dark.pdf) · [Light](films/pro6000-4way-charts/out/Perence_PRO6000_4Way_Benchmark_Light.pdf).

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

## Benchmarks: Muse Glimmer 1.5 30B (NVFP4) on RTX 5090

Measured across the full **PCIFIC-Bench** `v6` `default-neutral` (HTTP/SSE) and `realtime` (WebSocket `/v1/realtime` and `/v1/responses`) suites plus a standalone Meta-default (`T = 1.0, top_p = 0.95, top_k = 64`) `C = 1..16` sweep on a single **32 GiB NVIDIA GeForce RTX 5090** (`170 SMs`, `96 MiB` L2 with `60 MiB` persisting, `600 W` TDP, Driver `595.112.13`, CUDA `13.2`) running `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`29.6B` dense + `DFlash-2` + 50-layer ViT-G/14 vision) via native `sm_120a` Rust + CUDA (`crates/muse-glimmer-5090`). Interactive light and dark HTML scorecards and raw logs live in [scorecard_dark.html](experiments/runs/muse_glimmer_5090_pcific_v6/scorecard_dark.html), [scorecard_light.html](experiments/runs/muse_glimmer_5090_pcific_v6/scorecard_light.html), and [experiments/runs/muse_glimmer_5090_pcific_v6/](experiments/runs/muse_glimmer_5090_pcific_v6/).

<p align="center">
  <a href="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks/muse-glimmer-5090-scorecard-light.png">
      <img src="assets/benchmarks/muse-glimmer-5090-scorecard-dark.png" alt="Muse Glimmer 1.5 30B (NVFP4) on RTX 5090 PCIFIC-Bench v6 Scorecard showing 2.18s first-boot TTFT, 424.9 tok/s aggregate valid output, 6.29s N128K cold prefill, 5.43s 169.5K+21K mid-turn resume, 603/603 valid, and 0.890 tok/W (1.124 J/tok)" width="100%">
    </picture>
  </a>
</p>

**Headline results (`crates/muse-glimmer-5090`, `v6` vs `v5`, `512K x 32` slots, `0` Ampere/Hopper fallback kernels):**

- **First-boot TTFT (`H2`, exec to first token, `n = 3`):** **`2.18 s`** median (`2.02 / 2.18 / 2.30 s`), with `1.20 s` engine boot (`1.25 s` realtime, `19.19 GiB` flat `.mgbin` including `DFlash-2` + `50/50` ViT-G/14, `22.22 GB/s` H2D, `lt_hit=53 lt_miss=0`).
- **Tokens per watt & energy (on-device NVML GPU power, not wall power):** **`0.890 valid tok/W`** (**`1.124 J/valid tok`**, `0.881` NVML thermal `tok/W`) on `default-neutral` at `477.5 W` avg / `600.1 W` peak and `58.3 C` avg / `73 C` peak (up from `0.836 tok/W` / `1.196 J/tok` on `v5`). Realtime WS ran **`0.851 valid tok/W`** (**`1.175 J/tok`**, `0.850` NVML) at `485.9 W` avg / `601.1 W` peak and `65.6 C` avg / `75 C` peak (`sw_power_cap` active `84.2%` HTTP / `82.9%` WS at the `600 W` limit).
- **Throughput & `C = 1..16` concurrency:** Suite span dropped `10.8%` HTTP (`203.7 s -> 181.7 s`, **`378.8 -> 424.9 valid tok/s`**, `+12.2%`) and `11.4%` WS (`209.0 s -> 185.2 s`, **`368.9 -> 413.5 valid tok/s`**, `+12.1%`). `H3 C = 1` reached **`416.6 tok/s`** (`544.0` peak), `H4` Prose/JSON **`286.5 / 702.3 tok/s`**, `B2 C = 12` **`1,337.5 tok/s`** (`1,396.0` peak), and `H3 C = 16` WS **`870.1 tok/s`**. Standalone 4-prompt Meta-default sweep (`T = 1.0, top_p = 0.95, top_k = 64`, `0` fallbacks): **`203.5`** wall / `211.1` dec (`31.5 ms` TTFT) at `C = 1`, **`1,092.6`** wall at `C = 8`, and **`1,652.2`** wall / `2,020.2` max-stream dec (`275.5 ms` TTFT) at `C = 16`.
- **Prefill, mid-turn resume, and prefix cache:** Scheduler-owned dynamic prefill up to `4,096` tokens + native Blackwell `sm_120a` `m16n8k32` FP8 E4M3 attention (`Tile8Fp8`) cut `N128K` cold prefill **`2.13x`** (`13.36 s -> 6.29 s` HTTP, `6.33 s` WS, `6/6` exact needles, `247.3 / 247.1 tok/s` decode) and cut `169.5K + 21K` mid-turn resume **`3.01x`** (`16.33 s` on `512/Tile4` -> **`5.43 s`**, `3,870 tok/s`, `~203 TFLOP/s` effective attention). `H1` cold `8K` dropped from `499.6` to **`398.1 ms`** (`34.6 ms` warm `1K`, `125.0 ms` warm `8K`), with a prefix-stable BPE tokenizer eliminating prefix collapse past `256 KB` and staged SWA-2048 ring commits preventing self-overwrite.
- **Validity, fairness, and honest notes:** **`603/603`** non-cancelled valid (`298/298` HTTP, `305/305` WS; `0` empty, `0` truncated, **`82/82`** strict JSON, **`80/80`** multi-turn tools, **`8/8`** WS turns incl. cancel probe, `12/12` `B6` recovery), **`0.984`** HTTP / **`0.986`** WS Jain fairness, `0` BDF fallbacks, `0` loop breaks, and `6,833/6,851` HTTP / `6,923/6,941` WS `DFlash-2` graph hits (`2.79 / 2.78` accepted tokens/round). Under `4,096`-token overlap, `1` brief stall (`294 ms`) occurred in `H3_c16` HTTP and `2` (`476 ms`) in `H3_c4` WS.

## Supported models by architecture

Only crates merged on `main` are linked below.

| Model | Architecture / Format | Target GPU | Crate / Entrypoint | Context & Key Features |
| --- | --- | --- | --- | --- |
| **Muse Glimmer 1.5 30B** | Dense 52L (39 SWA-2048 + 13 Global), `NVFP4` | NVIDIA RTX 5090 (`sm_120a`, 32 GiB) | [`crates/muse-glimmer-5090`](crates/muse-glimmer-5090) | `512K x 32` slots, FP8 `m16n8k32` prefill, `DFlash-2`, 50L ViT-G/14 vision, RFC 6455 WebSockets |
| **NemoChonk 5 Nano** | Hybrid 72-sublayer GDP + DSA + 512E MoE, `NVFP4` | NVIDIA RTX PRO 6000 (`sm_120a`, 96 GiB) | [`crates/NemoChunk-Nano-PB6000`](crates/NemoChunk-Nano-PB6000) | `1M x 64` slots, TMA/conditional graphs, 30L Pixtral vision, Leviathan 3-token MTP, WebSockets |
| **Qwen4-35B-A3B** | Hybrid 30 GDN + 10 QSA + 256E MoE, `NVFP4` | NVIDIA RTX PRO 6000 (`sm_120a`, 96 GiB) | [`crates/perence-pro6000`](crates/perence-pro6000) | `1M x 64` slots, 8-SM Green Context ladder, `DFlash2`, Vision, `128 MiB` L2 |
| **Qwen4-35B-A3B** | Hybrid 30 GDN + 10 QSA + 256E MoE, `NVFP4` | NVIDIA RTX 5090 (`sm_120a`, 32 GiB) | [`crates/perence-5090`](crates/perence-5090) | `128K x 32` slots (`256K` tested), Split-SM Green Contexts, `DFlash2`, Vision, `60 MiB` L2 |
| **Qwen4-35B-A3B** | Hybrid 30 GDN + 10 QSA + 256E MoE, `NVFP4` | NVIDIA DGX Spark GB10 (`sm_121a`, 128 GiB) | [`crates/qwen4-server`](crates/qwen4-server) (`--profile gb10`) | Unified memory continuous batching up to `C = 128`, `DFlash2`, FP8 E4M3 KV |

## Hardware support and roadmap

| Hardware | Architecture | Status | Notes |
| --- | --- | --- | --- |
| **NVIDIA DGX Spark (GB10)** | Blackwell `sm_121a` | **Production (optimized)** | Unified memory (`128 GiB`), `--profile gb10`, continuous batching + `DFlash2` verified up to `C = 128` for `Qwen4-35B-A3B-NVFP4`; **NemoChonk 5 Small** coming soon. |
| **NVIDIA RTX 5090** | Blackwell `sm_120a` | **Production (optimized)** | Primary tuned target; `muse-glimmer-5090` (`Muse-Glimmer-1.5-30B-NVFP4`, `2.18 s` boot, `512K x 32`, `DFlash-2` + ViT-G/14 + WebSockets) and `perence-5090` (`Qwen4-35B-A3B-NVFP4`, Green Context SM partitions, `60 MiB` L2 persistence). |
| **NVIDIA RTX PRO 6000 Blackwell** | Blackwell `sm_120a` | **Production (optimized)** | `NemoChunk-Nano-PB6000` (`NemoChonk 5 Nano`, `1.62 s` boot, `346.4 tok/s` `C = 1`, WebSockets + Pixtral vision + exact Leviathan MTP) and `perence-pro6000` (`Qwen4-35B-A3B-NVFP4`, `1M` context x `64` slots). |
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

For **NemoChonk 5 Nano (`PCIFIC/NemoChonk-Nano-5-NVFP4`)** on an RTX PRO 6000 Blackwell (downloads weights from Hugging Face, compiles native `sm_120a` CUDA kernels, and launches the HTTP + WebSocket + Pixtral vision server on port `8000`):

```bash
git clone https://github.com/PcificLtd/perence.git
cd perence
./crates/NemoChunk-Nano-PB6000/scripts/quickstart-pro6000.sh
```

For **`Qwen4-35B-A3B-NVFP4` + `DFlash2`**, `scripts/quickstart.sh` detects your GPU (`sm_121a` DGX Spark GB10 or `sm_120a` RTX 5090 / RTX PRO 6000), builds `qwen4_live_server` with CUDA, compiles the matching `qwen4_sm120.cu` cubin, downloads `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` if needed, and starts a continuous-batching OpenAI-compatible server:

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
