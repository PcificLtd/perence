# Benchmarks

Perence ships with the MIT-licensed **PCIFIC benchmark** under [`benchmarks/pcific-bench/`](../benchmarks/pcific-bench/) (see [`benchmarks/README.md`](../benchmarks/README.md)). It has zero dependencies on Perence's internal crates so you can run the exact same binary against Perence, vLLM, SGLang, llama.cpp, or any OpenAI-compatible server.

The suite includes two harnesses:

1. **`pcific-bench`**: 11 deterministic clean-room synthetic business categories plus a 128K needle-in-a-haystack test (`N128K`), external Draft-7 / Draft 2020-12 JSON Schema validation, SQL AST verification, Realtime WebSocket probes, fail-closed runtime parity checks (streaming SHA-256 of weights and tokenizer), 1-second thermal/clock/power/NVMe telemetry, and anti-cherry-picking statistics (censored quantiles, 10,000-resample bootstrap confidence intervals, Holm-Bonferroni correction, and a hash-chained `ledger.jsonl`).
2. **`scenario-bench`**: end-to-end multi-turn session simulator for **Threadline**, a fictional secondhand clothing marketplace with fabricated tools (`batch_update_listing`, `get_listing`, `web_search`, `request_documents`, `submit_for_review`), CC0-1.0 product photos, human typing pauses and backspaces, mid-generation cancellations, and offline re-scoring.

## Reproducing a benchmark run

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

To stream live phase markers, logs, DVR frames, and telemetry into PerenceUI during any benchmark run, wrap the benchmark command with `perence-hub bench` from the repository root (see [docs/BUILDING.md](BUILDING.md) for current server build and launch commands):

```bash
./target/release/perence-hub bench \
  --name <run-name> \
  --engine perence \
  --model Qwen4-35B-A3B-NVFP4 \
  -- <benchmark-command>
```

## Perence V15 vs Basalt v0.7.1 head to head (same DGX Spark GB10, back-to-back)

Both engines were benchmarked back-to-back on the exact same NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 128 GiB unified LPDDR5X, driver `580.196.07`, CUDA `13.0`) using the same 9-section Stage 3 HTTP client suite, same `Qwen4-35B-A3B-NVFP4` model checkpoint and tokenizer, `131,072` context, `64` slots, and DFlash2 speculative decoding. All values below are medians of 3 runs.

![Test rig](../assets/benchmarks/v15-01-test-rig.png)
![Throughput by concurrency](../assets/benchmarks/v15-02-concurrency.png)
![Time to first token](../assets/benchmarks/v15-03-ttft.png)
![Other tests](../assets/benchmarks/v15-04-other-tests.png)

### Where Perence V15 is ahead

| Test | Perence V15 | Basalt v0.7.1 |
|---|---|---|
| TTFT, 308-token prompt (ms, lower is better) | **118.1** | 273.7 |
| TTFT, 2,386-token prompt (ms, lower is better) | **357.6** | 457.2 |
| TTFT, 9,646-token prompt (ms, lower is better) | **1,358.0** (`7,103 tok/s`) | 1,468.1 (`6,570 tok/s`) |
| TTFT, 39,878-token prompt (ms, lower is better) | **5,819.5** (`6,852 tok/s`) | 6,015.9 (`6,629 tok/s`) |
| Single stream decode, 256 tokens, T=0.2 / T=0.0 e2e (tok/s) | **103.4 / 99.4** (`106.3 / 101.9` dec) | 88.4 / 85.7 (`96.1 / 92.8` dec) |
| Throughput, 128-token replies, C=1 (tok/s) | **91.4** (`65 ms` TTFT) | 82.7 (`226 ms` TTFT) |
| Throughput, 128-token replies, C=4 (tok/s) | **202.1** (`206 ms` TTFT) | 155.7 (`845 ms` TTFT) |
| Throughput, 128-token replies, C=8 (tok/s) | **268.3** (`190 ms` TTFT p95) | 194.6 (`1,636 ms` TTFT p95) |
| Throughput, 128-token replies, C=16 (tok/s) | **402.5** (`328 ms` TTFT p95) | 258.8 (`3,315 ms` TTFT p95) |
| Throughput, 128-token replies, C=32 (tok/s) | **520.4** (`547 ms` TTFT p95) | 300.5 (`6,532 ms` TTFT p95) |
| Long multi-turn chat TTFT, turns 1 / 2 / 3 / 4 (ms, lower is better) | **576.5 / 85.7 / 89.2 / 88.8** | 671.0 / 176.0 / 191.9 / 173.9 |
| Bursty 16-request traffic, throughput / TTFT p95 | **185.0 tok/s / 4,445 ms** | 168.7 tok/s / 5,047 ms |
| Worst stall on a short stream while a 4K prompt prefills (ms, lower is better) | **89.4** | 1,115.4 |
| Tool calls, C=1 / C=8 (tok/s, 100% valid on both) | **126.2 / 232.1** | 84.0 / 161.7 |
| Strict JSON, C=1 / C=8 validity | **3/3 / 24/24** (`109.4 / 252.5 tok/s`) | 3/3 / 23/24 (`104.0 / 260.7 tok/s`) |
| Cancel recovery, post-8K-prefill / post-decode (ms, lower is better) | **1,930.4 / 62.3** | 2,208.7 / 231.2 |
| Sustained 15 s soak at C=4, requests / TTFT p50 / TTFT p95 (0 errors on both) | **30 reqs / 115.8 ms / 528.5 ms** | 24 reqs / 488.3 ms / 848.1 ms |

### Where Basalt v0.7.1 is ahead

| Test | Perence V15 | Basalt v0.7.1 |
|---|---|---|
| TTFT of the 4K prompt inside the mixed short+4K stall test (ms, lower is better) | 2,196 | **1,154** (unchunked, `1,115 ms` short stall) |
| Bursty 16-request ITL p95 (ms, lower is better) | 110.7 (max `~113 ms`, zero freezes) | **87.8** (unchunked stalls outside p95) |
| Strict JSON, C=8 throughput (tok/s, Perence 24/24 valid vs Basalt 23/24) | 252.5 (peak 268.9) | **260.7** |
| GPU power under sustained soak (W, lower is better) | 31.3 | **26.9** |

## Perence V12 vs Basalt v0.7.1 head to head (exp-046, historical baseline)

Source: [`experiments/runs/exp-046_stage3_h2h_gb10/`](../experiments/runs/exp-046_stage3_h2h_gb10/) and the `exp-046` row in [`experiments/INDEX.md`](../experiments/INDEX.md). All values below are medians of 3 runs.

### Test setup

| | Perence V12 | Basalt v0.7.1 |
|---|---|---|
| Machine | NVIDIA DGX Spark, GB10 (`sm_121a`) | NVIDIA DGX Spark, GB10 (`sm_121a`) |
| Model | Qwen4-35B-A3B-NVFP4 | Qwen4-35B-A3B-NVFP4 |
| Driver | 580.196.07 | 580.196.07 |
| CUDA | 13.0 | 13.0 |
| Context, slots | 131,072 tokens, 64 slots | 131,072 tokens, 64 slots |
| Client | Same HTTP client suite | Same HTTP client suite |

Both machines are DGX Sparks with the same GB10 GPU, driver and CUDA version, and both ran the same model, context length and slot count. The two engines do not use the same weight pack (as recorded on the launch head-to-head rig slide): Perence runs NVFP4 experts and dense weights with an FP8 KV cache, while Basalt v0.7.1 runs NVFP4 experts with INT8 dense weights, an INT8 KV cache and resident experts.

### Where Perence is ahead

| Test | Perence V12 | Basalt v0.7.1 |
|---|---|---|
| Cold load to first token (s, lower is better) | **3.90** | 18.10 |
| Throughput, 128-token replies, C=1 (tok/s) | **95.3** | 82.3 |
| Throughput, 128-token replies, C=4 (tok/s) | **200.0** | 156.5 |
| Throughput, 128-token replies, C=8 (tok/s) | **253.5** | 197.7 |
| Throughput, 128-token replies, C=16 (tok/s) | **339.9** | 261.1 |
| Throughput, 128-token replies, C=32 (tok/s) | **409.1** | 302.6 |
| TTFT, 300-token prompt (ms, lower is better) | **222.6** | 273.1 |
| Single stream decode, 256 tokens, T=0 (tok/s) | **109.6** | 103.0 |
| Worst stall on a short stream while a 4K prompt prefills (ms, lower is better) | **143.8** | 1,360.1 |
| Tool calls, C=1 / C=8 (tok/s) | **100.2 / 176.8** | 83.5 / 161.7 |
| Recovery after a mid-decode cancel (ms, lower is better) | **60.1** | 230.1 |
| 180 s soak at C=4, requests completed (0 errors on both) | **284** | 277 |
| Peak memory used (GB, lower is better) | **51.1** | 80.8 |

### Where Basalt is ahead

| Test | Perence V12 | Basalt v0.7.1 |
|---|---|---|
| TTFT, 2,322-token prompt (ms, lower is better) | 860.6 | **448.8** |
| TTFT, 9,390-token prompt (ms, lower is better) | 3,223.1 | **1,461.7** |
| TTFT, 39,878-token prompt (ms, lower is better) | 14,060.2 | **6,042.7** |
| Long multi-turn chat TTFT, turns 1 / 2 / 3 / 4 (ms, lower is better) | 1,327.9 / 311.0 / 395.5 / 292.6 | **672.1 / 178.4 / 194.2 / 174.3** |
| Bursty 16-request traffic (tok/s) | 144.8 | **164.7** |
| Strict JSON, C=8 (tok/s, 24/24 valid on both) | 228.0 | **267.9** |
| Strict JSON, C=1, valid outputs | 1/3 | **3/3** |
| `pcific-bench` H3 wave goodput, C=8 / C=16 (tok/s) | 179.8 / 237.1 | **227.8 / 296.0** |
| `scenario-bench` happy share, overall | 79.7% | **86.3%** |
| GPU power (W, lower is better) | 36.0 | **28.6** |

In short: Perence is ahead on cold load, on throughput at every concurrency from 1 to 32 users, on single stream decode, on short prompts and on memory use. Basalt v0.7.1 is ahead on time to first token for long prompts and multi-turn chat, on bursty traffic, on strict JSON at 8 users, on the `pcific-bench` and `scenario-bench` headline scores, and on power.

## Earlier measurements (before V12, DGX Spark GB10)

The numbers below are already measured on DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X) and logged in [`experiments/INDEX.md`](../experiments/INDEX.md):

- **Cold boot (`exp-033`):** `3.12 s` server ready (`22.0 GB` `.q4bin` image read in `2.53 s` at `14.41 GB/s`), `213 ms` first-token latency, `3.37 s` cold total from `drop_caches=3`.
- **Prose throughput (`exp-040`, 3-repeat mean, 128 tokens):** `101.1 tok/s` at `C=1`, `290.2 tok/s` (`36.3 tok/s/req`) at `C=8`, `365.4 tok/s` (`22.8 tok/s/req`) at `C=16`, and `454.8 tok/s` (`14.2 tok/s/req`) at `C=32`. On 256-token runs (`exp-028`), `C=32` reached `502.2 tok/s` end-to-end.
- **Strict JSON correctness (`exp-040`):** `171/171` (`100%`) schema-valid outputs across `C=1..32` (`384` tokens x 3 repeats).
- **`pcific-bench` quick profile (`exp-043`, `default-neutral` lane):** `H4` prose time-per-output-token `7.77 ms` (`128.7 tok/s`), `H4` JSON `11.64 ms` (`20/20` valid), `N128K` `3/3 PASS`, `H3` wave throughput `173.9 tok/s` (`C=8`) and `231.3 tok/s` (`C=16`), `B5` Jain fairness `0.976`, `B6` overload recovery `100.0%`, on-device efficiency `3.18 tok/W` at `36.2 W` mean (measured on-device, not wall power).
