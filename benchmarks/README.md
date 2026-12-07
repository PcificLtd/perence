# PCIFIC Benchmark Suite

The PCIFIC benchmark is a clean-room, MIT-licensed serving benchmark suite for any OpenAI-compatible HTTP/SSE or Realtime WebSocket inference server. It ships as a standalone Cargo workspace under [`pcific-bench/`](pcific-bench/) with zero dependencies on Perence's engine crates, so you can run the exact same binary against Perence, vLLM, SGLang, llama.cpp, or any other OpenAI-compatible server.

It contains two runnable harnesses:

1. **[`pcific-bench`](pcific-bench/README.md)**: synthetic throughput, latency, structured-output, long-context (128K needle), Realtime WebSocket, hardware equivalence, runtime parity gate, and 1-second thermal/power telemetry harness with anti-cherry-picking statistics (censored quantiles, bootstrap confidence intervals, Holm-Bonferroni correction, and a hash-chained run ledger).
2. **[`scenario-bench`](pcific-bench/scenario-bench/README.md)**: end-to-end multi-turn session simulator for **Threadline**, a fictional secondhand clothing marketplace with fabricated tools (`batch_update_listing`, `get_listing`, `web_search`, `request_documents`, `submit_for_review`), CC0-1.0 product photos, human typing cadence with pauses and backspaces, mid-generation cancellations, and offline re-scoring.

## Quick Start (No GPU Required)

Verify the entire benchmark workspace and run an end-to-end mock-engine scenario run locally:

```bash
cd benchmarks/pcific-bench

# Run all unit, integration, parity, and hygiene tests
cargo test --workspace

# Inspect the pcific-bench quick-profile wall-clock plan
cargo run --release --bin pcific-bench -- plan --profile quick

# Run scenario-bench locally against its built-in deterministic mock engine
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

## Running Against a Live Server

Start Perence (or any OpenAI-compatible server) on `http://127.0.0.1:8000`, then run either harness from `benchmarks/pcific-bench`:

```bash
# Synthetic throughput, latency, structured JSON, 128K needle, and telemetry run
cargo run --release --bin pcific-bench -- run \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --profile quick \
  --lane default-neutral \
  --out ./runs

# Threadline end-to-end concurrent marketplace scenario run
cargo run --release --bin scenario-bench -- run \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207 \
  --repeats 5 \
  --out ./runs/threadline
```

See [`pcific-bench/README.md`](pcific-bench/README.md) and [`pcific-bench/scenario-bench/README.md`](pcific-bench/scenario-bench/README.md) for all profiles, lanes, parity-gate flags, and offline report/scoring commands.
