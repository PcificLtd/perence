# PCIFIC Benchmark (`pcific-bench`)

Clean-room, MIT-licensed inference serving benchmark harness for OpenAI-compatible HTTP/SSE and OpenAI Realtime-style WebSocket serving engines.

## Design Highlights

- **Deterministic clean-room synthetic business workloads:** 11 weighted categories (`30/12/10/8/10/8/6/5/4/4/3`) plus a dedicated 128K needle scenario (`N128K`), calibrated with a frozen tokenizer-independent length model (`4.0 chars/token`) and domain-separated `ChaCha8` streams (`SHA-256("pcific-bench/v1" || seed || domain || item_idx)`).
- **Zero trust in engine self-reports:** External Draft-7 / Draft 2020-12 `jsonschema` validation (with format validation enabled), unordered multi-tool AST validation + mock executor, canonicalised needle/citation/math/SQL (`sqlparser`) verification, inline `<think>` stripping, and cumulative delta token accounting.
- **Anti-cherry-picking statistics:** Censored quantiles (failures = `+inf`), quantile minimum sample-size guards (`INSUFFICIENT_N` below `ceil(10 / (1 - p))`), 10,000-resample bootstrap difference and ratio CIs, Holm-Bonferroni correction across pre-registered primary WIN rows, `NO CONTEST` on invalid arms, fixed-row scoreboards with coverage counts, and hash-chained `ledger.jsonl`.
- **Three strict lanes:** `default-neutral` (frozen byte-identical templates, zero vendor headers, no `/debug/ecu` polling), `perence-tuned` (opt-in tenant/ZDR/cache headers), and `realtime` (OpenAI Realtime-style WebSocket dialect with automatic HTTP/SSE fallback on `404`/`405`/`426`/`501`).

## Commands

```bash
# Print estimated wall-clock plan before running
cargo run --release -- plan --profile quick

# Generate and verify deterministic corpus SHA-256 manifest
cargo run --release -- gen-manifest --seed 20270419 --out corpus_manifest.sha256.json

# Run benchmark against an OpenAI-compatible endpoint
cargo run --release -- run \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-NVFP4 \
  --profile quick \
  --lane default-neutral \
  --out runs/

# Deterministically regenerate Page-1 Markdown & HTML scoreboards from raw logs
cargo run --release -- report \
  --runs runs/<run-a> runs/<run-b> \
  --preregistration preregistration.json \
  --out reports/latest

# Compare two run directories head-to-head
cargo run --release -- compare --run-a runs/<run-a> --run-b runs/<run-b> --out reports/cmp

# Run hardware equivalence TOST pre-flight probe
cargo run --release -- hw-equiv --out runs/hw_equiv.json

# Scan run/report directories for leaked PII, paths, hostnames, UUIDs, or banned tokens
cargo run --release -- audit-artifacts runs/

# Clean up any leftover loopback netem qdisc
cargo run --release -- netem-cleanup
```

## Companion Scenario Benchmark (`scenario-bench`)

This workspace also includes [`scenario-bench`](scenario-bench/README.md), an end-to-end concurrent session simulator for **Threadline** (a fictional secondhand clothing marketplace with fabricated tools, human typing pauses/backspaces, CC0-1.0 product photos, and mid-generation cancellations).

```bash
# Run the Threadline scenario benchmark against its built-in mock engine (no GPU needed)
cargo run --release --bin scenario-bench -- run \
  --mock-engine \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207 \
  --repeats 2 \
  --time-scale 0.01 \
  --web-search-sleep-scale 0.0 \
  --out ./out/mock_run
```

## Verification

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --workspace
```
