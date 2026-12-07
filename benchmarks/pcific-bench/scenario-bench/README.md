# Threadline Scenario Benchmark (`scenario-bench`)

An open-source, engine-agnostic end-to-end scenario benchmark that simulates concurrent shoppers and sellers interacting with an AI assistant on **Threadline**, a fictional secondhand clothing marketplace.

Unlike batch stress harnesses that fire every heavy job in the same second against a hard timeout cliff, `scenario-bench` models realistic uneven human arrivals, human typing cadence (with pauses and occasional backspaces), multi-turn clarifying conversations, tool calls with realistic latency, mid-generation cancellations, and post-listing safety checks. It runs unchanged against any OpenAI-compatible HTTP/SSE endpoint and automatically uses an OpenAI Realtime-style WebSocket live-typing lane (`/v1/realtime` or `/v1/ws`) when available, falling back cleanly to HTTP/SSE on `404`/`405`/`426`/`501`.

## Scenarios

Every simulated session is driven by a single deterministic seed so arrival times, typing plans, tool latencies, and case assignments are exactly reproducible:

1. **Studio (Listing Creation)**:
   - A seller uploads 1 to 4 bundled CC0-1.0 clothing photos (`fixtures/photos/`) and types a request at human speed with pauses and occasional backspaces.
   - Prompts range from vague (`"sell this jacket"`) to detailed (brand, size, condition, flaws, asking price).
   - The assistant inspects the photos, optionally calls `web_search` (which returns canned comparable sold prices after a deterministic seeded 300 to 1500 ms delay), batches multiple listing fields into a single `batch_update_listing` JSON tool call, asks the seller a clarifying question when required fields are missing (answered by the simulated seller after a human delay), and calls `submit_for_review`.
2. **Guard (Safety Review)**:
   - Listings are submitted for automated safety review covering four policy areas: `counterfeit_risk`, `prohibited_item`, `misleading_claim`, and `personal_data_exposure` (in text or photos).
   - Output is validated against a strict JSON Schema (`verdict`, `reasons`, `policy_tags`, `confidence`) and scored against seeded positive and negative ground-truth labels.
3. **Ask (Help Desk)**:
   - Buyers and sellers ask questions about returns, items not as described, and missing deliveries.
   - When evidence is needed (`receipt`, `tracking_number`, `damage_photo`, `packaging_photo`, `sizing_tag_photo`), the assistant must call `request_documents` or explicitly ask for the missing documents before making a decision.
   - Multi-turn follow-ups continue the same conversation and verify context retention.

## Profiles and Concurrency

- **`spark-default`** (headline): Designed for single-box desktop/workstation GPUs. Mirrors a realistic interactive ramp: 1 person starts, a second joins and cancels mid-generation (measured), a third joins, then sessions arrive, pause, follow up, and leave at uneven seeded times. Peak concurrency is capped at 8, with 1 to 4 sessions active most of the time.
- **`large-gpu`** (headline, configurable): Staggered uneven arrivals scaled for larger GPUs via `--peak-concurrency` (default 24) and `--sessions` (default 36).
- **`burst-stress`** (non-headline, `stress_only: true`): Fires all sessions at `t = 0` for explicit scheduler stress testing only. Never included in headline scores.

Every run requires `--reasoning-effort` to be explicitly set to `low` or `medium`. The benchmark refuses to start if `reasoning_effort` is omitted or set to `high`.

## Metrics and Scoring (No Cliffs)

All metrics are computed strictly from the saved event log (`events_repeat_N.jsonl`), so any run can be re-scored offline without touching the inference server.

- **Latency and throughput** (per request, per flow, and overall): TTFT (time to first token), time to first answer token after thinking, end-to-end latency, output tokens/s, ITL p50/p95 (inter-token latency), and queue wait.
- **Customer-happy wait targets (no cliffs)**: Each flow has a configurable happy wait target (`--studio-target-ms`, `--guard-target-ms`, `--ask-target-ms`). Completed requests slower than the target are reported honestly as slow in both the share meeting the target and full latency distributions, never zeroed out. Real errors (HTTP errors, timeouts, transport errors) are counted separately.
- **Correctness**: Strict Guard JSON validity, Guard verdict accuracy against seeded labels, schema-valid tool calls, `batch_update_listing` batching usage, clarifying questions asked when info is missing, required evidence documents asked for in Ask cases, and multi-turn follow-up context retention.
- **Cancel safety**: Time to stop after cancel, leaked tokens after cancel (observed over a post-cancel drain window), and cross-session corruption checks.
- **Repeats**: Defaults to 5 repeats (`--repeats 5`), reporting distributions (`mean`, `std_dev`, `min`, `p50`, `p95`, `max`, `iqr`) across repeats alongside the seed, embedded runtime parity report, and 1-second thermal/system telemetry summary.

## Quick Start

### 1. Run locally with no GPU (Mock Engine)

```bash
cargo run --release --bin scenario-bench -- run \
  --mock-engine \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207 \
  --repeats 5 \
  --time-scale 0.01 \
  --web-search-sleep-scale 0.0 \
  --out ./out/mock_run
```

### 2. Inspect a deterministic timeline without calling a server

```bash
cargo run --release --bin scenario-bench -- plan \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207
```

### 3. Run against any OpenAI-compatible HTTP/SSE or Realtime WebSocket endpoint

```bash
cargo run --release --bin scenario-bench -- run \
  --base-url http://127.0.0.1:8000 \
  --model your-served-model-name \
  --profile spark-default \
  --reasoning-effort low \
  --seed 20261207 \
  --repeats 5 \
  --out ./out/live_run
```

### 4. Re-score saved event logs offline

```bash
cargo run --release --bin scenario-bench -- rescore \
  --events ./out/live_run/events_repeat_0.jsonl ./out/live_run/events_repeat_1.jsonl \
  --studio-target-ms 8000 \
  --guard-target-ms 5000 \
  --ask-target-ms 6000 \
  --out ./out/rescored
```

## Architecture

- `fixtures/`: Threadline marketplace prompts, JSON Schemas, canned search results, seeded Studio/Guard/Ask cases, and CC0-1.0 clothing PNGs (`fixtures/photos/LICENSE`).
- `src/tools.rs`: Deterministic fake tool server (`batch_update_listing`, `get_listing`, `web_search`, `request_documents`, `submit_for_review`) with JSON Schema validation and call logging.
- `src/persona.rs`: Seeded human typing generator (pauses and occasional backspaces), clarifying-question responder, and Ask follow-up generator.
- `src/timeline.rs`: Seeded arrival scheduler, profiles (`spark-default`, `large-gpu`, `burst-stress`), and `reasoning_effort` guard.
- `src/mock_engine.rs`: In-process deterministic HTTP/SSE + Realtime WebSocket mock server with configurable latency and fault injection.
- `src/runner.rs`: Concurrent session driver supporting WebSocket typing-ahead, automatic HTTP/SSE fallback, real mid-generation cancels, and timestamped event logging.
- `src/score.rs`: Pure offline scorer computing per-request, per-session, per-flow, correctness, cancel, and multi-repeat distribution summaries.
- `src/report.rs`: JSON report writer (embedding parity report, telemetry summary, and seed) and Markdown summary table renderer.
- `src/guard.rs`: Repository hygiene, banned-term, and product-import guard verified in `tests/hygiene_and_guard.rs`.

## Verification

```bash
cargo test -p scenario-bench
cargo clippy -p scenario-bench --all-targets -- -D warnings
cargo build --release -p scenario-bench
```
