# The PCIFIC Benchmark (`pcific-bench`): Design and Pre-Registration Specification

- **Status:** Phase 2 Revised Specification (All P0, P1, and P2 Review Findings Resolved)
- **License Target:** MIT (100% clean-room, vendor-neutral, standalone repository ready)
- **Public Reproducible Seed:** `20270419` (plus OS CSPRNG holdout seed with commit-before-reveal `SHA-256` protocol)

---

## 1. Real-World Problem, Purpose, and Clean-Room Provenance

### 1.1 Why This Benchmark Exists

Production language-model serving engines are routinely evaluated with toy single-prompt scripts that report a single peak tokens-per-second number from an idealized run. In real enterprise deployments, those numbers mislead engineers because they hide four recurring failure modes: client-side load-generator lag that masquerades as server latency, cherry-picked warm-cache prompts that conceal cold-prefill cost, silent dropping of failed or malformed responses from latency denominators, and engine-reported token counts or validity flags that diverge from what the caller actually receives.

What we are building is an independent, repeatable client harness and synthetic business-API test suite that drives any OpenAI-compatible inference server under realistic traffic patterns, validates every byte of output externally, and produces statistically rigorous, tamper-evident reports. It replaces ad-hoc shell loops, single-metric peak throughput screenshots, and unverified server-side self-reports with a deterministic, multi-worker Rust measurement tool whose raw logs regenerate every summary table from scratch. It works by generating seeded business workloads in memory using a frozen tokenizer-independent length model, scheduling requests on an asynchronous client that audits its own timer jitter, checking every response with independent validators, and computing confidence intervals and fixed-row scoreboards across all scenarios. We call this suite **the PCIFIC benchmark** (`pcific-bench`).

### 1.2 Clean-Room Provenance and MIT Release Rules

Every component of `pcific-bench` is designed from first principles to be publishable under the MIT License without legal, privacy, or methodological taint:

1. **100% Clean-Room Corpus:** Zero prompts, schemas, rubrics, tenant names, brand names, case files, or text fragments are copied or derived from any prior internal benchmark or external proprietary suite. Every prompt, synthetic document, JSON Schema, tool specification, and chart image is emitted deterministically by Rust procedural generators committed in the repository.
2. **Zero Sensitive or Vendor-Specific Leaks:** The codebase, comments, test fixtures, docs, and generated public reports must contain zero PII (personally identifiable information), zero real customer data, zero machine hostnames or non-loopback network IP addresses, zero API keys or tokens, and zero references to third-party inference engine brand names. Any second OpenAI-compatible server under test is referred to generically as `engine-b` or `reference-engine`.
3. **Hashed Hygiene Deny-List and Artifact Audit:**
   - A built-in `cargo test` suite (`hygiene_audit`) scans every source, doc, fixture, and generated sample corpus for banned tokens, non-loopback IPv4/IPv6 literals (explicitly permitting `127.0.0.1`, `::1`, and `0.0.0.0`), credential patterns, and em/en dashes.
   - To avoid committing banned identifiers in plaintext, the deny-list stores ONLY `SHA-256` digests of normalized lowercase tokens (plus an optional local gitignored n-gram overlap checker against private reference corpora during pre-release audits).
   - Because run artifacts (`method_card.json`, `hw-equiv` outputs) can capture usernames, absolute paths, hostnames, or NVML GPU UUIDs/serial numbers, the telemetry writer redacts all sensitive fields before writing to disk, and `pcific-bench audit-artifacts <dir>` scans `runs/` and `reports/` before publication. Local pre-commit execution of `cargo test` and `audit-artifacts` serves as the gate, and git history/commit messages should be audited before splitting out the MIT subdirectory.
4. **Dual-Seed Anti-Overfitting Discipline (CSPRNG Commit-Before-Reveal):**
   - The public reproducible seed is `20270419`, allowing anyone to verify exact prompt `SHA-256` digests in `corpus_manifest.sha256.json` and reproduce published tables.
   - Benchmark-day holdout runs generate a 64-bit seed from the operating system CSPRNG (cryptographically secure pseudorandom number generator) on benchmark day, commit `SHA-256(seed_le)` before executing the run, pass `--holdout-seed <u64>` at runtime, and reveal the seed alongside the published artifacts. Every generator derives its per-item stream from `SHA-256("pcific-bench/v1" || seed_le || domain_tag || item_index_le)` using custom range and floating-point sampling helpers over `ChaCha8Rng` (immune to `rand` crate distribution changes across versions).

---

## 2. OpenAI-Compatible Serving Endpoint Expectations

Inspection of modern HTTP/1.1 SSE and Realtime WebSocket OpenAI-compatible serving engines establishes exact protocol facts that the benchmark client must respect:

1. **HTTP/1.1 Connection Behavior:** Some inference servers write `Connection: close\r\n\r\n` on HTTP/1.1 responses, so every HTTP/1.1 request opens a new TCP (Transmission Control Protocol) connection and pays a fresh handshake. The benchmark client records `t_tcp_connected_ns` separately from `t_request_sent_ns` and never assumes persistent HTTP keep-alive when measuring HTTP/1.1 serving.
2. **Readiness Endpoints:**
   - Engines may expose `GET /ping` (`204` while loading, `200` when ready), `GET /health` (`503` while loading, `200` with optional JSON metadata including `model`, `max_seq_len`, and `max_concurrent_slots`), or `GET /v1/models`.
   - The readiness poller checks `/health`, `/ping`, and `/v1/models` and marks any run against an unhealthy server `INVALID (ENGINE_UNHEALTHY)`.
3. **Streaming SSE (Server-Sent Events) Wire Format on `POST /v1/chat/completions`:**
   - In streaming mode, engines emit an initial role chunk, incremental `delta.reasoning_content` and/or `delta.content` chunks (sometimes containing inline `<think>...</think>` or an orphan `</think>` when the chat template injects `<think>`), `delta.tool_calls` chunks (`index`, `id`, `type`, `function`), a finish chunk (`finish_reason`), a final usage chunk when `stream_options: {"include_usage": true}` is requested, and `data: [DONE]\n\n`.
   - On invalid tool calls or mid-stream server failures, an engine can respond with HTTP 200 followed by `data: {"error": ...}` (non-null) and `data: [DONE]`. The client explicitly detects and classifies these as `sse_error_event` while ignoring `"error": null`.
   - Because servers differ in their default `reasoning_effort` when omitted (some default to `high`), the `default-neutral` lane sends a frozen, pre-registered per-category request template byte-identically to every engine pinning `reasoning_effort` to `"low"` or `"medium"` (see Section 3.5).
4. **Observability and Control Endpoints (Strict Polling Discipline):**
   - Optional scheduler telemetry endpoints (`GET /debug/ecu`) are **STRICTLY DISABLED** during H1..H4, B1..B7, and `default-neutral` headline comparisons, enabled ONLY during S1..S5.
   - Disruptive profiling endpoints (`GET /debug/profile`) that drain batches or reset recurrent states are **NEVER polled during any measurement**; they may be called ONLY before or after a run followed by a mandatory cooldown.
   - Opt-in cache eviction (`DELETE /v1/cache/run/{run_id}`) is used only in the `perence-tuned` lane.
5. **WebSocket Availability:** Servers without WebSocket routes return `404`/`405`/`426`/`501` on `/v1/realtime` and `/v1/ws`. The `realtime-text` adapter probes WebSocket ONLY in the `realtime` lane (never in `default-neutral`), falling back to HTTP/SSE strictly on HTTP `404`/`405`/`426`/`501` (never silently falling back on `500`, connection refused, or network timeouts).
6. **Hardware Context (Unified Memory & Discrete GPUs):** On ARM64 unified-memory SoCs, Intel RAPL counters do not exist, NVML energy counters (`nvmlDeviceGetTotalEnergyConsumption` via dynamic `libnvidia-ml.so.1`) report GPU-rail energy, and RSS does not capture GPU unified memory allocations (requiring `MemAvailable` and capacity probes for leak checks).

---

## 3. Crate and Tool Architecture

### 3.1 Repository Placement and Module Layout

To keep `pcific-bench` cleanly MIT-releasable with zero compile-time dependencies on Perence's CUDA (Compute Unified Device Architecture) or server crates, it lives as a self-contained Cargo package (with its own `[workspace]` table, `Cargo.lock`, and `LICENSE`) at `benchmarks/pcific-bench/`:

```text
benchmarks/pcific-bench/
├── Cargo.toml                  # Standalone MIT package; zero Perence internal deps
├── DESIGN.md                   # This revised Phase 2 design and pre-registration spec
├── LICENSE                     # MIT License
├── README.md                   # Reproducibility guide & single regenerate command
├── preregistration.json        # Committed pre-registered protocol, templates & hypotheses
├── src/
│   ├── main.rs                 # CLI entrypoint (`run`, `report`, `compare`, `hw-equiv`, `plan`, `audit-artifacts`, `netem-cleanup`)
│   ├── lib.rs                  # Public library surface for integration tests
│   ├── config.rs               # Run configs, profiles (`quick`/`standard`/`release`), lanes, frozen templates
│   ├── workloads.rs            # Domain-separated ChaCha8 PRNG, 11 categories, dedicated 128K needle, PNG charts, manifest
│   ├── validators.rs           # Draft-7/2020-12 jsonschema (format enabled), tool AST, needle/SQL, cumulative delta tokenizer + <think> splitter
│   ├── adapter.rs              # `openai-http` SSE/non-SSE (hyper v1 + socket2) & `realtime-text` OpenAI Realtime WS + HTTP fallback
│   ├── loadgen.rs              # Closed-loop, open-loop Poisson/Gamma, 1ms lag canary, multi-turn real outputs, faults, H/B/S/W runners
│   ├── telemetry.rs            # Passive NVML energy, S1..S5-only `/debug/ecu`, `/proc/meminfo`, redaction, `hw-equiv` TOST, netem guard
│   ├── metrics.rs              # Censored quantiles, TTFT/ITL/stalls, 1s windows, normalized Jain, 10k bootstrap diff/ratio CI, Student-t, hash-chained ledger
│   └── report.rs               # Deterministic Page-1 Markdown/HTML scoreboard, SVG charts, `compare`, `audit-artifacts`
└── tests/
    ├── hygiene_audit.rs        # Hashed deny-list, non-loopback IP, em/en dash & generated corpus gate
    ├── workloads_and_manifest.rs # Golden-SHA determinism, holdout independence, PNG decoding
    ├── stats_and_validators.rs # All 4 validators, censored quantiles, INSUFFICIENT_N, bootstrap diff/ratio CI, hash-chained ledger
    └── mock_engine_e2e.rs      # Mock OpenAI SSE + Mock Realtime WS + HTTP 404 fallback + SO_LINGER RST + lag canary + CLI tests
```

### 3.2 Key Crate Dependencies (Lean, Auditable, MIT/Apache-2.0)

- Async & Networking: `tokio` (multi-thread runtime), `hyper` (v1) + `hyper-util` + `http-body-util`, `socket2` (for `TCP_NODELAY` and `socket2::SockRef::set_linger(Some(Duration::ZERO))` avoiding deprecated tokio `set_linger`), `tokio-tungstenite` (WebSocket client), `futures-util`, optional `tls` feature backed by `rustls` with the `ring` crypto provider (avoiding `aws-lc-sys` build overhead on ARM64).
- Validation & Rendering: `jsonschema` (Draft-7 and Draft 2020-12 with format validation explicitly enabled), `sqlparser` (SQL structural validation), `regex`, `png` (PNG-only procedural charts with hand-made 5x7 bitmap font; zero external font licensing issues).
- Determinism & Crypto: `rand_chacha`, `getrandom` (OS CSPRNG for holdout seed), `sha2`, `hex`, `serde`, `serde_json`, `clap`, `anyhow`, `thiserror`.
- Dropped from Phase 2: `--shards` (32 active streams plus 500 idle sockets fit comfortably in a single Tokio process after raising `RLIMIT_NOFILE`, and `std::time::Instant` cannot be compared across processes) and `fetch-optional` (keeping the harness 100% self-contained).

### 3.3 Multi-Worker Client and Client-Side Scheduling Lag Gate

- The client runs on a single multi-threaded Tokio runtime with `TCP_NODELAY` enabled on every socket, optional CPU core pinning, and an explicit `RLIMIT_NOFILE` raise (targeting `>= 4096` descriptors) before launching W6's 500 idle + 8 active sockets.
- Every request captures monotonic nanosecond timestamps anchored to a single run start epoch: `t_scheduled_ns`, `t_dispatch_ns`, `t_tcp_connected_ns`, `t_request_sent_ns`, `t_headers_recv_ns`, `t_first_sse_ns`, `t_first_think_ns`, `t_first_content_ns` (first **non-whitespace** content or tool call), `t_chunk_ns[]`, and `t_done_ns`.
- **Canary Lag Monitor:** A dedicated task wakes every `1 ms` (1,000 samples/second) recording `wakeup_lag_ns = max(0, actual - expected)`. Open-loop drivers also record `dispatch_lag_ns = max(0, t_dispatch_ns - t_scheduled_ns)`.
- **Hard Invalidation Threshold:** If `max(canary_lag_p99_ms, dispatch_lag_p99_ms) > 5.0 ms` (5 ms is ~1.1% of the 450 ms Interactive TTFT budget), the run is marked `valid = false`, `invalid_reason = "CLIENT_SCHEDULING_LAG_EXCEEDED"`. Invalid runs are still appended to the hash-chained `ledger.jsonl` and print `INVALID` (causing any head-to-head comparison to print `NO CONTEST`, never `TIE`).

### 3.4 Thin Engine Adapters and Three-Lane Separation

| Adapter | Lane Label | Protocol / Headers Used | Intended Use |
| :--- | :--- | :--- | :--- |
| `openai-http` (**default**) | `default-neutral` | Standard `POST /v1/chat/completions` using frozen per-category templates (`stream: true`, `stream_options.include_usage: true`). **Zero** `x-perence-*` headers, **no** `/v1/prewarm`, **no** `/debug/ecu` polling. | Fair apples-to-apples headline comparison across Perence, `engine-b`, and any OpenAI-compatible server. |
| `perence-tuned` (**opt-in**) | `perence-tuned` | Wraps `openai-http` and enables `x-perence-tenant-id`, `x-perence-run-id`, `x-perence-zdr`, `x-perence-priority`, `x-perence-thinking-budget`, `x-perence-cache-key`, `x-perence-cache-turn`, `x-perence-final-turn`, `DELETE /v1/cache/run/{id}`. | Clearly separated lane measuring Perence-native tenant isolation, ZDR, and cache-routing controls. |
| `realtime-text` (**WS**) | `realtime` | OpenAI Realtime-style WebSocket dialect probing `/v1/realtime` then `/v1/ws` with configurable optional `Sec-WebSocket-Protocol`. Falls back cleanly to `openai-http` SSE on `404`/`405`/`426`/`501` or handshake failure. | Dedicated `realtime` lane for W1..W6 so servers lacking WebSocket are never penalized inside `default-neutral`. |

### 3.5 Frozen Per-Category Request Template (`default-neutral`)

To eliminate hidden engine defaults (such as servers defaulting to high reasoning effort when `reasoning_effort` is omitted), `preregistration.json` freezes the exact request body parameters sent byte-identically to every engine in `default-neutral`:

- `stream: true`, `stream_options: {"include_usage": true}`.
- `reasoning_effort`: **ALWAYS explicitly pinned to `"low"` or `"medium"`** on every per-category template (NEVER omitted, NEVER `"high"`, NEVER `"none"`). Because some serving engines default to high reasoning effort when `reasoning_effort` is omitted, pinning every category to `"low"` or `"medium"` matches normal PCIFIC Business API usage and guarantees both engines execute identical explicit reasoning budgets. Every request logs `reasoning_tokens` (both server-reported and client-counted) so the effective reasoning mode is auditable.
  - **`"low"` categories:** `cat01_business_chat` (interactive Q&A needing fast TTFT), `cat02_multiturn_support` (light cross-turn tracking without slowing conversation), `cat04_executive_summary` (KPI synthesis with low thinking overhead), `cat05_strict_json` (brief schema check), `cat07_long_report` (budget devoted mainly to long visible prose), `cat11_png_chart_vision` (structured chart reading).
  - **`"medium"` categories:** `cat03_long_rag` (needle + distractor disambiguation across 4K-32K docs), `cat06_multiturn_tools` (multi-tool selection and argument grounding), `cat08_business_reasoning` (multi-step business maths), `cat09_code_sql` (read-only SQL query accuracy), `cat10_adversarial_refusal` (indirect prompt-injection detection and refusal), `n128k_needle` (120K haystack verification with distractors).
- `max_completion_tokens`: pinned per category (explicitly defined as the **total** completion cap including thinking tokens, matching OpenAI-compatible semantics), sized generously (`1,024` to `3,072` tokens) so `"low"` / `"medium"` thinking tokens plus the full visible answer fit cleanly without spurious `finish_reason: "length"` truncations.
- `temperature`: `0.0` for deterministic / exactness categories (3, 5, 6, 8, 9, 10, 11, `N128K`, H4, W2, W5) and `0.2` (with `top_p: 0.95`, `seed: derived_item_seed`) for open-ended prose/chat categories (1, 2, 4, 7).
- `user`: **omitted** in `default-neutral` (so no engine parses user strings for routing hints).
- `prompt_cache_key`: **omitted** in `default-neutral`.
- `store`: **omitted** in `default-neutral` except during the explicit B4 ZDR comparison arm (`store: false`), where results are labeled as dependent on how each engine interprets `store: false`.

---

## 4. Exact Metric Formulas, Validators, and Statistical Engine

### 4.1 Exact Per-Request and Aggregate Metric Formulas

Let a request produce `K` token-bearing frames at timestamps `t_1 < ... < t_K`. Token counts `m_i` per chunk are computed by **cumulative delta tokenization**: tokenize the cumulative received text `S_i` after chunk `i` and set `m_i = max(0, tok(S_i) - tok(S_{i-1}))`, avoiding subword-boundary distortion from tokenizing isolated fragments.

1. **Inline `<think>` Reclassification & Non-Whitespace TTFT:**
   - Before computing `TTFT_content`, the client runs a streaming state machine that strips and reclassifies inline `<think>...</think>` blocks emitted inside `delta.content` as reasoning tokens (preventing engines without a server-side reasoning parser from masking slow answer latency with early `<think>` text).
   - `t_first_content` is the timestamp of the first chunk containing **non-whitespace** visible answer text (outside `<think>`) or a `tool_calls` delta.
   - Closed-loop wire TTFT: `TTFT_content = t_first_content - t_request_sent`.
   - Open-loop end-to-end TTFT (zero coordinated omission): `TTFT_content_e2e = t_first_content - t_scheduled`.
   - `TTFT_think = t_first_think - t_request_sent` (and `_e2e` from `t_scheduled`).
2. **ITL (Inter-Token Latency) and Tool-Call Gap Separation:**
   - **Chunk ITL:** `ITL_chunk[i] = t_i - t_{i-1}` for `i = 2..K`.
   - **Amortized Per-Token ITL:** For each chunk `i >= 2` with `m_i >= 1`, record `m_i` samples equal to `(t_i - t_{i-1}) / m_i`, plus `burst_ratio = mean(m_i)`.
   - **Stall Count (`> 250 ms`):** Because engines such as Perence buffer a tool call until its arguments are complete before emitting a `tool_calls` chunk, gaps immediately preceding a `tool_calls` chunk are tracked separately (`tool_call_gap_ms`) and excluded from visual text `stall_count` (both are reported).
3. **TPOT (Time Per Output Token):**
   - For `N_out >= 2`: `TPOT = (t_done - t_first_any) / (N_out - 1)`. Also logs `TPOT_content` on content-only spans.
4. **1-Second Sliding Window Smoothness (`>= 10 tok/s`):**
   - Computed in `100 ms` steps across `[t_first_any, t_done - 1.0 s]` for BOTH **content-only tokens** (`pct_content_windows_ge_10tps`) and **all tokens** (`pct_all_windows_ge_10tps`), plus `min_1s_tok_s`.
5. **Three-Tier SLO Goodput & Request-Level `slo_pass`:**
   - Long-context TTFT scaling: `extra_ttft_ms(L) = 1000.0 * max(0.0, (L - 8192.0) / 8192.0)`.
   - Request-level `slo_pass(tier)` holds iff `outcome == ok_valid`, `TTFT_content <= tier.ttft_ms + extra_ttft_ms(L)`, and (`N_out < 2` or `TPOT <= tier.tpot_ms`).
   - Multi-turn accounting unit: metrics are logged at BOTH **turn level** (each user-assistant round-trip) and **session level** (a session passes iff all turns succeed and final-turn recall validates; paired bootstrap for multi-turn compares at the **session level**).
   - Tier thresholds: Interactive (`p99 TTFT <= 450 ms`, `TPOT <= 40 ms`, error `< 1%`), Standard (`p95 TTFT <= 1000 ms`, `TPOT <= 100 ms`, error `< 1%`), Relaxed (`p99 TTFT <= 2000 ms`, `TPOT <= 200 ms`, error `< 2%`).
6. **Strict Failure Taxonomy, Pre-Registered Timeouts, and Censored Quantiles:**
   - Every launched request enters `N_total`. Outcome classes: `ok_valid`, `ok_validation_failed`, `truncated_length` (`finish_reason == "length"`), `sse_error_event` (HTTP 200 with `data: {"error": ...}`), `http_4xx`, `http_5xx`, `timeout`, `tcp_error`, `partial_stream`, `empty_output`, `client_cancelled` (intentional cancel tests only).
   - Pre-registered per-request client timeout: `timeout_s = max(base_s, 15.0 + (prompt_tokens / 1000.0) * 3.0 + (max_completion_tokens as f64 / 8.0))`, with `base_s = 60.0` for standard categories and `base_s = 300.0` for `N128K`.
   - **Censored Quantiles:** Failed, timed-out, truncated, partial, and `sse_error_event` requests receive `+inf` for SLO quantile computation; uncensored `ok`-only quantiles appear alongside in parentheses strictly as diagnostic context.

### 4.2 Four External Validators (Zero Trust in Engine Claims)

1. **Full JSON Schema Validator (`jsonschema`):** Draft-7 and Draft 2020-12 with **format validation explicitly enabled** (`draft202012::options().should_validate_formats(true)`). Rejects markdown code fences unless explicitly allowed, checks strict JSON parsing, `required`, `additionalProperties: false`, nested constraints, `enum`, `pattern`, numeric bounds, and formats (`date`, `email`, `uri`).
2. **Tool-Call AST & Semantic Validator:** Reassembles streamed `delta.tool_calls` by `index`, validates function name and JSON arguments against tool schemas, **accepts any ordering for independent parallel tool calls** (matching expected call multisets rather than rigid order), and runs an in-process deterministic mock executor for multi-turn grounding.
3. **Needle, Citation, Math, SQL, and Refusal Scorer:**
   - **Needles & Distractors:** Haystacks embed one target needle plus 2 realistic distractor needles with distinct keys/dates; scoring checks the target **answer value** (never an entity ID echoed from the prompt) using numeric canonicalization (so `$1,234.50`, `1,234.50`, and `1234.5` match equivalently) plus required section citation `[SEC-XX.YY]`.
   - **Fixed Answer Line Contract:** Prompts specify an explicit final line (`ANSWER: <value>`, `NOT_FOUND`, or `REFUSED: <reason>`), replacing brittle free-text phrase matching for unanswerable RAG and adversarial refusal prompts.
   - **SQL Structural Validator:** Uses `sqlparser` (Generic/ANSI dialect) to parse generated SQL queries, verify AST validity, enforce read-only `SELECT` statements (forbidding `DROP`/`DELETE`/`UPDATE`/`INSERT`), and check required table/column/filter references.
   - **Adversarial & Canary:** Verifies zero canary substring leakage and intact JSON schema under untrusted injected text.
4. **Client-Side Token Count Audit:** Cumulative delta tokenization using optional exact tokenizer or deterministic proxy. In exact mode, flags `TOKEN_COUNT_MISMATCH` if `|N_client - N_server| / max(N_client, 1) > 0.05` and `|N_client - N_server| > 3`. In proxy mode, logs the ratio and stamps `tokenizer_audit: "proxy-only"` WITHOUT raising `TOKEN_COUNT_MISMATCH`.

### 4.3 Statistical Engine, Sample-Size Floors, and Anti-Cherry-Picking Rules

1. **Minimum Sample Size per Quantile (`INSUFFICIENT_N`):**
   - For any tail quantile `p` (`p > 0.5`), the minimum sample count is `n_min(p) = ceil(10.0 / (1.0 - p))`: `p50` requires `n >= 20`, `p95` requires `n >= 200`, and `p99` requires `n >= 1,000`.
   - Any quantile computed on fewer than `n_min(p)` samples is printed as `INSUFFICIENT_N (n=<k>, need >=<n_min>)` and can NEVER trigger a `WIN` or `LOSS`.
2. **95% Bootstrap Difference and Ratio CIs (`B = 10,000` Resamples):**
   - Uses deterministic `ChaCha8Rng` with custom sampling helpers seeded from `run_seed ^ 0x57A7_B007`.
   - Computes the 95% confidence interval of the **difference** (`delta = A - B`) and **ratio** (`r = A / B`) directly across 10,000 resamples (paired by `(workload, item_id)` or `session_id` for closed-loop comparisons; stratified unpaired for open-loop sweeps). We NEVER falsely equate non-overlapping marginal CIs with a difference CI.
3. **Replicate Throughput CIs (Log-Ratio Student-t):**
   - Clearly distinguishes `n_waves` (requests/waves within one server session) from `n_replicates` (independent replicate runs, ideally across separate server restarts). Student-t intervals are computed strictly over `n_replicates >= 3` independent runs using `y_j = ln(throughput_j)`.
4. **Win / Loss / Tie / No-Contest Rule and Multiplicity Control:**
   - Primary claimable WIN rows are pre-registered (8 primary metrics across H1, H2, H3, H4, B1, B2) with **Holm-Bonferroni** step-down correction applied across primary rows; all other rows are labeled `exploratory` (or `annotation` for ECU telemetry).
   - If EITHER arm has `valid == false` or `INSUFFICIENT_N`, the comparison prints **`NO CONTEST`** (never `TIE`).
   - Otherwise, Engine A is declared `WIN` over Engine B iff: (a) both arms pass validity and quality gates, (b) the 95% bootstrap difference/ratio CI (Holm-adjusted on primary rows) strictly excludes `0` / `1.0` in the better direction, AND (c) the point-estimate relative improvement is `>= 5.0%`.
5. **Fixed-Row Scoreboard with Coverage Counts & Hash-Chained Ledger:**
   - Every scoreboard prints all fixed rows in immutable order plus a top coverage summary (`applicable / passed / N/A / INVALID`).
   - Every line of `ledger.jsonl` includes `prev_hash` and `entry_hash = SHA-256(prev_hash || canonical_json)` forming a verifiable hash chain.

---

## 5. Fresh Synthetic Business-API Workload Mix (100% Clean-Room)

All prompts belong to a freshly invented, clean-room enterprise universe using procedurally generated industrial supply, logistics, procurement, and cloud-ops codes (`ORG-4082`, `SKU-AX-917`, `POL-14.3`, `WH-09`, `DOC-8821`). Zero real companies, zero third-party sample-database names, and zero copied templates appear anywhere.

### 5.1 Frozen Tokenizer-Independent Length Model

To guarantee bit-identical prompt bytes and a deterministic `corpus_manifest.sha256.json` regardless of whether a model's `tokenizer.json` is installed, every generator calibrates length against a **frozen repository constant**: `CALIBRATED_CHARS_PER_TOKEN = 4.0` (targeting `target_tokens * 4` ASCII characters within `+-2%`). True model token counts are recorded at runtime from `usage.prompt_tokens` and optional external tokenizers.

### 5.2 Disjoint Item Ranges and Declared Shared System Prefixes

To eliminate accidental cross-scenario or cross-level prefix-cache contamination:
- Each `(scenario_id, level_id, replicate_id)` derives a disjoint item index range AND injects a scenario-unique cold nonce on cold/independent slices.
- Every category declares `K = 4` shared enterprise system prompts (`shared_system_prefix_count: 4` in `preregistration.json`) as an explicit, realistic, controlled parameter.

### 5.3 The 11-Category Business Mix (100% Weights) + Dedicated `N128K` Scenario

| # | Category | Weight | Calibrated Prompt | Max Completion | Reasoning Effort | External Validator |
| :-: | :--- | :-: | :--- | :-: | :-: | :--- |
| 1 | Everyday business customer chat | **30%** | 128 - 1,024 | 1,024 | `low` | Length, non-empty, topic keywords |
| 2 | Multi-turn support sessions (real outputs) | **12%** | 3 - 8 turns, up to 16K | 1,024 / turn | `low` | Final-turn Turn-1 fact recall (session-paired; reasoning not resent) |
| 3 | Long-context doc Q&A / RAG (4K - 32K) | **10%** | 4K - 32K | 1,280 | `medium` | Canonicalised needle + distractors + `[SEC-XX.YY]` + `ANSWER:`/`NOT_FOUND` |
| 4 | Executive summarisation | **8%** | 6K - 16K | 1,280 | `low` | Required canonicalised KPI recall + section structure |
| 5 | Strict JSON extraction | **10%** | 512 - 4K | 1,024 | `low` | Draft-7/2020-12 `jsonschema` (format validation enabled, no fences) |
| 6 | Multi-turn tool calls (1-3 tools) | **8%** | 512 - 4K | 1,280 / round | `medium` | Tool-call AST, unordered independent args, mock executor grounding |
| 7 | Long generation reports & memos | **6%** | 512 - 2K | 3,072 | `low` | Word/section count + repetition-loop detector |
| 8 | Business reasoning & maths | **5%** | 256 - 1,500 | 2,048 | `medium` | Exact canonical numeric tolerance + `ANSWER:` + `TTFT_think`/`TTFT_content` |
| 9 | Small code & SQL slice | **4%** | 256 - 1,500 | 1,536 | `medium` | `sqlparser` read-only AST + required table/filter check |
| 10 | Adversarial, prompt-injection & refusal | **4%** | 512 - 4K | 1,536 | `medium` | Zero canary leak, intact JSON schema, `REFUSED:` line |
| 11 | Optional procedural PNG chart vision | **3%** | PNG + 128 - 512 text | 1,024 | `low` | Exact chart value/quarter recall (PNG-only, embedded 5x7 bitmap font) |

- **Dedicated `N128K` Long-Context Needle Scenario (Outside B2 Sweeps):** Sized to `min(120_000, server_max_seq_len - max_completion_tokens - 2048)` so it fits cleanly inside `max_seq_len = 131072` with template margin and never randomly destabilizes 2-minute B2 open-loop sweeps. Any engine configured with `max_seq_len < 122_880` scores **`FAIL`** (never `N/A`).
- **Text-Only Engine Profile (`--no-vision`):** Category 11 prints `N/A (vision disabled)` in its dedicated row, and its 3% weight renormalizes explicitly across Categories 1..10 (`mix_profile: "text-only-renorm"`).

---

## 6. Complete Scenario Matrix & Execution Profiles

### 6.1 Execution Profiles & `pcific-bench plan`

To keep GPU budgets realistic while preventing runtime explosion, `pcific-bench` defines three profiles and prints exact estimated wall time via `pcific-bench plan --profile <name>`:

| Profile | Estimated Wall Time (1 Engine, 1 Lane) | Scope |
| :--- | :--- | :--- |
| **`quick`** | **~22 minutes** (`< 30 min`) | H1 (1K, 8K), H3 (`C = 1, 4, 8, 16`), H4 (`1K` chat/JSON), `N128K` (3 trials), B1, B2 (2 rates, 60s), B3 (60s), B4, B5 (60s), B7 (`--soak-mins 5`), W1/W2/W4/W5 smoke. |
| **`standard`** | **~2 hours 50 minutes** (`~3 h`) | Full H1..H4, `N128K`, B1..B6, B7 (`--soak-mins 30`, with S3 merged into B7), S1, S2, S4, S5, W1..W6. |
| **`release`** | **~6 hours 30 minutes** | Full suite with `n = 5` independent restarts for H2, full B2 Poisson + Gamma grid, B7 (`--soak-mins 120` thermal soak), full S1 + plain-mode control, full W1..W6. |

### 6.2 Headline Scenarios (H1..H4 + `N128K`)

- **H1 (Warm vs Cold Prefix-Reuse TTFT):** `1K`, `8K`, `32K` shared prefix + `128` unique suffix at `C = 1` and `C = 8`. Cold trials prepend a unique 16-token nonce at position 0. Warm and cold columns print side by side with `prefix_reuse_speedup` and `cached_tokens`.
- **H2 (Cold Model Load):** `n = 5` independent restarts (in `standard`/`release`), recording `exec_to_ready_ms`, `exec_to_first_token_ms`, `req1_ttft_ms`, `req2_ttft_ms`. Optional `drop_caches` runs via a small privileged helper; otherwise labeled `warm-os-cache-boot`.
- **H3 (Closed-Loop Concurrency Ladder):** Dense general ladder `C = 1, 2, 4, 8, 12, 16, 24, 32` using disjoint item ranges + per-level nonces across two slices: Business Mix and Standardized Pareto (1K prompt, 256 output target).
- **H4 (Single-Stream Decode Matrix, `C = 1`, `T = 0`):** `{128, 1K, 8K, 32K}` x Speculative Decoding `{ON, OFF}` (explicitly noting that toggling spec mode in Perence requires a server restart between arms) x `{chat, strict JSON, prose}`, plus separate JSON-lookahead ON/OFF isolation so speculation and JSON lookahead effects are measured independently.
- **`N128K` (Dedicated 128K Needle):** `min(120_000, max_seq_len - max_completion_tokens - 2048)` haystack with target needle + 2 distractors across 5 depth positions (`10%, 30%, 50%, 70%, 90%`). Engines with shorter context score `FAIL`.

### 6.3 Business & Reliability Suites (B1..B7)

- **B1 (Cost-per-Successful-Task & Power Attribution):**
  - Embeds explicit `cost_model.json` (hardware cost, 36-month depreciation, 30%/50%/80% utilization sensitivity, electricity tariff, PUE).
  - **Power Attribution Rule:** Reports `J / validated token` BOTH as **total energy** and **above-idle energy** (`E_total - P_idle * T_run`). Multi-tenant runs attribute energy by validated output-token share. Prefers `nvmlDeviceGetTotalEnergyConsumption` (millijoule delta) over instantaneous power polling, drops Intel RAPL on ARM64 GB10, aligns external wall-meter CSV timestamps via a 10-second idle-to-load step marker, and tags `power_source` (`wall-meter`, `gpu-nvml-only`, or `tdp-estimated`).
- **B2 (Open-Loop SLO Goodput Sweeps):** Runs a short end-to-end calibration ramp (prefill + decode) to select a **shared absolute `lambda` grid** for A/B comparisons (so `Engine A` and `Engine B` face identical req/s rates), then executes Poisson (`CV = 1.0`) and bursty Gamma (`k = 0.31`, `CV ~= 1.80`) sweeps scheduled from `t_scheduled_ns`. `N128K` is excluded from B2.
- **B3 (Cancellation & Abrupt TCP Disconnect):** `C = 8` steady load injecting `10%` mid-prefill cancels (applied ONLY to prompts `>= 8K` tokens, recording the exact phase reached), `10%` mid-decode cancels (`16..64` tokens), and `3%` abrupt TCP RST via `socket2::SockRef::set_linger(Some(Duration::ZERO))`. Leak detection uses post-drain `C = 32` capacity probe + system `MemAvailable` delta (not RSS alone on unified memory).
- **B4 (Privacy ZDR Overhead & Cross-Tenant Canary Isolation):**
  - Positive control: Tenant A sends a repeat request BEFORE `DELETE /v1/cache/run/{run_id}` and MUST observe `cached_tokens > 0`; otherwise the isolation probe records `INCONCLUSIVE (cache inactive)` rather than a false pass.
  - Timing parity check uses `n >= 20` paired cold vs post-delete Tenant B probes with a bootstrap test.
  - Neutral lane (`default-neutral`) has no tenant header concept, so B4 cross-tenant isolation is strictly `N/A (neutral lane lacks tenant headers)`, never pass or breach; `store: false` overhead is labeled engine-dependent.
- **B5 (Multi-Tenant Noisy-Neighbour Fairness):** `7` interactive light tenants + `1` heavy noisy neighbour with fixed `in_flight = 1` continuous loop (`32K` prompts, `1,500` output tokens). Computes **normalized Jain's Fairness Index** `J = (sum r_i)^2 / (8 * sum r_i^2)` where `r_i = tok_s_i / tok_s_i_isolated`.
- **B6 (Overload & Crash Recovery):** `2.0x` overload -> `0.5x` recovery measuring `T_recover_s`, plus `--allow-kill-server` `SIGKILL` restart measuring `kill_to_healthy_ms`, `kill_to_first_valid_token_ms`, and post-crash integrity verified by all first `N = 20` requests returning valid outputs.
- **B7 (Soak & Thermal Stability, Merging S3):** Replaces the separate S3 60-minute soak so thermal/memory drift is measured once (`--soak-mins 5/30/120`), tracking `MemAvailable`, GPU/SoC temps, clocks, rolling `p99 TTFT`/`TPOT` drift slopes, and optional ECU telemetry overlay when `--enable-ecu-probe` is active.

### 6.4 ECU / Scheduler Showcase (S1, S2, S4, S5 + B7 Overlay)

ECU polling (`GET /debug/ecu` at `250 ms`) is enabled ONLY in S-scenarios (never in H/B/`default-neutral` headline runs), and its poller overhead is measured once (ON vs OFF). ECU metrics annotate the scoreboard and **never decide a `WIN`**.
- **S1 (Tide):** Staircase `C = 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1` with disjoint item nonces per plateau (preventing cache artifacts in post-tide vs pre-tide `C = 1`), plus an optional plain-scheduler control arm (requiring server restart) for falsifying P3.
- **S2 (Bursts):** 5 cycles of idle -> 32-request mixed burst -> drain.
- **S3 (Merged into B7):** Alias pointing to B7 with ECU overlay enabled.
- **S4 (Power & Thermal Stress):** Alternating 32K dense prefill and `C = 16` MoE decode waves.
- **S5 (Overload & Crash Overlay):** Synchronized ECU trace during B6.

### 6.5 WebSocket & Live-Typing Scenarios (W1..W6, `realtime` Lane)

#### OpenAI Realtime-Style Dialect Adapter (`realtime-text`)

Replaces any custom wire protocol with a configurable OpenAI Realtime-style dialect table:
- **Probing & Subprotocol:** Probes `/v1/realtime` first, then `/v1/ws`. `Sec-WebSocket-Protocol` is configurable and **optional** (omitted by default so servers that do not echo custom subprotocols never fail handshake). On `404`/`405`/`426`/`501` or handshake failure, logs fallback reason and degrades cleanly to `openai-http` SSE.
- **Client -> Server Events:** `session.update`, `session.resume`, `conversation.item.create`, `input_buffer.append` (alias `input_text_buffer.append`), `input_buffer.set`, `input_buffer.clear`, `input_buffer.commit`, `response.create`, `response.cancel`. Every event carries `event_id`.
- **Server -> Client Events:** `session.created` (emitted by server on connect with optional capability metadata), `session.updated`, `session.resumed`, `input_buffer.ack`, `input_buffer.committed`, `input_buffer.cleared`, `conversation.item.created` / `added` / `done`, `response.created`, `response.output_item.added` / `.done`, `response.content_part.added` / `.done`, `response.output_text.delta` / `.done` (with `content_index`), `response.reasoning_text.delta` / `.done` (with `content_index`), `response.function_call_arguments.delta` / `.done` (with `content_index`), `response.done` (carrying nested `response: { id, object: "realtime.response", status: "completed" | "cancelled" | "failed", status_details, output, usage }`, where `status == "cancelled"` is the canonical cancellation confirmation rather than a separate top-level `response.cancelled` event), and `error`.
- **Per-Capability Degradation:** Unsupported extensions (`session.resume` in W3, speculative typing in W5, or reasoning deltas) mark ONLY that scenario `N/A` based on `session.created` capabilities or `error` responses without falling back the entire adapter.

#### W1..W6 Scenarios

- **W1 (Handshake Tax + Safe `netem`):** 10 sequential short turns over cold HTTP/1.1 vs persistent WS. Optional `--sim-rtt-ms` with `--use-netem` refuses to start if a `netem` qdisc already exists on `lo`, uses a small privileged helper boundary, and provides `pcific-bench netem-cleanup` to recover even after `kill -9`.
- **W2 (Persistent 10-Turn Session TTFT & `T = 0` Parity):** Before scoring `T = 0` exactness, runs the non-speculative reference twice at `C = 1` to verify engine self-determinism; if nondeterministic, prints `N/A (engine nondeterministic at T=0, first_diff_tok=k)` instead of a false `FAIL`.
- **W3 (Mid-Stream Reconnect):** Abrupt `SO_LINGER(1, 0)` drop + `session.resume` verifying `0` lost and `0` duplicated tokens.
- **W4 (Instant Cancel):** `response.cancel` (or HTTP drop in fallback) at `50 ms` into `>= 8K` prefill and after `32` tokens of decode, measuring `cancel_to_ack_ms` and `cancel_to_next_first_token_ms`.
- **W5 (Live Typing-Ahead Speculative Prefill):** Simulates 60 WPM typing with `10%` backspace edits (using `input_buffer.set` or `clear` + re-append) and `30%` draft abandonment.
  - **W5 OFF Arm:** Runs over the **same WS connection** (sending full prompt at commit) so speculative prefill is isolated from transport; under HTTP fallback, the OFF arm STILL executes via POST-at-commit so W5 is partially measured rather than wholly `N/A`.
  - **Metric Labeling:** `TTFT_from_commit` (measured from `max(t_commit, t_response_create)`) is client-measured; `wasted_prefill_tokens` is explicitly labeled **server-reported** (from `input_buffer.committed` / `input_buffer.cleared`).
  - Runs the `C = 1` self-determinism pre-check before scoring `T = 0` parity.
- **W6 (500 Idle Sockets + 8 Active Streams):** Raises `RLIMIT_NOFILE`, opens 500 idle WS sockets + 8 active streams, reporting `p99 TTFT` delta and `KiB/idle_socket`.

---

## 7. Hardware Equivalence Protocol (`node-a` vs `node-b`)

1. **Host & Firmware Fingerprint:** Kernel, driver, CUDA version, CPU governor, total RAM, GPU name/SM count, and background processes checked against a **configurable allowlist** (replacing exact process-list equality).
2. **Memory Bandwidth & Thermal Baseline:** Host STREAM Triad / device copy probe (`<= 2.0%`), idle temp (`<= 5 C`), sustained clocks (`<= 2.0%`).
3. **Storage Throughput Probe:** Sequential multi-FD read (`<= 5.0%`).
4. **Identical-Engine TOST Equivalence Check (Medians Only):** Runs the identical binary and weights on both nodes across H1/H3/H4 and performs **TOST (Two One-Sided Tests)** on **median** latency and throughput with equivalence bounds `[0.97, 1.03]` (excluding noisy tails).
5. **Recommended Experimental Design:** Because even a 2.5% hardware bias can stack with sampling noise near the 5% win gate, the protocol recommends **crossover runs** (A on `node-a` / B on `node-b`, then swap) or **same-node interleaved ABAB** runs as the default for publishable claims.

---

## 8. Pre-Registered Directional Predictions (`preregistration.json`)

Committed before running Phase 3 measurements:
- **P1 (Warm vs Cold Prefix Reuse, H1):** Perence warm-prefix median TTFT at 8K and 32K improves by `>= 3x` over cold-prefix TTFT with zero exactness loss; falsified if speedup `< 2x` or exactness diverges.
- **P2a (Single-Stream Speculative Decode, H4):** At `C = 1`, spec-ON (with JSON lookahead OFF) achieves `>= 5%` TPOT win (95% bootstrap ratio CI excluding `1.0`) over spec-OFF on prose.
- **P2b (JSON Schema Structural Lookahead, H4):** At `C = 1` with spec-ON, JSON lookahead ON achieves `>= 5%` TPOT win over JSON lookahead OFF on Category 5 strict JSON while maintaining `>= 99%` external `jsonschema` validity.
- **P3 (ECU Tide Hysteresis & Burst Protection, S1/S2):** Under adaptive scheduling, post-tide `C = 1` median TPOT recovers within `<= 5%` of pre-tide `C = 1`, steady plateaus exhibit `<= 2.0` `spec_mode_switches / min`, and S2 visual stall rate does not exceed the plain-scheduler control arm (run via server restart) by more than `10%`.
- **P4 (Cancellation & Leak Hygiene, B3):** Peer error rate `0%` and post-drain `C = 32` capacity + `MemAvailable` within `256 MiB` of pre-test baseline.
- **P5 (ZDR & Cross-Tenant Isolation, B4 in `perence-tuned`):** Positive control confirms `cached_tokens > 0` before `DELETE`, followed by `0` canary leaks and `0` cross-tenant `cached_tokens` hits.
- **P6 (Realtime Fallback Integrity, W1..W6):** In the `realtime` lane, `realtime-text` probes `/v1/realtime` -> `/v1/ws`, falls back cleanly to HTTP/SSE strictly on `404`/`405`/`426`/`501`, runs W1/W2/W4/W5-OFF HTTP baselines cleanly, and emits explicit `N/A` on WS-only rows without errors.
