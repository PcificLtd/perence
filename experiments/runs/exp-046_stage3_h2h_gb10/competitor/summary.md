# Threadline Marketplace Scenario Benchmark Summary

| Field | Value |
|---|---|
| Profile | `spark-default` (headline: true, stress_only: false) |
| Model | `Qwen4-35B-A3B-NVFP4` |
| Seed | `20261207` |
| Repeats | `3` |
| Reasoning Effort | `low` |
| Transport | `http_sse` |
| Runtime Parity Gate | `PASS` (single-host-capture) |
| Thermal / Telemetry | peak temp 66.0 C, avg power 23.3 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 86.3% (min 85.4%, max 87.8%) | 382.8 ms (sd 9.2, min 372.3, max 389.1) | 1045.4 ms (sd 211.6, min 851.2, max 1270.8) | 3139.6 ms (sd 210.9, min 2922.4, max 3343.6) / 7308.5 ms (sd 836.4, min 6587.5, max 8225.5) | 47.5 (sd 2.6, min 44.5, max 49.0) | 0.1 ms (sd 0.1, min 0.0, max 0.2) / 129.3 ms (sd 29.3, min 105.5, max 162.1) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 17 | 0 |
| Studio | 8000 ms | 98.6% (min 95.7%, max 100.0%) | 390.1 ms (sd 10.4, min 380.5, max 401.2) | 838.3 ms (sd 36.0, min 797.9, max 866.9) | 2386.6 ms (sd 26.7, min 2362.1, max 2415.0) / 5640.5 ms (sd 315.8, min 5275.8, max 5825.5) | 50.9 (sd 1.5, min 49.3, max 52.1) | 0.0 ms (sd 0.0, min 0.0, max 0.0) / 227.2 ms (sd 122.0, min 155.0, max 368.1) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 1 | 0 |
| Guard | 5000 ms | 33.3% (min 25.0%, max 50.0%) | 278.1 ms (sd 15.6, min 261.7, max 292.9) | 2178.5 ms (sd 326.6, min 1920.5, max 2545.7) | 5537.2 ms (sd 645.0, min 4930.0, max 6214.4) / 6487.3 ms (sd 521.8, min 6003.0, max 7039.9) | 33.2 (sd 2.1, min 31.5, max 35.5) | 0.1 ms (sd 0.0, min 0.1, max 0.2) / 51.9 ms (sd 6.9, min 47.6, max 59.8) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 8 | 0 |
| Ask | 6000 ms | 80.9% (min 76.9%, max 85.7%) | 374.0 ms (sd 20.0, min 351.5, max 389.4) | 1396.7 ms (sd 20.4, min 1377.1, max 1417.8) | 4023.2 ms (sd 448.0, min 3724.9, max 4538.4) / 8642.5 ms (sd 636.7, min 8245.8, max 9376.9) | 46.2 (sd 6.3, min 39.0, max 50.7) | 0.2 ms (sd 0.1, min 0.1, max 0.3) / 57.6 ms (sd 3.2, min 54.1, max 60.4) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 8 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 66.7% (min 66.7%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 50.0% (min 25.0%, max 75.0%) |
| Ask Follow-Up Context Preserved | 100.0% (min 100.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
