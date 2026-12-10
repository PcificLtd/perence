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
| Thermal / Telemetry | peak temp 42.0 C, avg power 138.6 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 100.0% (min 100.0%, max 100.0%) | 67.6 ms (sd 7.6, min 63.1, max 76.4) | 197.9 ms (sd 2.7, min 196.0, max 201.0) | 579.8 ms (sd 31.9, min 543.8, max 604.6) / 1369.2 ms (sd 47.6, min 1315.4, max 1406.0) | 256.7 (sd 19.4, min 236.7, max 275.4) | 0.9 ms (sd 1.6, min 0.0, max 2.7) / 79.3 ms (sd 15.3, min 69.2, max 96.9) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Studio | 8000 ms | 100.0% (min 100.0%, max 100.0%) | 75.8 ms (sd 7.8, min 68.4, max 84.0) | 174.4 ms (sd 18.7, min 159.2, max 195.3) | 471.2 ms (sd 36.8, min 430.2, max 501.3) / 1100.0 ms (sd 95.8, min 994.3, max 1180.9) | 286.2 (sd 54.0, min 238.0, max 344.6) | 0.7 ms (sd 1.2, min 0.0, max 2.1) / 107.7 ms (sd 42.9, min 78.0, max 157.0) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Guard | 5000 ms | 100.0% (min 100.0%, max 100.0%) | 55.4 ms (sd 12.1, min 44.5, max 68.5) | 345.8 ms (sd 53.3, min 288.4, max 393.6) | 658.0 ms (sd 102.8, min 539.3, max 719.1) / 880.4 ms (sd 217.8, min 654.9, max 1089.7) | 109.0 (sd 13.7, min 98.3, max 124.4) | 3.9 ms (sd 1.3, min 2.4, max 4.8) / 10.0 ms (sd 1.8, min 8.0, max 11.4) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Ask | 6000 ms | 100.0% (min 100.0%, max 100.0%) | 64.2 ms (sd 1.7, min 63.1, max 66.2) | 170.8 ms (sd 34.5, min 136.3, max 205.2) | 652.9 ms (sd 72.5, min 578.8, max 723.8) / 1433.1 ms (sd 102.4, min 1346.3, max 1546.0) | 275.0 (sd 25.3, min 254.3, max 303.3) | 0.9 ms (sd 1.6, min 0.0, max 2.7) / 6.7 ms (sd 0.0, min 6.7, max 6.8) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 66.7% (min 66.7%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 50.0% (min 25.0%, max 75.0%) |
| Ask Follow-Up Context Preserved | 91.7% (min 75.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
