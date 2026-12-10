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
| Thermal / Telemetry | peak temp 54.0 C, avg power 141.5 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 100.0% (min 100.0%, max 100.0%) | 83.0 ms (sd 12.3, min 73.3, max 96.8) | 174.3 ms (sd 27.9, min 147.8, max 203.4) | 475.6 ms (sd 18.7, min 454.8, max 491.1) / 943.9 ms (sd 83.0, min 868.2, max 1032.7) | 301.5 (sd 11.6, min 294.6, max 314.9) | 0.1 ms (sd 0.0, min 0.1, max 0.2) / 15.8 ms (sd 7.5, min 10.3, max 24.4) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Studio | 8000 ms | 100.0% (min 100.0%, max 100.0%) | 78.7 ms (sd 8.2, min 69.4, max 84.8) | 147.4 ms (sd 6.4, min 140.2, max 152.2) | 353.4 ms (sd 11.5, min 341.5, max 364.3) / 760.8 ms (sd 162.1, min 663.9, max 947.9) | 319.7 (sd 31.2, min 295.9, max 355.0) | 0.1 ms (sd 0.0, min 0.1, max 0.1) / 27.6 ms (sd 18.3, min 13.4, max 48.2) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Guard | 5000 ms | 100.0% (min 100.0%, max 100.0%) | 79.0 ms (sd 29.4, min 53.1, max 111.0) | 304.2 ms (sd 52.2, min 258.1, max 360.9) | 607.4 ms (sd 28.5, min 574.9, max 628.3) / 798.4 ms (sd 87.3, min 730.4, max 896.8) | 224.5 (sd 46.8, min 171.0, max 258.1) | 0.2 ms (sd 0.0, min 0.1, max 0.2) / 7.6 ms (sd 0.7, min 7.1, max 8.3) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Ask | 6000 ms | 100.0% (min 100.0%, max 100.0%) | 93.7 ms (sd 21.3, min 75.3, max 117.0) | 166.3 ms (sd 27.7, min 147.8, max 198.1) | 590.6 ms (sd 34.1, min 557.8, max 626.0) / 1007.5 ms (sd 84.3, min 910.3, max 1060.7) | 302.9 (sd 5.9, min 296.2, max 306.9) | 0.2 ms (sd 0.0, min 0.2, max 0.2) / 8.6 ms (sd 0.8, min 7.8, max 9.3) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 72.2% (min 66.7%, max 83.3%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 41.7% (min 0.0%, max 75.0%) |
| Ask Follow-Up Context Preserved | 100.0% (min 100.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
