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
| Thermal / Telemetry | peak temp 42.0 C, avg power 146.8 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 100.0% (min 100.0%, max 100.0%) | 63.1 ms (sd 4.2, min 59.6, max 67.8) | 164.2 ms (sd 21.1, min 144.4, max 186.4) | 619.3 ms (sd 72.3, min 548.7, max 693.2) / 1121.4 ms (sd 237.8, min 856.4, max 1316.4) | 262.8 (sd 35.1, min 225.2, max 294.8) | 0.0 ms (sd 0.0, min 0.0, max 0.0) / 44.2 ms (sd 19.2, min 30.6, max 66.1) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Studio | 8000 ms | 100.0% (min 100.0%, max 100.0%) | 70.7 ms (sd 7.8, min 66.1, max 79.8) | 161.5 ms (sd 34.8, min 123.1, max 190.9) | 433.3 ms (sd 40.1, min 394.3, max 474.4) / 968.2 ms (sd 255.2, min 788.5, max 1260.3) | 298.1 (sd 52.8, min 237.4, max 331.9) | 0.0 ms (sd 0.0, min 0.0, max 0.0) / 71.2 ms (sd 25.6, min 41.8, max 88.2) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Guard | 5000 ms | 100.0% (min 100.0%, max 100.0%) | 47.1 ms (sd 3.1, min 43.9, max 50.1) | 393.3 ms (sd 94.4, min 334.3, max 502.2) | 663.5 ms (sd 100.6, min 570.6, max 770.3) / 932.8 ms (sd 264.3, min 748.3, max 1235.7) | 112.5 (sd 18.8, min 95.2, max 132.4) | 3.6 ms (sd 1.2, min 2.2, max 4.3) / 8.0 ms (sd 1.5, min 6.7, max 9.6) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Ask | 6000 ms | 100.0% (min 100.0%, max 100.0%) | 51.6 ms (sd 9.9, min 40.9, max 60.4) | 157.8 ms (sd 25.2, min 138.8, max 186.4) | 747.0 ms (sd 104.7, min 675.8, max 867.2) / 1206.6 ms (sd 210.8, min 979.6, max 1396.2) | 281.5 (sd 35.0, min 242.8, max 310.9) | 0.0 ms (sd 0.0, min 0.0, max 0.0) / 17.6 ms (sd 11.6, min 6.7, max 29.7) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 94.5% (min 94.1%, max 95.0%) |
| Studio Batching Used | 66.7% (min 66.7%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 83.3% (min 75.0%, max 100.0%) |
| Ask Follow-Up Context Preserved | 100.0% (min 100.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
