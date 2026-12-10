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
| Thermal / Telemetry | peak temp 44.0 C, avg power 140.3 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 100.0% (min 100.0%, max 100.0%) | 61.8 ms (sd 2.9, min 59.8, max 65.1) | 185.2 ms (sd 15.7, min 167.7, max 197.9) | 530.6 ms (sd 40.8, min 490.7, max 572.3) / 954.8 ms (sd 60.0, min 885.5, max 991.2) | 293.1 (sd 15.8, min 276.9, max 308.5) | 0.0 ms (sd 0.0, min 0.0, max 0.0) / 27.5 ms (sd 9.0, min 20.7, max 37.7) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Studio | 8000 ms | 100.0% (min 100.0%, max 100.0%) | 65.5 ms (sd 5.9, min 62.0, max 72.3) | 178.6 ms (sd 17.4, min 164.2, max 197.9) | 454.4 ms (sd 61.8, min 384.7, max 502.5) / 783.3 ms (sd 116.0, min 653.9, max 877.9) | 294.5 (sd 15.4, min 276.9, max 304.7) | 0.0 ms (sd 0.0, min 0.0, max 0.0) / 80.6 ms (sd 37.7, min 39.0, max 112.4) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Guard | 5000 ms | 100.0% (min 100.0%, max 100.0%) | 43.1 ms (sd 1.1, min 42.3, max 44.4) | 255.9 ms (sd 32.9, min 235.8, max 293.9) | 475.8 ms (sd 59.4, min 438.4, max 544.3) / 695.8 ms (sd 195.3, min 558.1, max 919.4) | 162.0 (sd 29.2, min 131.6, max 189.9) | 1.1 ms (sd 1.9, min 0.0, max 3.4) / 7.8 ms (sd 0.8, min 7.0, max 8.7) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Ask | 6000 ms | 100.0% (min 100.0%, max 100.0%) | 59.4 ms (sd 1.3, min 58.0, max 60.4) | 192.7 ms (sd 43.2, min 152.0, max 238.0) | 689.9 ms (sd 26.6, min 664.1, max 717.3) / 1051.9 ms (sd 177.5, min 900.8, max 1247.4) | 301.0 (sd 11.3, min 290.5, max 313.0) | 0.0 ms (sd 0.0, min 0.0, max 0.0) / 7.8 ms (sd 0.5, min 7.4, max 8.4) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 55.6% (min 50.0%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 75.0% (min 25.0%, max 100.0%) |
| Ask Follow-Up Context Preserved | 100.0% (min 100.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
