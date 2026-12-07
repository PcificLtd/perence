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
| Thermal / Telemetry | peak temp 66.0 C, avg power 27.1 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 79.7% (min 76.3%, max 84.6%) | 321.2 ms (sd 122.5, min 249.9, max 462.6) | 1409.4 ms (sd 289.2, min 1108.0, max 1684.5) | 3742.0 ms (sd 479.4, min 3356.9, max 4278.9) / 7892.1 ms (sd 1245.4, min 6723.6, max 9202.2) | 41.8 (sd 1.6, min 40.7, max 43.7) | 19.4 ms (sd 0.3, min 19.1, max 19.7) / 382.5 ms (sd 103.2, min 271.9, max 476.2) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 24 | 0 |
| Studio | 8000 ms | 98.3% (min 95.0%, max 100.0%) | 307.3 ms (sd 41.1, min 267.1, max 349.2) | 1127.1 ms (sd 247.6, min 898.0, max 1389.7) | 2715.2 ms (sd 470.1, min 2419.1, max 3257.2) / 6042.8 ms (sd 1690.8, min 4658.2, max 7927.1) | 46.2 (sd 4.0, min 42.3, max 50.2) | 22.2 ms (sd 2.1, min 20.3, max 24.5) / 466.7 ms (sd 152.6, min 312.5, max 617.6) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 1 | 0 |
| Guard | 5000 ms | 75.0% (min 50.0%, max 100.0%) | 308.6 ms (sd 343.8, min 107.2, max 705.5) | 2162.0 ms (sd 983.6, min 1577.4, max 3297.6) | 3777.5 ms (sd 1076.7, min 3033.0, max 5012.0) / 4901.9 ms (sd 1383.5, min 3312.8, max 5838.9) | 23.8 (sd 2.8, min 20.8, max 26.4) | 20.0 ms (sd 0.6, min 19.3, max 20.5) / 57.7 ms (sd 7.7, min 51.4, max 66.3) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 3 | 0 |
| Ask | 6000 ms | 51.5% (min 35.7%, max 61.5%) | 350.9 ms (sd 171.2, min 249.9, max 548.6) | 1928.3 ms (sd 473.3, min 1381.9, max 2207.7) | 5922.9 ms (sd 630.3, min 5501.3, max 6647.5) / 10507.5 ms (sd 660.1, min 9886.8, max 11200.9) | 43.5 (sd 1.3, min 42.2, max 44.8) | 17.3 ms (sd 2.8, min 14.1, max 19.0) / 119.7 ms (sd 42.5, min 85.9, max 167.4) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 20 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 66.7% (min 66.7%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 83.3% (min 75.0%, max 100.0%) |
| Ask Follow-Up Context Preserved | 100.0% (min 100.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
