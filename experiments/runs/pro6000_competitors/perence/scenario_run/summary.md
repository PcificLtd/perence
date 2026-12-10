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
| Thermal / Telemetry | peak temp 43.0 C, avg power 141.6 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 100.0% (min 100.0%, max 100.0%) | 63.6 ms (sd 3.9, min 60.6, max 67.9) | 168.7 ms (sd 12.8, min 157.2, max 182.5) | 493.3 ms (sd 8.9, min 484.0, max 501.8) / 1302.9 ms (sd 157.8, min 1129.2, max 1437.5) | 346.5 (sd 15.5, min 334.8, max 364.0) | 6.6 ms (sd 0.0, min 6.6, max 6.6) / 57.5 ms (sd 13.0, min 44.8, max 70.7) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Studio | 8000 ms | 100.0% (min 100.0%, max 100.0%) | 66.3 ms (sd 3.9, min 64.0, max 70.8) | 133.1 ms (sd 21.1, min 109.3, max 149.8) | 366.4 ms (sd 21.7, min 350.0, max 391.0) / 601.7 ms (sd 19.5, min 579.4, max 615.5) | 392.2 (sd 19.7, min 380.6, max 414.9) | 6.6 ms (sd 0.0, min 6.6, max 6.6) / 80.3 ms (sd 32.6, min 58.5, max 117.8) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Guard | 5000 ms | 100.0% (min 100.0%, max 100.0%) | 44.8 ms (sd 13.2, min 34.0, max 59.6) | 301.5 ms (sd 46.7, min 257.6, max 350.6) | 600.0 ms (sd 145.5, min 500.3, max 767.0) / 757.2 ms (sd 81.5, min 678.1, max 841.0) | 186.7 (sd 38.9, min 144.8, max 221.7) | 5.1 ms (sd 0.6, min 4.4, max 5.4) / 9.0 ms (sd 2.6, min 6.8, max 11.8) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Ask | 6000 ms | 100.0% (min 100.0%, max 100.0%) | 50.3 ms (sd 7.8, min 42.2, max 57.8) | 244.8 ms (sd 36.4, min 208.8, max 281.6) | 801.9 ms (sd 26.1, min 777.5, max 829.3) / 1356.6 ms (sd 125.0, min 1220.6, max 1466.5) | 275.1 (sd 51.9, min 218.4, max 320.4) | 5.8 ms (sd 1.3, min 4.3, max 6.5) / 31.8 ms (sd 18.9, min 16.3, max 52.9) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 66.7% (min 66.7%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 75.0% (min 50.0%, max 100.0%) |
| Ask Follow-Up Context Preserved | 100.0% (min 100.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
