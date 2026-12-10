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
| Thermal / Telemetry | peak temp 46.0 C, avg power 184.8 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 100.0% (min 100.0%, max 100.0%) | 94.8 ms (sd 7.4, min 89.6, max 103.2) | 366.1 ms (sd 67.4, min 301.3, max 435.8) | 973.7 ms (sd 57.6, min 928.5, max 1038.5) / 2306.1 ms (sd 346.0, min 1942.9, max 2631.8) | 207.2 (sd 4.2, min 202.9, max 211.2) | 9.9 ms (sd 0.1, min 9.8, max 10.1) / 32.9 ms (sd 5.4, min 26.8, max 37.0) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Studio | 8000 ms | 100.0% (min 100.0%, max 100.0%) | 97.9 ms (sd 9.3, min 92.4, max 108.7) | 269.2 ms (sd 65.1, min 225.3, max 344.0) | 687.5 ms (sd 11.9, min 676.4, max 700.1) / 1076.0 ms (sd 111.5, min 987.5, max 1201.3) | 223.0 (sd 12.1, min 214.6, max 236.9) | 9.8 ms (sd 0.0, min 9.7, max 9.8) / 35.7 ms (sd 7.6, min 28.6, max 43.7) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Guard | 5000 ms | 100.0% (min 100.0%, max 100.0%) | 70.7 ms (sd 16.3, min 59.3, max 89.4) | 608.2 ms (sd 26.0, min 579.2, max 629.5) | 1025.6 ms (sd 36.7, min 986.7, max 1059.8) / 1274.2 ms (sd 87.0, min 1184.3, max 1358.0) | 180.3 (sd 12.4, min 165.9, max 187.8) | 11.3 ms (sd 0.1, min 11.3, max 11.4) / 12.8 ms (sd 0.8, min 11.9, max 13.5) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Ask | 6000 ms | 100.0% (min 100.0%, max 100.0%) | 95.5 ms (sd 6.5, min 88.3, max 100.9) | 521.3 ms (sd 46.6, min 467.4, max 548.7) | 1361.7 ms (sd 48.3, min 1309.3, max 1404.5) / 2816.3 ms (sd 222.7, min 2597.7, max 3042.8) | 196.4 (sd 5.8, min 192.3, max 203.1) | 10.2 ms (sd 0.7, min 9.8, max 11.0) / 26.9 ms (sd 2.9, min 23.6, max 29.2) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 66.7% (min 66.7%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 41.7% (min 0.0%, max 75.0%) |
| Ask Follow-Up Context Preserved | 100.0% (min 100.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
