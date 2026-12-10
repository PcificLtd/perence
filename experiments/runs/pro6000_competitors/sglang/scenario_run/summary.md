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
| Thermal / Telemetry | peak temp 43.0 C, avg power 151.9 W, throttled: false, xid_new: 0, valid: true |

## Per-Flow Latency, Throughput, and Happy-Target Share

| Flow | Happy Target | Happy Share | TTFT p50 | TTFT After Think p50 | E2E p50 / p95 | Out tok/s p50 | ITL p50 / p95 | Queue Wait p50 | Slow | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 6333 ms | 100.0% (min 100.0%, max 100.0%) | 197.7 ms (sd 17.1, min 184.5, max 217.1) | 422.9 ms (sd 22.5, min 398.6, max 443.1) | 885.2 ms (sd 80.6, min 792.2, max 934.8) / 1702.9 ms (sd 146.3, min 1567.6, max 1858.2) | 192.6 (sd 9.5, min 185.6, max 203.4) | 9.8 ms (sd 0.0, min 9.7, max 9.8) / 52.4 ms (sd 12.5, min 40.8, max 65.6) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Studio | 8000 ms | 100.0% (min 100.0%, max 100.0%) | 223.5 ms (sd 31.6, min 195.0, max 257.5) | 454.3 ms (sd 33.2, min 417.2, max 481.3) | 719.1 ms (sd 73.1, min 650.7, max 796.2) / 1337.5 ms (sd 383.0, min 1028.1, max 1765.8) | 197.4 (sd 11.4, min 188.6, max 210.2) | 9.7 ms (sd 0.0, min 9.7, max 9.7) / 110.9 ms (sd 55.5, min 74.6, max 174.8) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Guard | 5000 ms | 100.0% (min 100.0%, max 100.0%) | 182.9 ms (sd 37.7, min 140.1, max 211.2) | 550.6 ms (sd 260.4, min 337.3, max 840.8) | 1012.0 ms (sd 168.1, min 901.8, max 1205.5) / 1359.9 ms (sd 346.5, min 1068.4, max 1743.0) | 178.9 (sd 4.0, min 174.7, max 182.7) | 12.0 ms (sd 0.7, min 11.2, max 12.5) / 22.2 ms (sd 5.9, min 16.7, max 28.5) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |
| Ask | 6000 ms | 100.0% (min 100.0%, max 100.0%) | 161.8 ms (sd 22.8, min 145.5, max 187.8) | 329.7 ms (sd 18.6, min 309.4, max 346.0) | 1101.8 ms (sd 21.5, min 1084.4, max 1125.8) / 1851.6 ms (sd 189.5, min 1738.2, max 2070.3) | 196.8 (sd 9.7, min 190.7, max 208.0) | 10.8 ms (sd 1.2, min 9.7, max 12.0) / 29.5 ms (sd 16.6, min 16.4, max 48.2) | 0.0 ms (sd 0.0, min 0.0, max 0.0) | 0 | 0 |

## Correctness and Cancel Isolation

| Check | Score Across Repeats |
|---|---|
| Guard Valid Strict JSON | 100.0% (min 100.0%, max 100.0%) |
| Guard Verdict Accuracy | 100.0% (min 100.0%, max 100.0%) |
| Schema-Valid Tool Calls | 100.0% (min 100.0%, max 100.0%) |
| Studio Batching Used | 66.7% (min 66.7%, max 66.7%) |
| Studio Clarifying Question Asked | 100.0% (min 100.0%, max 100.0%) |
| Ask Required Documents Requested | 58.3% (min 50.0%, max 75.0%) |
| Ask Follow-Up Context Preserved | 91.7% (min 75.0%, max 100.0%) |
| Cancel Stop Latency p50 | 0.0 ms (sd 0.0, min 0.0, max 0.0) |
| Cancel Leaked Tokens (Total) | 0 |
| Other Sessions Corrupted by Cancel | 0 |
