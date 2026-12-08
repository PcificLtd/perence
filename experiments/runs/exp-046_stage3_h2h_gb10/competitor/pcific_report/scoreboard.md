# PCIFIC Benchmark Page-1 Fixed-Row Scoreboard

**VERDICT BANNER:** COMPARABLE

Coverage: applicable=13, passed=8, failed=5, N/A=4, INVALID=0
Holm-Bonferroni primary family: tested=0/8

| Row ID | Metric | competitor-v0.7.1 (default-neutral) | Verdict / Class |
| :--- | :--- | :--- | :--- |
| `H1_warm_8k_ttft_p50` | H1 Warm 8K Prefix TTFT p50 (ms) | inf (n=20, ok=8) | primary |
| `H1_cold_8k_ttft_p50` | H1 Cold 8K Prefix TTFT p50 (ms) | 4036.24 (n=20, ok=20) | primary |
| `H2_cold_boot_ready_ms` | H2 Cold Boot Ready (ms) | N/A (attach mode: no --boot-cmd) | primary |
| `H3_c8_aggregate_goodput_tok_s` | H3 C=8 Wave Aggregate Goodput (tok/s, higher=better) | 227.8 tok/s (waves=3) | primary |
| `H3_c16_aggregate_goodput_tok_s` | H3 C=16 Wave Aggregate Goodput (tok/s, higher=better) | 296.0 tok/s (waves=3) | primary |
| `H4_c1_1k_prose_tpot_p50` | H4 C=1 1K Prose TPOT p50 (ms) | 8.08 (n=20, ok=17) | primary |
| `H4_c1_1k_json_tpot_p50` | H4 C=1 1K Strict JSON TPOT p50 (ms) | 6.99 (n=20, ok=20) | primary |
| `B2_standard_slo_goodput_req_s` | B2 Standard SLO Wave Goodput (req/s, higher=better) | 0.00 req/s (waves=3) | primary |
| `N128K` | N128K Dedicated 116K Clean-Prose Needle | PASS (3/3) | exploratory |
| `B1_power_cost` | B1 Power & Cost (J/tok & $/1M tok) | 0.20 J/tok total (0.00 above-idle), $0.606/1M tok [GpuNvmlOnly] | exploratory |
| `B3_cancel` | B3 Concurrent Cancel Peer TTFT (ms) | INSUFFICIENT_N (n=2, need >=20, ok=2) | exploratory |
| `B4_isolation` | B4 ZDR & Cross-Tenant Isolation | N/A (neutral lane lacks tenant headers) | exploratory |
| `B5_jain_fairness` | B5 Normalized Jain Fairness (higher=better) | J=0.991 | exploratory |
| `B6_recovery` | B6 Overload Step-Down Recovery Pass Rate | 83.3% recovery pass | exploratory |
| `B7_soak` | B7/S3 Post-Warmup Soak MemAvailable Drift (MiB/hr) | 7982.92 MiB/hr | exploratory |
| `S1_S5_ecu` | S1-S5 ECU Showcase (Annotation) | N/A (ECU probe disabled on neutral headline lane) | exploratory |
| `W1_W6_realtime` | W1-W6 Realtime WS / Fallback | N/A (non-realtime lane or not run) | exploratory |

## Thermal, Clocks & Throttling Summary

Power Measurement Scope: **On-Device Power (NOT wall power)**

| Engine | Verdict | GPU Temp Mean/Peak (C) | Mem Temp Mean/Peak (C) | CPU Temp Mean/Peak (C) | Room Temp (C) | SM Clock Base/Min/MaxDrop | Mem Clock Mean/Min/Drop | On-Device Power GPU / Total / Limit (W) | Tokens/W (GPU / GPU+SoC On-Device) | Throttled Time (% Active) by Reason | HW Errors (Xid / ECC Corr / Uncorr) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| competitor-v0.7.1 | COMPARABLE | 65.2 / 74.0 | N/A / N/A | 67.4 / 79.6 [fallback_non_cpu_zones] | N/A | 2190 MHz / 2177 MHz / 13 MHz (0.6%) | N/A / N/A / N/A | 28.6 W / 28.6 W / N/A | 4.96 tok/W / 4.96 tok/W | [VERIFIED] sw_therm=-0.0s (-0.0%), hw_therm=-0.0s (-0.0%), sw_pwr=-0.0s (-0.0%), hw_slow=-0.0s (-0.0%), hw_brake=-0.0s (-0.0%), sync=-0.0s (-0.0%), app_clk=-0.0s (-0.0%), disp_clk=-0.0s (-0.0%), idle=-0.0s (-0.0%) | xid=0 [journalctl / CLEAN], ecc_corr=0, ecc_uncorr=0 |

## Unified Memory, NVMe & CPU Detailed Telemetry Summary

| Engine | Mem Used Peak / Avail Min / Swap Peak (MiB) | Page Faults (Major / Minor) | Hugepages (Anon / Shmem MiB / Used Count) | NVMe Read Mean/Peak (MiB/s) | NVMe QD Peak / Temp Peak (C) | CPU Util Mean/Peak (Busiest Core) | CPU Ctxt/s / IOwait Mean (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| competitor-v0.7.1 | 80766.0 / 43842.0 / 0.0 | 54 / 6172503 | 22330.0 / 0.0 / 0 | 0.1 / 59.4 | 0 / 61.9 C | 6.0% / 100.0% (cpu16) | 3284/s / 0.07% |

## Runtime Parity Gate & Environment Metadata

| Engine | Parity Gate | Mode | Mismatches | Reasoning Effort | Quantization | Room Temp (C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| competitor-v0.7.1 | SINGLE_HOST_ONLY (not cross-host verified) | single-host-capture | 0 | per-category (6 low, 6 medium) | NVFP4 | N/A |
