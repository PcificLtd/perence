# PCIFIC Benchmark Page-1 Fixed-Row Scoreboard

**VERDICT BANNER:** NOT COMPARABLE: basalt-v0.7.2-rtx5090: NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted))

**COMPARABILITY WARNING:** basalt-v0.7.2-rtx5090: NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted))

Coverage: applicable=11, passed=9, failed=2, N/A=6, INVALID=0
Holm-Bonferroni primary family: tested=0/8

| Row ID | Metric | basalt-v0.7.2-rtx5090 (default-neutral) | Verdict / Class |
| :--- | :--- | :--- | :--- |
| `H1_warm_8k_ttft_p50` | H1 Warm 8K Prefix TTFT p50 (ms) | inf (n=20, ok=9) | primary |
| `H1_cold_8k_ttft_p50` | H1 Cold 8K Prefix TTFT p50 (ms) | 655.21 (n=20, ok=18) | primary |
| `H2_cold_boot_ready_ms` | H2 Cold Boot Ready (ms) | N/A (not run in profile) | primary |
| `H3_c8_aggregate_goodput_tok_s` | H3 C=8 Wave Aggregate Goodput (tok/s, higher=better) | 1164.0 tok/s (waves=3) | primary |
| `H3_c16_aggregate_goodput_tok_s` | H3 C=16 Wave Aggregate Goodput (tok/s, higher=better) | 1559.1 tok/s (waves=3) | primary |
| `H4_c1_1k_prose_tpot_p50` | H4 C=1 1K Prose TPOT p50 (ms) | 1.47 (n=20, ok=17) | primary |
| `H4_c1_1k_json_tpot_p50` | H4 C=1 1K Strict JSON TPOT p50 (ms) | 1.27 (n=20, ok=20) | primary |
| `B2_standard_slo_goodput_req_s` | B2 Standard SLO Wave Goodput (req/s, higher=better) | 2.73 req/s (waves=3) | primary |
| `N128K` | N128K Dedicated 116K Clean-Prose Needle | N/A (not run in profile) | exploratory |
| `B1_power_cost` | B1 Power & Cost (J/tok & $/1M tok) | 0.58 J/tok total (0.54 above-idle), $0.136/1M tok [GpuNvmlOnly] | exploratory |
| `B3_cancel` | B3 Concurrent Cancel Peer TTFT (ms) | INSUFFICIENT_N (n=2, need >=20, ok=2) | exploratory |
| `B4_isolation` | B4 ZDR & Cross-Tenant Isolation | N/A (neutral lane lacks tenant headers) | exploratory |
| `B5_jain_fairness` | B5 Normalized Jain Fairness (higher=better) | J=0.994 | exploratory |
| `B6_recovery` | B6 Overload Step-Down Recovery Pass Rate | 100.0% recovery pass | exploratory |
| `B7_soak` | B7/S3 Post-Warmup Soak MemAvailable Drift (MiB/hr) | N/A (non-Linux or not run) | exploratory |
| `S1_S5_ecu` | S1-S5 ECU Showcase (Annotation) | N/A (ECU probe disabled on neutral headline lane) | exploratory |
| `W1_W6_realtime` | W1-W6 Realtime WS / Fallback | N/A (non-realtime lane or not run) | exploratory |

## Thermal, Clocks & Throttling Summary

Power Measurement Scope: **On-Device Power (NOT wall power)**

| Engine | Verdict | GPU Temp Mean/Peak (C) | Mem Temp Mean/Peak (C) | CPU Temp Mean/Peak (C) | Room Temp (C) | SM Clock Base/Min/MaxDrop | Mem Clock Mean/Min/Drop | On-Device Power GPU / Total / Limit (W) | Tokens/W (GPU / GPU+SoC On-Device) | Throttled Time (% Active) by Reason | HW Errors (Xid / ECC Corr / Uncorr) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| basalt-v0.7.2-rtx5090 | NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted)) | 55.3 / 60.0 | N/A / N/A | 49.5 / 61.9 [cpu_sensors] | N/A | 2985 MHz / 2460 MHz / 525 MHz (17.6%) | 13801 MHz / 13801 MHz / 0 MHz | 459.7 W / 459.7 W / 600.0 W | 1.72 tok/W / 1.72 tok/W | [VERIFIED] sw_therm=-0.0s (-0.0%), hw_therm=-0.0s (-0.0%), sw_pwr=6.0s (3.5%), hw_slow=-0.0s (-0.0%), hw_brake=-0.0s (-0.0%), sync=-0.0s (-0.0%), app_clk=-0.0s (-0.0%), disp_clk=-0.0s (-0.0%), idle=-0.0s (-0.0%) | xid=0 [unavailable / UNVERIFIED (kernel log restricted)], ecc_corr=0, ecc_uncorr=0 |

## Unified Memory, NVMe & CPU Detailed Telemetry Summary

| Engine | Mem Used Peak / Avail Min / Swap Peak (MiB) | Page Faults (Major / Minor) | Hugepages (Anon / Shmem MiB / Used Count) | NVMe Read Mean/Peak (MiB/s) | NVMe QD Peak / Temp Peak (C) | CPU Util Mean/Peak (Busiest Core) | CPU Ctxt/s / IOwait Mean (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| basalt-v0.7.2-rtx5090 | 207346.4 / 308231.2 / 0.0 | 678 / 28738030 | 1414.0 / 0.0 / 0 | 317.9 / 6625.2 | 34 / 30.9 C | 11.4% / 100.0% (cpu60) | 66946/s / 0.02% |

## Runtime Parity Gate & Environment Metadata

| Engine | Parity Gate | Mode | Mismatches | Reasoning Effort | Quantization | Room Temp (C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| basalt-v0.7.2-rtx5090 | SINGLE_HOST_ONLY (not cross-host verified) | single-host-capture | 0 | per-category (6 low, 6 medium) | NVFP4 | N/A |
