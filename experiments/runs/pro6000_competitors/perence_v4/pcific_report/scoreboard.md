# PCIFIC Benchmark Page-1 Fixed-Row Scoreboard

**VERDICT BANNER:** NOT COMPARABLE: perence-pro6000: NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted))

**COMPARABILITY WARNING:** perence-pro6000: NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted))

Coverage: applicable=13, passed=12, failed=1, N/A=4, INVALID=0
Holm-Bonferroni primary family: tested=0/8

| Row ID | Metric | perence-pro6000 (default-neutral) | Verdict / Class |
| :--- | :--- | :--- | :--- |
| `H1_warm_8k_ttft_p50` | H1 Warm 8K Prefix TTFT p50 (ms) | 763.06 (n=20, ok=16) | primary |
| `H1_cold_8k_ttft_p50` | H1 Cold 8K Prefix TTFT p50 (ms) | 911.31 (n=20, ok=18) | primary |
| `H2_cold_boot_ready_ms` | H2 Cold Boot Ready (ms) | N/A (attach mode: no --boot-cmd) | primary |
| `H3_c8_aggregate_goodput_tok_s` | H3 C=8 Wave Aggregate Goodput (tok/s, higher=better) | 820.6 tok/s (waves=3) | primary |
| `H3_c16_aggregate_goodput_tok_s` | H3 C=16 Wave Aggregate Goodput (tok/s, higher=better) | 1086.1 tok/s (waves=3) | primary |
| `H4_c1_1k_prose_tpot_p50` | H4 C=1 1K Prose TPOT p50 (ms) | 1.89 (n=20, ok=20) | primary |
| `H4_c1_1k_json_tpot_p50` | H4 C=1 1K Strict JSON TPOT p50 (ms) | 1.26 (n=20, ok=20) | primary |
| `B2_standard_slo_goodput_req_s` | B2 Standard SLO Wave Goodput (req/s, higher=better) | 1.77 req/s (waves=3) | primary |
| `N128K` | N128K Dedicated 116K Clean-Prose Needle | PASS (3/3) | exploratory |
| `B1_power_cost` | B1 Power & Cost (J/tok & $/1M tok) | 0.47 J/tok total (0.42 above-idle), $0.157/1M tok [GpuNvmlOnly] | exploratory |
| `B3_cancel` | B3 Concurrent Cancel Peer TTFT (ms) | INSUFFICIENT_N (n=2, need >=20, ok=2) | exploratory |
| `B4_isolation` | B4 ZDR & Cross-Tenant Isolation | N/A (neutral lane lacks tenant headers) | exploratory |
| `B5_jain_fairness` | B5 Normalized Jain Fairness (higher=better) | J=0.981 | exploratory |
| `B6_recovery` | B6 Overload Step-Down Recovery Pass Rate | 100.0% recovery pass | exploratory |
| `B7_soak` | B7/S3 Post-Warmup Soak MemAvailable Drift (MiB/hr) | -3197449.17 MiB/hr | exploratory |
| `S1_S5_ecu` | S1-S5 ECU Showcase (Annotation) | N/A (ECU probe disabled on neutral headline lane) | exploratory |
| `W1_W6_realtime` | W1-W6 Realtime WS / Fallback | N/A (non-realtime lane or not run) | exploratory |

## Thermal, Clocks & Throttling Summary

Power Measurement Scope: **On-Device Power (NOT wall power)**

| Engine | Verdict | GPU Temp Mean/Peak (C) | Mem Temp Mean/Peak (C) | CPU Temp Mean/Peak (C) | Room Temp (C) | SM Clock Base/Min/MaxDrop | Mem Clock Mean/Min/Drop | On-Device Power GPU / Total / Limit (W) | Tokens/W (GPU / GPU+SoC On-Device) | Throttled Time (% Active) by Reason | HW Errors (Xid / ECC Corr / Uncorr) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| perence-pro6000 | NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted)) | 47.7 / 55.0 | N/A / N/A | 52.4 / 67.6 [cpu_sensors] | N/A | 2422 MHz / 2295 MHz / 127 MHz (5.2%) | 12481 MHz / 12481 MHz / 0 MHz | 297.7 W / 297.7 W / 600.0 W | 2.13 tok/W / 2.13 tok/W | [VERIFIED] sw_therm=-0.0s (-0.0%), hw_therm=-0.0s (-0.0%), sw_pwr=-0.0s (-0.0%), hw_slow=-0.0s (-0.0%), hw_brake=-0.0s (-0.0%), sync=-0.0s (-0.0%), app_clk=-0.0s (-0.0%), disp_clk=-0.0s (-0.0%), idle=-0.0s (-0.0%) | xid=0 [unavailable / UNVERIFIED (kernel log restricted)], ecc_corr=0, ecc_uncorr=0 |

## Unified Memory, NVMe & CPU Detailed Telemetry Summary

| Engine | Mem Used Peak / Avail Min / Swap Peak (MiB) | Page Faults (Major / Minor) | Hugepages (Anon / Shmem MiB / Used Count) | NVMe Read Mean/Peak (MiB/s) | NVMe QD Peak / Temp Peak (C) | CPU Util Mean/Peak (Busiest Core) | CPU Ctxt/s / IOwait Mean (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| perence-pro6000 | 208464.1 / 1339297.1 / 0.0 | 18 / 201401015 | 2908.0 / 0.0 / 0 | 0.0 / 0.7 | 303 / 44.9 C | 34.6% / 100.0% (cpu13) | 760116/s / 0.01% |

## Runtime Parity Gate & Environment Metadata

| Engine | Parity Gate | Mode | Mismatches | Reasoning Effort | Quantization | Room Temp (C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| perence-pro6000 | SINGLE_HOST_ONLY (not cross-host verified) | single-host-capture | 0 | per-category (6 low, 6 medium) | NVFP4 | N/A |
