# PCIFIC Benchmark Page-1 Fixed-Row Scoreboard

**VERDICT BANNER:** NOT COMPARABLE: sglang-qwen4-rtx5090: NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted))

**COMPARABILITY WARNING:** sglang-qwen4-rtx5090: NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted))

Coverage: applicable=11, passed=10, failed=1, N/A=6, INVALID=0
Holm-Bonferroni primary family: tested=0/8

| Row ID | Metric | sglang-qwen4-rtx5090 (default-neutral) | Verdict / Class |
| :--- | :--- | :--- | :--- |
| `H1_warm_8k_ttft_p50` | H1 Warm 8K Prefix TTFT p50 (ms) | 1480.13 (n=20, ok=14) | primary |
| `H1_cold_8k_ttft_p50` | H1 Cold 8K Prefix TTFT p50 (ms) | 1216.91 (n=20, ok=19) | primary |
| `H2_cold_boot_ready_ms` | H2 Cold Boot Ready (ms) | N/A (not run in profile) | primary |
| `H3_c8_aggregate_goodput_tok_s` | H3 C=8 Wave Aggregate Goodput (tok/s, higher=better) | 931.2 tok/s (waves=3) | primary |
| `H3_c16_aggregate_goodput_tok_s` | H3 C=16 Wave Aggregate Goodput (tok/s, higher=better) | 1314.5 tok/s (waves=3) | primary |
| `H4_c1_1k_prose_tpot_p50` | H4 C=1 1K Prose TPOT p50 (ms) | 2.57 (n=20, ok=16) | primary |
| `H4_c1_1k_json_tpot_p50` | H4 C=1 1K Strict JSON TPOT p50 (ms) | 2.22 (n=20, ok=20) | primary |
| `B2_standard_slo_goodput_req_s` | B2 Standard SLO Wave Goodput (req/s, higher=better) | 1.34 req/s (waves=3) | primary |
| `N128K` | N128K Dedicated 116K Clean-Prose Needle | N/A (not run in profile) | exploratory |
| `B1_power_cost` | B1 Power & Cost (J/tok & $/1M tok) | 0.73 J/tok total (0.67 above-idle), $0.197/1M tok [GpuNvmlOnly] | exploratory |
| `B3_cancel` | B3 Concurrent Cancel Peer TTFT (ms) | INSUFFICIENT_N (n=2, need >=20, ok=2) | exploratory |
| `B4_isolation` | B4 ZDR & Cross-Tenant Isolation | N/A (neutral lane lacks tenant headers) | exploratory |
| `B5_jain_fairness` | B5 Normalized Jain Fairness (higher=better) | J=0.989 | exploratory |
| `B6_recovery` | B6 Overload Step-Down Recovery Pass Rate | 100.0% recovery pass | exploratory |
| `B7_soak` | B7/S3 Post-Warmup Soak MemAvailable Drift (MiB/hr) | N/A (non-Linux or not run) | exploratory |
| `S1_S5_ecu` | S1-S5 ECU Showcase (Annotation) | N/A (ECU probe disabled on neutral headline lane) | exploratory |
| `W1_W6_realtime` | W1-W6 Realtime WS / Fallback | N/A (non-realtime lane or not run) | exploratory |

## Thermal, Clocks & Throttling Summary

Power Measurement Scope: **On-Device Power (NOT wall power)**

| Engine | Verdict | GPU Temp Mean/Peak (C) | Mem Temp Mean/Peak (C) | CPU Temp Mean/Peak (C) | Room Temp (C) | SM Clock Base/Min/MaxDrop | Mem Clock Mean/Min/Drop | On-Device Power GPU / Total / Limit (W) | Tokens/W (GPU / GPU+SoC On-Device) | Throttled Time (% Active) by Reason | HW Errors (Xid / ECC Corr / Uncorr) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| sglang-qwen4-rtx5090 | NOT COMPARABLE (Xid status UNVERIFIED (kernel log restricted)) | 50.1 / 57.0 | N/A / N/A | 47.9 / 61.6 [cpu_sensors] | N/A | 2992 MHz / 2460 MHz / 532 MHz (17.8%) | 13801 MHz / 13801 MHz / 0 MHz | 386.3 W / 386.3 W / 600.0 W | 1.37 tok/W / 1.37 tok/W | [VERIFIED] sw_therm=-0.0s (-0.0%), hw_therm=-0.0s (-0.0%), sw_pwr=10.0s (3.7%), hw_slow=-0.0s (-0.0%), hw_brake=-0.0s (-0.0%), sync=-0.0s (-0.0%), app_clk=-0.0s (-0.0%), disp_clk=-0.0s (-0.0%), idle=-0.0s (-0.0%) | xid=0 [unavailable / UNVERIFIED (kernel log restricted)], ecc_corr=0, ecc_uncorr=0 |

## Unified Memory, NVMe & CPU Detailed Telemetry Summary

| Engine | Mem Used Peak / Avail Min / Swap Peak (MiB) | Page Faults (Major / Minor) | Hugepages (Anon / Shmem MiB / Used Count) | NVMe Read Mean/Peak (MiB/s) | NVMe QD Peak / Temp Peak (C) | CPU Util Mean/Peak (Busiest Core) | CPU Ctxt/s / IOwait Mean (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| sglang-qwen4-rtx5090 | 181641.9 / 333935.6 / 0.0 | 6 / 37668756 | 1214.0 / 0.0 / 0 | 0.0 / 4.5 | 69 / 31.9 C | 6.9% / 100.0% (cpu16) | 82518/s / 0.02% |

## Runtime Parity Gate & Environment Metadata

| Engine | Parity Gate | Mode | Mismatches | Reasoning Effort | Quantization | Room Temp (C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| sglang-qwen4-rtx5090 | SINGLE_HOST_ONLY (not cross-host verified) | single-host-capture | 0 | per-category (6 low, 6 medium) | NVFP4 | N/A |
