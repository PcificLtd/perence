# exp-025..029 Sanitized Verification Logs (V6 Stage 4 Audit + V7 Compact-K & Final Verification)

## exp-025: Stage 4 Independent Live Verification of V6 (`gb10-node-b`, commit `fd61e3e`)
- Verifier: Independent live critic (GPT 6.2 Astra, high reasoning) against byte-identical CUDA release build (`sha256: 4c8df697...454795e`).
- Live throughput (`EcuAdaptive`, reasoning prose):
  - C=1 (128 tok): 104.7 tok/s (repeats: 123.0, 118.2, 114.1 tok/s)
  - C=4 (128 tok): 213.0 agg / 53.27 req_p50 (50.9% of C=1), all-active ITL 17.20 / 18.93 ms (1.10x)
  - C=8 (128 tok): 276.0 agg / 34.90 req_p50 (33.3% of C=1), all-active ITL 25.99 / 29.37 ms (1.13x)
  - C=16 (128 tok): 364.8 agg / 23.89 req_p50 (22.8% of C=1)
  - C=32 (128 tok): 409.5 agg (repeats: 413.1, 409.9), all-active 533-576 events/s
  - C=32 (256 tok): 447.9 agg (repeats: 451.8, 455.2), all-active 536-541 events/s, all-active ITL 59.59 / 63.86 ms (1.07x, repeats 1.08x, 1.07x)
- Visible-answer control (`reasoning_effort="none"`): C=1 80.15 tok/s; C=32 (128 tok) 364.64 tok/s; C=32 (256 tok) 442.06 tok/s.
- Mixed interference (`7x short + 1x 3,499-tok prompt`): short mean gap rose +19.00% and +19.38% (24.42 -> 29.06 ms, 24.39 -> 29.12 ms; <= 20% target); short p99 28 -> 104 ms; long TTFT ~5.04 s.
- Long-context V25 GQA-8 TC attention A/B (`8,193` prompt tokens, `768` output tokens, genuine 4-stream simultaneous overlap):
  - Simultaneous 4-stream interval: 132.3 -> 199.0 events/s (+50.4%; gb10-node-a reversed order: 134.4 -> 196.7 / 200.6 events/s).
  - End-to-end elapsed (including prefill): 85.6 -> 107.2 tok/s (+25.2%).
  - Methodology note: corrects earlier `exp-019` 200-token burst where 4 requests did not overlap simultaneously.
- Real 4-tool workload (generic profile, seed 20261206, 240s timeout):
  - C=1: 4/4 passed, 1.8775 jobs/min, 70.93 out tok/s, TTFT p50/p95 2.36 / 6.26 s, ITL p50/p95 13.64 / 21.98 ms.
  - C=8: 6/8 passed, 2.2541 jobs/min (2.44x archived Wave 9 0.9220), 107.47 out tok/s, 0 timeouts, TTFT 6.46 / 30.52 s, ITL 33.69 / 38.75 ms.
- Health: 46-73 C, 0 thermal slowdown, min MemAvailable 76.86 GiB, 0 OOM kills.
- Surfaced 3 P1s and 2 P2s (all resolved in V7 commit `0ebdcf3`).

## exp-026: V7 Compact-K Sweep (`gb10-node-a`, `plain` vs `spec K = 2, 3, 4, 6, 8`)
- Flags: `--kv-dtype fp8 --swizzle-nvfp4-scales --nvfp4-lm-head --enable-ssd-engram --enable-mtp --mtp-steps 2`; `QWEN4_SCHED_MODE=plain` or `always-spec` with `QWEN4_CONCURRENT_SPEC_MAX_K=2,3,4,6,8`.
- Workload: `256`-tok visible prose (`reasoning_effort="none"`, `T=0.2`) and `384`-tok strict JSON (`T=0.2`) across `C = 1, 4, 8, 16, 32`.
- Prose (`agg tok/s | req_p50 | dec_p50`):
  - C=1:  plain `94.9 | 95.0 | 97.4`; spec_k8 `91.2 | 91.2 | 93.5`
  - C=4:  plain `210.0 | 52.5 | 54.7`; k2 `205.6 | 54.0 | 56.0`; k3 `98.2 | 25.1 | 25.4` (B=12<16 W4A16 cliff!); k4 `177.6 | 45.7 | 47.3`; k6 `167.1 | 45.2 | 45.7`; k8 `154.5 | 42.0 | 43.4`
  - C=8:  plain `273.0 | 34.2 | 35.8`; k2 `244.6 | 31.7 | 32.8`; k3 `254.4 | 34.2 | 35.8`; k4 `254.0 | 34.7 | 36.4`; k6 `237.2 | 31.3 | 32.6`; k8 `217.3 | 28.3 | 29.6`
  - C=16: plain `320.8 | 20.3 | 21.4`; k2 `342.2 | 22.6 | 24.7`; k3 `350.6 | 23.9 | 25.6`; k4 `355.4 | 23.2 | 25.3` (+10.8% vs plain, +15.0% vs k8); k6 `320.6 | 21.7 | 23.4`; k8 `309.1 | 20.3 | 22.3`
  - C=32: plain `435.7 | 14.2 | 15.7`; k2 `444.7 | 14.7 | 16.3`; k3 `450.0 | 15.6 | 17.8` (+13.4% dec vs plain, +19.2% vs k8); k4 `447.5 | 15.3 | 17.3` (+18.5% vs k8); k6 `406.8 | 14.0 | 16.1`; k8 `377.5 | 12.6 | 14.5`
- Strict JSON (`agg tok/s | req_p50 | dec_p50`):
  - C=4:  plain `187.3 | 51.6`; k2 `178.6 | 50.8`; k3 `96.4 | 31.5`; k4 `136.7 | 38.5`; k6 `122.4 | 37.2`; k8 `121.8 | 36.4`
  - C=8:  plain `245.9 | 34.9`; k2 `202.4 | 28.5`; k3 `182.8 | 28.2`; k4 `185.3 | 29.7`; k6 `186.1 | 27.1`; k8 `171.3 | 25.4`
  - C=16: plain `263.8 | 19.0`; k2 `274.1 | 20.5`; k3 `291.4 | 21.4`; k4 `286.2 | 21.0` (+25.0% vs k8); k6 `272.1 | 19.0`; k8 `229.0 | 16.2`
  - C=32: plain `396.3 | 14.3`; k2 `384.6 | 14.0`; k3 `388.6 | 14.0`; k4 `368.6 | 13.0` (+23.6% vs k8); k6 `330.1 | 12.1`; k8 `298.1 | 10.9`
- Verdict: Compact `K = 4` beats `K = 8` at every `C = 4, 8, 16, 32` by +8%..+25% while keeping `C * K >= 16` (avoiding the `B < 16` W4A16 cliff). Promoted as default for `unified_memory && c >= 4` in V7 (`0ebdcf3`); discrete GPUs untouched.

## exp-027: True Steady-State `ncu` Hardware Bandwidth Capture (`gb10-node-b`, commit `fd61e3e`)
- Metrics: `gpu__time_duration.sum`, `lts__t_sectors_lookup_miss.sum` (32 B/sector = external LPDDR5X traffic), `lts__d_sectors_fill_sysmem.sum`, `lts__t_sectors.sum` (total L2), `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`.
- Corrects earlier capture where `C=16/32` sampled 8-row kernels and counted L2 hits.
- Results (`237 GB/s` measured streaming ceiling):
  - C=1 (`v26` W4A4, grid `(8,264,1)` / `(32,264,1)`): `gate_up` 169.6 GB/s L2-miss (71.6%, sysmem 169.4, L2 tot 230.3); `down` 177.0 GB/s L2-miss (74.7%, sysmem 173.7, L2 tot 219.9).
  - C=8 (`v15`/`v16` W4A16, grid `(64,64,1)` / `(256,64,1)`): `gate_up` 141.6 GB/s L2-miss (59.7%, L2 tot 219.0); `down` 67.5 GB/s L2-miss (28.5%, L2 tot 161.7) -- pinpoints `v16` down-projection at C=8 as next non-scheduler kernel opportunity.
  - C=16 (`v26` W4A4, grid `(8,288,1)` / `(32,288,1)`): `gate_up` 184.3 GB/s L2-miss (77.8%, sysmem 183.4, L2 tot 270.3); `down` 203.4 GB/s L2-miss (85.8%, sysmem 194.9, L2 tot 288.5).
  - C=32 (`v26` W4A4, grid `(8,264,1)` / `(32,264,1)`): `gate_up` 150.7 GB/s L2-miss (63.6%, sysmem 150.2, L2 tot 208.2); `down` 160.2 GB/s L2-miss (67.6%, sysmem 155.7, L2 tot 208.3).

## exp-028: V7 Out-of-the-Box Default Live Verification (`gb10-node-a`, commit `0ebdcf3`, Opus 5.5 SHIP)
- Zero scheduler env overrides (`sched_mode="ecu-adaptive"`, default compact `K=4` on GB10 UMA). Ready time: `3,646 ms`.
- Reasoning prose (`256` tok, `T=0.2`):
  - C=1:  131.2 agg / 131.2 req_p50 / 135.5 common ev/s / TTFT p99 61 ms
  - C=4:  211.7 agg / 53.3 req_p50 / 222.1 common ev/s / TTFT p99 240 ms / common ITL 18.1 / 19.8 ms (1.09x) / plain 253, spec 1, switches 2
  - C=8:  287.6 agg / 36.5 req_p50 / 310.4 common ev/s / TTFT p99 525 ms / common ITL 27.6 / 60.9 ms (2.21x) / plain 181, spec 31, switches 8
  - C=16: 405.2 agg / 27.0 req_p50 / 461.3 common ev/s / TTFT p99 1550 ms / plain 24, spec 105, switches 2, k=4
  - C=32: 502.2 agg / 17.2 req_p50 / 621.7 common ev/s / TTFT p99 4125 ms / plain 22, spec 126, switches 2, k=4 (2.36x Wave 9, +18.2% above 425 target!)
- Visible prose (`reasoning_effort="none"`, `256` tok, `T=0.2`):
  - C=1:  99.5 agg / 99.5 req_p50 / 101.9 common ev/s
  - C=4:  204.4 agg / 51.5 req_p50 / 214.1 common ev/s
  - C=8:  271.5 agg / 35.2 req_p50 / 293.9 common ev/s
  - C=16: 369.7 agg / 24.3 req_p50 / 411.4 common ev/s / plain 19, spec 117, switches 2, k=4
  - C=32: 469.2 agg / 16.1 req_p50 / 545.0 common ev/s / plain 64, spec 112, switches 4, k=4
- Live `/debug/ecu` L2 re-pin proof post-concurrent: `l2_persist_releases: 2`, `l2_persist_restores: 2`, `l2_persist_active: true`, `pressure_state: "green"`, `pressure_transitions: 0`, `avail_mib: 81298`, post-concurrent `C=1`: 102.6 and 101.4 tok/s.

## exp-029: V7 Full 4-Tool Real-Traffic Benchmark (`gb10-node-a` & `gb10-node-b`, commit `0ebdcf3`)
- Byte-identical CUDA release binaries on both Sparks (`sha256: f3d44c1f...e79b34e`).
- `gb10-node-a` generic profile (`seed 20261206`, `240s` timeout):
  - C=1: 4/4 passed, 1.71 jobs/min (1.68x Wave 9), 75.8 out tok/s, TTFT 2.37/4.58 s, ITL 14/23 ms, 100% schema/cite/advers, ECU l2_restores=1, pressure_transitions=0.
  - C=4: 5/8 passed, 1.11 jobs/min (2.27x Wave 9), 45.1 out tok/s, 0 timeouts, ITL 19/28 ms, 100% schema/cite/advers.
  - C=8: 5/8 passed, 1.61 jobs/min (1.75x Wave 9), 78.7 out tok/s, 0 timeouts, ITL 23/73 ms, 100% schema/cite/advers.
  - C=8 Perence profile (no session-cache-dir, `QWEN4_ALLOW_LIVE_L1_BAKE=1`): 7/8 passed, 3.43 jobs/min (2.13x V7 generic, 3.73x Wave 9), 106.3 out tok/s, 0 timeouts, ITL 23/47 ms, dec p50 42.9 tok/s.
- `gb10-node-b` generic profile (`seed 20261206`, `240s` timeout):
  - C=16: 15/16 passed (ALL-TIME RECORD!), 3.36 jobs/min (2.95x Wave 9), 153.1 out tok/s (5.82x Wave 9), 0 timeouts, ITL 24/104 ms, 100% schema/cite/advers, ECU active_v25_splits=8, pressure_transitions=0.
  - C=32: 10/32 passed, 1.55 jobs/min (7.38x Wave 9), 37.2 out tok/s (37.2x Wave 9), ITL 27/176 ms, 100% schema/advers, ECU pressure_transitions=0, l2_restores=2.
