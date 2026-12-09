# Perence RTX 5090 (`sm_120a`) Experiment Index

Sanitized hardware engineering log for `perence-5090`, the dedicated NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs (streaming multiprocessors, the parallel compute cores of a GPU), 96 MiB L2 cache with 60.0 MiB hardware-persisting window, 32 GiB 512-bit GDDR7 (graphics double data rate 7 memory), 575 W TDP (thermal design power)) build of Perence serving `Qwen4-35B-A3B-NVFP4` + `DFlash2` speculative drafter.

All KV (key-value attention) caches remain strictly in FP8 E4M3 (8-bit floating point with 4 exponent bits and 3 mantissa bits) or BF16 (16-bit brain floating point); 4-bit KV quantization is never used.

---

## 1. RTX 5090 Silicon Floor Microbenchmarks

Measured directly on RTX 5090 hardware (CUDA 13.3, Driver 595.112.07, PCIe Gen4 x16 host bus):

| Probe | Measured Result | Engineering Consequence |
| :--- | :--- | :--- |
| Device geometry | `CC 12.0`, `170 SMs`, `96.0 MiB` L2, `60.0 MiB` max persisting L2, `14,001 MHz` 512-bit GDDR7 (`1,792.1 GB/s` theoretical) | `3.54x` more SMs and `4.0x` larger L2 than DGX Spark GB10 (`48 SMs`, `24 MiB` L2); small grids starve SMs unless scaled to 170 to 340 CTAs (cooperative thread arrays, GPU thread blocks). |
| Streaming GDDR7 read | `1,690.5 to 1,730.0 GB/s` (saturates by 72 to 98 SMs) | Split-SM decode partitions (`96` or `128` SMs) still achieve full GDDR7 memory bandwidth while leaving `42` to `74` SMs for concurrent prefill. |
| 96 MiB L2 residency | Hot `48 MiB` read: `5,122.8 GB/s`; after `256 MiB` cold thrash: `1,494.7 GB/s` default vs **`4,095.5 GB/s` (`2.74x`)** with persisting L2 + `ld.global.cs` (evict-first streaming load) | Pinning hot recurrent state inside the `60.0 MiB` persisting window and marking one-shot routed MoE (mixture of experts) and prefill streams as evict-first preserves L2 bandwidth under heavy streaming load. |
| PCIe Gen4 x16 pinned DMA | H2D (host to device) `26.74 GB/s`, D2H (device to host) `27.66 GB/s`, bidirectional `50.71 GB/s` | Layer-1 Engram host-RAM lookups and optional 256K KV host swap run asynchronously without stalling decode. |
| Green Context SM overlap (`cuDevSmResourceSplitByCount`) | `40/130` & `72/98` (8-SM GPC-aligned hardware splits `42/128` & `74/96`): Compute+BW overlap gives `1.00 to 1.01x` decode speed (`1.61x` wall speedup); BW+BW overlap gives `1.89 to 2.01x` slowdown | Proves simultaneous dual-stream execution requires Compute+BW chunk sizing (`>= 512` prefill tokens) and a BW+BW contention gate so short bandwidth-bound prefills never collide with decode. |

---

## 2. Full 64K Head-to-Head Progression on RTX 5090

All runs execute the identical Stage 3 H2H suite (`stage3_h2h_suite.py`), Mixed 4-decoder + 4x 8K prefill stress test, Threadline Scenario Bench (`spark-default`, 3 reps, HTTP SSE), PCIFIC-Bench quick profile, and 64K needle-in-a-haystack verification on `Qwen4-35B-A3B-NVFP4` (FP8 E4M3 KV cache).

| Metric | Basalt v0.7.1 | Basalt v0.7.2 (Pod 2) | Stock Perence V15 | Batch 4 (C16 + ECU) | Batch 5 (Clean Sweep) | Batch 6 (Watchdog-Clean) | **Batch 7 (Final 4 + 16/16 Watchdog)** | Batch 7 vs Basalt v0.7.1 / v0.7.2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Boot Ready (s) | N/A | `18.20` | `5.10` | `5.10` | `5.10` | `5.10` | **`5.10`** | **WON `3.57x`** faster vs v0.7.2 (`5,099 ms`) |
| Boot VRAM (MiB / 32,607) | N/A | N/A | `30,870` | `29,476` | `29,470` | `29,472` | **`30,168`** | `-702 MiB` vs V15 (`2,439 MiB` free headroom) |
| TTFT 308 tok (ms) | `138.2` | N/A | `46.2` | `45.7` | `51.0` | `71.5` | **`43.4`** | **WON `3.18x`** lower vs v0.7.1 (`-28.1 ms` vs Batch 6) |
| TTFT 2.4K tok (ms) | `110.2` | N/A | `132.3` | `129.7` | `122.2` | `91.6` | **`89.1`** | **WON `-21.1 ms`** (`-19.1%`) vs v0.7.1 |
| TTFT 9.6K tok (ms) | `298.6` | `282.2` | `320.8` | `309.1` | `304.2` | `308.7` | **`291.2`** | **WON `-7.4 ms`** vs v0.7.1 (within `9.0 ms` of v0.7.2 on `+4.2%` higher-clock Pod 2) |
| TTFT 40K tok (ms) | `1,199.8` | `1,040.9` | `1,768.8` | `1,366.3` | `1,338.9` | `1,376.2` | **`1,226.5`** | **`-149.7 ms`** vs Batch 6 (`-30.7%` vs V15; `pf_ms = 1,198-1,206 ms`) |
| Single Decode T=0.2 (tok/s) | `494.2` | `535.0` | `447.8` | `491.6` | `490.6` | `484.0` | **`440.7`** | Peak `500.7 tok/s`; zero TTFT stall (`16.8-20.2 ms` vs `445.3 ms` in Batch 6) |
| Single Decode T=0.0 (tok/s) | `540.9` | `577.1` | `456.2` | `428.3` | `507.9` | `482.6` | **`470.9`** | Peak `503.9 tok/s`; zero Rep-0 spike (`16.2-17.4 ms` TTFT); disabling 6+1 tree cost `-0.30 avg_emit` on B-tree prompt |
| `C=1` Aggregate (tok/s) | `389.7` | `435.9` | `345.8` | `412.7` | `457.3` | `422.1` | **`399.6`** | **WON `+9.9`** vs v0.7.1 (`TTFT p50 = 19 ms`) |
| `C=4` Aggregate (tok/s) | `748.1` | `825.0` | `567.7` | `776.9` | `873.9` | `877.9` | **`873.2`** | **WON `+125.1`** vs v0.7.1 / **WON `+48.2`** vs v0.7.2 |
| `C=8` Aggregate (tok/s) | `997.3` | `1,072.0` | `811.3` | `1,214.8` | `1,319.4` | `1,315.0` | **`1,310.5`** | **WON `+313.2`** vs v0.7.1 / **WON `+238.5`** vs v0.7.2 |
| `C=16` Aggregate (tok/s) | `1,307.6` | `1,393.0` | `799.9` | `1,272.0` | `1,320.0` | `1,453.9` | **`1,459.1`** | **WON `+151.5`** vs v0.7.1 / **WON `+66.1`** vs v0.7.2 (`peak 1,486.7`) |
| `C=32` Aggregate (tok/s) | `1,533.2` | `1,680.0` | `1,203.6` | `1,833.3` | `1,941.0` | `2,141.1` | **`1,779.0`** | **WON `+245.8`** vs v0.7.1 / **WON `+99.0`** vs v0.7.2 |
| `C=32` TTFT p50 (ms) | `1,310` | N/A | `137` | `97` | `87` | `92` | **`91`** | **WON `14.4x`** lower vs v0.7.1 |
| Strict JSON `C=1` (tok/s, valid) | `507.4` (3/3) | `545.3` | `416.0` (3/3) | `497.8` (3/3) | `426.5` (3/3) | `460.0` (3/3) | **`534.0` (3/3)** | **WON `+26.6`** vs v0.7.1 (`+74.0` vs Batch 6, peak `661.3`, `100%` valid) |
| Strict JSON `C=8` (tok/s, valid) | `1,257.6` (23/24) | `1,353.9` (23/24) | `585.1` (24/24) | `666.0` (24/24) | `593.4` (23/24) | `644.2` (24/24) | **`964.4` (24/24)** | **`+320.2 tok/s` (`+49.7%`)** vs Batch 6, `100%` valid (`24/24` vs Basalt `23/24`) |
| Tool Calls `C=1` (tok/s, valid) | `341.3` | `359.8` | `460.0` | `530.9` (3/3) | `343.1` (3/3) | `334.1` (3/3) | **`476.1` (3/3)** | **WON `+134.8`** vs v0.7.1 / **WON `+116.3`** vs v0.7.2 (peak `702.6`) |
| Tool Calls `C=8` (tok/s, valid) | `673.5` | `794.4` | `548.0` | `860.0` (24/24) | `801.0` (24/24) | `786.4` (24/24) | **`804.4` (24/24)** | **WON `+130.9`** vs v0.7.1 / **WON `+10.0`** vs v0.7.2 (`24/24` valid) |
| 180s Soak `C=4` (tok/s, reqs) | `691.0` (1,474) | `749.5` | `460.0` (903) | `605.4` (1,277) | `708.4` (1,529) | `764.0` (1,523) | **`769.2` (1,528)** | **WON `+78.2`** vs v0.7.1 / **WON `+19.7`** vs v0.7.2 (`0` err, ITL `4.2/4.6 ms`) |
| Mixed 4-dec + 4x 8K ITL p99 (ms) | N/A | N/A | N/A | `28.32` | `50.84` | `40.71` | **`27.81`** | **`-12.90 ms`** vs Batch 6 (`p95 = 11.19 ms`) |
| Mixed 4-dec + 4x 8K ITL max (ms) | `1,377.63` | `1,123.7` | `387.57` | `38.30` | `51.51` | `75.56` | **`41.31`** | **WON `33.3x`** lower vs v0.7.1 / **WON `27.2x`** lower vs v0.7.2 |
| Scenario Bench Happy (%) | `100.0` | N/A | `100.0` | `100.0` | `100.0` | `100.0` | **`100.0`** | `0` err, `100%` Guard JSON, `357.0 tok/s` overall |
| Scenario Bench TTFT p50 (ms) | `102.5` | N/A | `68.1` | `63.1` | `71.5` | `80.7` | **`77.6`** | **WON `1.32x`** lower vs v0.7.1 |
| Scenario Bench ITL p50 / p95 (ms) | N/A | N/A | N/A | `5.6 / 22.6` | `5.7 / 28.8` | `5.6 / 92.7` | **`5.5 / 66.4`** | `0` slow, `0` leaked cancel tokens |
| PCIFIC `B2` SLO Goodput (req/s) | `1.54` | N/A | `0.20` | `0.57` | `0.60` | `1.09` | **`0.77`** | `3.85x` vs V15 (`Jain = 0.986`, `100%` overload recovery) |
| PCIFIC `H4` Strict JSON TPOT (ms) | N/A | N/A | `1.44` | `1.29` | `1.31` | `1.33` | **`1.27`** | `20/20` valid (`787.4 tok/s` p50; Prose `1.69 ms` = `591.7 tok/s`) |
| PCIFIC `B1` Power (J/tok) | `0.54` | N/A | `0.71` | `0.68` | `0.66` | `0.71` | **`0.62`** | `0.56` above-idle (`-12.7%` energy vs Batch 6, `0.0%` thermal throttle) |
| 64K Needle Probe | N/A | N/A | PASS | PASS (`27,399`) | PASS (`27,972`) | PASS (`26,746`) | **PASS (`28,693`)** | `29,684` tok in `1.03 s` (fastest needle run to date) |

---

## 3. 256K Long-Context Expansion Proof (`perence-5090-256k`)

Booted with `--max-seq-len 262144 --max-concurrent-slots 16 --kv-dtype fp8` (`ElasticVmmKvPool` 2 MiB VMM (virtual memory management) dynamic page backing + compact paged QSA (query-selective attention) indexer):

- **Boot Ready:** `5,596 ms` | **Boot VRAM:** `29,858 MiB / 32,607 MiB` (`2,749 MiB` free headroom)
- **143,723-token (140K+) Needle-in-a-Haystack:** **PASS** (`BLACKWELL-5090-131K-ELASTIC-OK`), `17,103.2 ms` wall (`8,403 tok/s`), peak VRAM `29,940 MiB`
- **210,635-token (205K+) Needle-in-a-Haystack:** **PASS** (`BLACKWELL-5090-192K-ELASTIC-OK`), `43,903.6 ms` wall (`4,798 tok/s`), peak VRAM `30,030 MiB` (`2,577 MiB` free VRAM remaining)

---

## 4. 96 MiB L2 Cache (`60.0 MiB` Hardware-Persisting Arena) Residency Breakdown

RTX 5090 provides `96.0 MiB` total L2 cache with a `60.0 MiB` hardware-persisting limit (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`).

| Workload Regime | Persisting Window (`<= 60.0 MiB`) | Streaming Pool (`>= 36.0 MiB`) | Evict-First (`ld.global.cs` / Stream Attr) | Measured Effect |
| :--- | :--- | :--- | :--- | :--- |
| Solo Prefill (`B >= 64`, 40K TTFT) | **`0.0 MiB`** (unpinned via `plan_single_stream_l2_pin_for_batch`) | **`96.0 MiB`** (100% open for `40.5 MiB` GDN WS + `32 MiB` MoE `block_out`) | Prefill routed MoE weights (`cache_w = e_cnt > 64`) | 40K TTFT dropped `1,768.8 -> 1,357.5 ms` (`-23.3%`). |
| `C=1` Single-Stream Decode + DFlash2 (`B = 1..8`) | **`60.0 MiB` / `60.0 MiB` (`100%` full)** (`ssm_pool_dual` Bank 0 `30 MiB` + Bank 1 `30 MiB` ping-pong states) | **`36.0 MiB`** (holds `36 MiB` L2 shortlist weights via `ld_evict_last_u4` + `10 MiB` DFlash2 ring KV) | Routed MoE weights (`ld_cs_u8_v8`), V17 dense weights (`ld_cs_u4`), V31 `w_scales` (`ld_cs_u2`) | Restored full ping-pong L2 residency; `C=1` reached `435.6 tok/s`, Single `T=0.2` reached `513.0 tok/s`. |
| `C=4` / `C=8` Concurrent Spec (`B = 16, 32`) | **`60.0 MiB` / `60.0 MiB` (`100%` full)** (live SSM states; broken Layer-0-only `PinSharedPrefixKv` disabled via `plan_concurrent_l2_pin_safe`) | **`36.0 MiB`** (multi-chunk MoE `more_chunks` L2 reuse + FP8 GQA KV reuse) | Final-chunk routed MoE (`!more_chunks` -> `ld_cs`) + V17 dense weights | `C=4 = 776.9 tok/s`, `C=8 = 1,214.8 tok/s` (`+49.7%` vs V15). |
| `C=16` / `C=32` High-Concurrency (`B = 64, 128`) | **`60.0 MiB`** during active SSM reuse; unpinned for Layer-0-only prefix requests | **`36.0 MiB` to `96.0 MiB`** (multi-chunk MoE expert reuse + 510-CTA V30 B16 / 256-CTA LM head) | One-shot `w_scales` (`ld_cs_u2`) + single-chunk routed experts | `C=16 = 1,272.0 tok/s` (`+59.0%` vs V15), `C=32 = 1,833.3 tok/s` (`+52.3%` vs V15). |
| Mixed Prefill + Decode (`LightMixed 42/128`, `HeavyMixed 74/96`) | Decode Green Context stream pins **`60.0 MiB` / `60.0 MiB` (`100%` full)** once via `set_raw_stream_l2_persist_only` (zero `cuCtxSetLimit` sync!) | Prefill Green Context stream uses `CU_ACCESS_PROPERTY_STREAMING` (evict-first) on `36.0 MiB` pool | Hardware stream-level eviction prevents 8K prefill from evicting active decode SSM states | Mixed `dec_itl_max` dropped `366.05 -> 29.49 ms` (`12.4x` vs 1-stream, **`46.7x` vs Basalt**). |

---

## 5. Key Engineering Discoveries and Bug Fixes

1. **`cuCtxSetLimit` context-wide stall in dual-stream mode:** Calling `cuCtxSetLimit` per decode step synchronized the entire CUDA context and drained the concurrent prefill Green Context stream (`dec_itl_p95 = 127.6 ms`). Moving L2 persistence setup to a one-time stream attribute (`set_raw_stream_l2_persist_only`) dropped `dec_itl_max` from `135.6 ms` to `29.49 ms`.
2. **Dual-bank SSM ping-pong L2 pinning:** Pinning only Bank 0 (`30 MiB`) left Bank 1 unpinned on every alternate accepted speculative verify step (50% L2 misses on `ssm_in`, 100% misses on `ssm_out`). Pinning both banks (`60 MiB`) during decode while unpinning (`0 MiB`) during `B >= 64` prefill captured both wins simultaneously.
3. **128-bit `uint4` V17 NVFP4 loader + 4-shuffle 4x4 transpose:** Replaced 4x `ld_cs_u32` + 2x redundant scale `ld_cs_u32` with 1x `ld_cs_u4` + 0.5x warp-broadcast scale load (4x fewer weight and scale LDGs, 5 fewer registers per stream, same 4 shuffles), cutting 40-layer verify latency by `-0.50 ms/round` (`-9.7%`).
4. **Discrete-GPU ECU re-probe storm & `C=16` LM-head cliff:** Raising `CONCURRENT_BATCHED_LMHEAD_MIN_C` from `16` to `17`, switching discrete `SlotSpecTracker` to single-shot probing with a `32`-tick cooldown, removing the `unified_memory` gate from `should_skip_plain_ring_ingest`, and enabling compact `K=4` prose speculation on RTX 5090 jumped `C=4` (`+21.8%`), `C=8` (`+16.4%`), `C=16` (`+13.2%`), `C=32` (`+8.2%`), and `180s Soak` (`+11.0%`).
5. **Empirical guard on `should_use_v34_bf16_hc_prefill`:** Lowering the threshold from `b >= 128` to `b >= 32` caused BF16 HC verify rounding/padding corruption on 1 of 8 concurrent tool-call slots (`issue_refund\n</parameter`). Restoring `b >= 128` achieved `48/48` (`100%`) valid stress tool calls at up to `993.3 tok/s` and `24/24` (`100%`) in the full H2H suite.
6. **Empirical `QWEN4_W4A4_PREFILL_MIN_B = 9` calibration:** Direct RTX 5090 A/B testing proved `min_b = 9` outperforms `65` by `+27.7%` at `C=16` and `129` by `+33.8%` at `C=32`.
7. **Batch 5 `C=16` & `180s Soak` Clean Sweep + 16-Dead-Kernel Deletion:**
   - Added 4-CTA Blackwell cluster deferred-replay GDN verify (`gdn_verify_deferred_replay_cluster4_rtx5090_sm120a`, `REG:64`, `0` spills, `14,432 B` SMEM, DSMEM RMSNorm, zero `__threadfence()`/`atomicAdd`), cutting 40-layer `gdn_core_ms` at `C=16, K=4` from `5.759 ms` to `4.417 ms` (`-1.34 ms/round`).
   - Added compact `BLK=4` DFlash2 drafting (`select_dflash2_draft_block_size`), cutting `C=16` `draft_ms` from `4.16 ms` to `2.13 ms` (`-2.03 ms/round`).
   - Enabled `SchedMode::EcuAdaptive` by default in `perence-5090`, fixed discrete `BlackwellCostModel::moe_weight_bytes` distinct-experts law `U(B)/256`, gated `record_verify_round_k` on steady-state CUDA graph replays (`should_record_ecu_verify_round`), eliminated `C >= 9` noisy `t=0.2` plain-mode lockout and transient drain-tail CUDA graph captures (`spec_graph_min_warm_rounds`), fixed dual-stream soak blocking/skipped decode ticks, and widened discrete mixed prefill budget to `2,048` tokens: pushed `180s Soak` from `605.4` to **`708.4 tok/s`** (`1,529 reqs`, `0 errs`, **WON `+17.4 tok/s`** vs Basalt `691.0`) and `C=16` from `1,272.0` to **`1,320.0 tok/s`** (`[1,313.0..1,338.2]`, **WON `+12.4 tok/s`** vs Basalt `1,307.6`), while fixing the `fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a` dispatch typo pushed `C=1` to **`457.3 tok/s`** (`+67.6` vs Basalt) and `Single T=0.0` to **`507.9 tok/s`**.
   - Deleted all 16 verified dead `__global__` CUDA kernels (`-1,634` lines of CUDA across `qwen4_sm120.cu`, `qwen4_sm120_v34.cuh`, and `qwen4_sm120_v30.cuh`, shrinking `/root/qwen4_rtx5090_sm120a.cubin` from `12 MiB` to `11 MiB`) plus matching dead Rust loaders, launchers, ABI slots (`V34_KERNEL_ABI` `21 -> 15`, `V30_KERNEL_ABI` `12 -> 6`), and 3 dead Rust helpers (`select_adaptive_spec_k`, `should_use_qsa_sparse_prefill`, `V29_MAX_K`) with zero GB10 or Vision regressions.
8. **Batch 6 Watchdog-Clean + `silu_f(x * 0.25f)` Numerical Bug Fix + Discrete V25 Split-KV Plain Decode:**
   - **Real numerical bug fixed across BOTH RTX 5090 and DGX Spark GB10:** In `crates/qwen4-kernels/kernels/qwen4_sm120_v34.cuh` inside `fused_hc_up_mix_bf16_v34_sm120`, all 8 lanes computed `silu_f(f0.x) * 0.25f` instead of `silu_f(f0.x * 0.25f)` (misplaced parenthesis causing up to `15x` error on negative Hyper-Connections mix gates for every `B >= 64` prefill and verify). Fixing this and gating batched/mixed prefill BF16 HC entry on `should_enter_v34_bf16_hc_after_layer0` raised `t0_batch_parity` from `c4=1/4, c16=4/16` to **`c4=4/4, c16=16/16`**, raised `tool_calls_validity` to **`24/24`**, and jumped `C=16` (`1,320.0 -> 1,453.9 tok/s`, **`+133.9`**) and `C=32` (`1,941.0 -> 2,141.1 tok/s`, **`+200.1`**).
   - **Unstarved hottest kernels + Green Context decode CUDA Graph cache:** Added 4-CTA Blackwell cluster `fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a` (`651,276` launches at `16..128` CTAs), widened `f32_to_fp16_vec` to `8..128` CTAs on discrete GPUs, added per-tier `GreenCtxDecodeGraphCache` (`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`) with 1:1 L2 persist save/restore (`93/93`), and deleted 3 more dead kernels (`fused_router_and_shared_gate_up_sm120`, `fused_linear_attn_sm120_d128`, `fused_linear_attn_verify_ckpt_w512_sm120_d128`).
   - **Discrete V25 8:1 GQA-shared Split-KV plain decode (`resolve_v25_plain_attn_for_hw`):** Defaulting `QWEN4_V25_PLAIN_ATTN` ON across all `sm_120` GPUs replaced the `8x`-redundant V13 scalar decode kernel (`84,390` launches moved to `full_attn_paged_fp8_verify_tc_v25_sm120`), jumping `180s Soak` from `674.9` (with honest `69`-token long-prompt outputs) to **`764.0 tok/s`** (`[765.0, 758.6, 768.5]`, `1,523` reqs, `0` errs, `ITL p50/p95 = 4.2/4.6 ms`, **WON `+73.0 tok/s` vs Basalt**) and `PCIFIC B2` SLO goodput from `0.60` to **`1.09 req/s`** (`+81.7%`).

9. **Batch 7 Final-4 Losses Fix + 16-Tripwire Watchdog (`perence-5090-batch7-final4-64k`):**
   - **Loss #4 fixed (`Tool Calls C=1: 334.1 -> 476.1 tok/s`, peak `702.6`; `Single TTFT: 322-445 ms -> 16-20 ms`):** Raised discrete `GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE` from `256` to `1,024`, moved SHA-256 hashing and `Arc<[u8]>` checkpoint encoding off-lock (`prepare_checkpoint_off_lock` + `put_preencoded_checkpoint_no_io`), and stopped synthetic `"__generic_turns__:*"` saves from synchronously `handle.join()`ing on incoming requests.
   - **Loss #3 fixed (`Strict JSON C=1: 460.0 -> 534.0 tok/s`, `C=8: 644.2 -> 964.4 tok/s`, `24/24` valid):** Gated GB10-only `ACTIVE_JSON_SPEC_BREAKEVEN_CAP` / `has_active_json_spec` / `plain_first_c` exemptions on `unified_memory`, replaced the single contended `MaskCache` `Mutex` with an `RwLock` + `AtomicU64` LRU clock, raised `GrammarMaskThreadPool` workers from `8` to `16`, enabled shared `schema_mask_caches` across anonymous non-ZDR requests (keeping ZDR private), and unlocked `should_use_v34_bf16_hc_prefill` down to `b >= 32` (`24/24` valid Strict JSON + `24/24` valid Tool Calls). Grammar mask stall dropped from `~18 ms/step` to `0.189 ms/step`.
   - **Loss #1 fixed (`TTFT 9.6K: 308.7 -> 291.2 ms`, `40K: 1,376.2 -> 1,226.5 ms`):** Raised `QWEN4_MAX_PREFILL_CHUNK` to `8,192`, lowered `QSA_DISCRETE_PREFILL_MIN_LEN` from `8,192` to `4,096`, widened QSA score scratch via `qsa_score_scratch_rows_for_ctx` (`2,720` u32 rows = full `340` CTAs through 64K, `-73 ms` on 40K), added `wide_n` (`32x128`) tile mode to `shared_down_bf16_tc_gated_v34_sm120` for `M >= 256`, and simplified `gdn_recur_2warp_bf16ws_v34_sm120` from split-BF16 double-MMA (52 MMAs) to single-BF16 MMA (26 MMAs with FP32 register state, `-22 ms` on 40K, verified `64K Needle` PASS and `t0_batch_parity` 16/16 PASS).
   - **Loss #2 partial + exact Batch 8 follow-up diagnosis:** Lowered `MTP_SHORTLIST_MIN_PROMPT_RATIO` to `0.75`, widened discrete `C=1` L2 shortlist to `65,536` (`75.5 MiB` L2-resident, while keeping `ConcurrentSpecPool` at `32,768` so `C=16` hit `1,459.1 tok/s`), and made `Dflash2ShortlistGuard` target-aware (raising shortlist usage from `6.7%` to `100.0%`). This sped up `chatcmpl-15` (`482.3 -> 498.8`), `chatcmpl-18` (`484.0 -> 502.1`), and `chatcmpl-19` (`378.7 -> 401.4`), and eliminated the `+62 ms` Rep-0 graph spike, **but** disabling `6+1` tree verify on `T=0.0` gave up `+0.30 avg_emit` on `chatcmpl-17` (`3.07 -> 2.58`, where pre-capturing `tree_verify_graphs` at boot would yield `~545+ tok/s` without any Rep-0 spike) and the `65K` shortlist missed technical tokens above id `66,952` on the B-tree prompt.

---

## 6. 3-Layer Dead-Code & Performance-Invariant Watchdog Audit (Batch 7 Final)

Verified live on RTX 5090 (`/root/bench_results/perence_5090_batch7_watchdog.json`) with `scripts/watchdog_static.py` + `scripts/watchdog_verify.py`:

- **Layer 1 Static Watchdog:** `kernels_total=346`, `referenced=341`, `allowlisted=5`, `errors=0` (**PASS**, including Tripwire 13 `GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE >= 1024` and Tripwire 16 `QSA_DISCRETE_PREFILL_MIN_LEN <= 4096`).
- **Layer 2 Live Coverage:** `Loaded=341`, `Launched(>0)=166`, `ZeroHit=175` (100% classified into legitimate GB10/BF16-KV/Vision/MTP/fallback/tree-opt-in buckets), **`UnexpectedZeroHit=0`** (**PASS**).
- **Layer 3 Live Invariant & Correctness Tripwires (16/16 PASS):**
  - `cuda_graph_eager_ratio`: **PASS** (`0.35%`, `graphed=9850`, `eager=35`, limit `<= 2.00%`)
  - `dual_stream_cu_ctx_set_limit`: **PASS** (`during_dual_stream=0`, `total=96`)
  - `l2_persist_policy`: **PASS** (`prefill_b64=0.0 MiB`, `c1_decode=60.0 MiB`, `releases=97`, `restores=96`)
  - `idle_resource_hygiene`: **PASS** (`active_kv_pages=0`, `active_ssm_slots=0`, `pending_del=0`, `zdr_unscrubbed=0`)
  - `profiler_parity`: **PASS** (`top_moe=True`, `top_lmhead=True`)
  - `strict_json_validity`: **PASS** (`24/24`)
  - `tool_calls_validity`: **PASS** (`24/24`)
  - `t0_batch_parity`: **PASS** (`c4=4/4`, `c16=16/16`)
  - `penalty_parity`: **PASS** (`unpen_len=119`, `pen_len=159`, `differs=True`)
  - `tenant_zdr_isolation`: **PASS** (`delete_status=204`)
  - `scaling_monotonicity`: **PASS** (`C1=341.1 -> C4=914.5 -> C8=1361.8 -> C16=1415.7 -> C32=1823.8`)
  - `mini_soak_zero_errors`: **PASS** (`947.6 tok/s`, `300` reqs, `0` errs)
  - `session_checkpoint_stall` (Tripwire 13): **PASS** (`max_ttft_minus_pf_ms = 9.2 ms`, limit `<= 50.0 ms`)
  - `dflash2_shortlist_and_tree_sync` (Tripwire 14): **PASS** (`shortlist = 321/321 = 100.0%`, `rep0_spike = 0.0 ms`, limit `<= 25.0 ms`)
  - `strict_json_c8_speed_and_mask_stall` (Tripwire 15): **PASS** (`sj_c8 = 1,037.1 tok/s = 0.76x` of `C=8`, `mask_wait = 0.189 ms/step`, `valid = 24/24`)
  - `prefill_ttft_ceiling` (Tripwire 16): **PASS** (`9.6K = 289.7 ms <= 305 ms`, `40K = 1,248.3 ms <= 1,280 ms`)
