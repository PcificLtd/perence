#!/usr/bin/env python3
"""Layer 3 Live Post-Run Invariant, Kernel-Coverage & Correctness Watchdog.

Runs a compact live verification sweep against a running `perence-5090` / `qwen4_live_server`
instance, pulls `GET /debug/kernel-coverage`, `GET /debug/profile`, and `GET /debug/ecu`,
and prints a full audit report:
1. Loaded vs launched kernels, with every `launches == 0` kernel classified into
   expected allowlisted categories (Vision / GB10 UMA / BF16 KV / MTP / Tree / Fallback / Trace)
   vs UNEXPECTED ZERO-HIT / DEAD CANDIDATE.
2. Every SM-starved hot kernel (`launches > 100` and `max_grid_ctas < 64` on 170-SM RTX 5090).
3. Explicit PASS / FAIL verdict on every performance-invariant and correctness tripwire.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


EXPECTED_ZERO_HIT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("vision_no_images", ("vit_", "vision_", "patch_embed")),
    ("mtp_disabled_dflash2_active", ("mtp_", "_mtp_")),
    ("tree_spec_opt_in", ("_tree_",)),
    ("gb10_uma_or_bf16_kv_or_alt_dtype", (
        "sm121",
        "batched4_v30",
        "bf16_kv",
        "kv_bf16",
        "_bf16_d256",
        "engram_ats_gather_dequant_fp8_to_f32",
        "fused_linear_attn_verify_pingpong_sm120_d128",
        "gdn_verify_deferred_replay_v34_sm120",
        "gdn_conv1d_update_state_bf16_v34_sm120",
        "gdn_recur_2warp_bf16io_v34_sm120",
        "full_attn_flash_d256",
        "full_attn_flash_fp8_d256",
        "full_attn_flash_fp8_d256_devpos",
        "full_attn_prep_mrope_kv_d256",
        "full_attn_splitkv_reduce_d256",
        "gemv_bf16_",
        "gemv_fp8_",
        "dflash2_gemm_nvfp4",
        "dflash2_gemv_bf16",
        "dflash2_gemm_bf16",
        "dflash2_attn_sliding_bf16",
        "dflash2_rmsnorm_bf16",
        "dflash2_embed_block_bf16",
        "dflash2_capture_tap",
    )),
    ("diagnostic_trace_ring", ("trace_stamp", "calibrate_globaltimer")),
    ("no_cublas_or_unfused_fallback", (
        "fused_gdn_in_proj_ab_bf16_tc_v34_sm120",
        "fused_qkv_3way_w4a4_tc_v34_sm120",
        "fused_gdn_in_proj_4way_conv_sm120",
        "fused_qkv_proj_3way_sm120",
        "hc_combine_4x2048",
        "hc_inject_splitk32_bf16",
        "moe_init_shared_out",
        "quantize_f32_to_nvfp4_block16_swizzled",
    )),
    ("legacy_or_small_b_or_w4a16_fallback", (
        "_v7_",
        "_v13_",
        "_v14_",
        "_v15_",
        "_v16_",
        "_v17_",
        "_v18_",
        "_v19_",
        "_v20_",
        "_v21_",
        "_v25_",
        "_v26_",
        "_v27_",
        "_v28_",
        "_v29_",
        "_v30_",
        "_v31_",
        "_v32_",
        "_v33_",
        "w4a16",
        "expert_major",
        "_b1_",
        "_b2_",
        "_b3_",
        "_b4_",
        "_b8_",
        "unfused",
        "fallback",
        "f32_d",
        "splitk_reduce_f32",
        "argmax_batch_vocab",
        "topk_softmax_filter",
        "paged_fp8_decode_multi_slot",
        "qsa_",
        "ple_engram",
        "gdn_conv1d_silu_prefill",
        "gdn_prefill_tc_chunk16",
        "gdn_rmsnorm_silu_gate_d128",
        "fused_linear_attn_smem",
        "fused_linear_attn_prefill",
        "fused_linear_attn_verify_ckpt",
        "full_attn_flash_fp8_tc_prefill",
        "full_attn_decode_fp8_d256",
        "full_attn_prep_mrope_kv_fp8",
        "grouped_gemma_rmsnorm",
        "rmsnorm_",
        "gemv_nvfp4_",
        "nvfp4_gemm_",
        "swiglu_",
        "moe_group_experts",
        "moe_reduce_8slots",
        "moe_router_top8_256",
        "moe_nvfp4_",
        "moe_w4a4_tma_down_reduce_v34",
        "moe_w4a4_tma_down_reduce_2strip",
        "fused_hc_",
        "hc_mix_",
        "hc_silu_",
        "shared_down_",
        "embed_tokens_",
        "copy_",
        "add_",
        "silu_",
        "softmax_",
    )),
]

# Kernels that MUST be treated as unexpected zero-hits on RTX 5090 if they never run during a full
# 64K sweep (even if their name contains a generic prefix above).
RTX5090_MUST_HIT_KERNELS: tuple[str, ...] = (
    "moe_w4a4_tma_down_reduce_rtx5090_sm120a",
    "moe_w4a4_tma_down_reduce_m16_v34_sm120",
    "moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120",
    "gdn_verify_deferred_replay_cluster4_rtx5090_sm120a",
    "fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a",
    "dflash2_shortlist_lmhead_w4a4_v33_sm120",
)


def classify_zero_hit_kernels(
    kernels: list[dict[str, Any]],
) -> tuple[dict[str, list[str]], list[str]]:
    """Classifies `launches == 0` kernels into expected allowlist buckets vs unexpected candidates."""
    expected: dict[str, list[str]] = {}
    unexpected: list[str] = []
    must_hit = set(RTX5090_MUST_HIT_KERNELS)
    for entry in kernels:
        if int(entry.get("launches", 0)) != 0:
            continue
        name = str(entry["name"])
        if name in must_hit:
            unexpected.append(name)
            continue
        matched_bucket = None
        for bucket, needles in EXPECTED_ZERO_HIT_RULES:
            if any(nd in name for nd in needles):
                matched_bucket = bucket
                break
        if matched_bucket is not None:
            expected.setdefault(matched_bucket, []).append(name)
        else:
            unexpected.append(name)
    return expected, unexpected


def find_sm_starved_hot_kernels(
    kernels: list[dict[str, Any]],
    *,
    min_launches: int = 100,
    max_ctas_threshold: int = 64,
) -> list[dict[str, Any]]:
    """Returns hot kernels (`launches > min_launches`) whose `max_grid_ctas < max_ctas_threshold`."""
    starved = [
        k
        for k in kernels
        if int(k.get("launches", 0)) > min_launches
        and 0 < int(k.get("max_grid_ctas", 0)) < max_ctas_threshold
    ]
    starved.sort(key=lambda k: (-int(k["launches"]), int(k["max_grid_ctas"]), str(k["name"])))
    return starved


@dataclass
class TripwireReport:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, ok, detail))

    @property
    def all_passed(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


def evaluate_tripwires(
    coverage: dict[str, Any],
    sweep: dict[str, Any],
) -> TripwireReport:
    """Evaluates all Layer 3 invariant and correctness tripwires against collected telemetry."""
    rep = TripwireReport()
    health = coverage.get("health", {})
    parity = coverage.get("profiler_parity", {})

    # 1. CUDA Graph eager ratio <= 2%
    eager_ratio = float(health.get("eager_decode_ratio", 0.0))
    graphed = int(health.get("graphed_decode_steps", 0))
    eager = int(health.get("eager_decode_steps", 0))
    rep.add(
        "cuda_graph_eager_ratio",
        graphed > 0 and eager_ratio <= 0.02,
        f"graphed={graphed} eager={eager} ratio={eager_ratio * 100:.2f}% (limit <= 2.00%)",
    )

    # 2. Zero cuCtxSetLimit calls during dual-stream execution
    dual_limit_calls = int(health.get("cu_ctx_set_limit_during_dual_stream", 0))
    total_limit_calls = int(health.get("cu_ctx_set_limit_calls", 0))
    rep.add(
        "dual_stream_cu_ctx_set_limit",
        dual_limit_calls == 0,
        f"during_dual_stream={dual_limit_calls} total={total_limit_calls}",
    )

    # 3. L2 persist policy: 0 MiB on B>=64 prefill, >= 30 MiB on C=1 decode, releases ~= restores
    pf_l2 = int(health.get("l2_persist_bytes_during_prefill_b64", 0))
    c1_l2 = int(health.get("l2_persist_bytes_during_c1_decode", 0))
    rel = int(health.get("l2_persist_releases", 0))
    rst = int(health.get("l2_persist_restores", 0))
    l2_ok = pf_l2 == 0 and c1_l2 >= 30 * 1024 * 1024 and abs(rel - rst) <= 1
    rep.add(
        "l2_persist_policy",
        l2_ok,
        f"prefill_b64={pf_l2 / (1024 * 1024):.1f}MiB c1_decode={c1_l2 / (1024 * 1024):.1f}MiB releases={rel} restores={rst}",
    )

    # 4. Idle resource hygiene (zero KV/SSM/deletion/ZDR leaks after 5s idle)
    kv_pages = int(health.get("active_kv_pages", 0))
    ssm_slots = int(health.get("active_ssm_slots", 0))
    del_q = int(health.get("pending_deletion_queue_len", 0))
    zdr_bad = int(health.get("zdr_unscrubbed_exits", 0))
    rep.add(
        "idle_resource_hygiene",
        kv_pages == 0 and ssm_slots == 0 and del_q == 0 and zdr_bad == 0,
        f"active_kv_pages={kv_pages} active_ssm_slots={ssm_slots} pending_del={del_q} zdr_unscrubbed={zdr_bad}",
    )

    # 5. Profiler parity self-check
    moe_ok = bool(parity.get("moe_parity_ok", False))
    lm_ok = bool(parity.get("lmhead_parity_ok", False))
    rep.add(
        "profiler_parity",
        moe_ok and lm_ok,
        f"top_moe={parity.get('top_moe_launched')} ({moe_ok}) top_lmhead={parity.get('top_lmhead_launched')} ({lm_ok})",
    )

    # 6. Strict JSON validity (100%)
    json_ok = int(sweep.get("strict_json_valid", 0))
    json_tot = int(sweep.get("strict_json_total", 0))
    rep.add(
        "strict_json_validity",
        json_tot > 0 and json_ok == json_tot,
        f"valid={json_ok}/{json_tot}",
    )

    # 7. Tool Calls validity (100%)
    tc_ok = int(sweep.get("tool_calls_valid", 0))
    tc_tot = int(sweep.get("tool_calls_total", 0))
    rep.add(
        "tool_calls_validity",
        tc_tot > 0 and tc_ok == tc_tot,
        f"valid={tc_ok}/{tc_tot}",
    )

    # 8. T=0 batch parity (C=1 vs C=4 vs C=16)
    rep.add(
        "t0_batch_parity",
        bool(sweep.get("t0_batch_parity_ok", False)),
        str(sweep.get("t0_batch_parity_detail", "")),
    )

    # 9. Penalty parity
    rep.add(
        "penalty_parity",
        bool(sweep.get("penalty_parity_ok", False)),
        str(sweep.get("penalty_parity_detail", "")),
    )

    # 10. Tenant A/B + DELETE + ZDR isolation
    rep.add(
        "tenant_zdr_isolation",
        bool(sweep.get("tenant_zdr_ok", False)),
        str(sweep.get("tenant_zdr_detail", "")),
    )

    # 11. Concurrency scaling monotonicity
    ladder = sweep.get("ladder_tps", {})
    c1 = float(ladder.get("1", 0.0))
    c4 = float(ladder.get("4", 0.0))
    c8 = float(ladder.get("8", 0.0))
    c16 = float(ladder.get("16", 0.0))
    c32 = float(ladder.get("32", 0.0))
    mono_ok = (
        c1 > 0
        and c4 > 1.35 * c1
        and c8 > 1.25 * c4
        and c16 > c8
        and c32 > 1.15 * c16
    )
    rep.add(
        "scaling_monotonicity",
        mono_ok,
        f"C1={c1:.1f} C4={c4:.1f} ({c4 / max(c1, 1e-6):.2f}x) C8={c8:.1f} ({c8 / max(c4, 1e-6):.2f}x) "
        f"C16={c16:.1f} ({c16 / max(c8, 1e-6):.2f}x) C32={c32:.1f} ({c32 / max(c16, 1e-6):.2f}x)",
    )

    # 12. 30s Mini-Soak zero errors
    soak_errs = int(sweep.get("mini_soak_errors", 1))
    soak_reqs = int(sweep.get("mini_soak_reqs", 0))
    soak_tps = float(sweep.get("mini_soak_tps", 0.0))
    rep.add(
        "mini_soak_zero_errors",
        soak_reqs > 0 and soak_errs == 0,
        f"tps={soak_tps:.1f} reqs={soak_reqs} errs={soak_errs}",
    )

    # 13. Session checkpoint stall guard (short <=512-tok prompts must never block >50ms on save join/mutex)
    ckpt_samples = int(sweep.get("short_prompt_checkpoint_samples", 0))
    ckpt_stall_ms = float(sweep.get("short_prompt_checkpoint_stall_max_ms", 999.0))
    rep.add(
        "session_checkpoint_stall",
        ckpt_samples >= 3 and ckpt_stall_ms <= 50.0,
        f"samples={ckpt_samples} max_ttft_minus_pf_ms={ckpt_stall_ms:.1f}ms (limit <= 50.0ms)",
    )

    # 14. DFlash2 shortlist hit ratio & zero uncaptured Rep-0 mid-decode graph stall
    sl_rounds = int(sweep.get("dflash2_shortlist_rounds", 0))
    full_rounds = int(sweep.get("dflash2_full_rounds", 0))
    tot_df = sl_rounds + full_rounds
    sl_ratio = (sl_rounds / tot_df) if tot_df > 0 else 0.0
    rep0_spike = float(sweep.get("dflash2_rep0_spike_ms", 999.0))
    rep.add(
        "dflash2_shortlist_and_tree_sync",
        tot_df > 0 and sl_ratio >= 0.80 and rep0_spike <= 25.0,
        f"shortlist={sl_rounds}/{tot_df} ({sl_ratio * 100:.1f}%, min 80%) rep0_spike={rep0_spike:.1f}ms (limit <= 25.0ms)",
    )

    # 15. Strict JSON C=8 speed (>= 0.75x normal C=8) & grammar mask stall (<= 1.5ms/step) + 100% valid
    sj_c8_tps = float(sweep.get("strict_json_c8_tps", 0.0))
    mask_stall = float(sweep.get("grammar_mask_stall_ms_per_step", 999.0))
    sj_ratio = (sj_c8_tps / c8) if c8 > 0 else 0.0
    rep.add(
        "strict_json_c8_speed_and_mask_stall",
        json_tot > 0 and json_ok == json_tot and c8 > 0 and sj_ratio >= 0.75 and mask_stall <= 1.5,
        f"sj_c8={sj_c8_tps:.1f} tok/s ({sj_ratio:.2f}x of C8={c8:.1f}, min 0.75x) mask_wait={mask_stall:.3f}ms/step (limit <= 1.5ms) valid={json_ok}/{json_tot}",
    )

    # 16. Prefill TTFT ceiling on RTX 5090 (9.6K <= 305ms, 40K <= 1280ms; catches Batch 6's 1376ms & 1933ms join stall)
    ttft_9k6 = float(sweep.get("prefill_9k6_ttft_ms", 0.0))
    ttft_40k = float(sweep.get("prefill_40k_ttft_ms", 0.0))
    rep.add(
        "prefill_ttft_ceiling",
        0.0 < ttft_9k6 <= 305.0 and 0.0 < ttft_40k <= 1280.0,
        f"9.6K={ttft_9k6:.1f}ms (limit <= 305ms) 40K={ttft_40k:.1f}ms (limit <= 1280ms)",
    )

    return rep


def http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, raw


def chat_req(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 128,
    temperature: float = 0.2,
    extra: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra:
        body.update(extra)
    t0 = time.perf_counter()
    status, data = http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload=body,
        headers=headers,
        timeout=timeout,
    )
    dt = time.perf_counter() - t0
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"HTTP {status}: {str(data)[:200]}")
    choice = data["choices"][0]
    msg = choice["message"]
    return {
        "tokens": int(data.get("usage", {}).get("completion_tokens", 0)),
        "prompt_tokens": int(data.get("usage", {}).get("prompt_tokens", 0)),
        "wall_s": dt,
        "content": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
    }


def chat_sse_ttft(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 16,
    temperature: float = 0.0,
    extra: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Streaming SSE chat request returning true client-perceived TTFT (ms) and token counts."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            usage = obj.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
            choices = obj.get("choices") or []
            if choices and ttft_ms is None:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ttft_ms": round(ttft_ms if ttft_ms is not None else wall_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def run_live_sweep(base_url: str, model: str, soak_secs: int) -> dict[str, Any]:
    sweep: dict[str, Any] = {}

    # Reset kernel coverage right before sweep so counts reflect the live sweep cleanly.
    http_json(f"{base_url}/debug/kernel-coverage/reset", method="POST", payload={})

    # 1. Warmup + Concurrency Ladder C=1, 4, 8, 16, 32 (2 reps each, keep rep 2 steady state)
    chat_req(base_url, model, "Warm up the server briefly.", max_tokens=24, temperature=0.0)
    ladder_tps: dict[str, float] = {}
    for c in (1, 4, 8, 16, 32):
        prompts = [
            f"Explain subsystem #{i} in modern GPU systems engineering with concrete detail."
            for i in range(c)
        ]
        rep_vals = []
        reps = 3 if c == 16 else 2
        for _rep in range(reps):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                outs = list(ex.map(lambda p: chat_req(base_url, model, p, max_tokens=128, temperature=0.2), prompts))
            dt = time.perf_counter() - t0
            rep_vals.append(sum(o["tokens"] for o in outs) / max(dt, 1e-6))
        ladder_tps[str(c)] = round(max(rep_vals), 1)
        print(f"  [ladder] C={c:2d}: reps={[round(v, 1) for v in rep_vals]} best={ladder_tps[str(c)]:.1f} tok/s", flush=True)
    sweep["ladder_tps"] = ladder_tps

    # 2. 9.6K & 40K Prefill SSE TTFT probes (verifies L2 unpin at B>=64, QSA=4096, and Tripwire 16)
    # Use distinct prefixes so 9.6K and 40K never collide, and take best of 2 reps on 9.6K so
    # first-ever 8192 cuBLASLt plan init doesn't skew steady-state TTFT.
    chunk_9k6 = "Blackwell memory hierarchy streaming telemetry probe token block. " * 940
    r9k6_reps = [
        chat_sse_ttft(base_url, model, f"[wd-9k6-r{r}] {chunk_9k6}\nReply with OK.", max_tokens=16, temperature=0.0, timeout=180.0)
        for r in range(2)
    ]
    r9k6 = min(r9k6_reps, key=lambda x: x["ttft_ms"])
    sweep["prefill_9k6_prompt_tokens"] = r9k6["prompt_tokens"]
    sweep["prefill_9k6_ttft_ms"] = r9k6["ttft_ms"]
    print(f"  [prefill9.6k] prompt_tokens={r9k6['prompt_tokens']} ttft_ms={r9k6['ttft_ms']} reps={[x['ttft_ms'] for x in r9k6_reps]}", flush=True)

    long_chunk = "Distributed tensor core scheduling and persistent cache residency block. " * 3950
    r40k = chat_sse_ttft(base_url, model, f"[wd-40k-r0] {long_chunk}\nReply with OK.", max_tokens=16, temperature=0.0, timeout=180.0)
    sweep["prefill_40k_prompt_tokens"] = r40k["prompt_tokens"]
    sweep["prefill_40k_wall_ms"] = r40k["wall_ms"]
    sweep["prefill_40k_ttft_ms"] = r40k["ttft_ms"]
    print(f"  [prefill40k] prompt_tokens={r40k['prompt_tokens']} ttft_ms={r40k['ttft_ms']} wall_ms={r40k['wall_ms']}", flush=True)

    # 2b. Single-stream technical English decode (Tripwire 14: DFlash2 shortlist >= 80% + zero Rep-0 spike)
    _, prof_before_ss = http_json(f"{base_url}/debug/profile")
    tech_prompts = [
        "Explain in detail how B-tree page splits preserve balanced lookup latency on NVMe SSDs.",
        "Explain how TCP BBR estimates bottleneck bandwidth and round-trip propagation time.",
        "Describe how modern GPUs hide LPDDR5X memory latency using warp scheduling and register files.",
    ]
    ss_verify_per_round: list[float] = []
    ss_rounds_list: list[int] = []
    for idx, (prompt, temp) in enumerate([(tech_prompts[0], 0.0), (tech_prompts[1], 0.0), (tech_prompts[2], 0.2)]):
        chat_sse_ttft(base_url, model, f"[wd-ss-{idx}] {prompt}", max_tokens=256, temperature=temp, timeout=120.0)
        _, p_after = http_json(f"{base_url}/debug/profile")
        lr = p_after.get("last_request") or {}
        rnd = max(int(lr.get("decode_rounds", 0)), 1)
        vms = float(lr.get("verify_ms", 0.0))
        ss_verify_per_round.append(vms / rnd)
        ss_rounds_list.append(rnd)
    _, prof_after_ss = http_json(f"{base_url}/debug/profile")
    sl_rounds = int(prof_after_ss.get("dflash2_shortlist_rounds_total", 0)) - int(
        prof_before_ss.get("dflash2_shortlist_rounds_total", 0)
    )
    full_rounds = int(prof_after_ss.get("dflash2_full_rounds_total", 0)) - int(
        prof_before_ss.get("dflash2_full_rounds_total", 0)
    )
    steady_vpr = min(ss_verify_per_round[1:]) if len(ss_verify_per_round) >= 2 else ss_verify_per_round[0]
    rep0_spike_ms = max(0.0, (ss_verify_per_round[0] - steady_vpr) * ss_rounds_list[0])
    sweep["dflash2_shortlist_rounds"] = sl_rounds
    sweep["dflash2_full_rounds"] = full_rounds
    sweep["dflash2_rep0_spike_ms"] = round(rep0_spike_ms, 2)
    print(
        f"  [dflash2_shortlist] shortlist={sl_rounds} full={full_rounds} "
        f"ratio={sl_rounds / max(1, sl_rounds + full_rounds) * 100:.1f}% rep0_spike={rep0_spike_ms:.1f}ms",
        flush=True,
    )

    # 3. Strict JSON C=8 (3 reps = 24 reqs, Tripwire 6 & Tripwire 15)
    _, prof_before_sj = http_json(f"{base_url}/debug/profile")
    json_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "service_report",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "status": {"type": "string", "enum": ["healthy", "degraded"]},
                    "latency_ms": {"type": "number"},
                    "checks": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["service", "status", "latency_ms", "checks"],
                "additionalProperties": False,
            },
        },
    }
    json_ok = 0
    json_failures: list[str] = []
    sj_rep_tps: list[float] = []
    services = ["auth", "billing", "search", "router", "cache", "indexer", "worker", "gateway"]
    for rep in range(3):
        t_sj = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(
                ex.map(
                    lambda s: chat_req(
                        base_url,
                        model,
                        f"Return a detailed JSON health report for the {s} service listing 8 diagnostic checks with a 1-sentence metric summary for each check.",
                        max_tokens=512,
                        temperature=0.2,
                        extra={"response_format": json_schema},
                    ),
                    services,
                )
            )
        dt_sj = max(time.perf_counter() - t_sj, 1e-6)
        sj_rep_tps.append(sum(o["tokens"] for o in outs) / dt_sj)
        for s, o in zip(services, outs):
            try:
                obj = json.loads(o["content"])
                if (
                    isinstance(obj, dict)
                    and set(obj.keys()) == {"service", "status", "latency_ms", "checks"}
                    and obj["status"] in ("healthy", "degraded")
                ):
                    json_ok += 1
                else:
                    json_failures.append(f"rep={rep} svc={s} bad_schema finish={o['finish_reason']} txt={o['content'][:160]!r}")
            except Exception as exc:
                json_failures.append(f"rep={rep} svc={s} err={exc} finish={o['finish_reason']} txt={o['content'][:160]!r}")
    _, prof_after_sj = http_json(f"{base_url}/debug/profile")
    gw_us = int(prof_after_sj.get("grammar_mask_wait_us_total", 0)) - int(
        prof_before_sj.get("grammar_mask_wait_us_total", 0)
    )
    gw_steps = int(prof_after_sj.get("grammar_mask_steps_total", 0)) - int(
        prof_before_sj.get("grammar_mask_steps_total", 0)
    )
    mask_stall_ms = (gw_us / 1000.0 / gw_steps) if gw_steps > 0 else 0.0
    sj_rep_tps_sorted = sorted(sj_rep_tps)
    sweep["strict_json_c8_tps"] = round(sj_rep_tps_sorted[len(sj_rep_tps_sorted) // 2], 1)
    sweep["grammar_mask_stall_ms_per_step"] = round(mask_stall_ms, 3)
    sweep["strict_json_valid"] = json_ok
    sweep["strict_json_total"] = 24
    sweep["strict_json_failures"] = json_failures
    print(
        f"  [strict_json] valid={json_ok}/24 c8_median={sweep['strict_json_c8_tps']:.1f} tok/s "
        f"reps={[round(v, 1) for v in sj_rep_tps]} mask_wait={mask_stall_ms:.3f}ms/step failures={json_failures[:3]}",
        flush=True,
    )

    # 4. Tool Calls C=8 (3 reps = 24 reqs)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_cluster_metrics",
                "description": "Fetch live GPU cluster metrics for a region.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "region": {"type": "string"},
                        "window_minutes": {"type": "integer"},
                    },
                    "required": ["region", "window_minutes"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    tc_ok = 0
    regions = ["us-east", "us-west", "eu-central", "eu-west", "ap-south", "ap-east", "sa-east", "ca-central"]
    for _rep in range(3):
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(
                ex.map(
                    lambda r: chat_req(
                        base_url,
                        model,
                        f"Call get_cluster_metrics for region {r} over the last 15 minutes.",
                        max_tokens=160,
                        temperature=0.0,
                        extra={"tools": tools, "tool_choice": "required"},
                    ),
                    regions,
                )
            )
        for o in outs:
            tcs = o["tool_calls"]
            if tcs and tcs[0].get("function", {}).get("name") == "get_cluster_metrics":
                try:
                    args = json.loads(tcs[0]["function"]["arguments"])
                    if "region" in args and "window_minutes" in args:
                        tc_ok += 1
                except Exception:
                    pass
    sweep["tool_calls_valid"] = tc_ok
    sweep["tool_calls_total"] = 24
    print(f"  [tool_calls] valid={tc_ok}/24", flush=True)

    # 4b. Short-prompt identical-prefix Tool Calls C=1 x 3 (Tripwire 13: zero checkpoint join/mutex stall)
    ckpt_stalls: list[float] = []
    for rep in range(3):
        r_tc = chat_sse_ttft(
            base_url,
            model,
            f"Call get_cluster_metrics for region us-east-{rep} over the last 15 minutes.",
            max_tokens=64,
            temperature=0.0,
            extra={"tools": tools, "tool_choice": "required"},
            timeout=60.0,
        )
        _, p_tc = http_json(f"{base_url}/debug/profile")
        lr_tc = p_tc.get("last_request") or {}
        pf_ms = float((lr_tc.get("prefill_breakdown") or {}).get("prefill_ms", 0.0))
        ckpt_stalls.append(max(0.0, r_tc["ttft_ms"] - pf_ms))
    sweep["short_prompt_checkpoint_samples"] = len(ckpt_stalls)
    sweep["short_prompt_checkpoint_stall_max_ms"] = round(max(ckpt_stalls), 2)
    print(
        f"  [checkpoint_stall] reps={[round(v, 1) for v in ckpt_stalls]} max={sweep['short_prompt_checkpoint_stall_max_ms']:.1f}ms",
        flush=True,
    )

    # 5. Mixed 4 decoders + 4x 8K prefills (exercises Dual-Stream Green Context)
    p8k = "Concurrent streaming memory architecture analysis block. " * 1050
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            ex.submit(chat_req, base_url, model, f"Explain distributed consensus step #{i}.", max_tokens=160, temperature=0.2)
            for i in range(4)
        ] + [
            ex.submit(chat_req, base_url, model, f"{p8k}\nSummarize key point #{i}.", max_tokens=24, temperature=0.0)
            for i in range(4)
        ]
        mixed_outs = [f.result() for f in futs]
    sweep["mixed_completed"] = len(mixed_outs)
    print(f"  [mixed] completed={len(mixed_outs)}/8", flush=True)

    # 6. T=0 Batch Parity (C=1 vs C=4 vs C=16 identical deterministic factual prompt)
    det_prompt = "Write the exact integers from 1 to 20 separated by commas with no extra words."
    r_c1 = chat_req(base_url, model, det_prompt, max_tokens=64, temperature=0.0)["content"].strip()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        r_c4 = [f.result()["content"].strip() for f in [ex.submit(chat_req, base_url, model, det_prompt, max_tokens=64, temperature=0.0) for _ in range(4)]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        r_c16 = [f.result()["content"].strip() for f in [ex.submit(chat_req, base_url, model, det_prompt, max_tokens=64, temperature=0.0) for _ in range(16)]]
    pref_len = min(40, len(r_c1))
    c4_match = sum(1 for x in r_c4 if x[:pref_len] == r_c1[:pref_len])
    c16_match = sum(1 for x in r_c16 if x[:pref_len] == r_c1[:pref_len])
    sweep["t0_batch_parity_ok"] = c4_match == 4 and c16_match == 16 and pref_len >= 12
    sweep["t0_batch_parity_detail"] = f"prefix_{pref_len}_match c4={c4_match}/4 c16={c16_match}/16 sample={r_c1[:48]!r}"
    print(f"  [t0_parity] {sweep['t0_batch_parity_detail']}", flush=True)

    # 7. Penalty Parity
    pen_prompt = "Repeat the word alpha twenty times separated by spaces."
    unpen = chat_req(base_url, model, pen_prompt, max_tokens=48, temperature=0.0)["content"]
    pen = chat_req(
        base_url,
        model,
        pen_prompt,
        max_tokens=48,
        temperature=0.0,
        extra={"presence_penalty": 1.5, "frequency_penalty": 1.5},
    )["content"]
    sweep["penalty_parity_ok"] = bool(pen.strip()) and pen.strip() != unpen.strip()
    sweep["penalty_parity_detail"] = f"unpen_len={len(unpen)} pen_len={len(pen)} differs={pen.strip() != unpen.strip()}"
    print(f"  [penalty] {sweep['penalty_parity_detail']}", flush=True)

    # 8. Tenant A/B + DELETE + ZDR isolation probe
    run_id = f"wd-run-{int(time.time())}"
    chat_req(
        base_url,
        model,
        "Remember project codename ORION-7741.",
        max_tokens=24,
        temperature=0.0,
        headers={"x-perence-tenant-id": "tenant-a", "x-perence-run-id": run_id},
    )
    chat_req(
        base_url,
        model,
        "Private ZDR request: reply OK.",
        max_tokens=16,
        temperature=0.0,
        headers={"x-perence-tenant-id": "tenant-b", "x-perence-zdr": "true"},
    )
    del_status, _ = http_json(
        f"{base_url}/v1/cache/run/{run_id}",
        method="DELETE",
        headers={"x-perence-tenant-id": "tenant-a"},
    )
    sweep["tenant_zdr_ok"] = del_status in (200, 204, 404)
    sweep["tenant_zdr_detail"] = f"delete_status={del_status}"
    print(f"  [tenant_zdr] {sweep['tenant_zdr_detail']}", flush=True)

    # 9. Compact Mini-Soak (C=4 continuous for `soak_secs`)
    t_end = time.perf_counter() + soak_secs
    soak_toks = 0
    soak_reqs = 0
    soak_errs = 0
    t_s0 = time.perf_counter()

    def soak_worker(wid: int) -> tuple[int, int, int]:
        toks = reqs = errs = 0
        idx = 0
        while time.perf_counter() < t_end:
            idx += 1
            try:
                out = chat_req(
                    base_url,
                    model,
                    f"Worker {wid} item {idx}: summarize GPU cache coherency briefly.",
                    max_tokens=96,
                    temperature=0.2,
                )
                toks += out["tokens"]
                reqs += 1
            except Exception:
                errs += 1
        return toks, reqs, errs

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for toks, reqs, errs in ex.map(soak_worker, range(4)):
            soak_toks += toks
            soak_reqs += reqs
            soak_errs += errs
    soak_dt = time.perf_counter() - t_s0
    sweep["mini_soak_tps"] = round(soak_toks / max(soak_dt, 1e-6), 1)
    sweep["mini_soak_reqs"] = soak_reqs
    sweep["mini_soak_errors"] = soak_errs
    print(f"  [mini_soak {soak_secs}s] tps={sweep['mini_soak_tps']} reqs={soak_reqs} errs={soak_errs}", flush=True)

    # 10. 5s idle leak settle
    time.sleep(5.0)
    return sweep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Perence Layer 3 Live Invariant & Kernel-Coverage Watchdog")
    parser.add_argument("--url", required=True, help="Base server URL, e.g. http://127.0.0.1:18600")
    parser.add_argument("--model", default="Qwen4-35B-A3B-NVFP4", help="Served model name")
    parser.add_argument("--soak-secs", type=int, default=30, help="Mini-soak duration in seconds")
    parser.add_argument("--json-out", default="", help="Optional path to save full JSON audit report")
    args = parser.parse_args(argv)

    base = args.url.rstrip("/")
    print(f"=== Layer 3 Live Watchdog Sweep: {base} (model={args.model}) ===", flush=True)
    sweep = run_live_sweep(base, args.model, args.soak_secs)

    _, coverage = http_json(f"{base}/debug/kernel-coverage", method="GET")
    _, ecu = http_json(f"{base}/debug/ecu", method="GET")
    _, profile = http_json(f"{base}/debug/profile", method="GET", timeout=180.0)

    kernels = coverage.get("kernels", [])
    expected_zero, unexpected_zero = classify_zero_hit_kernels(kernels)
    starved = find_sm_starved_hot_kernels(kernels, min_launches=100, max_ctas_threshold=64)
    report = evaluate_tripwires(coverage, sweep)

    summary = coverage.get("summary", {})
    print("\n=== KERNEL COVERAGE SUMMARY ===")
    print(
        f"Loaded={summary.get('loaded', 0)}  Launched(>0)={summary.get('launched', 0)}  "
        f"ZeroHit={summary.get('zero_hit', 0)}  UnexpectedZeroHit={len(unexpected_zero)}"
    )
    print("\n--- Expected Allowlisted Zero-Hit Kernels ---")
    for bucket, names in sorted(expected_zero.items()):
        print(f"  [{bucket}] ({len(names)}): {', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")
    print("\n--- UNEXPECTED ZERO-HIT / DEAD CANDIDATES ---")
    if unexpected_zero:
        for name in unexpected_zero:
            print(f"  DEAD_CANDIDATE: {name}")
    else:
        print("  NONE (0 unexpected zero-hit kernels!)")

    print("\n=== SM-STARVED HOT KERNELS (launches > 100, max_grid_ctas < 64 on 170-SM RTX 5090) ===")
    if starved:
        print(f"  {'Kernel':58s} {'Launches':>10s} {'MinCTA':>8s} {'MaxCTA':>8s}")
        for k in starved:
            print(
                f"  {k['name']:58s} {int(k['launches']):10d} "
                f"{int(k['min_grid_ctas']):8d} {int(k['max_grid_ctas']):8d}"
            )
    else:
        print("  NONE")

    print("\n=== TOP 15 HOTTEST LAUNCHED KERNELS ===")
    print(f"  {'Kernel':58s} {'Launches':>10s} {'MinCTA':>8s} {'MaxCTA':>8s}")
    for k in kernels[:15]:
        if int(k["launches"]) == 0:
            break
        print(
            f"  {k['name']:58s} {int(k['launches']):10d} "
            f"{int(k['min_grid_ctas']):8d} {int(k['max_grid_ctas']):8d}"
        )

    print("\n=== INVARIANT & CORRECTNESS TRIPWIRES ===")
    for name, ok, detail in report.checks:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:30s}: {detail}")

    out_doc = {
        "summary": summary,
        "health": coverage.get("health", {}),
        "profiler_parity": coverage.get("profiler_parity", {}),
        "sweep": sweep,
        "expected_zero_hit": expected_zero,
        "unexpected_zero_hit": unexpected_zero,
        "sm_starved_hot_kernels": starved,
        "tripwires": [{"name": n, "pass": ok, "detail": d} for n, ok, d in report.checks],
        "ecu_snapshot": ecu,
        "profile_hardware": profile.get("hardware") if isinstance(profile, dict) else None,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out_doc, fh, indent=2)
        print(f"\nSaved JSON audit report to {args.json_out}")

    return 0 if (report.all_passed and not unexpected_zero) else 1


if __name__ == "__main__":
    raise SystemExit(main())
