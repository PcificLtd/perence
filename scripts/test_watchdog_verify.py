#!/usr/bin/env python3
"""Unit tests for Layer 3 Live Invariant Watchdog (`scripts/watchdog_verify.py`)."""

from __future__ import annotations

import json
import pathlib
import re
import unittest
from unittest import mock

import watchdog_verify


def healthy_coverage() -> dict:
    return {
        "summary": {"loaded": 3, "launched": 2, "zero_hit": 1},
        "health": {
            "graphed_decode_steps": 500,
            "eager_decode_steps": 5,
            "masked_eager_decode_steps": 0,
            "eager_decode_ratio": 5 / 505,
            "cu_ctx_set_limit_calls": 4,
            "cu_ctx_set_limit_during_dual_stream": 0,
            "l2_persist_bytes_during_prefill_b64": 0,
            "l2_persist_bytes_during_c1_decode": 60 * 1024 * 1024,
            "l2_persist_releases": 3,
            "l2_persist_restores": 3,
            "active_kv_pages": 0,
            "active_ssm_slots": 0,
            "pending_deletion_queue_len": 0,
            "zdr_unscrubbed_exits": 0,
        },
        "profiler_parity": {
            "top_moe_launched": "moe_w4a4_tma_down_reduce_m16_v34_sm120",
            "top_lmhead_launched": "dflash2_shortlist_lmhead_w4a4_v33_sm120",
            "moe_parity_ok": True,
            "lmhead_parity_ok": True,
        },
        "kernels": [
            {"name": "moe_w4a4_tma_down_reduce_rtx5090_sm120a", "launches": 4000, "min_grid_ctas": 564, "max_grid_ctas": 564},
            {"name": "moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
            {"name": "fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a", "launches": 1200, "min_grid_ctas": 128, "max_grid_ctas": 128},
            {"name": "fused_hc_down_up_mix_128_rtx5090_sm120a", "launches": 1200, "min_grid_ctas": 128, "max_grid_ctas": 128},
            {"name": "fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a", "launches": 1200, "min_grid_ctas": 196, "max_grid_ctas": 196},
            {"name": "gdn_verify_deferred_replay_cluster4_rtx5090_sm120a", "launches": 600, "min_grid_ctas": 512, "max_grid_ctas": 1024},
            {"name": "fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a", "launches": 2400, "min_grid_ctas": 64, "max_grid_ctas": 256},
            {"name": "moe_w4a4_tma_down_reduce_m16_v34_sm120", "launches": 4000, "min_grid_ctas": 680, "max_grid_ctas": 680},
            {"name": "moe_w4a4_group_and_plan_m16_v34_sm120", "launches": 4000, "min_grid_ctas": 1, "max_grid_ctas": 1},
            {"name": "vit_gemm_fp8_tc_v34_sm120", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
        ],
    }


def healthy_sweep() -> dict:
    return {
        "ladder_tps": {"1": 450.0, "4": 870.0, "8": 1310.0, "16": 1340.0, "32": 1940.0},
        "strict_json_valid": 24,
        "strict_json_total": 24,
        "tool_calls_valid": 24,
        "tool_calls_total": 24,
        "t0_batch_parity_ok": True,
        "t0_batch_parity_detail": "ok",
        "penalty_parity_ok": True,
        "penalty_parity_detail": "ok",
        "tenant_zdr_ok": True,
        "tenant_zdr_detail": "delete_status=200",
        "mini_soak_tps": 705.0,
        "mini_soak_reqs": 250,
        "mini_soak_errors": 0,
        "short_prompt_checkpoint_stall_max_ms": 4.2,
        "short_prompt_checkpoint_samples": 3,
        "dflash2_shortlist_rounds": 180,
        "dflash2_full_rounds": 0,
        "dflash2_rep0_spike_ms": 2.5,
        "strict_json_c8_tps": 1150.0,
        "grammar_mask_stall_ms_per_step": 0.25,
        "prefill_9k6_ttft_ms": 265.0,
        "prefill_40k_ttft_ms": 1020.0,
        "long_ctx_graphed_decode_steps": 14,
        "long_ctx_eager_decode_steps": 0,
        "conc_graphed_decode_steps": 380,
        "conc_eager_decode_steps": 4,
        "c4_c8_spec_rounds": 96,
        "c4_c8_spec_avg_emit": 3.45,
        "strict_json_c8_spec_rounds": 84,
        "strict_json_c8_spec_avg_emit": 4.20,
        "tool_calls_c8_spec_rounds": 42,
        "tool_calls_c8_spec_avg_emit": 3.80,
    }


def gb10_hardware() -> dict:
    return {
        "arch": "sm_121a",
        "sm_count": 48,
        "l2_mib": 24,
        "max_persisting_l2_mib": 0,
        "unified_memory": True,
    }


def pro6000_hardware() -> dict:
    return {
        "arch": "sm_120a",
        "sm_count": 188,
        "l2_mib": 128.0,
        "max_persisting_l2_mib": 80.0,
        "unified_memory": False,
    }


def gb10_sweep() -> dict:
    """Healthy sweep with the live GB10 prefill and soak numbers from the spark-0799 30 s run."""
    sw = healthy_sweep()
    sw["prefill_9k6_ttft_ms"] = 1342.0
    sw["prefill_40k_ttft_ms"] = 5832.0
    sw["mini_soak_tps"] = 183.2
    sw["mini_soak_reqs"] = 60
    return sw


def gb10_coverage() -> dict:
    """GB10 health where the engine intentionally pins no L2 persist window (24 MiB L2 total)."""
    cov = healthy_coverage()
    cov["health"]["l2_persist_bytes_during_c1_decode"] = 0
    cov["kernels"] = [k for k in cov["kernels"] if "sm120a" not in k["name"]]
    return cov


def gb10_inkling_hardware() -> dict:
    """Same verified GB10 silicon signature as `gb10_hardware` (sm_121a, 48 SMs, unified)."""
    return gb10_hardware()


def gb10_inkling_coverage() -> dict:
    """Healthy gb10_inkling coverage: 0.0 MiB L2 pin, zero managed allocs, both Green pairs."""
    cov = gb10_coverage()
    cov["health"]["cuda_malloc_managed_calls"] = 0
    cov["health"]["green_context_pairs"] = ["32/16", "40/8"]
    cov["kernels"] = [
        {"name": "inkling_gemv_nvfp4_w4a16", "launches": 4000, "min_grid_ctas": 48, "max_grid_ctas": 48},
        {"name": "inkling_moe_router_top8", "launches": 400, "min_grid_ctas": 48, "max_grid_ctas": 48},
        {"name": "inkling_rmsnorm_bf16", "launches": 3000, "min_grid_ctas": 48, "max_grid_ctas": 48},
    ]
    return cov


def gb10_inkling_sweep() -> dict:
    return gb10_sweep()


class WatchdogVerifyTests(unittest.TestCase):
    def test_healthy_snapshot_passes_all_tripwires(self) -> None:
        cov = healthy_coverage()
        rep = watchdog_verify.evaluate_tripwires(cov, healthy_sweep())
        self.assertTrue(rep.all_passed, f"Unexpected failures: {[c for c in rep.checks if not c[1]]}")
        exp, unexp = watchdog_verify.classify_zero_hit_kernels(cov["kernels"])
        self.assertIn("vision_no_images", exp)
        self.assertEqual(unexp, [])

    def test_sm_starved_hot_kernel_detector_flags_sub_64_cta_kernels(self) -> None:
        starved = watchdog_verify.find_sm_starved_hot_kernels(healthy_coverage()["kernels"])
        self.assertEqual(len(starved), 1)
        self.assertEqual(starved[0]["name"], "moe_w4a4_group_and_plan_m16_v34_sm120")

    def test_unexpected_zero_hit_must_hit_kernel_is_flagged(self) -> None:
        kernels = [
            {"name": "gdn_verify_deferred_replay_cluster4_rtx5090_sm120a", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
            {"name": "mystery_unclassified_kernel", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
        ]
        _, unexp = watchdog_verify.classify_zero_hit_kernels(kernels)
        self.assertEqual(
            unexp,
            ["gdn_verify_deferred_replay_cluster4_rtx5090_sm120a", "mystery_unclassified_kernel"],
        )

    def test_tripwires_catch_eager_regression_l2_leak_idle_leak_and_bad_scaling(self) -> None:
        cov = healthy_coverage()
        cov["health"]["eager_decode_ratio"] = 0.15
        cov["health"]["cu_ctx_set_limit_during_dual_stream"] = 2
        cov["health"]["l2_persist_bytes_during_prefill_b64"] = 60 * 1024 * 1024
        cov["health"]["active_kv_pages"] = 3
        sw = healthy_sweep()
        sw["strict_json_valid"] = 23
        sw["ladder_tps"]["16"] = 1200.0
        rep = watchdog_verify.evaluate_tripwires(cov, sw)
        failed = {name for name, ok, _ in rep.checks if not ok}
        self.assertIn("cuda_graph_eager_ratio", failed)
        self.assertIn("dual_stream_cu_ctx_set_limit", failed)
        self.assertIn("l2_persist_policy", failed)
        self.assertIn("idle_resource_hygiene", failed)
        self.assertIn("strict_json_validity", failed)
        self.assertIn("scaling_monotonicity", failed)

    def test_batch7_tripwires_13_to_16_catch_all_four_regressions(self) -> None:
        cov = healthy_coverage()
        sw = healthy_sweep()
        sw["short_prompt_checkpoint_stall_max_ms"] = 179.0
        sw["dflash2_shortlist_rounds"] = 39
        sw["dflash2_full_rounds"] = 541
        sw["dflash2_rep0_spike_ms"] = 62.0
        sw["strict_json_c8_tps"] = 644.2
        sw["grammar_mask_stall_ms_per_step"] = 3.8
        sw["prefill_9k6_ttft_ms"] = 312.0
        sw["prefill_40k_ttft_ms"] = 1376.2
        rep = watchdog_verify.evaluate_tripwires(cov, sw)
        self.assertEqual(len(rep.checks), 18)
        failed = {name for name, ok, _ in rep.checks if not ok}
        self.assertIn("session_checkpoint_stall", failed)
        self.assertIn("dflash2_shortlist_and_tree_sync", failed)
        self.assertIn("strict_json_c8_speed_and_mask_stall", failed)
        self.assertIn("prefill_ttft_ceiling", failed)

    def test_tripwire_17_catches_long_ctx_and_concurrency_eager_fallbacks(self) -> None:
        cov = healthy_coverage()
        sw_lc = healthy_sweep()
        sw_lc["long_ctx_graphed_decode_steps"] = 0
        sw_lc["long_ctx_eager_decode_steps"] = 12
        rep_lc = watchdog_verify.evaluate_tripwires(cov, sw_lc)
        self.assertIn("long_ctx_and_concurrency_cuda_graphs", {n for n, ok, _ in rep_lc.checks if not ok})

        sw_cc = healthy_sweep()
        sw_cc["conc_graphed_decode_steps"] = 50
        sw_cc["conc_eager_decode_steps"] = 50
        rep_cc = watchdog_verify.evaluate_tripwires(cov, sw_cc)
        self.assertIn("long_ctx_and_concurrency_cuda_graphs", {n for n, ok, _ in rep_cc.checks if not ok})

    def test_tripwire_18_catches_wrong_arch_spec_lockout_l2_clamp_and_sm_starved_work(self) -> None:
        pro6000_hw = {
            "sm_count": 188,
            "l2_mib": 128.0,
            "max_persisting_l2_mib": 80.0,
            "unified_memory": False,
        }
        cov_ok = healthy_coverage()
        cov_ok["health"]["l2_persist_bytes_during_c1_decode"] = 80 * 1024 * 1024
        rep_ok = watchdog_verify.evaluate_tripwires(cov_ok, healthy_sweep(), pro6000_hw)
        self.assertTrue(rep_ok.all_passed, f"Unexpected failures: {[c for c in rep_ok.checks if not c[1]]}")

        cov_arch = healthy_coverage()
        cov_arch["health"]["l2_persist_bytes_during_c1_decode"] = 80 * 1024 * 1024
        cov_arch["kernels"].append({"name": "gdn_recur_sm121_uma", "launches": 10, "min_grid_ctas": 16, "max_grid_ctas": 16})
        rep_arch = watchdog_verify.evaluate_tripwires(cov_arch, healthy_sweep(), pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_arch.checks if not ok})

        sw_lock = healthy_sweep()
        sw_lock["strict_json_c8_spec_rounds"] = 0
        sw_lock["strict_json_c8_spec_avg_emit"] = 1.00
        rep_lock = watchdog_verify.evaluate_tripwires(cov_ok, sw_lock, pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_lock.checks if not ok})

        cov_l2 = healthy_coverage()
        cov_l2["health"]["l2_persist_bytes_during_c1_decode"] = 60 * 1024 * 1024
        rep_l2 = watchdog_verify.evaluate_tripwires(cov_l2, healthy_sweep(), pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_l2.checks if not ok})

        cov_starved = healthy_coverage()
        cov_starved["health"]["l2_persist_bytes_during_c1_decode"] = 80 * 1024 * 1024
        cov_starved["kernels"].append(
            {"name": "qsa_decode_topk_from_keys_v35_sm120", "launches": 400, "min_grid_ctas": 8, "max_grid_ctas": 8}
        )
        rep_starved = watchdog_verify.evaluate_tripwires(cov_starved, healthy_sweep(), pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_starved.checks if not ok})

    def test_v4_watchdog_catches_missing_wide_sm120a_cubin_gb10_fallback_and_masked_eager(self) -> None:
        pro6000_hw = {
            "sm_count": 188,
            "l2_mib": 128.0,
            "max_persisting_l2_mib": 80.0,
            "unified_memory": False,
        }
        cov_missing = healthy_coverage()
        cov_missing["health"]["l2_persist_bytes_during_c1_decode"] = 80 * 1024 * 1024
        cov_missing["kernels"] = [
            k for k in cov_missing["kernels"]
            if k["name"] != "fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a"
        ]
        rep_missing = watchdog_verify.evaluate_tripwires(cov_missing, healthy_sweep(), pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_missing.checks if not ok})

        cov_gb10 = healthy_coverage()
        cov_gb10["health"]["l2_persist_bytes_during_c1_decode"] = 80 * 1024 * 1024
        cov_gb10["kernels"].append(
            {"name": "moe_w4a4_tma_down_reduce_v34_sm120", "launches": 40, "min_grid_ctas": 188, "max_grid_ctas": 188}
        )
        rep_gb10 = watchdog_verify.evaluate_tripwires(cov_gb10, healthy_sweep(), pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_gb10.checks if not ok})

        cov_masked = healthy_coverage()
        cov_masked["health"]["l2_persist_bytes_during_c1_decode"] = 80 * 1024 * 1024
        cov_masked["health"]["masked_eager_decode_steps"] = 30
        rep_masked = watchdog_verify.evaluate_tripwires(cov_masked, healthy_sweep(), pro6000_hw)
        self.assertIn("cuda_graph_eager_ratio", {n for n, ok, _ in rep_masked.checks if not ok})


class Gb10HardwareProfileTests(unittest.TestCase):
    GB10_ZERO_HIT = (
        "engram_gather_dequant_dual_f32_fp16_v35_sm120",
        "gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120",
        "gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120",
        "nvfp4_w4a4_small_n_v36_sm120",
        "moe_w4a4_group_and_plan_m16_v34_sm120",
        "moe_w4a4_tma_down_reduce_m16_v34_sm120",
        "moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120",
        "pack_dflash2_verify_ctrl_v36_sm120",
    )

    def test_gb10_profile_accepts_zero_l2_pin_and_archived_prefill_ttft(self) -> None:
        policy = watchdog_verify.resolve_hardware_policy("gb10", gb10_hardware())
        rep = watchdog_verify.evaluate_tripwires(gb10_coverage(), gb10_sweep(), gb10_hardware(), policy=policy)
        self.assertTrue(rep.all_passed, f"Unexpected failures: {[c for c in rep.checks if not c[1]]}")

        auto = watchdog_verify.evaluate_tripwires(gb10_coverage(), gb10_sweep(), gb10_hardware())
        failed = {name for name, ok, _ in auto.checks if not ok}
        self.assertIn("l2_persist_policy", failed)
        self.assertIn("prefill_ttft_ceiling", failed)

    def test_gb10_profile_still_fails_l2_pin_and_slow_prefill(self) -> None:
        policy = watchdog_verify.resolve_hardware_policy("gb10", gb10_hardware())

        pinned = healthy_coverage()
        pinned["health"]["l2_persist_bytes_during_c1_decode"] = 18 * 1024 * 1024
        rep_pin = watchdog_verify.evaluate_tripwires(pinned, gb10_sweep(), gb10_hardware(), policy=policy)
        self.assertIn("l2_persist_policy", {n for n, ok, _ in rep_pin.checks if not ok})

        prefill_pin = gb10_coverage()
        prefill_pin["health"]["l2_persist_bytes_during_prefill_b64"] = 8 * 1024 * 1024
        rep_prefill_pin = watchdog_verify.evaluate_tripwires(
            prefill_pin, gb10_sweep(), gb10_hardware(), policy=policy
        )
        self.assertIn("l2_persist_policy", {n for n, ok, _ in rep_prefill_pin.checks if not ok})

        slow_9k6 = gb10_sweep()
        slow_9k6["prefill_9k6_ttft_ms"] = 1501.0
        rep_9k6 = watchdog_verify.evaluate_tripwires(gb10_coverage(), slow_9k6, gb10_hardware(), policy=policy)
        self.assertIn("prefill_ttft_ceiling", {n for n, ok, _ in rep_9k6.checks if not ok})

        slow_40k = gb10_sweep()
        slow_40k["prefill_40k_ttft_ms"] = 6101.0
        rep_40k = watchdog_verify.evaluate_tripwires(gb10_coverage(), slow_40k, gb10_hardware(), policy=policy)
        self.assertIn("prefill_ttft_ceiling", {n for n, ok, _ in rep_40k.checks if not ok})

    def test_gb10_mode_refuses_hardware_it_cannot_verify(self) -> None:
        with self.assertRaises(watchdog_verify.HardwareProfileError):
            watchdog_verify.resolve_hardware_policy("gb10", pro6000_hardware())
        with self.assertRaises(watchdog_verify.HardwareProfileError):
            watchdog_verify.resolve_hardware_policy("gb10", {})
        with self.assertRaises(watchdog_verify.HardwareProfileError):
            watchdog_verify.resolve_hardware_policy("gb10", {**gb10_hardware(), "sm_count": 72})

    def test_main_fails_before_sweeping_when_gb10_hardware_does_not_match(self) -> None:
        def no_sweep(*_args: object, **_kwargs: object) -> dict:
            raise AssertionError("live sweep must not run when the GB10 hardware is unverified")

        with mock.patch.object(
            watchdog_verify, "profile_counters", lambda _url, **_kwargs: {"hardware": pro6000_hardware()}
        ), mock.patch.object(watchdog_verify, "run_live_sweep", no_sweep):
            code = watchdog_verify.main(["--url", "http://127.0.0.1:18600", "--hardware-profile", "gb10"])
        self.assertEqual(code, 2)

    def test_gb10_zero_hit_allowlist_is_scoped_to_gb10(self) -> None:
        kernels = [
            {"name": name, "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0}
            for name in self.GB10_ZERO_HIT
        ]
        expected, unexpected = watchdog_verify.classify_zero_hit_kernels(kernels, gb10=True)
        self.assertEqual(unexpected, [])
        self.assertIn("gb10_wide_sm_only_dispatch", expected)
        self.assertIn("gb10_uma_ple_host_gather", expected)

        _, auto_unexpected = watchdog_verify.classify_zero_hit_kernels(kernels)
        self.assertEqual(auto_unexpected, list(self.GB10_ZERO_HIT))

    def test_host_ple_32gib_rtx5090_allowlists_vram_ple_only_kernels(self) -> None:
        kernels_host_ple = [
            {"name": "dequant_fp8_engram_to_f32", "launches": 400, "min_grid_ctas": 32, "max_grid_ctas": 32},
            {"name": "engram_gather_dequant_dual_f32_fp16_v35_sm120", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
            {"name": "pack_dflash2_verify_ctrl_v36_sm120", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
        ]
        expected, unexpected = watchdog_verify.classify_zero_hit_kernels(kernels_host_ple)
        self.assertEqual(unexpected, [])
        self.assertIn("host_ple_replaces_vram_ple", expected)
        self.assertEqual(
            sorted(expected["host_ple_replaces_vram_ple"]),
            [
                "engram_gather_dequant_dual_f32_fp16_v35_sm120",
                "pack_dflash2_verify_ctrl_v36_sm120",
            ],
        )

        kernels_vram_ple = [
            {"name": "dequant_fp8_engram_to_f32", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
            {"name": "engram_gather_dequant_dual_f32_fp16_v35_sm120", "launches": 400, "min_grid_ctas": 32, "max_grid_ctas": 32},
            {"name": "pack_dflash2_verify_ctrl_v36_sm120", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
        ]
        expected_vram, unexpected_vram = watchdog_verify.classify_zero_hit_kernels(kernels_vram_ple)
        self.assertIn("vram_ple_replaces_host_engram", expected_vram)
        self.assertEqual(unexpected_vram, ["pack_dflash2_verify_ctrl_v36_sm120"])

    def test_gb10_architecture_guard_accepts_native_kernels_only(self) -> None:
        coverage = gb10_coverage()
        policy = watchdog_verify.resolve_hardware_policy("gb10", gb10_hardware())
        coverage["kernels"] = [{"name": "gemm_bf16_f32_tc_sm121_v34_sm120", "launches": 1}]
        native = watchdog_verify.evaluate_tripwires(coverage, gb10_sweep(), gb10_hardware(), policy=policy)
        self.assertTrue({name: ok for name, ok, _ in native.checks}["arch_and_spec_lockout_hygiene"])
        coverage["kernels"].append({"name": "kv_quant_rtx5090_sm120a", "launches": 1})
        discrete = watchdog_verify.evaluate_tripwires(coverage, gb10_sweep(), gb10_hardware(), policy=policy)
        self.assertFalse({name: ok for name, ok, _ in discrete.checks}["arch_and_spec_lockout_hygiene"])

    def test_auto_policy_keeps_discrete_and_pro6000_limits(self) -> None:
        rtx = watchdog_verify.resolve_hardware_policy(
            "auto", {"sm_count": 170, "l2_mib": 96.0, "unified_memory": False}
        )
        self.assertEqual((rtx.prefill_9k6_limit_ms, rtx.prefill_40k_limit_ms), (305.0, 1280.0))
        pro = watchdog_verify.resolve_hardware_policy("auto", pro6000_hardware())
        self.assertEqual((pro.prefill_9k6_limit_ms, pro.prefill_40k_limit_ms), (345.0, 1435.0))
        gb10 = watchdog_verify.resolve_hardware_policy("gb10", gb10_hardware())
        self.assertEqual(gb10.name, "gb10")
        self.assertEqual((gb10.prefill_9k6_limit_ms, gb10.prefill_40k_limit_ms), (1500.0, 6100.0))

    def test_v33_wide_hc_up_mix_zero_hit_is_never_masked_by_fused_hc_allowlist(self) -> None:
        kernels = [
            {
                "name": "fused_hc_up_mix_nvfp4_wide_v33_sm120",
                "launches": 0,
                "min_grid_ctas": 0,
                "max_grid_ctas": 0,
            }
        ]
        _, unexpected = watchdog_verify.classify_zero_hit_kernels(kernels)
        self.assertEqual(unexpected, ["fused_hc_up_mix_nvfp4_wide_v33_sm120"])

    def test_prefill40k_settle_delay_covers_uma_checkpoint_drain(self) -> None:
        self.assertGreaterEqual(watchdog_verify.prefill40k_settle_seconds(unified_memory=True), 1.0)
        self.assertGreaterEqual(watchdog_verify.prefill40k_settle_seconds(unified_memory=False), 0.0)


class CounterOnlyProfileQueryTests(unittest.TestCase):
    COUNTERS = {
        "hardware": {
            "sm_count": 48,
            "l2_mib": 128,
            "max_persisting_l2_mib": 0,
            "unified_memory": True,
        },
        "last_request": {
            "decode_rounds": 4,
            "verify_ms": 1.0,
            "prefill_breakdown": {"prefill_ms": 2.0},
        },
        "dflash2_shortlist_rounds_total": 90,
        "dflash2_full_rounds_total": 10,
        "grammar_mask_wait_us_total": 1200,
        "grammar_mask_steps_total": 800,
        "concurrent_spec": {"rounds": 30, "total_emitted": 60},
    }

    def test_spec_round_totals_read_the_counter_only_query(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake_http_json(url: str, **kwargs: object) -> tuple[int, dict]:
            calls.append((url, str(kwargs.get("method"))))
            return 200, dict(self.COUNTERS)

        with mock.patch.object(watchdog_verify, "http_json", fake_http_json):
            rounds, emitted = watchdog_verify._spec_round_totals("http://spark:18600")
        self.assertEqual((rounds, emitted), (30, 60))
        self.assertEqual(calls, [("http://spark:18600/debug/profile?counters=1", "GET")])

    def test_missing_counters_and_http_errors_are_not_silently_accepted(self) -> None:
        incomplete = {k: v for k, v in self.COUNTERS.items() if k != "concurrent_spec"}
        with mock.patch.object(watchdog_verify, "http_json", lambda *a, **k: (200, incomplete)):
            with self.assertRaises(RuntimeError):
                watchdog_verify.profile_counters("http://spark:18600")
        with mock.patch.object(
            watchdog_verify, "http_json", lambda *a, **k: (503, "model is still loading")
        ):
            with self.assertRaises(RuntimeError):
                watchdog_verify.profile_counters("http://spark:18600")
        no_last_request = {**self.COUNTERS, "last_request": None}
        with mock.patch.object(watchdog_verify, "http_json", lambda *a, **k: (200, no_last_request)):
            with self.assertRaises(RuntimeError):
                watchdog_verify.profile_counters("http://spark:18600")

    def test_hardware_preflight_works_before_the_first_request(self) -> None:
        profile = {**self.COUNTERS, "hardware": gb10_hardware(), "last_request": None}
        seen = []

        def fake_http_json(url: str, **_kwargs: object) -> tuple[int, dict]:
            if url.endswith("/debug/profile?counters=1"):
                return 200, profile
            return 200, gb10_coverage() if url.endswith("/debug/kernel-coverage") else {}

        def sweep(*_args: object) -> dict:
            seen.append("sweep")
            return gb10_sweep()

        with (
            mock.patch.object(watchdog_verify, "http_json", fake_http_json),
            mock.patch.object(watchdog_verify, "run_live_sweep", sweep),
            mock.patch("builtins.print"),
        ):
            code = watchdog_verify.main(["--url", "http://spark:18600", "--hardware-profile", "gb10"])
        self.assertEqual((code, seen), (0, ["sweep"]))

    def test_every_profile_read_uses_the_counter_helper(self) -> None:
        src = pathlib.Path(watchdog_verify.__file__).read_text(encoding="utf-8")
        direct = re.findall(r"http_json\([^)]*debug/profile[^)]*\)", src)
        self.assertEqual(direct, [], "profile reads must go through profile_counters")
        self.assertIn('PROFILE_COUNTERS_PATH = "/debug/profile?counters=1"', src)

    def test_pro6000_fused_plain_c4_c8_passes_tripwire_18_when_structured_spec_active(self) -> None:
        pro6000_hw = pro6000_hardware()
        cov = healthy_coverage()
        cov["health"]["l2_persist_bytes_during_c1_decode"] = 60 * 1024 * 1024
        sw = healthy_sweep()
        sw["l2_arena_mode"] = "ssm-only"
        sw["c4_c8_spec_rounds"] = 0
        sw["c4_c8_spec_avg_emit"] = 0.0
        sw["ladder_tps"] = {"1": 440.0, "4": 780.0, "8": 1150.0, "16": 1700.0, "32": 2550.0}
        sw["strict_json_c8_tps"] = 940.0
        rep = watchdog_verify.evaluate_tripwires(cov, sw, pro6000_hw)
        self.assertTrue(rep.all_passed, f"Unexpected failures: {[c for c in rep.checks if not c[1]]}")

        sw_slow = dict(sw)
        sw_slow["ladder_tps"] = {"1": 440.0, "4": 780.0, "8": 920.0, "16": 1700.0, "32": 2550.0}
        rep_slow = watchdog_verify.evaluate_tripwires(cov, sw_slow, pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_slow.checks if not ok})

        sw_lock = dict(sw)
        sw_lock["tool_calls_c8_spec_rounds"] = 0
        rep_lock = watchdog_verify.evaluate_tripwires(cov, sw_lock, pro6000_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_lock.checks if not ok})

        rtx5090_hw = {"sm_count": 170, "l2_mib": 96.0, "max_persisting_l2_mib": 60.0, "unified_memory": False}
        rep_5090 = watchdog_verify.evaluate_tripwires(cov, sw, rtx5090_hw)
        self.assertIn("arch_and_spec_lockout_hygiene", {n for n, ok, _ in rep_5090.checks if not ok})


class Gb10InklingHardwareProfileTests(unittest.TestCase):
    def test_gb10_inkling_profile_accepts_healthy_snapshot(self) -> None:
        policy = watchdog_verify.resolve_hardware_policy("gb10_inkling", gb10_inkling_hardware())
        self.assertEqual(policy.name, "gb10_inkling")
        self.assertEqual((policy.prefill_9k6_limit_ms, policy.prefill_40k_limit_ms), (1500.0, 6100.0))
        self.assertEqual((policy.l2_c1_decode_min_mib, policy.l2_c1_decode_max_mib), (0.0, 0.0))
        rep = watchdog_verify.evaluate_tripwires(
            gb10_inkling_coverage(), gb10_inkling_sweep(), gb10_inkling_hardware(), policy=policy
        )
        self.assertEqual(len(rep.checks), 20)
        self.assertTrue(rep.all_passed, f"Unexpected failures: {[c for c in rep.checks if not c[1]]}")

        gb10_policy = watchdog_verify.resolve_hardware_policy("gb10", gb10_hardware())
        gb10_rep = watchdog_verify.evaluate_tripwires(
            gb10_coverage(), gb10_sweep(), gb10_hardware(), policy=gb10_policy
        )
        self.assertEqual(len(gb10_rep.checks), 18)

    def test_gb10_inkling_mode_refuses_hardware_it_cannot_verify(self) -> None:
        with self.assertRaises(watchdog_verify.HardwareProfileError):
            watchdog_verify.resolve_hardware_policy("gb10_inkling", pro6000_hardware())
        with self.assertRaises(watchdog_verify.HardwareProfileError):
            watchdog_verify.resolve_hardware_policy("gb10_inkling", {})
        with self.assertRaises(watchdog_verify.HardwareProfileError):
            watchdog_verify.resolve_hardware_policy("gb10_inkling", {**gb10_inkling_hardware(), "sm_count": 72})
        with self.assertRaises(watchdog_verify.HardwareProfileError):
            watchdog_verify.resolve_hardware_policy(
                "gb10_inkling", {**gb10_inkling_hardware(), "arch": "sm_120a"}
            )

    def test_gb10_inkling_catches_managed_allocs_green_pairs_wrong_arch_and_l2_eager(self) -> None:
        policy = watchdog_verify.resolve_hardware_policy("gb10_inkling", gb10_inkling_hardware())

        def failed_names(cov: dict, sw: dict | None = None) -> set[str]:
            rep = watchdog_verify.evaluate_tripwires(
                cov, sw or gb10_inkling_sweep(), gb10_inkling_hardware(), policy=policy
            )
            return {name for name, ok, _ in rep.checks if not ok}

        managed = gb10_inkling_coverage()
        managed["health"]["cuda_malloc_managed_calls"] = 3
        self.assertIn("inkling_managed_memory_zero", failed_names(managed))

        missing_counter = gb10_inkling_coverage()
        del missing_counter["health"]["cuda_malloc_managed_calls"]
        self.assertIn("inkling_managed_memory_zero", failed_names(missing_counter))

        one_pair = gb10_inkling_coverage()
        one_pair["health"]["green_context_pairs"] = ["32/16"]
        self.assertIn("inkling_green_context_pairs", failed_names(one_pair))

        seq_pairs = gb10_inkling_coverage()
        seq_pairs["health"]["green_context_pairs"] = [[40, 8], [32, 16]]
        self.assertNotIn("inkling_green_context_pairs", failed_names(seq_pairs))

        no_pairs = gb10_inkling_coverage()
        del no_pairs["health"]["green_context_pairs"]
        self.assertIn("inkling_green_context_pairs", failed_names(no_pairs))

        wide_sm = gb10_inkling_coverage()
        wide_sm["kernels"].append({"name": "moe_w4a4_tma_down_reduce_rtx5090_sm120a", "launches": 5})
        self.assertIn("arch_and_spec_lockout_hygiene", failed_names(wide_sm))

        no_inkling = gb10_inkling_coverage()
        no_inkling["kernels"] = [
            {"name": "moe_w4a4_tma_down_reduce_m16_v34_sm120", "launches": 10, "min_grid_ctas": 48, "max_grid_ctas": 48}
        ]
        self.assertIn("arch_and_spec_lockout_hygiene", failed_names(no_inkling))

        pinned = gb10_inkling_coverage()
        pinned["health"]["l2_persist_bytes_during_c1_decode"] = 18 * 1024 * 1024
        self.assertIn("l2_persist_policy", failed_names(pinned))

        eager = gb10_inkling_coverage()
        eager["health"]["eager_decode_steps"] = 200
        self.assertIn("cuda_graph_eager_ratio", failed_names(eager))

    def test_normalize_green_context_pairs_accepts_strings_and_sequences(self) -> None:
        self.assertEqual(
            watchdog_verify.normalize_green_context_pairs(["32/16", [40, 8], "bad", [1], None]),
            {(32, 16), (40, 8)},
        )
        self.assertEqual(watchdog_verify.normalize_green_context_pairs(None), set())

    def test_inkling_zero_hit_classification_differs_from_qwen4_default(self) -> None:
        kernels = [
            {"name": "inkling_gemv_nvfp4_w4a16", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
            {"name": "gdn_verify_deferred_replay_cluster4_rtx5090_sm120a", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
            {"name": "inkling_vision_patch_embed", "launches": 0, "min_grid_ctas": 0, "max_grid_ctas": 0},
        ]
        exp, unexp = watchdog_verify.classify_zero_hit_kernels(kernels)
        self.assertIn("gdn_verify_deferred_replay_cluster4_rtx5090_sm120a", unexp)
        self.assertIn("inkling_gemv_nvfp4_w4a16", exp["legacy_or_small_b_or_w4a16_fallback"])

        exp_i, unexp_i = watchdog_verify.classify_zero_hit_kernels(kernels, gb10_inkling=True)
        self.assertIn("inkling_gemv_nvfp4_w4a16", unexp_i)
        self.assertIn("inkling_vision_patch_embed", exp_i["vision_no_images"])

    def test_chat_payload_uses_reasoning_effort_only_for_gb10_inkling(self) -> None:
        captured: dict = {}

        def fake_http_json(_url: str, **kwargs: object) -> tuple[int, dict]:
            captured.update(kwargs)
            return 200, {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 1, "prompt_tokens": 2},
            }

        with mock.patch.object(watchdog_verify, "http_json", fake_http_json):
            watchdog_verify.chat_req("http://spark:18600", "m", "hi", gb10_inkling=True)
            self.assertEqual(captured["payload"]["reasoning_effort"], "none")
            self.assertNotIn("chat_template_kwargs", captured["payload"])

            watchdog_verify.chat_req(
                "http://spark:18600", "m", "hi", gb10_inkling=True, reasoning_effort="low"
            )
            self.assertEqual(captured["payload"]["reasoning_effort"], "low")

            watchdog_verify.chat_req("http://spark:18600", "m", "hi")
            self.assertEqual(captured["payload"]["chat_template_kwargs"], {"enable_thinking": False})
            self.assertNotIn("reasoning_effort", captured["payload"])

    def test_sse_payload_uses_reasoning_effort_only_for_gb10_inkling(self) -> None:
        captured: list = []

        class FakeSseResponse:
            def __enter__(self) -> "FakeSseResponse":
                return self

            def __exit__(self, *_exc: object) -> bool:
                return False

            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"content":"OK"}}],'
                    b'"usage":{"prompt_tokens":3,"completion_tokens":1}}\n',
                    b"data: [DONE]\n",
                ])

        def fake_urlopen(req: object, timeout: float | None = None) -> FakeSseResponse:
            captured.append(req)
            return FakeSseResponse()

        with mock.patch.object(watchdog_verify.urllib.request, "urlopen", fake_urlopen):
            watchdog_verify.chat_sse_ttft("http://spark:18600", "m", "hi", gb10_inkling=True, reasoning_effort="low")
            payload = json.loads(captured[-1].data)
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertNotIn("chat_template_kwargs", payload)

            watchdog_verify.chat_sse_ttft("http://spark:18600", "m", "hi")
            payload = json.loads(captured[-1].data)
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
            self.assertNotIn("reasoning_effort", payload)

    def test_main_fails_before_sweeping_when_gb10_inkling_hardware_does_not_match(self) -> None:
        def no_sweep(*_args: object) -> dict:
            raise AssertionError("live sweep must not run when gb10_inkling hardware is unverified")

        with mock.patch.object(
            watchdog_verify, "profile_counters", lambda _url, **_kwargs: {"hardware": pro6000_hardware()}
        ), mock.patch.object(watchdog_verify, "run_live_sweep", no_sweep):
            code = watchdog_verify.main(
                ["--url", "http://127.0.0.1:18600", "--hardware-profile", "gb10_inkling"]
            )
        self.assertEqual(code, 2)

    def test_main_passes_gb10_inkling_flag_to_sweep(self) -> None:
        captured: list = []

        def sweep(*args: object) -> dict:
            captured.append(args)
            return gb10_inkling_sweep()

        def fake_http_json(url: str, **_kwargs: object) -> tuple[int, dict]:
            if url.endswith("/debug/kernel-coverage"):
                return 200, gb10_inkling_coverage()
            return 200, {}

        with (
            mock.patch.object(
                watchdog_verify,
                "profile_counters",
                lambda _url, **_kwargs: {"hardware": gb10_inkling_hardware(), "last_request": None},
            ),
            mock.patch.object(watchdog_verify, "run_live_sweep", sweep),
            mock.patch.object(watchdog_verify, "http_json", fake_http_json),
            mock.patch("builtins.print"),
        ):
            code = watchdog_verify.main(
                ["--url", "http://spark:18600", "--hardware-profile", "gb10_inkling"]
            )
        self.assertEqual(code, 0)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][3], True)


if __name__ == "__main__":
    unittest.main()
