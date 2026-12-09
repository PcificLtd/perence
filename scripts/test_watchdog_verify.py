#!/usr/bin/env python3
"""Unit tests for Layer 3 Live Invariant Watchdog (`scripts/watchdog_verify.py`)."""

from __future__ import annotations

import unittest

import watchdog_verify


def healthy_coverage() -> dict:
    return {
        "summary": {"loaded": 3, "launched": 2, "zero_hit": 1},
        "health": {
            "graphed_decode_steps": 500,
            "eager_decode_steps": 5,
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
    }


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
        sw["ladder_tps"]["16"] = 1200.0  # drops below C=8 (1310.0)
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
        self.assertEqual(len(rep.checks), 16)
        failed = {name for name, ok, _ in rep.checks if not ok}
        self.assertIn("session_checkpoint_stall", failed)
        self.assertIn("dflash2_shortlist_and_tree_sync", failed)
        self.assertIn("strict_json_c8_speed_and_mask_stall", failed)
        self.assertIn("prefill_ttft_ceiling", failed)


if __name__ == "__main__":
    unittest.main()
