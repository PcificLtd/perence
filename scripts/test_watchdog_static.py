#!/usr/bin/env python3
"""Unit tests for Layer 1 Static Watchdog (`scripts/watchdog_static.py`)."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import watchdog_static


def make_fixture(root: pathlib.Path, *, cu: str, rs: str, sh: str = "", allowlist: str = "") -> pathlib.Path:
    (root / "crates/qwen4-kernels/kernels").mkdir(parents=True, exist_ok=True)
    (root / "crates/qwen4-server/src").mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "crates/qwen4-kernels/kernels/test.cu").write_text(cu, encoding="utf-8")
    (root / "crates/qwen4-server/src/gpu_engine.rs").write_text(rs, encoding="utf-8")
    if sh:
        (root / "scripts/build.sh").write_text(sh, encoding="utf-8")
    al = root / "scripts/watchdog_allowlist.toml"
    al.write_text(allowlist or "[dead_kernel_allowlist]\n", encoding="utf-8")
    return al


class WatchdogStaticTests(unittest.TestCase):
    def test_clean_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(
                root,
                cu='extern "C" __global__ void live_kernel_sm120(int n) {}\n',
                rs=(
                    "struct Kernels { live_kernel_sm120: Option<CudaFunction>, }\n"
                    'fn load() { let _ = opt("live_kernel_sm120"); let k = live_kernel_sm120; }\n'
                    "fn run(k: &Kernels) { let _ = k.live_kernel_sm120.as_ref(); }\n"
                    "fn should_use_fast(b: i32) -> bool { b >= 4 }\n"
                ),
                sh="nvcc -arch=sm_120a -cubin test.cu -o test.cubin\n",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertEqual(res.errors, [])
            self.assertEqual(res.total_kernels, 1)
            self.assertEqual(res.referenced_kernels, 1)

    def test_catches_dead_kernel_not_in_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(
                root,
                cu='extern "C" __global__ void orphan_dead_kernel_sm120(int n) {}\n',
                rs="fn noop() {}\n",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(any("DEAD KERNEL" in e and "orphan_dead_kernel_sm120" in e for e in res.errors))

    def test_catches_hardcoded_false_kill_switch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(
                root,
                cu="",
                rs="fn should_use_broken_path(_b: i32) -> bool {\n    // disabled\n    false\n}\n",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(any("HARDCODED KILL SWITCH" in e and "should_use_broken_path" in e for e in res.errors))

    def test_catches_unlaunched_kernel_handle_and_sync_hazard_and_missing_a_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(
                root,
                cu='extern "C" __global__ void loaded_never_run(int n) {}\n',
                rs=(
                    "struct Kernels {\n    loaded_never_run: Option<CudaFunction>,\n}\n"
                    'fn load() { let loaded_never_run = opt("loaded_never_run"); }\n'
                    "fn hot() { cuCtxSynchronize(); }\n"
                ),
                sh="nvcc -arch=sm_120 -cubin test.cu -o test.cubin\n",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(any("UNLAUNCHED KERNEL HANDLE" in e for e in res.errors))
            self.assertTrue(any("HOT-PATH SYNC HAZARD" in e for e in res.errors))
            self.assertTrue(any("MISSING BLACKWELL 'a' SUFFIX" in e for e in res.errors))

    def test_catches_batch7_threshold_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(
                root,
                cu="",
                rs=(
                    "pub const GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE: usize = 256;\n"
                    "pub const QSA_DISCRETE_PREFILL_MIN_LEN: usize = 8_192;\n"
                ),
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(
                any("GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE" in e for e in res.errors),
                f"Expected Tripwire 13 static failure, got: {res.errors}",
            )
            self.assertTrue(
                any("QSA_DISCRETE_PREFILL_MIN_LEN" in e for e in res.errors),
                f"Expected Tripwire 16 static failure, got: {res.errors}",
            )

    def test_catches_sm120a_cubin_built_from_base_cu_without_wide_sm_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(
                root,
                cu="",
                rs="fn noop() {}\n",
                sh=(
                    "nvcc -O3 -gencode arch=compute_120a,code=sm_120a -cubin "
                    "crates/qwen4-kernels/kernels/qwen4_sm120.cu -o target/qwen4_sm120a.cubin\n"
                ),
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(
                any("MISSING WIDE-SM120A OVERLAY" in e for e in res.errors),
                f"Expected missing wide-SM120A overlay error, got: {res.errors}",
            )

    def test_split_gpu_engine_directory_scanned_and_tests_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "crates/qwen4-kernels/kernels").mkdir(parents=True, exist_ok=True)
            (root / "crates/qwen4-server/src/gpu_engine/tests").mkdir(parents=True, exist_ok=True)
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            (root / "crates/qwen4-kernels/kernels/test.cu").write_text(
                'extern "C" __global__ void split_live_k(int n) {}\n'
                'extern "C" __global__ void split_unlaunched_k(int n) {}\n',
                encoding="utf-8",
            )
            (root / "crates/qwen4-server/src/gpu_engine/config_and_types.rs").write_text(
                "pub(in crate::gpu_engine) struct Kernels {\n"
                "    pub(in crate::gpu_engine) split_live_k: Option<CudaFunction>,\n"
                "    pub(in crate::gpu_engine) split_unlaunched_k: Option<CudaFunction>,\n"
                "}\n"
                'fn load() { let split_live_k = opt("split_live_k"); let split_unlaunched_k = opt("split_unlaunched_k"); }\n',
                encoding="utf-8",
            )
            (root / "crates/qwen4-server/src/gpu_engine/moe_and_layers.rs").write_text(
                "fn run(k: &Kernels) { let _ = k.split_live_k.as_ref(); }\n",
                encoding="utf-8",
            )
            # Test subdir must NOT count as a production launch site or trigger hot-path sync hazard.
            (root / "crates/qwen4-server/src/gpu_engine/tests/mod.rs").write_text(
                "fn test_only(k: &Kernels) { let _ = k.split_unlaunched_k; cuCtxSynchronize(); }\n",
                encoding="utf-8",
            )
            al = root / "scripts/watchdog_allowlist.toml"
            al.write_text("[dead_kernel_allowlist]\n", encoding="utf-8")
            res = watchdog_static.audit_repo(root, al)
            self.assertEqual(res.total_kernels, 2)
            self.assertEqual(res.referenced_kernels, 2)
            self.assertTrue(
                any("UNLAUNCHED KERNEL HANDLE" in e and "split_unlaunched_k" in e for e in res.errors),
                f"Expected unlaunched handle error for split_unlaunched_k, got: {res.errors}",
            )
            self.assertFalse(
                any("split_live_k" in e for e in res.errors),
                f"Did not expect error for split_live_k: {res.errors}",
            )
            self.assertFalse(
                any("HOT-PATH SYNC HAZARD" in e for e in res.errors),
                f"tests/ subdir should be excluded from prod scan: {res.errors}",
            )

    def test_nested_sm120_domain_headers_are_scanned_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "crates/qwen4-kernels/kernels/sm120").mkdir(parents=True, exist_ok=True)
            (root / "crates/qwen4-server/src").mkdir(parents=True, exist_ok=True)
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            (root / "crates/qwen4-kernels/kernels/qwen4_sm120.cu").write_text(
                '#include "sm120/moe.cuh"\n', encoding="utf-8"
            )
            (root / "crates/qwen4-kernels/kernels/sm120/moe.cuh").write_text(
                'extern "C" __global__ void nested_live_kernel(int n) {}\n'
                'extern "C" __global__ void nested_dead_kernel(int n) {}\n',
                encoding="utf-8",
            )
            (root / "crates/qwen4-server/src/gpu_engine.rs").write_text(
                'fn load() { let _ = opt("nested_live_kernel"); }\n', encoding="utf-8"
            )
            al = root / "scripts/watchdog_allowlist.toml"
            al.write_text("[dead_kernel_allowlist]\n", encoding="utf-8")
            res = watchdog_static.audit_repo(root, al)
            self.assertEqual(res.total_kernels, 2)
            self.assertEqual(res.referenced_kernels, 1)
            self.assertTrue(
                any("DEAD KERNEL" in e and "nested_dead_kernel" in e for e in res.errors),
                f"Expected DEAD KERNEL error for nested header kernel, got: {res.errors}",
            )

    def test_real_repo_passes_cleanly(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        res = watchdog_static.audit_repo(repo_root, repo_root / "scripts/watchdog_allowlist.toml")
        self.assertEqual(res.errors, [], f"Repo watchdog failed: {res.errors}")
        self.assertGreaterEqual(res.total_kernels, 200)
        self.assertLessEqual(res.total_kernels, 225)
        self.assertEqual(res.allowlisted_kernels, [])
        cuda_syms = watchdog_static.collect_cuda_kernels(repo_root)
        for dead in (
            "moe_down_w4a4_m16_v30_sm120",
            "moe_nvfp4_down_w4a16_v28_sm120",
            "moe_nvfp4_w4a4_down_m64_v31_sm120",
            "gemv_nvfp4_b8_bf16x2",
            "lmhead_nvfp4_w4a4_topk32_v27_sm120",
            "dflash2_gemv_bf16_b8_v15_sm120",
            "fused_top8_and_shared_down_v17_sm120",
            "engram_ats_gather_dequant_fp8_to_f32",
            "qsa_indexer_prep_pool_v26_sm120",
            "vit_layernorm_f32",
        ):
            self.assertNotIn(dead, cuda_syms, f"Pruned dead kernel `{dead}` must not remain in CUDA sources")


if __name__ == "__main__":
    unittest.main()
