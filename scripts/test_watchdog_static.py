#!/usr/bin/env python3
"""Unit tests for Layer 1 Static Watchdog (`scripts/watchdog_static.py`)."""

from __future__ import annotations

import contextlib
import io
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


def make_inkling_fixture(root: pathlib.Path, *, cu: str, rs: str, spark_rs: str = "") -> pathlib.Path:
    (root / "crates/qwen4-kernels/kernels").mkdir(parents=True, exist_ok=True)
    (root / "crates/inkling2-core/src").mkdir(parents=True, exist_ok=True)
    (root / "crates/perence-spark/src").mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "crates/qwen4-kernels/kernels/inkling_sm121.cu").write_text(cu, encoding="utf-8")
    (root / "crates/inkling2-core/src/lib.rs").write_text(rs, encoding="utf-8")
    (root / "crates/perence-spark/src/main.rs").write_text(spark_rs, encoding="utf-8")
    al = root / "scripts/watchdog_allowlist.toml"
    al.write_text("[dead_kernel_allowlist]\n", encoding="utf-8")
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
        self.assertEqual(res.allowlisted_kernels, [])
        cuda_syms = watchdog_static.collect_cuda_kernels(repo_root)
        self.assertEqual(res.total_kernels, len(cuda_syms))
        self.assertEqual(res.referenced_kernels, res.total_kernels)
        self.assertIn("gdn_verify_deferred_replay_pro6000_sm120a", cuda_syms)
        self.assertEqual(res.total_kernels, 241)
        self.assertLessEqual(sum(not s.endswith("_pro6000_sm120a") for s in cuda_syms), 225)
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


class InklingStaticTargetTests(unittest.TestCase):
    CLEAN_CU = 'extern "C" __global__ void inkling_live_kernel(int n) {}\n'
    CLEAN_RS = 'fn load() { let _ = opt("inkling_live_kernel"); }\n'
    HAZARD_CU = (
        'extern "C" __global__ void inkling_live_kernel(int n) {\n'
        "    griddepcontrol.launch_dependents;\n"
        "    cp.async.cg.shared.global [smem], [gmem], 16;\n"
        "}\n"
    )

    def test_inkling_target_clean_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_inkling_fixture(root, cu=self.CLEAN_CU, rs=self.CLEAN_RS)
            res = watchdog_static.audit_repo(root, al, target="inkling")
            self.assertEqual(res.errors, [])
            self.assertEqual(res.total_kernels, 1)
            self.assertEqual(res.referenced_kernels, 1)

    def test_inkling_target_catches_pdl_cp_async_cg_and_managed_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_inkling_fixture(
                root,
                cu=self.HAZARD_CU,
                rs=self.CLEAN_RS,
                spark_rs="fn alloc() { unsafe { cudaMallocManaged(ptr); } }\n",
            )
            res = watchdog_static.audit_repo(root, al, target="inkling")
            self.assertTrue(any("INKLING PDL HAZARD" in e for e in res.errors), res.errors)
            self.assertTrue(any("INKLING CP.ASYNC.CG HAZARD" in e for e in res.errors), res.errors)
            self.assertTrue(any("INKLING MANAGED MEMORY HAZARD" in e for e in res.errors), res.errors)

            res_qwen4 = watchdog_static.audit_repo(root, al)
            self.assertFalse(any("INKLING" in e for e in res_qwen4.errors), res_qwen4.errors)
            self.assertEqual(res_qwen4.total_kernels, 0)

    def test_inkling_target_ignores_hazard_words_in_comments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_inkling_fixture(
                root,
                cu="// griddepcontrol.launch_dependents; cp.async.cg are banned on GB10\n" + self.CLEAN_CU,
                rs="// cudaMallocManaged is banned in inkling2\n" + self.CLEAN_RS,
                spark_rs="/// GB10 has no cudaMallocManaged support.\nfn main() {}\n",
            )
            res = watchdog_static.audit_repo(root, al, target="inkling")
            self.assertEqual(res.errors, [])

    def test_all_target_also_catches_inkling_hazards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_inkling_fixture(root, cu=self.HAZARD_CU, rs=self.CLEAN_RS)
            res = watchdog_static.audit_repo(root, al, target="all")
            self.assertTrue(any("INKLING PDL HAZARD" in e for e in res.errors), res.errors)
            self.assertTrue(any("INKLING CP.ASYNC.CG HAZARD" in e for e in res.errors), res.errors)

    def test_main_defaults_to_qwen4_and_accepts_inkling_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            make_inkling_fixture(root, cu=self.HAZARD_CU, rs=self.CLEAN_RS)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(watchdog_static.main(["--root", str(root)]), 0)
                self.assertEqual(watchdog_static.main(["--root", str(root), "--target", "inkling"]), 1)

    def test_real_repo_default_qwen4_scan_ignores_inkling_kernels(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        qwen_syms = watchdog_static.collect_cuda_kernels(repo_root)
        self.assertFalse(
            any(sym.startswith("inkling_") for sym in qwen_syms),
            "default qwen4 scan must not collect inkling_* kernels",
        )
        inkling_cu = repo_root / "crates/qwen4-kernels/kernels/inkling_sm121.cu"
        if inkling_cu.exists():
            ink_syms = watchdog_static.collect_cuda_kernels(repo_root, target="inkling")
            self.assertTrue(any(sym.startswith("inkling_") for sym in ink_syms))


class ExtraKernelAndSm121GuardTests(unittest.TestCase):
    def test_pro6000_wrapper_enables_entry_and_memory_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            pro = root / "crates/perence-pro6000/kernels"
            pro.mkdir(parents=True)
            (pro / "qwen4_pro6000_sm120a.cu").write_text('#include "test.cuh"\n')
            (pro / "test.cuh").write_text(
                'extern "C" __global__ void missing_pro_k() {}\n'
                "void f() { cudaMallocManaged(p, 16); }\n"
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(any("DEAD KERNEL" in e and "missing_pro_k" in e for e in res.errors))
            self.assertTrue(any("MANAGED MEMORY HAZARD" in e and "test.cuh" in e for e in res.errors))
            self.assertNotIn("missing_pro_k", watchdog_static.collect_cuda_kernels(root, "inkling"))

    def test_stale_perence_pro6000_kernels_dir_is_not_scanned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            stale_dir = root / "crates/perence-pro6000/kernels"
            stale_dir.mkdir(parents=True, exist_ok=True)
            (stale_dir / "stale.cu").write_text(
                'extern "C" __global__ void stale_pro6000_k(int n) {}\n',
                encoding="utf-8",
            )
            syms = watchdog_static.collect_cuda_kernels(root)
            self.assertNotIn("stale_pro6000_k", syms)
            res = watchdog_static.audit_repo(root, al)
            self.assertEqual(res.errors, [])

    def test_extra_kernel_dirs_catch_managed_memory_and_4bit_kv_without_qkv_fp4_fp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            nemo_k = root / "crates/nemochonk/nemochonk-model/kernels"
            pro6000_k = root / "crates/NemoChunk-Nano-PB6000/kernels/sm120a"
            glim_k = root / "crates/muse-glimmer-5090/kernels/sm120a"
            nemo_k.mkdir(parents=True, exist_ok=True)
            pro6000_k.mkdir(parents=True, exist_ok=True)
            glim_k.mkdir(parents=True, exist_ok=True)
            (nemo_k / "mem.cu").write_text("void f() { cudaMallocManaged(p, 16); }\n", encoding="utf-8")
            (pro6000_k / "mem.cu").write_text("void g() { cuMemAllocManaged(p, 16, 1); }\n", encoding="utf-8")
            (glim_k / "kv.cuh").write_text(
                "static int g_qkv_fp4 = 1;\n"
                "struct Cache { uint8_t* kv_nvfp4_buf; };\n",
                encoding="utf-8",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(
                any("MANAGED MEMORY HAZARD" in e and "nemochonk/nemochonk-model/kernels/mem.cu" in e for e in res.errors),
                res.errors,
            )
            self.assertTrue(
                any("MANAGED MEMORY HAZARD" in e and "NemoChunk-Nano-PB6000/kernels/sm120a/mem.cu" in e for e in res.errors),
                res.errors,
            )
            self.assertTrue(
                any("4-BIT KV CACHE HAZARD" in e and "muse-glimmer-5090/kernels/sm120a/kv.cuh" in e for e in res.errors),
                res.errors,
            )
            self.assertFalse(any("g_qkv_fp4" in e for e in res.errors), res.errors)

    def test_extra_kernel_dirs_sm121_pdl_and_cp_async_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            nemo_k = root / "crates/nemochonk/nemochonk-model/kernels"
            pro6000_k = root / "crates/NemoChunk-Nano-PB6000/kernels/sm120a"
            glim_k = root / "crates/muse-glimmer-5090/kernels/sm120a"
            nemo_k.mkdir(parents=True, exist_ok=True)
            pro6000_k.mkdir(parents=True, exist_ok=True)
            glim_k.mkdir(parents=True, exist_ok=True)
            (nemo_k / "gb10.cuh").write_text(
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 1210)\n"
                'asm volatile("griddepcontrol.wait;" ::: "memory");\n'
                "#endif\n"
                'asm volatile("cp.async.cg.shared.global [%0], [%1], 16;");\n',
                encoding="utf-8",
            )
            (pro6000_k / "bad_pdl.cu").write_text(
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)\n"
                'asm volatile("griddepcontrol.wait;" ::: "memory");\n'
                "#endif\n",
                encoding="utf-8",
            )
            (pro6000_k / "good_pdl.cu").write_text(
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)\n"
                'asm volatile("griddepcontrol.wait;" ::: "memory");\n'
                "#endif\n",
                encoding="utf-8",
            )
            (glim_k / "bad_pdl.cuh").write_text(
                'asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n',
                encoding="utf-8",
            )
            (glim_k / "good_pdl.cuh").write_text(
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210)\n"
                "#else\n"
                'asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
                "#endif\n",
                encoding="utf-8",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(
                any("NEMOCHONK PDL HAZARD" in e and "gb10.cuh" in e for e in res.errors),
                res.errors,
            )
            self.assertTrue(
                any("NEMOCHONK CP.ASYNC.CG HAZARD" in e and "gb10.cuh" in e for e in res.errors),
                res.errors,
            )
            self.assertTrue(
                any("UNGUARDED SM121 PDL" in e and "bad_pdl.cu" in e for e in res.errors),
                res.errors,
            )
            self.assertTrue(
                any("UNGUARDED SM121 PDL" in e and "bad_pdl.cuh" in e for e in res.errors),
                res.errors,
            )
            self.assertFalse(any("good_pdl.cu" in e for e in res.errors), res.errors)
            self.assertFalse(any("good_pdl.cuh" in e for e in res.errors), res.errors)

    def test_cp_async_cg_l2_256b_requires_sm121_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            sm120_dir = root / "crates/qwen4-kernels/kernels/sm120"
            sm120_dir.mkdir(parents=True, exist_ok=True)
            (sm120_dir / "moe_bad.cuh").write_text(
                'asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;");\n',
                encoding="utf-8",
            )
            (sm120_dir / "moe_or_bug.cuh").write_text(
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) || (__CUDA_ARCH__ != 1210)\n"
                'asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;");\n'
                "#endif\n",
                encoding="utf-8",
            )
            (sm120_dir / "moe_good.cuh").write_text(
                "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 1210)\n"
                'asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;");\n'
                "#endif\n",
                encoding="utf-8",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertTrue(
                any("UNGUARDED SM121 L2::256B" in e and "moe_bad.cuh" in e for e in res.errors),
                res.errors,
            )
            self.assertTrue(
                any("UNGUARDED SM121 L2::256B" in e and "moe_or_bug.cuh" in e for e in res.errors),
                res.errors,
            )
            self.assertFalse(any("moe_good.cuh" in e for e in res.errors), res.errors)

    def test_v9p_pdl_helpers_in_common_cuh_require_sm121_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            sm120_dir = root / "crates/qwen4-kernels/kernels/sm120"
            sm120_dir.mkdir(parents=True, exist_ok=True)
            common = sm120_dir / "common.cuh"
            common.write_text(
                "__device__ __forceinline__ void v9p_pdl_wait_primary() {\n"
                "#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)\n"
                '    asm volatile("griddepcontrol.wait;" ::: "memory");\n'
                "#endif\n"
                "}\n"
                "__device__ __forceinline__ void v9p_pdl_launch_dependents() {\n"
                "#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)\n"
                '    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
                "#endif\n"
                "}\n",
                encoding="utf-8",
            )
            res_bad = watchdog_static.audit_repo(root, al)
            self.assertTrue(
                any("MISSING SM121 GUARD (v9p_pdl)" in e and "v9p_pdl_wait_primary" in e for e in res_bad.errors),
                res_bad.errors,
            )
            self.assertTrue(
                any("MISSING SM121 GUARD (v9p_pdl)" in e and "v9p_pdl_launch_dependents" in e for e in res_bad.errors),
                res_bad.errors,
            )
            self.assertFalse(
                any("UNGUARDED SM121 PDL" in e and "common.cuh" in e for e in res_bad.errors),
                res_bad.errors,
            )

            common.write_text(
                "__device__ __forceinline__ void v9p_pdl_wait_primary() {\n"
                "#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && \\\n"
                "    (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)\n"
                '    asm volatile("griddepcontrol.wait;" ::: "memory");\n'
                "#endif\n"
                "}\n"
                "__device__ __forceinline__ void v9p_pdl_launch_dependents() {\n"
                "#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)\n"
                '    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n'
                "#endif\n"
                "}\n",
                encoding="utf-8",
            )
            res_good = watchdog_static.audit_repo(root, al)
            self.assertEqual(res_good.errors, [])

    def test_kv_cache_dtype_enum_rejects_4bit_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            cfg_dir = root / "crates/muse-glimmer-5090/src"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg = cfg_dir / "model_config.rs"
            cfg.write_text(
                "pub enum KvCacheDType {\n    Fp8E4M3,\n    Bf16,\n    Nvfp4,\n}\n",
                encoding="utf-8",
            )
            res_bad = watchdog_static.audit_repo(root, al)
            self.assertTrue(
                any("4-BIT KV CACHE HAZARD" in e and "Nvfp4" in e for e in res_bad.errors),
                res_bad.errors,
            )
            cfg.write_text(
                "pub enum KvCacheDType {\n    Fp8E4M3,\n    Bf16,\n}\n",
                encoding="utf-8",
            )
            res_good = watchdog_static.audit_repo(root, al)
            self.assertEqual(res_good.errors, [])

    def test_extra_kernel_checks_ignore_comments_and_preserve_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            al = make_fixture(root, cu="", rs="fn noop() {}\n")
            glim_k = root / "crates/muse-glimmer-5090/kernels/sm120a"
            glim_k.mkdir(parents=True, exist_ok=True)
            (glim_k / "comments.cuh").write_text(
                "/*\n"
                " * griddepcontrol.wait;\n"
                " * cudaMallocManaged\n"
                " * kv_fp4\n"
                " */\n"
                "// cp.async.cg.shared.global.L2::256B\n"
                'asm volatile("griddepcontrol.wait;" ::: "memory");\n',
                encoding="utf-8",
            )
            res = watchdog_static.audit_repo(root, al)
            self.assertEqual(len(res.errors), 1, res.errors)
            self.assertIn("comments.cuh:7", res.errors[0])


if __name__ == "__main__":
    unittest.main()
