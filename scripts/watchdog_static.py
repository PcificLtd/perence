#!/usr/bin/env python3
"""Layer 1 Static Pre-Build & CI Dead-Code and Performance-Invariant Watchdog.

Checks:
1. Every `__global__ void <sym>` across `crates/qwen4-kernels/kernels/*.cu{,h}` and
   `crates/perence-5090/kernels/*.cu{,h}` is referenced by a Rust production loader
   (or explicitly listed with a reason + date in `scripts/watchdog_allowlist.toml`).
2. Every `CudaFunction` field in `struct Kernels` has at least one production dispatch
   or launch site beyond its field declaration and `opt(...)` loader.
3. Zero hardcoded `false` / `return false;` kill-switch bodies in `fn should_use_*` or
   `fn can_use_*` predicates across production Rust sources.
4. Zero hot-path CUDA synchronization or allocation hazards:
   - No `cuCtxSynchronize` inside decode/verify hot loops.
   - No `cudaMallocManaged` / `cuMemAllocManaged` in production Rust or CUDA sources.
   - No direct `cuCtxSetLimit` outside approved backend/regime-switch wrappers.
5. Every `nvcc ... -cubin` command in `scripts/` uses a Blackwell `a`-suffixed target
   (`sm_120a` or `sm_121a`) rather than bare `sm_120` / `sm_121`.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tomllib
from dataclasses import dataclass, field


GLOBAL_KERNEL_RE = re.compile(
    r"__global__[^{;]*?\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.S,
)
KILL_SWITCH_RE = re.compile(
    r"fn\s+((?:should_use|can_use)_[A-Za-z0-9_]+)\s*\([^)]*\)\s*->\s*bool\s*\{([^}]*)\}",
    re.S,
)
NVCC_ARCH_RE = re.compile(r"nvcc\b[^\n]*?(?:-arch=|-gencode\s+arch=compute_)sm_12([01])(?![a-zA-Z0-9_])")
NVCC_SM120A_BASE_ONLY_RE = re.compile(
    r"nvcc\b[^\n]*?(?:sm_120a|compute_120a)[^\n]*?\bqwen4_sm120\.cu\b"
)


@dataclass
class AuditResult:
    total_kernels: int = 0
    referenced_kernels: int = 0
    allowlisted_kernels: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def strip_line_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def strip_rust_tests_module(text: str) -> str:
    idx = text.find("#[cfg(test)]\nmod tests")
    if idx != -1:
        return text[:idx]
    idx = text.find("#[cfg(test)]\r\nmod tests")
    if idx != -1:
        return text[:idx]
    return text


def load_allowlist(path: pathlib.Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    errors: list[str] = []
    if not path.exists():
        return {}, [f"Missing allowlist file: {path}"]
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    raw = data.get("dead_kernel_allowlist", {})
    valid: dict[str, dict[str, str]] = {}
    for sym, entry in raw.items():
        if not isinstance(entry, dict):
            errors.append(f"Allowlist entry `{sym}` must be a table with added_date and reason.")
            continue
        date = str(entry.get("added_date", "")).strip()
        reason = str(entry.get("reason", "")).strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            errors.append(f"Allowlist entry `{sym}` has invalid added_date `{date}` (expected YYYY-MM-DD).")
        if len(reason) < 8:
            errors.append(f"Allowlist entry `{sym}` must provide a descriptive reason.")
        valid[sym] = {"added_date": date, "reason": reason}
    return valid, errors


def collect_cuda_kernels(root: pathlib.Path) -> dict[str, list[str]]:
    kernel_dirs = [
        root / "crates/qwen4-kernels/kernels",
        root / "crates/perence-5090/kernels",
        root / "crates/perence-pro6000/kernels",
    ]
    syms: dict[str, list[str]] = {}
    for kdir in kernel_dirs:
        if not kdir.exists():
            continue
        for ext in ("*.cu", "*.cuh"):
            for f in sorted(kdir.rglob(ext)):
                text = strip_line_comments(f.read_text(encoding="utf-8", errors="replace"))
                rel = str(f.relative_to(root))
                for m in GLOBAL_KERNEL_RE.finditer(text):
                    syms.setdefault(m.group(1), []).append(rel)
    return syms


def collect_prod_rust_sources(root: pathlib.Path) -> dict[pathlib.Path, str]:
    src_dirs = [
        root / "crates/qwen4-server/src",
        root / "crates/qwen4-kernels/src",
        root / "crates/perence-5090/src",
        root / "crates/perence-pro6000/src",
    ]
    out: dict[pathlib.Path, str] = {}
    for sdir in src_dirs:
        if not sdir.exists():
            continue
        for f in sorted(sdir.rglob("*.rs")):
            if "tests" in f.relative_to(sdir).parts:
                continue
            out[f] = strip_rust_tests_module(f.read_text(encoding="utf-8", errors="replace"))
    return out


def collect_gpu_engine_prod_blob(root: pathlib.Path, rust_sources: dict[pathlib.Path, str]) -> str:
    """Return concatenated production Rust source for `gpu_engine` (single file or split directory)."""
    gpu_engine_file = root / "crates/qwen4-server/src/gpu_engine.rs"
    gpu_engine_dir = root / "crates/qwen4-server/src/gpu_engine"
    chunks: list[str] = []
    if gpu_engine_file in rust_sources:
        chunks.append(rust_sources[gpu_engine_file])
    for fpath in sorted(rust_sources):
        try:
            fpath.relative_to(gpu_engine_dir)
        except ValueError:
            continue
        chunks.append(rust_sources[fpath])
    return "\n".join(chunks)


def audit_repo(root: pathlib.Path, allowlist_path: pathlib.Path) -> AuditResult:
    res = AuditResult()
    allowlist, allow_errs = load_allowlist(allowlist_path)
    res.errors.extend(allow_errs)

    cuda_syms = collect_cuda_kernels(root)
    rust_sources = collect_prod_rust_sources(root)
    rust_blob = "\n".join(rust_sources.values())

    res.total_kernels = len(cuda_syms)

    # 1. Check every __global__ kernel has a production Rust loader or allowlist entry.
    for sym, files in sorted(cuda_syms.items()):
        if f'"{sym}"' in rust_blob:
            res.referenced_kernels += 1
        elif sym in allowlist:
            res.allowlisted_kernels.append(sym)
        else:
            res.errors.append(
                f"DEAD KERNEL: `{sym}` in {files} has no production Rust loader and is not allowlisted."
            )

    # Flag stale allowlist entries that no longer exist in CUDA sources.
    for sym in sorted(allowlist):
        if sym not in cuda_syms:
            res.errors.append(f"STALE ALLOWLIST ENTRY: `{sym}` no longer exists in CUDA sources.")

    # 2. Check struct Kernels fields across gpu_engine (single file or split directory)
    #    have >= 3 hits in production code (declaration + loader + at least 1 launch/dispatch site).
    prod_ge = collect_gpu_engine_prod_blob(root, rust_sources)
    if prod_ge:
        m_struct = re.search(r"struct Kernels\s*\{(.*?)\n\s*\}", prod_ge, re.S)
        if m_struct:
            prod_ge_no_strs = re.sub(r'"(?:\\.|[^"\\])*"', '""', strip_line_comments(prod_ge))
            fields = re.findall(
                r"^\s+(?:pub(?:\([^)]*\))?\s+)?([a-z0-9_]+)\s*:\s*(?:Option<)?CudaFunction",
                m_struct.group(1),
                re.M,
            )
            for fld in fields:
                hits = len(re.findall(rf"\b{re.escape(fld)}\b", prod_ge_no_strs))
                if hits <= 2:
                    res.errors.append(
                        f"UNLAUNCHED KERNEL HANDLE: `Kernels::{fld}` has only {hits} production references."
                    )

    # 3. Check hardcoded `return false` / `false` kill-switch predicates.
    for fpath, prod_txt in rust_sources.items():
        rel = fpath.relative_to(root)
        for m in KILL_SWITCH_RE.finditer(prod_txt):
            fn_name, body = m.group(1), strip_line_comments(m.group(2)).strip()
            if body in ("false", "return false;"):
                res.errors.append(
                    f"HARDCODED KILL SWITCH: `{rel}` defines `fn {fn_name}(...) -> false`."
                )

    # 4. Check CUDA hot-path hazards in production Rust sources.
    for fpath, prod_txt in rust_sources.items():
        rel = str(fpath.relative_to(root))
        clean = strip_line_comments(prod_txt)
        # Direct cuCtxSetLimit / cuCtxSynchronize / cuMemAllocManaged calls are only allowed
        # inside low-level CUDA driver FFI wrappers in backend.rs (never on server hot paths).
        if not rel.endswith("crates/qwen4-kernels/src/backend.rs"):
            if "cudaMallocManaged" in clean or "cuMemAllocManaged" in clean:
                res.errors.append(
                    f"MANAGED MEMORY HAZARD: `{rel}` references cudaMallocManaged/cuMemAllocManaged on hot server path."
                )
            if re.search(r"\bcu_ctx_set_limit\b|\bcuCtxSetLimit\b", clean):
                res.errors.append(
                    f"HOT-PATH SYNC HAZARD: `{rel}` invokes `cuCtxSetLimit` outside backend.rs."
                )
            if re.search(r"\bcu_ctx_synchronize\b|\bcuCtxSynchronize\b", clean):
                res.errors.append(
                    f"HOT-PATH SYNC HAZARD: `{rel}` invokes `cuCtxSynchronize` in production server code."
                )

    # 5. Check nvcc -cubin commands in scripts/ use sm_120a / sm_121a arch suffixes.
    scripts_dir = root / "scripts"
    if scripts_dir.exists():
        for f in sorted(scripts_dir.rglob("*")):
            if not f.is_file() or f.suffix not in (".sh", ".py", ".bash"):
                continue
            if f.name in ("watchdog_static.py", "test_watchdog_static.py"):
                continue
            txt = f.read_text(encoding="utf-8", errors="replace")
            for m in NVCC_ARCH_RE.finditer(txt):
                rel = f.relative_to(root)
                res.errors.append(
                    f"MISSING BLACKWELL 'a' SUFFIX: `{rel}` uses `sm_12{m.group(1)}` instead of `sm_12{m.group(1)}a`."
                )
            for _m in NVCC_SM120A_BASE_ONLY_RE.finditer(txt):
                rel = f.relative_to(root)
                res.errors.append(
                    f"MISSING WIDE-SM120A OVERLAY: `{rel}` compiles `qwen4_sm120.cu` for `sm_120a` instead of `qwen4_rtx5090_sm120a.cu` (omits the 7 wide-SM Blackwell kernels)."
                )

    # 6. Batch 7 static regression guards (Tripwires 13 & 16):
    #    - GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE >= 1024 (prevents 180-230ms short-prompt checkpoint stalls)
    #    - QSA_DISCRETE_PREFILL_MIN_LEN <= 4096 (prevents dense 8K Chunk-1 prefill regression)
    if prod_ge:
        prod_ge_clean = strip_line_comments(prod_ge)
        m_gen = re.search(
            r"const\s+GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE\s*:\s*usize\s*=\s*([0-9_]+)\s*;",
            prod_ge_clean,
        )
        if m_gen:
            val = int(m_gen.group(1).replace("_", ""))
            if val < 1024:
                res.errors.append(
                    f"BATCH7 TRIPWIRE 13 REGRESSION: `GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE` is {val} (< 1024)."
                )
        m_qsa = re.search(
            r"const\s+QSA_DISCRETE_PREFILL_MIN_LEN\s*:\s*usize\s*=\s*([0-9_]+)\s*;",
            prod_ge_clean,
        )
        if m_qsa:
            val = int(m_qsa.group(1).replace("_", ""))
            if val > 4096:
                res.errors.append(
                    f"BATCH7 TRIPWIRE 16 REGRESSION: `QSA_DISCRETE_PREFILL_MIN_LEN` is {val} (> 4096)."
                )

    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Perence Layer 1 Static Dead-Code & Invariant Watchdog")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."), help="Repository root")
    parser.add_argument(
        "--allowlist",
        type=pathlib.Path,
        default=None,
        help="Path to watchdog_allowlist.toml (defaults to <root>/scripts/watchdog_allowlist.toml)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    allowlist_path = args.allowlist.resolve() if args.allowlist else (root / "scripts/watchdog_allowlist.toml")

    result = audit_repo(root, allowlist_path)
    print(
        f"[watchdog_static] kernels_total={result.total_kernels} "
        f"referenced={result.referenced_kernels} "
        f"allowlisted={len(result.allowlisted_kernels)} "
        f"errors={len(result.errors)}"
    )
    if result.errors:
        for err in result.errors:
            print(f"  FAIL: {err}", file=sys.stderr)
        return 1
    print("[watchdog_static] PASS: zero dead kernels, zero kill switches, zero CUDA hot-path hazards.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
