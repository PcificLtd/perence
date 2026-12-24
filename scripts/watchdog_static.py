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
6. Batch 7 static threshold guards (`GENERIC_POST_TOK0_MIN_TOKENS_DISCRETE >= 1024`,
   `QSA_DISCRETE_PREFILL_MIN_LEN <= 4096`).
7. Cross-target CUDA/KV static guards (default `--target qwen4|all`):
   - `crates/qwen4-kernels/kernels/sm120/common.cuh` `v9p_pdl_*` guards `__CUDA_ARCH__ != 1210`.
   - `crates/nemochonk/nemochonk-model/kernels` (GB10 `sm_121a`): zero PDL/`griddepcontrol`,
     zero `cp.async.cg`, zero managed memory, zero 4-bit KV cache.
   - `crates/qwen4-kernels/kernels` (non-Inkling), `crates/perence-5090/kernels`,
     `crates/NemoChunk-Nano-PB6000/kernels`, and `crates/muse-glimmer-5090/kernels`:
     PDL/`griddepcontrol` and `cp.async.cg.shared.global.L2::256B` guarded with
     `__CUDA_ARCH__ != 1210`, zero managed memory, zero 4-bit KV cache.
   - `KvCacheDType` enums allow only FP8 E4M3 or BF16 (never 4-bit variants).
8. Additive Inkling target (`--target inkling|all`; default `--target qwen4` is unchanged and
   does not scan Inkling sources): zero `griddepcontrol`/PDL and zero `cp.async.cg` in
   `crates/qwen4-kernels/kernels/inkling_sm121*`, and zero `cudaMallocManaged` calls in
   `crates/inkling2-*` / `crates/perence-spark/src/`.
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

TARGET_CHOICES = ("qwen4", "inkling", "all")
INKLING_KERNEL_FILE_PREFIX = "inkling_sm121"
INKLING_PDL_RE = re.compile(
    r"\bgriddepcontrol\b|\bcudaGridDependencySynchronize\b|\bcudaTriggerProgrammaticLaunchCompletion\b"
)
INKLING_CP_ASYNC_CG_RE = re.compile(r"cp\.async\.cg\b")
CP_ASYNC_CG_L2_256B_RE = re.compile(r"cp\.async\.cg\.shared\.global\.L2::256B\b")
MANAGED_MEMORY_RE = re.compile(r"\b(?:cudaMallocManaged|cuMemAllocManaged)\b")
KV_4BIT_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:kv_(?:cache_)?(?:q4|int4|u4|fp4|nvfp4|e2m1|4bit|four_?bit)"
    r"|(?:q4|int4|u4|fp4|nvfp4|e2m1|4bit|four_?bit)_kv)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
KV_DTYPE_ENUM_RE = re.compile(r"pub\s+enum\s+KvCacheDType\s*\{([^}]*)\}", re.S)
KV_4BIT_VARIANT_RE = re.compile(
    r"\b[A-Za-z0-9_]*(?:nvfp4|fp4|int4|uint4|u4|q4|e2m1|4bit|fourbit|four_bit)[A-Za-z0-9_]*\b",
    re.IGNORECASE,
)
ARCH_NE_1210_RE = re.compile(
    r"(?:\b__CUDA_ARCH__\s*!=\s*1210\b|\b1210\s*!=\s*__CUDA_ARCH__\b"
    r"|\b__CUDA_ARCH__\s*<\s*1210\b|\b1210\s*>\s*__CUDA_ARCH__\b"
    r"|\b__CUDA_ARCH__\s*==\s*1200\b|\b1200\s*==\s*__CUDA_ARCH__\b)"
)
ARCH_EQ_1210_RE = re.compile(r"(?:\b__CUDA_ARCH__\s*==\s*1210\b|\b1210\s*==\s*__CUDA_ARCH__\b)")
V9P_PDL_FN_RE = re.compile(r"\bvoid\s+(v9p_pdl_[A-Za-z0-9_]*)\s*\([^)]*\)\s*\{")
COMMENTS_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
CUDA_EXTS = ("*.cu", "*.cuh", "*.h", "*.cpp", "*.c", "*.cc")
NEMOCHONK_KERNEL_DIR = "crates/nemochonk/nemochonk-model/kernels"
EXTRA_KERNEL_DIRS = (
    NEMOCHONK_KERNEL_DIR,
    "crates/NemoChunk-Nano-PB6000/kernels",
    "crates/muse-glimmer-5090/kernels",
)
QWEN_KERNEL_DIRS = (
    "crates/qwen4-kernels/kernels",
    "crates/perence-5090/kernels",
)
KV_DTYPE_SRC_DIRS = (
    "crates/qwen4-core/src",
    "crates/nemochonk/nemochonk-core/src",
    "crates/NemoChunk-Nano-PB6000/src",
    "crates/muse-glimmer-5090/src",
)


@dataclass
class AuditResult:
    total_kernels: int = 0
    referenced_kernels: int = 0
    allowlisted_kernels: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def strip_line_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def strip_block_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


def strip_comments_preserve_lines(text: str) -> str:
    return COMMENTS_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _strip_outer_parens(expr: str) -> str:
    expr = expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        depth = 0
        wraps_all = True
        for i, ch in enumerate(expr):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(expr) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            expr = expr[1:-1].strip()
        else:
            break
    return expr


def _split_top_level(expr: str, op: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    oplen = len(op)
    while i < len(expr):
        ch = expr[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and expr.startswith(op, i):
            parts.append(expr[start:i].strip())
            i += oplen
            start = i
            continue
        i += 1
    parts.append(expr[start:].strip())
    return parts


def _expr_holds_for_1210(expr: str) -> bool:
    expr = _strip_outer_parens(expr)
    if not expr:
        return False
    or_parts = _split_top_level(expr, "||")
    if len(or_parts) > 1:
        return any(_expr_holds_for_1210(p) for p in or_parts)
    and_parts = _split_top_level(expr, "&&")
    if len(and_parts) > 1:
        return all(_expr_holds_for_1210(p) for p in and_parts)
    return bool(
        ARCH_EQ_1210_RE.fullmatch(expr)
        or re.fullmatch(r"defined\s*\(?\s*__CUDA_ARCH__\s*\)?", expr)
    )


def _expr_excludes_1210(expr: str) -> bool:
    expr = _strip_outer_parens(expr)
    if not expr:
        return False
    or_parts = _split_top_level(expr, "||")
    if len(or_parts) > 1:
        return all(_expr_excludes_1210(p) for p in or_parts)
    and_parts = _split_top_level(expr, "&&")
    if len(and_parts) > 1:
        return any(_expr_excludes_1210(p) for p in and_parts)
    if expr.startswith("!"):
        return _expr_holds_for_1210(expr[1:])
    return bool(ARCH_NE_1210_RE.fullmatch(expr))


def compute_sm121_guarded_lines(clean_text: str) -> set[int]:
    """Return 1-based line numbers enclosed in a preprocessor guard excluding __CUDA_ARCH__ == 1210."""
    lines = clean_text.splitlines()
    guarded: set[int] = set()
    stack: list[tuple[bool, bool]] = []
    i = 0
    while i < len(lines):
        lineno = i + 1
        raw = lines[i]
        stripped = raw.lstrip()
        if stripped.startswith("#"):
            directive = stripped
            while directive.rstrip().endswith("\\") and i + 1 < len(lines):
                directive = directive.rstrip()[:-1] + " " + lines[i + 1].strip()
                i += 1
            m_if = re.match(r"^#\s*if\b(.*)", directive)
            m_elif = re.match(r"^#\s*elif\b(.*)", directive)
            if m_if:
                cond = m_if.group(1).strip()
                stack.append((_expr_excludes_1210(cond), _expr_holds_for_1210(cond)))
            elif re.match(r"^#\s*if(?:n)?def\b", directive):
                stack.append((False, False))
            elif m_elif and stack:
                cond = m_elif.group(1).strip()
                _, prior_holds = stack[-1]
                stack[-1] = (prior_holds or _expr_excludes_1210(cond), prior_holds or _expr_holds_for_1210(cond))
            elif re.match(r"^#\s*else\b", directive) and stack:
                _, prior_holds = stack[-1]
                stack[-1] = (prior_holds, False)
            elif re.match(r"^#\s*endif\b", directive) and stack:
                stack.pop()
        elif any(excl for excl, _ in stack):
            guarded.add(lineno)
        i += 1
    return guarded


def audit_v9p_pdl_guards(common_path: pathlib.Path, rel: str) -> tuple[list[str], set[int]]:
    """Verify every PDL instruction inside `v9p_pdl_*` helpers guards `__CUDA_ARCH__ != 1210`."""
    clean = strip_comments_preserve_lines(common_path.read_text(encoding="utf-8", errors="replace"))
    guarded = compute_sm121_guarded_lines(clean)
    lines = clean.splitlines()
    errors: list[str] = []
    flagged_lines: set[int] = set()
    for m in V9P_PDL_FN_RE.finditer(clean):
        fn_name = m.group(1)
        brace_open = m.end() - 1
        depth = 0
        brace_close = len(clean)
        for pos in range(brace_open, len(clean)):
            if clean[pos] == "{":
                depth += 1
            elif clean[pos] == "}":
                depth -= 1
                if depth == 0:
                    brace_close = pos
                    break
        start_line = clean.count("\n", 0, brace_open) + 1
        end_line = clean.count("\n", 0, brace_close) + 1
        for lineno in range(start_line, min(end_line, len(lines)) + 1):
            if INKLING_PDL_RE.search(lines[lineno - 1]) and lineno not in guarded:
                errors.append(
                    f"MISSING SM121 GUARD (v9p_pdl): `{rel}:{lineno}` ({fn_name}) must guard `__CUDA_ARCH__ != 1210`."
                )
                flagged_lines.add(lineno)
    return errors, flagged_lines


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


def _is_inkling_kernel_path(path: pathlib.Path) -> bool:
    return path.name.startswith(INKLING_KERNEL_FILE_PREFIX) or INKLING_KERNEL_FILE_PREFIX in path.parts


def _valid_target(target: str) -> str:
    if target not in TARGET_CHOICES:
        raise ValueError(f"unknown watchdog target {target!r} (expected one of {TARGET_CHOICES})")
    return target


def qwen_kernel_dirs(root: pathlib.Path) -> tuple[str, ...]:
    pro = "crates/perence-pro6000/kernels"
    if (root / pro / "qwen4_pro6000_sm120a.cu").is_file():
        return (*QWEN_KERNEL_DIRS, pro)
    return QWEN_KERNEL_DIRS


def collect_cuda_kernels(root: pathlib.Path, target: str = "qwen4") -> dict[str, list[str]]:
    _valid_target(target)
    kernel_dirs = [root / path for path in qwen_kernel_dirs(root)]
    syms: dict[str, list[str]] = {}
    for kdir in kernel_dirs:
        if not kdir.exists():
            continue
        for ext in ("*.cu", "*.cuh"):
            for f in sorted(kdir.rglob(ext)):
                is_inkling = _is_inkling_kernel_path(f)
                if target == "qwen4" and is_inkling:
                    continue
                if target == "inkling" and not is_inkling:
                    continue
                text = strip_line_comments(f.read_text(encoding="utf-8", errors="replace"))
                rel = str(f.relative_to(root))
                for m in GLOBAL_KERNEL_RE.finditer(text):
                    syms.setdefault(m.group(1), []).append(rel)
    return syms


def collect_inkling_kernel_files(root: pathlib.Path) -> list[pathlib.Path]:
    """Every `crates/qwen4-kernels/kernels/inkling_sm121*` CUDA source file (file or directory tree)."""
    kdir = root / "crates/qwen4-kernels/kernels"
    if not kdir.exists():
        return []
    out: list[pathlib.Path] = []
    for p in sorted(kdir.glob(f"{INKLING_KERNEL_FILE_PREFIX}*")):
        if p.is_file() and p.suffix in (".cu", ".cuh", ".h", ".cpp", ".c", ".cc"):
            out.append(p)
        elif p.is_dir():
            for ext in ("*.cu", "*.cuh", "*.h", "*.cpp", "*.c", "*.cc"):
                out.extend(sorted(p.rglob(ext)))
    return sorted(set(out))


def collect_kernel_files_in_dirs(
    root: pathlib.Path, rel_dirs: tuple[str, ...], *, skip_inkling: bool = False
) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for rel_dir in rel_dirs:
        kdir = root / rel_dir
        if not kdir.exists():
            continue
        for ext in CUDA_EXTS:
            for p in sorted(kdir.rglob(ext)):
                if skip_inkling and _is_inkling_kernel_path(p):
                    continue
                out.append(p)
    return sorted(set(out))


def collect_inkling_rust_dirs(root: pathlib.Path) -> list[pathlib.Path]:
    """`crates/inkling2-*` crate roots plus `crates/perence-spark/src/` (additive Inkling scan)."""
    crates = root / "crates"
    if not crates.exists():
        return []
    dirs = [p for p in sorted(crates.glob("inkling2-*")) if p.is_dir()]
    spark_src = crates / "perence-spark/src"
    if spark_src.exists():
        dirs.append(spark_src)
    elif (crates / "perence-spark").exists():
        dirs.append(crates / "perence-spark")
    return dirs


def collect_prod_rust_sources(root: pathlib.Path, target: str = "qwen4") -> dict[pathlib.Path, str]:
    _valid_target(target)
    src_dirs = [
        root / "crates/qwen4-server/src",
        root / "crates/qwen4-kernels/src",
        root / "crates/perence-5090/src",
        root / "crates/perence-pro6000/src",
    ]
    if target in ("inkling", "all"):
        src_dirs.extend(collect_inkling_rust_dirs(root))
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


def audit_repo(root: pathlib.Path, allowlist_path: pathlib.Path, target: str = "qwen4") -> AuditResult:
    _valid_target(target)
    res = AuditResult()
    allowlist, allow_errs = load_allowlist(allowlist_path)
    res.errors.extend(allow_errs)

    cuda_syms = collect_cuda_kernels(root, target=target)
    rust_sources = collect_prod_rust_sources(root, target=target)
    rust_blob = "\n".join(rust_sources.values())

    res.total_kernels = len(cuda_syms)

    for sym, files in sorted(cuda_syms.items()):
        if f'"{sym}"' in rust_blob:
            res.referenced_kernels += 1
        elif sym in allowlist:
            res.allowlisted_kernels.append(sym)
        else:
            res.errors.append(
                f"DEAD KERNEL: `{sym}` in {files} has no production Rust loader and is not allowlisted."
            )

    if target in ("qwen4", "all"):
        for sym in sorted(allowlist):
            if sym not in cuda_syms:
                res.errors.append(f"STALE ALLOWLIST ENTRY: `{sym}` no longer exists in CUDA sources.")

    prod_ge = collect_gpu_engine_prod_blob(root, rust_sources)
    if prod_ge and target in ("qwen4", "all"):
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

    for fpath, prod_txt in rust_sources.items():
        rel = fpath.relative_to(root)
        for m in KILL_SWITCH_RE.finditer(prod_txt):
            fn_name, body = m.group(1), strip_line_comments(m.group(2)).strip()
            if body in ("false", "return false;"):
                res.errors.append(
                    f"HARDCODED KILL SWITCH: `{rel}` defines `fn {fn_name}(...) -> false`."
                )

    for fpath, prod_txt in rust_sources.items():
        rel = str(fpath.relative_to(root))
        clean = strip_line_comments(prod_txt)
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

    scripts_dir = root / "scripts"
    if target in ("qwen4", "all") and scripts_dir.exists():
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

    if prod_ge and target in ("qwen4", "all"):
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

    if target in ("qwen4", "all"):
        common_cuh = root / "crates/qwen4-kernels/kernels/sm120/common.cuh"
        v9p_flagged: dict[str, set[int]] = {}
        if common_cuh.exists():
            rel_common = str(common_cuh.relative_to(root))
            v9p_errs, flagged = audit_v9p_pdl_guards(common_cuh, rel_common)
            res.errors.extend(v9p_errs)
            v9p_flagged[rel_common] = flagged

        scanned_kfiles = collect_kernel_files_in_dirs(
            root, qwen_kernel_dirs(root), skip_inkling=True
        ) + collect_kernel_files_in_dirs(root, EXTRA_KERNEL_DIRS)
        for fpath in sorted(set(scanned_kfiles)):
            rel = str(fpath.relative_to(root))
            clean = strip_comments_preserve_lines(fpath.read_text(encoding="utf-8", errors="replace"))
            is_nemochonk = rel.startswith(f"{NEMOCHONK_KERNEL_DIR}/")
            guarded = set() if is_nemochonk else compute_sm121_guarded_lines(clean)
            skip_pdl_lines = v9p_flagged.get(rel, set())
            for lineno, line in enumerate(clean.splitlines(), 1):
                if MANAGED_MEMORY_RE.search(line):
                    res.errors.append(
                        f"MANAGED MEMORY HAZARD: `{rel}:{lineno}` references cudaMallocManaged/cuMemAllocManaged."
                    )
                if KV_4BIT_RE.search(line):
                    res.errors.append(
                        f"4-BIT KV CACHE HAZARD: `{rel}:{lineno}` references 4-bit KV cache (FP8 E4M3 or BF16 only)."
                    )
                if is_nemochonk:
                    if INKLING_PDL_RE.search(line):
                        res.errors.append(
                            f"NEMOCHONK PDL HAZARD: `{rel}:{lineno}` must contain zero griddepcontrol/PDL instructions on GB10 sm_121a."
                        )
                    if INKLING_CP_ASYNC_CG_RE.search(line):
                        res.errors.append(
                            f"NEMOCHONK CP.ASYNC.CG HAZARD: `{rel}:{lineno}` must contain zero cp.async.cg instructions on GB10 sm_121a."
                        )
                else:
                    if lineno not in skip_pdl_lines and INKLING_PDL_RE.search(line) and lineno not in guarded:
                        res.errors.append(
                            f"UNGUARDED SM121 PDL: `{rel}:{lineno}` must guard `__CUDA_ARCH__ != 1210`."
                        )
                    if CP_ASYNC_CG_L2_256B_RE.search(line) and lineno not in guarded:
                        res.errors.append(
                            f"UNGUARDED SM121 L2::256B: `{rel}:{lineno}` must guard `__CUDA_ARCH__ != 1210`."
                        )

        for rel_dir in KV_DTYPE_SRC_DIRS:
            sdir = root / rel_dir
            if not sdir.exists():
                continue
            for fpath in sorted(sdir.rglob("*.rs")):
                if "tests" in fpath.relative_to(sdir).parts:
                    continue
                prod_txt = strip_comments_preserve_lines(
                    strip_rust_tests_module(fpath.read_text(encoding="utf-8", errors="replace"))
                )
                rel = str(fpath.relative_to(root))
                for m_enum in KV_DTYPE_ENUM_RE.finditer(prod_txt):
                    for m_var in KV_4BIT_VARIANT_RE.finditer(m_enum.group(1)):
                        res.errors.append(
                            f"4-BIT KV CACHE HAZARD: `{rel}` defines disallowed KvCacheDType variant `{m_var.group(0)}`."
                        )

    if target in ("inkling", "all"):
        for fpath in collect_inkling_kernel_files(root):
            rel = str(fpath.relative_to(root))
            clean = strip_line_comments(
                strip_block_comments(fpath.read_text(encoding="utf-8", errors="replace"))
            )
            if INKLING_PDL_RE.search(clean):
                res.errors.append(
                    f"INKLING PDL HAZARD: `{rel}` must contain zero griddepcontrol/PDL instructions in inkling_sm121*."
                )
            if INKLING_CP_ASYNC_CG_RE.search(clean):
                res.errors.append(
                    f"INKLING CP.ASYNC.CG HAZARD: `{rel}` must contain zero cp.async.cg instructions in inkling_sm121*."
                )
        for sdir in collect_inkling_rust_dirs(root):
            for ext in ("*.rs", "*.cu", "*.cuh", "*.cpp", "*.c", "*.h", "*.cc"):
                for fpath in sorted(sdir.rglob(ext)):
                    if "tests" in fpath.relative_to(sdir).parts:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="replace")
                    if fpath.suffix == ".rs":
                        text = strip_rust_tests_module(text)
                    clean = strip_line_comments(strip_block_comments(text))
                    if "cudaMallocManaged" in clean:
                        rel = str(fpath.relative_to(root))
                        res.errors.append(
                            f"INKLING MANAGED MEMORY HAZARD: `{rel}` must contain zero cudaMallocManaged calls in crates/inkling2-*/perence-spark."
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
    parser.add_argument(
        "--target",
        choices=TARGET_CHOICES,
        default="qwen4",
        help=(
            "Watchdog target. `qwen4` (default) is unchanged and scans no Inkling sources. "
            "`inkling` scans only `inkling_sm121*` kernels plus `crates/inkling2-*` and "
            "`crates/perence-spark/src/`. `all` scans both."
        ),
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    allowlist_path = args.allowlist.resolve() if args.allowlist else (root / "scripts/watchdog_allowlist.toml")

    result = audit_repo(root, allowlist_path, target=args.target)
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
