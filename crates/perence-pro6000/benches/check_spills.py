import argparse
import json
import re


ENTRY = re.compile(r"Compiling entry function '([^']+)'")
PROPERTIES = re.compile(r"Function properties for\s+(\S+)")
SPILL = re.compile(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads")
FUNCTION = re.compile(r"^(?:Function\s*:\s*|\.section\s+\.text\.)([^\s,:]+)")
OP = re.compile(r"^(?:/\*\s*[0-9a-fA-F]+\s*\*/\s*)?(?:\{\s*)?(?:@!?\w+\s+)?([A-Z][A-Z0-9_]*)(?:\.[\w.]+)?(?:\s|;)")


DIRECT_GATE = "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120"
DIRECT = frozenset(("moe_router_top8_256_fast_hist_v13_sm120", "moe_nvfp4_down_shared_gated_reduce_v14_sm120"))
PROJECTED = frozenset(("moe_router_top8_projected_pro6000_sm120a", "moe_nvfp4_down_projected_pro6000_sm120a"))
ROUTED = ("moe_w4a4_tma_", "moe_plan_two_widths_", "moe_w4a4_group_and_plan_m16_",
          "moe_build_expert_groups_v13_", "moe_nvfp4_gate_up_swiglu_v33_", "moe_nvfp4_down_atomic_",
          "moe_router_top8_256_prefill_warp_v34_", "shared_down_bf16_tc_gated_v34_")


def audit(ptxas, assembly, expect=None, direct_pdl=False):
    entries, spills, functions = set(), {}, {}
    errors = []
    name = None
    for line in ptxas:
        if match := ENTRY.search(line):
            name = None
            if match[1] in entries:
                errors.append(f"{match[1]} has multiple compiled entries")
            entries.add(match[1])
        elif match := PROPERTIES.search(line):
            name = match[1]
        elif "spilled to local memory" in line:
            errors.append(line.strip())
        elif match := SPILL.search(line):
            if not name or name in spills:
                errors.append(f"unexpected spill record for {name}")
                continue
            stores, loads = map(int, match.groups())
            spills[name] = stores, loads
            if stores or loads:
                errors.append(f"{name} spilled {stores} store bytes and {loads} load bytes")
            name = None
        elif re.search(r"(?:ptxas|nvcc)\s+(?:error|fatal)", line):
            errors.append(line.strip())

    name = None
    local_ops = 0
    waiting = set()
    if direct_pdl:
        waiting.add(DIRECT_GATE)
        waiting.update(name for name in entries if name.startswith(ROUTED))
        if entries & PROJECTED:
            waiting.update(PROJECTED)
        if entries & DIRECT or not entries & PROJECTED:
            waiting.update(DIRECT)
    for line in assembly:
        line = line.lstrip()
        if line.startswith(("/* 0x", "/*0x")):
            continue
        if match := FUNCTION.match(line):
            name = match[1]
            if name in functions:
                errors.append(f"{name} has multiple disassembled entries")
            functions[name] = 0
        elif name and (match := OP.match(line)):
            functions[name] += 1
            if direct_pdl and name in waiting:
                if match[1] == "ACQBULK" and "@" not in match[0]:
                    waiting.remove(name)
                elif match[1] in ("LDG", "LDGSTS"):
                    errors.append(f"{name} reads before ACQBULK at {line.strip()}")
            if match[1] in ("LDL", "STL"):
                local_ops += 1
                errors.append(f"{name} uses local memory at {line.strip()}")

    errors.extend(f"{kernel} lacks unconditional ACQBULK" for kernel in sorted(waiting))
    if not entries or (expect is not None and len(entries) != expect):
        errors.append(f"expected {expect or 'at least one'} kernels, found {len(entries)}")
    for kernel in sorted(entries | functions.keys() | spills.keys()):
        if kernel not in entries:
            errors.append(f"{kernel} has no compiled entry")
        if kernel not in spills:
            errors.append(f"{kernel} is missing compiler spill counts")
        if not functions.get(kernel):
            errors.append(f"{kernel} has no disassembled instructions")
    return dict(
        kernels=len(entries),
        instructions=sum(functions.values()),
        spill_stores=sum(pair[0] for pair in spills.values()),
        spill_loads=sum(pair[1] for pair in spills.values()),
        local_ops=local_ops,
        errors=errors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ptxas", type=argparse.FileType("r"))
    parser.add_argument("assembly", type=argparse.FileType("r"))
    parser.add_argument("--expect", type=int)
    parser.add_argument("--direct-pdl", action="store_true")
    args = parser.parse_args()
    result = audit(args.ptxas, args.assembly, args.expect, direct_pdl=args.direct_pdl)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result["errors"])))
