import argparse
import json
import statistics


def footprint(rows, padded):
    if rows < 1 or rows > padded:
        raise ValueError("invalid prefill size")
    return rows * 8192, padded * 4096, ((padded + 127) // 128) * 128 * 512


def verify(expected, actual):
    if hasattr(expected, "numel"):
        if expected.numel() and expected.equal(actual):
            return expected.numel()
    elif expected and expected == actual:
        return len(expected)
    raise ValueError("prefill output bytes changed")


def median_bandwidth(rows, millis):
    traffic = (3 * 8192 * 2 + 2048 * 4 + 4096 + 512) * rows
    return traffic / (statistics.median(millis) * 1e6)


def mix_layout(rows, tap):
    if rows < 1 or not 0 <= tap < 5:
        raise ValueError("invalid projection layout")
    return (rows + 15) & ~15, (rows + 127) & ~127, tap * 2048


def mixing(torch, mods, rows, full, checked, layer):
    from expert_tiles import random_packed
    tap = layer % 5
    padded, scales, offset = mix_layout(rows, tap)
    def rational(n):
        return torch.randint(-16, 17, (n,), device="cuda").to(torch.bfloat16) * (1 / 16)
    low = torch.randn(rows, 256, device="cuda")
    weight, scale = random_packed(8192, 256)
    norm, inject = rational(rows * 8192), rational(32768)
    gate = torch.zeros(2048, device="cuda", dtype=torch.bfloat16) if full else None
    if full:
        start = (rows + layer) % 128 * 16
        gate[start:start + 16] = rational(16)
    ops = []
    for i, mod in enumerate(mods):
        def alloc(n, dtype=torch.uint8):
            return torch.full((n,), 127 + i, dtype=dtype, device="cuda")
        data, swz = alloc(padded * 1024), alloc(scales * 128)
        fp = alloc(rows * 2048, torch.float32) if full else None
        half = alloc(rows * 2048, torch.bfloat16) if full else None
        taps = torch.zeros(rows, 5 * 2048, dtype=torch.bfloat16, device="cuda") if full else None
        lin = alloc(rows * 128) if full else None
        gs = alloc(rows, torch.float32) if full else None
        shared = torch.zeros(rows, device="cuda") if full else alloc(rows, torch.float32)
        dot = torch.zeros(rows * 4, device="cuda")
        launch = mod.call("fused_hc_up_mix_bf16_v34_sm120", (32, scales // 64, 1), 256,
                          low, weight, scale, 0.125, 0.015625, norm, fp, half, taps,
                          tap if full else -1, data, swz, lin, gs, gate, shared, inject, dot,
                          0.0625, rows, padded)
        launch()
        if full:
            verify(half, taps[:, offset:offset + 2048].reshape(-1))
            verify(half, fp.to(torch.bfloat16))
        elif shared.count_nonzero().item():
            raise ValueError("uncleared shared gate")
        outputs = (data, swz, fp, half, taps, lin, gs, shared, dot)
        if not i:
            expected = [v.view(torch.uint8) for v in outputs if v is not None]
        else:
            actual = [v.view(torch.uint8) for v in outputs if v is not None]
            for ref, observed in zip(expected, actual, strict=True):
                checked[i] += verify(ref, observed)
        ops.append(launch)
    return ops


def injection(torch, mods, rows, precompute, checked):
    padded = ((rows + 15) // 16) * 16
    words, packed, scales = footprint(rows, padded)
    def rand(n, dtype=torch.bfloat16):
        return torch.randn(n, dtype=dtype, device="cuda")
    w, g = rand(32768), rand(8192)
    state, prev = rand(words), rand(words)
    out = rand(rows * 2048, torch.float32) * 0.015625
    alpha = rand(rows * 4, torch.float32)
    ops = []
    for i, mod in enumerate(mods):
        dot = alpha.clone() if precompute else None
        work = state.clone()
        result = torch.full_like(work, float("nan"))
        data = torch.full((packed,), 127 + i, dtype=torch.uint8, device="cuda")
        swz = torch.full((scales,), 127 + i, dtype=torch.uint8, device="cuda")
        launch = mod.call("fused_hc_inject_rmsnorm_bf16_quant_v34_sm120",
                          (4, scales // 512, 1), 256, w, prev, out, work, g, result,
                          data, swz, 0.125, 1e-6, rows, padded, dot)
        launch()
        if not torch.isfinite(work).all().item() or not torch.isfinite(result).all().item():
            raise ValueError("non-finite state")
        if precompute and dot.count_nonzero().item():
            raise ValueError("uncleared injection buffer")
        if i == 0:
            ref = [x.view(torch.uint8) for x in (work, result, data, swz)]
        else:
            for label, expected, actual in zip(("state", "norm", "packed", "scale"),
                                                ref, (work, result, data, swz), strict=True):
                view = actual.view(torch.uint8)
                try:
                    checked[i] += verify(expected, view)
                except ValueError as err:
                    raise ValueError(f"{mod.path} changed {label} for {rows} rows") from err
        ops.append(launch)
    return ops


def run(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench
    tiles.torch = torch
    torch.manual_seed(39817)
    with torch.cuda.stream(torch.cuda.Stream()):
        mods = [tiles.Module(f, args.pdl) for f in args.images]
        for size in args.rows:
            checked = [0] * len(mods)
            calls = [mixing(torch, mods, size, args.full, checked, layer) if args.mix
                     else injection(torch, mods, size, not args.full, checked)
                     for layer in range(args.layers)]
            samples = bench(list(zip(*calls, strict=True)), args.layers, args.rounds, args.repeats)
            for i, (mod, times) in enumerate(zip(mods, samples, strict=True)):
                result = dict(image=mod.path, rows=size, layers=args.layers, full=args.full,
                              pdl=args.pdl, bytes=checked[i], samples=times)
                if args.mix:
                    result["mix_us"] = statistics.median(times)
                else:
                    result["inject_us"] = statistics.median(times)
                    result["minimum_gbps"] = median_bandwidth(size, [t * .001 for t in times])
                print(json.dumps(result), flush=True)
            del calls


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--rows", nargs="+", type=int, default=[9, 33, 511, 1024, 2048, 4096, 10240])
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--mix", action="store_true")
    run(p.parse_args())
