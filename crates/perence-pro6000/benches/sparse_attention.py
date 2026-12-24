import argparse
import json
import random
import statistics


def footprint(rows, offset):
    if rows <= 0 or offset < 0:
        raise ValueError("invalid row range")
    padded = ((rows + offset + 15) // 16) * 16
    aligned = ((padded + 127) // 128) * 128
    return padded, aligned, padded * 2048, aligned * 256


def blocks(pos, n):
    if pos < 0 or n < 0 or n > 512:
        raise ValueError("invalid selection")
    total = pos // 4 + 1
    count = min(n, total)
    first = total - min(count, 128)
    old = random.Random(pos + 179).sample(range(first), count - (total - first))
    return sorted(old) + list(range(first, total))


def layer(torch, modules, rows, start, offset, selection, checks):
    from prefill import verify
    padded, aligned, data_bytes, scale_bytes = footprint(rows, offset)
    dev = "cuda"
    def fp8(n):
        return (torch.randn(n, dtype=torch.float16, device=dev) * 42).to(torch.float8_e4m3fn).view(torch.uint8)

    length = start + rows
    q = fp8(rows * 4096)
    gate = torch.randn(rows * 8192, dtype=torch.bfloat16, device=dev)
    k, v = fp8(length * 512), fp8(length * 512)
    qs = torch.rand(rows * 16, device=dev) * 0.003 + 0.001
    ks = torch.rand(length * 2, device=dev) * 0.014 + 0.009
    vs = torch.rand(length * 2, device=dev) * 0.018 + 0.014
    sel, ns = selection
    calls = []
    for i, module in enumerate(modules):
        buf = torch.full((data_bytes + 512,), 77, dtype=torch.uint8, device=dev)
        meta = torch.full((scale_bytes + 512,), 77, dtype=torch.uint8, device=dev)
        fn = module.call("full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120",
                         (aligned, 2, 1), 128, q, qs, gate, k, ks, v, vs, sel, ns,
                         buf[256:], meta[256:], 0.11, start, rows, padded, offset)
        fn()
        for x in [buf, meta]:
            if not (x[:256].eq(77).all() and x[-256:].eq(77).all()):
                raise ValueError(f"{module.path} overwrote a guard")
        if not buf[:offset * 2048 + 256].eq(77).all():
            raise ValueError("overwrote previous queries")
        if i:
            for label, expected, actual in zip(("data", "scale"), ref, (buf, meta), strict=True):
                try:
                    checks[i] += verify(expected, actual)
                except ValueError as err:
                    n = (expected != actual).sum().item()
                    raise ValueError(f"{module.path} changed {n} {label} bytes at {start}+{rows}") from err
        else:
            if not buf[256:-256].ne(0).any() or not meta[256:-256].ne(0).any():
                raise ValueError("empty reference")
            ref = (buf, meta)
        calls.append(fn)
    return calls


def run(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench
    tiles.torch = torch
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        modules = [tiles.Module(path, args.pdl) for path in args.images]
        for start in args.start:
            for rows in args.rows:
                limits = [0, 1, 3, 7, 8, 9, 255, 511, 512] if args.edges else [512]
                ids = [blocks(start + i, limits[i % len(limits)]) for i in range(rows)]
                ns = torch.tensor(list(map(len, ids)), dtype=torch.int32, device="cuda")
                sel = torch.tensor([a + [-1] * (512-len(a)) for a in ids], device="cuda", dtype=torch.int32)
                checked = [0] * len(modules)
                ops = [layer(torch, modules, rows, start, args.offset, (sel, ns), checked)
                       for _ in range(args.layers)]
                samples = bench(list(zip(*ops, strict=True)), args.layers, args.rounds, args.repeats)
                for i, t in enumerate(samples):
                    print(json.dumps(dict(image=modules[i].path, rows=rows, start=start, seed=args.seed,
                                          layers=args.layers, pdl=args.pdl, edges=args.edges, bytes=checked[i],
                                          offset=args.offset, us=statistics.median(t), samples=t)), flush=True)
                del ops


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--start", type=int, nargs="+", default=[65539])
    p.add_argument("--rows", type=int, nargs="+", default=[65, 128, 512, 1024, 4096, 10240])
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--edges", action="store_true")
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=7123)
    run(p.parse_args())
