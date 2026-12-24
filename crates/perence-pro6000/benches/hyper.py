import argparse
import json
import statistics

import torch

import expert_tiles as tiles


def layer(modules, rows, kinds):
    def fp(*shape, dtype=torch.float32):
        return torch.randn(*shape, dtype=dtype, device="cuda")
    def buf(*shape, dtype=torch.float32, value=float("nan")):
        return torch.full(shape, value, dtype=dtype, device="cuda")
    w = fp(4, 8192, dtype=torch.bfloat16)
    prev = fp(rows, 8192)
    block = fp(rows, 2048)
    streams = fp(rows, 8192)
    norm = fp(8192, dtype=torch.bfloat16)
    down = tiles.random_packed(256, 8192)
    up = tiles.random_packed(8192, 256)
    ref = None
    ops = []
    for mod, kind in zip(modules, kinds, strict=True):
        state = streams.clone()
        n = buf(rows, 8192)
        h = buf(rows, 8192, dtype=torch.float16)
        if kind == "single":
            symbol = "fused_hc_inject_rmsnorm_pro6000_sm120a"
            grid, threads = 4, 512
        else:
            symbol = "fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a"
            grid, threads = 16, 128
        inject = mod.call(symbol, (grid, rows, 1), threads, w, prev, block, state, norm, n, h, 1e-6, rows)
        todo = [inject]
        out, half = buf(rows, 2048), buf(rows, 2048, dtype=torch.float16)
        if rows <= 8:
            partial = buf(8, 8, 256)
            low = buf(rows, 256, dtype=torch.float16)
            done = buf(18, dtype=torch.int32, value=0)
            mix = mod.call("fused_hc_down_up_mix_128_rtx5090_sm120a", 128, 128, *down, 0.25, h,
                           *up, 0.125, n, out, half, partial, low, done, rows, 256)
            todo.append(mix)
        for iteration in range(2):
            for fn in todo:
                fn()
            tensors = [state, n, h]
            if rows <= 8:
                if done.count_nonzero().item():
                    raise ValueError("barrier did not reset")
                tensors.extend([out, half, low])
            words = torch.cat([t.view(torch.uint8).flatten() for t in tensors])
            if mod is modules[0]:
                if not all(torch.isfinite(t).all() for t in tensors):
                    raise ValueError("non-finite reference")
                if ref is None:
                    ref = []
                ref.append(words)
            elif not torch.equal(ref[iteration], words):
                raise ValueError(f"{mod.path} {rows} rows {iteration} changed {(ref[iteration] != words).sum().item()} bytes")
        ops.append(todo)
    return ops, sum(t.numel() for t in ref)


def bench(ops, layers, rounds, repeats):
    graphs = [tiles.capture(group, repeats) for group in ops]
    samples = [[] for _ in graphs]
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for graph in graphs:
        graph.replay()
    for r in range(rounds):
        for index in range(len(graphs)):
            i = (r + index) % len(graphs)
            begin.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            samples[i].append(1000 * begin.elapsed_time(end) / (layers * repeats))
    return samples


def run(args):
    tiles.torch = torch
    torch.manual_seed(args.seed)
    modules = [tiles.Module(path) for path in args.images]
    for rows in args.rows:
        cases = [layer(modules, rows, args.kinds) for _ in range(args.layers)]
        checked = sum(count for _, count in cases)
        pipelines = list(zip(*(ops for ops, _ in cases)))
        parts = {"inject": [[v[0] for v in group] for group in pipelines]}
        if rows <= 8:
            parts["mix"] = [[v[1] for v in group] for group in pipelines]
            parts["combined"] = [[fn for v in group for fn in v] for group in pipelines]
        metrics = [dict(image=mod.path, rows=rows, bit_exact_bytes=checked, seed=args.seed,
                        layers=args.layers) for mod in modules]
        for part, ops in parts.items():
            samples = bench(ops, args.layers, args.rounds, args.repeats)
            for result, values in zip(metrics, samples, strict=True):
                result[part + "_us"] = statistics.median(values)
                result[part + "_samples_us"] = values
        for result in metrics:
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--kinds", nargs="+", required=True, choices=["cluster", "single"])
    p.add_argument("--layers", type=int, default=64)
    p.add_argument("--seed", type=int, default=520173)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 5, 6, 7, 8, 9, 12, 16])
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
