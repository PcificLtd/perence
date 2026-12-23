import argparse
from dataclasses import dataclass
import json
import statistics


@dataclass(frozen=True)
class Layout:
    width: int
    cluster: int

    def launch(self):
        if self.width <= 0 or self.cluster not in (1, 2, 4):
            raise ValueError("invalid output tile")
        return (self.width + 15) // 16 * self.cluster, 512 // self.cluster


@dataclass(frozen=True)
class Stride:
    elements: int

    def data_ptr(self):
        return self.elements


def compare(reference, candidate):
    for index, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
        if expected != actual:
            raise ValueError(f"projection mismatch in output {index}")
    return sum(map(len, reference))


def conv_arguments(weights, state, history, skip):
    if skip:
        if history is not None:
            raise ValueError("cannot checkpoint an omitted convolution")
        return None, None, None, Stride(0)
    return weights, state, history, Stride(8192 * 3)


def layer(torch, tiles, modules, sizes, rows, dim, checkpoints, skip=False):
    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, dtype=dtype, device="cuda")

    def output(*shape):
        return torch.full(shape, float("nan"), device="cuda")

    q, z, h, k, n = 8192, 4096, 32, 2048, 2048
    weights = (*tiles.random_packed(q, k), .03125, *tiles.random_packed(z, k), .125,
               rand(h, k, dtype=torch.bfloat16), rand(h, k, dtype=torch.bfloat16),
               rand(q, 4, dtype=torch.bfloat16))
    initial, x, data = rand(q, 3), rand(rows, k), rand(rows, dim, dtype=torch.float16)
    dense = tiles.random_packed(n, dim)
    reference, runs, checked = [], [], 0
    for index, (module, size) in enumerate(zip(modules, sizes, strict=True)):
        state = initial.clone()
        history = output(rows - 1, q, 3) if checkpoints and rows > 1 else None
        parts = [output(rows, cols) for cols in (q, z, h, h)]
        result = output(rows, n)
        conv = conv_arguments(weights[-1], state, history, skip)
        gdn = module.call("fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120",
                          (q + z) // 16 + 2 * h, 128, *weights[:-1], *conv,
                          x.half(), x, *parts, q, z, h, h, k, rows)
        name = ("gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a" if size == 4
                else "gemv_nvfp4_tc_b8_splitk_pro6000_sm120a")
        gemv = module.call(name, *Layout(n, size).launch(), *dense, .25, data, result, n, dim, rows)
        for i in range(2):
            gdn()
            gemv()
            tensors = [*parts, result]
            if not skip:
                tensors.append(state)
            if history is not None:
                tensors.append(history)
            if not all(torch.isfinite(t).all().item() for t in tensors):
                raise ValueError(f"{module.path} unwritten or non-finite projection")
            values = [t.cpu().numpy().tobytes() for t in tensors]
            if index == 0:
                reference.append(values)
                checked += sum(map(len, values))
            else:
                compare(reference[i], values)
        runs.append((gdn, gemv))
    return runs, checked


def run(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench
    tiles.torch = torch
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        modules = [tiles.Module(path, args.pdl) for path in args.images]
        for rows in args.rows:
            cases = [layer(torch, tiles, modules, args.cluster, rows, args.dim, not (args.raw or args.skip_conv), args.skip_conv)
                     for _ in range(args.layers)]
            checked = sum(item[1] for item in cases)
            pipelines = list(zip(*(item[0] for item in cases), strict=True))
            results = [dict(image=mod.path, rows=rows, bit_exact_bytes=checked, seed=args.seed,
                            pdl=args.pdl, layers=args.layers, dim=args.dim, checkpoints=not (args.raw or args.skip_conv), skip_conv=args.skip_conv)
                       for mod in modules]
            for name, indices in (("gdn", (0,)), ("gemv", (1,)), ("all", (0, 1))):
                batch = [[v[i] for v in group for i in indices] for group in pipelines]
                samples = bench(batch, args.layers, args.rounds, args.repeats)
                for item, timings in zip(results, samples, strict=True):
                    item[name + "_us"] = statistics.median(timings)
                    item[name + "_samples_us"] = timings
            for item in results:
                print(json.dumps(item), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--cluster", nargs="+", type=int)
    p.add_argument("--dim", type=int, default=4096)
    p.add_argument("--seed", type=int, default=316023)
    p.add_argument("--layers", type=int, default=30)
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 4, 6, 8])
    p.add_argument("--pdl", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--raw", action="store_true")
    mode.add_argument("--skip-conv", action="store_true")
    args = p.parse_args()
    if not args.cluster:
        args.cluster = [4] * len(args.images)
    run(args)
