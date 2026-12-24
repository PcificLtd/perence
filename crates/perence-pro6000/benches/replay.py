import argparse
import json
import statistics


def layout(shape):
    users, steps = map(int, shape.split("x"))
    if not (1 <= users <= 64 and 1 <= steps <= 16):
        raise ValueError(shape)
    return users, steps, users * steps


def pattern(users, steps):
    return [i % min(steps + 1, 16) for i in range(users)]


def compare(torch, modules, shape, args, counts):
    users, steps, rows = layout(shape)
    device = "cuda"
    def rand(*dims, dtype=torch.float32):
        return torch.randn(*dims, device=device, dtype=dtype) * 0.125

    def pointers(data):
        return torch.arange(users, device=device, dtype=torch.int64) * (
            data.stride(0) * data.element_size()) + data.data_ptr()

    bf = torch.bfloat16
    x, a, b = rand(rows, 8192), rand(rows, 32), rand(rows, 32)
    w, bias = rand(32, dtype=bf), rand(32, dtype=bf)
    z, norm = rand(rows, 4096), rand(128, dtype=bf)
    state = rand(users, 32, 128, 128, dtype=bf)
    kv, gb = rand(users, 15, 48, 128, dtype=bf), rand(users, 15, 64)
    adv = torch.tensor(pattern(users, steps), dtype=torch.int32, device=device)
    calls = []
    ref = []
    for i, mod in enumerate(modules):
        data = state.clone()
        kv_out, gb_out = torch.zeros_like(kv), torch.zeros_like(gb)
        next_state = torch.full_like(state, float("nan")) if args.dense or steps == 16 else None
        out = torch.full_like(z, float("nan"))
        out16 = torch.full_like(out, float("nan"), dtype=torch.float16)
        full = i in args.single
        name = ("gdn_verify_deferred_replay_pro6000_sm120a" if full else
                "gdn_verify_deferred_replay_cluster4_rtx5090_sm120a")
        op = mod.call(name, (32, 1 if full else 4, users), 256,
                      x, a, b, w, bias, pointers(data),
                      pointers(next_state) if next_state is not None else None,
                      pointers(kv), pointers(gb), adv, pointers(kv_out), pointers(gb_out),
                      z, norm, out, out16, None, users, steps, 15)
        outputs = dict(state=data, kv=kv_out, gb=gb_out, out=out, half=out16)
        if next_state is not None:
            outputs["next"] = next_state
        op.keep = (outputs, kv, gb)
        for iteration in range(2):
            op()
            if not i:
                if any(not t.isfinite().all().item() for t in outputs.values()):
                    raise ValueError("non-finite reference")
                ref.append({k: t.view(torch.uint8).clone() for k, t in outputs.items()})
            else:
                for label, expected in ref[iteration].items():
                    actual = outputs[label].view(torch.uint8)
                    if not expected.equal(actual):
                        diff = (expected != actual).sum().item()
                        raise ValueError(f"{mod.path} changed {label} in {shape}, step {iteration}, {diff} bytes")
                    counts[i] += expected.numel()
        calls.append(op)
    return calls


def run(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench
    tiles.torch = torch
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        modules = [tiles.Module(path, args.pdl) for path in args.images]
        for shape in args.shapes:
            checked = [0] * len(modules)
            calls = [compare(torch, modules, shape, args, checked) for _ in range(args.layers)]
            groups = list(zip(*calls, strict=True))
            samples = bench(groups, args.layers, args.rounds, args.repeats)
            for i, times in enumerate(samples):
                print(json.dumps(dict(image=modules[i].path, shape=shape, seed=args.seed, dense=args.dense,
                                      pdl=args.pdl, layers=args.layers, bytes=checked[i],
                                      us=statistics.median(times), samples=times)), flush=True)
            del calls, groups


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--shapes", nargs="+", default=["1x8", "4x8", "8x8", "16x8", "32x4", "64x4"])
    p.add_argument("--single", nargs="+", type=int, default=[])
    p.add_argument("--seed", type=int, default=19283)
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--repeats", type=int, default=3)
    run(p.parse_args())
