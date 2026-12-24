import argparse
import json
import statistics

from expert_tiles import has_kernel
from prefill import verify

WIDE_WY = "gdn_wy_prep_wide_pro6000_sm120a"


def layout(rows, chunk=64):
    if not 1 <= rows < 2**31 or chunk not in (16, 32, 64):
        raise ValueError("invalid GDN row count")
    chunks = (rows + chunk - 1) // chunk
    gates = chunks * 32 * chunk
    value = gates * 128
    if chunk in (16, 32):
        return chunks, (value // 2, value // 2, gates, gates * chunk, gates * chunk)
    return chunks, (value, value, value // 2, value // 2, gates)


def equal_outputs(expected, actual, chunk=64, conv=False):
    total = 0
    fields = ("w", "u", "k", "q", "g") if chunk == 64 else ("q", "k", "g", "solve", "mqk")
    if conv:
        if chunk != 32:
            raise ValueError("convolved preparation requires 32-row chunks")
        fields += ("value", "history")
    for name, reference, result in zip(fields, expected, actual, strict=True):
        try:
            total += verify(reference, result)
        except ValueError as exc:
            raise ValueError(f"GDN {name} changed") from exc
    return total


def prep_shape(chunk, wide, conv=False):
    if conv:
        if chunk != 32 or wide:
            raise ValueError("invalid convolved GDN shape")
        return "gdn_conv_prep32_dual_pro6000_sm120a", 32, 256, 2
    if chunk == 64:
        return (WIDE_WY, 32, 256, 4) if wide else ("gdn_prefill_wy_chunk64_prep_sm120", 32, 128, 4)
    if chunk == 32 and not wide:
        return "gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120", 16, 128, 2
    if chunk == 16 and not wide:
        return "gdn_prefill_tc_chunk16_prep_v27_sm120", 32, 128, 2
    raise ValueError("invalid GDN preparation width")


def prepare(torch, modules, rows, counts, chunk, conv=False):
    if conv and chunk != 32:
        raise ValueError("--conv requires --chunk 32")
    chunks, sizes = layout(rows, chunk)
    device = "cuda"

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float32)

    qkv = rand(rows, 8192) * 0.125
    a, b = rand(rows, 32), rand(rows, 32)
    log = (rand(32) * 0.4).bfloat16()
    bias = (rand(32) - 2.0).bfloat16()
    if rows >= 4:
        qkv[2].zero_()
        a[1, :16] = 23
        b[-1, :8] = -20
    if chunk == 32:
        qkv = qkv.bfloat16()
    if conv:
        from gdn_sequence import sequence_launch
        w = (rand(8192, 4) * 0.25).bfloat16()
        initial = rand(3 * 8192 + 32) * 0.125
    calls = []
    buffers = []
    fused, heads, workers, _ = prep_shape(32, False, conv=True)
    for module in modules:
        kernel, grid, threads, gate = prep_shape(chunk, chunk == 64 and has_kernel(module, WIDE_WY))
        storage = [torch.empty(n + 32, dtype=torch.float32 if chunk == 16 or i == gate else torch.bfloat16,
                               device=device) for i, n in enumerate(sizes)]
        outputs = [t[16:-16] for t in storage]
        args = (a, b, log, bias, *outputs, rows, chunks)
        direct = conv and has_kernel(module, fused)
        history = values = None
        if conv:
            history = initial.clone()
            values = torch.empty(rows + 2, 8192, dtype=torch.bfloat16, device=device)
            if direct:
                launch = module.call(fused, (chunks, heads, 1), workers, qkv, w, history[16:-16],
                                     values[1:-1], *args)
            else:
                first = module.call("gdn_conv1d_silu_bf16_io_v34_sm120", (32, (rows + 7) // 8, 1),
                                    256, qkv, w, history[16:-16], values[1:-1], rows)
                prep = module.call(kernel, (chunks, grid, 1), threads, values[1:-1], *args)
                launch = sequence_launch(first, prep)
        else:
            launch = module.call(kernel, (chunks, grid, 1), threads, qkv, *args)
        calls.append(launch)
        buffers.append((storage, values, history, direct))
    for step in range(2 if conv else 1):
        if conv:
            qkv.mul_(-0.875)
        for index, (launch, data) in enumerate(zip(calls, buffers, strict=True)):
            storage, values, history, direct = data
            poison = 111 + index + 8 * step
            guarded = [(t, 16) for t in storage]
            if conv:
                guarded.append((values, 1))
            for t, _ in guarded:
                t.fill_(poison)
            launch()
            for t, n in guarded:
                if t[:n].ne(poison).any().item() or t[-n:].ne(poison).any().item():
                    raise ValueError(f"{modules[index].path} overran workspace at {rows} rows")
            results = [t[16:-16] for t in storage]
            if conv:
                if direct and values[1:-1, :4096].ne(poison).any().item():
                    raise ValueError("fused preparation overwrote unused query or key output")
                if not history[:16].equal(initial[:16]) or not history[-16:].equal(initial[-16:]):
                    raise ValueError("convolution state overrun")
                results.extend([values[1:-1, 4096:], history[16:-16]])
            words = [t.view(torch.uint8) for t in results]
            if index == 0:
                if any(not torch.isfinite(t).all().item() for t in results):
                    raise ValueError(f"non-finite reference for {rows} rows")
                reference = words
            else:
                try:
                    counts[index] += equal_outputs(reference, words, chunk, conv)
                except ValueError as exc:
                    raise ValueError(f"{modules[index].path} at {rows} rows step {step}: {exc}") from exc
    return calls


def run(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench
    if min(args.rounds, args.repeats, args.layers) < 1:
        raise ValueError("rounds, repeats and layers must be positive")
    tiles.torch = torch
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        modules = [tiles.Module(path, args.pdl) for path in args.images]
        for rows in args.rows:
            counts = [0] * len(modules)
            calls = [prepare(torch, modules, rows, counts, args.chunk, args.conv) for _ in range(args.layers)]
            groups = list(zip(*calls, strict=True))
            samples = bench(groups, args.layers, args.rounds, args.repeats)
            for i, times in enumerate(samples):
                print(json.dumps(dict(image=modules[i].path, seed=args.seed, rows=rows,
                                      pdl=args.pdl, chunk=args.chunk, conv=args.conv, layers=args.layers, bytes=counts[i],
                                      us=statistics.median(times), samples=times)), flush=True)
            del groups, calls


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--rows", nargs="+", type=int,
                   default=[1, 7, 8, 15, 16, 31, 32, 33, 39, 48, 63, 64, 65, 96, 127,
                            128, 129, 192, 255, 256, 511, 512, 1024, 2048, 4096, 8192, 10240])
    p.add_argument("--chunk", choices=(16, 32, 64), type=int, default=64)
    p.add_argument("--seed", type=int, default=30197)
    p.add_argument("--conv", action="store_true")
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--repeats", type=int, default=3)
    run(p.parse_args())
