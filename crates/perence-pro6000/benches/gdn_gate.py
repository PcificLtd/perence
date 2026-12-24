import argparse
import json
import statistics

from prefill import verify


def gate_geometry(rows, pro):
    if not 1 <= rows <= 2**31 - 128:
        raise ValueError("invalid gate rows")
    padded = next((m for m in (16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024)
                   if rows <= m), (rows + 15) // 16 * 16)
    scale_rows = (padded + 127) // 128 * 128
    width = 8 if pro else 1
    grid = (32 // width, scale_rows, 1)
    return padded, grid, width * 32, padded * 2048, scale_rows * 256


def gate_match(expected, actual):
    return sum(verify(before, after) for _, before, after in
               zip(("packed", "scales"), expected, actual, strict=True))


def float_geometry(rows, warps):
    if not 1 <= rows < 2**31 or warps not in (1, 2, 4, 8):
        raise ValueError("invalid full-precision gate shape")
    return (32 // warps, rows, 1), 32 * warps, 4096 * rows


def float_signature(pro, fp16, half, rows):
    if fp16:
        name = "gdn_gate_f16_pro6000_sm120a" if pro else "gdn_rmsnorm_silu_gate_fp16_d128"
        return name, (half, rows)
    if half is not None:
        raise ValueError("half output requires six arguments")
    name = "gdn_gate_f32_pro6000_sm120a" if pro else "gdn_rmsnorm_silu_gate_d128"
    return name, (rows,)


def float_layer(torch, variants, rows, checked, fp16):
    def rand(count):
        return torch.randn(count, device="cuda")

    raw, z, norm = rand(rows * 4096), rand(rows * 4096), rand(128).bfloat16()
    if rows > 1:
        raw[:4096].zero_()
        z[-128::2] = -32
        z[-127::2] = 32
    calls = []
    for i, (module, warps) in enumerate(variants):
        grid, threads, count = float_geometry(rows, warps)
        types = (torch.float32, torch.float16) if fp16 else (torch.float32,)
        stores = [torch.full((count + 32,), 107.0 + i, dtype=t, device="cuda") for t in types]
        outputs = [store[16:-16] for store in stores]
        name, tail = float_signature(i, fp16, outputs[1] if fp16 else None, rows)
        launch = module.call(name, grid, threads, raw, z, norm, outputs[0], *tail)
        launch()
        for store in stores:
            if torch.cat((store[:16], store[-16:])).ne(107.0 + i).any().item():
                raise ValueError(f"{module.path} wrote beyond gate output at {rows} rows")
        words = [t.view(torch.uint8) for t in outputs]
        if i == 0:
            if not all(torch.isfinite(t).all().item() for t in outputs):
                raise ValueError("non-finite reference output")
            reference = [x.clone() for x in words]
        else:
            checked[i] += sum(verify(a, b) for a, b in zip(reference, words, strict=True))
        if fp16:
            outputs[1].fill_(float("nan"))
        alias = raw.clone()
        module.call(name, grid, threads, alias, z, norm, alias, *tail)()
        checked[i] += verify(reference[0], alias.view(torch.uint8))
        if fp16:
            checked[i] += verify(reference[1], words[1])
            _, empty = float_signature(i, fp16, None, rows)
            alias.copy_(raw)
            module.call(name, grid, threads, alias, z, norm, alias, *empty)()
            checked[i] += verify(reference[0], alias.view(torch.uint8))
        calls.append(launch)
    return calls


def layer(torch, variants, rows, checked, scale):
    def rand(count):
        return torch.randn(count, device="cuda", dtype=torch.bfloat16)

    raw, z, norm = rand(rows * 4096), rand(rows * 4096), rand(128)
    if rows > 1:
        raw[:4096].zero_()
        z[-128::2] = -32
        z[-127::2] = 32
    calls = []
    for i, (module, pro) in enumerate(variants):
        padded, grid, threads, packed_bytes, scale_bytes = gate_geometry(rows, pro)
        stores = [torch.full((n + 64,), 101 + i, dtype=torch.uint8, device="cuda")
                  for n in (packed_bytes, scale_bytes)]
        outputs = [store[32:-32] for store in stores]
        name = "gdn_gate_quant_pro6000_sm120a" if pro else "gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120"
        launch = module.call(name, grid, threads, raw, z, norm, *outputs, scale, rows, padded)
        launch()
        for store in stores:
            if torch.cat((store[:32], store[-32:])).ne(101 + i).any().item():
                raise ValueError(f"{module.path} wrote beyond gate output at {rows} rows")
        if i == 0:
            reference = outputs
        else:
            try:
                checked[i] += gate_match(reference, outputs)
            except ValueError as err:
                raise ValueError(f"{module.path} gate changed for {rows} rows") from err
        calls.append(launch)
    return calls


def run(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench
    if min(args.layers, args.rounds, args.repeats) < 1:
        raise ValueError("bench counts must be positive")
    tiles.torch = torch
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        old = tiles.Module(args.old, args.pdl)
        new = tiles.Module(args.new, args.pdl)
        full = args.f32 or args.fp16
        variants = ([(old, 1)] + [(new, width) for width in args.warps] if full
                    else [(old, False), (new, True)])
        for rows in args.rows:
            checked = [0] * len(variants)
            launches = [float_layer(torch, variants, rows, checked, args.fp16) if full else
                        layer(torch, variants, rows, checked, (0.125, 0.005, 0.0625)[i % 3])
                        for i in range(args.layers)]
            groups = list(zip(*launches, strict=True))
            samples = bench(groups, args.layers, args.rounds, args.repeats)
            for i, ((module, pro), times) in enumerate(zip(variants, samples, strict=True)):
                print(json.dumps(dict(image=module.path, rows=rows, seed=args.seed, pdl=args.pdl,
                                      layers=args.layers, f32=args.f32, fp16=args.fp16,
                                      warps=pro if full else 8 if pro else 1, bytes=checked[i],
                                      us=statistics.median(times), samples=times)), flush=True)
            del groups, launches


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--rows", nargs="+", type=int,
                   default=[1, 7, 16, 33, 39, 63, 64, 127, 128, 129, 255, 256,
                            384, 511, 512, 513, 1024, 1025, 2048, 4096, 4507, 8192, 10240])
    p.add_argument("--seed", type=int, default=30199)
    outputs = p.add_mutually_exclusive_group()
    outputs.add_argument("--f32", action="store_true")
    outputs.add_argument("--fp16", action="store_true")
    p.add_argument("--warps", type=int, nargs="+", choices=(1, 2, 4, 8), default=[2, 4, 8])
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--repeats", type=int, default=3)
    run(p.parse_args())
