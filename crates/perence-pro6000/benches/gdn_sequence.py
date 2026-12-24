import argparse
import json
import statistics

from expert_tiles import has_kernel
from gdn_prep import WIDE_WY, layout, prep_shape
from prefill import verify


def sequence_layout(rows, op, paired=False, quad=False, fused=False):
    if fused and op != "conv_f32":
        raise ValueError("incompatible convolution mode")
    if quad and (paired or op != "recur"):
        raise ValueError("incompatible recurrence width")
    if not 1 <= rows <= 2**31 - (64 if op == "wy" else 32):
        raise ValueError("invalid sequence length")
    if op == "conv_f32" and not fused and not paired:
        return (32, rows, 1), 256, 3 * 8192, rows * 8192
    if op in ("conv", "conv_f32") and not paired:
        return (32, (rows + 7) // 8, 1), 256, 3 * 8192, rows * 8192
    if op in ("tc16", "tc16_3") and not paired:
        return (32, 4 if op == "tc16" else 3, 1), 128, 32 * 128 * 128, rows * 4096
    if op == "wy" and not paired:
        return (32, 4, 1), 128, 32 * 128 * 128, rows * 4096
    if op == "recur":
        width = 4 if quad else 2 if paired else 1
        return (16 // width, 32, 1), 64 * width, 32 * 128 * 128, rows * 4096
    raise ValueError("invalid recurrence phase")


def sequence_precision(op):
    if op in ("wy", "tc16", "tc16_3"):
        return 32, 16, 32
    return {"conv": (16, 32, 16), "conv_f32": (32, 32, 32), "recur": (16, 16, 16)}[op]


def sequence_launch(first, second=None):
    if second is None:
        return first

    def run():
        first()
        second()
    return run


def sequence_match(reference, result):
    return sum(verify(a, b) for _, a, b in zip(("state", "output"), reference, result, strict=True))


def layer(torch, modules, rows, op, checked):
    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    _, _, state_size, output_size = sequence_layout(rows, op)
    dtypes = {16: torch.bfloat16, 32: torch.float32}
    qkv_type, state_type, out_type = map(dtypes.get, sequence_precision(op))
    qkv = (rand(rows, 8192) * 0.125).to(qkv_type)
    if rows > 2:
        qkv[rows // 2].zero_()
    state = (rand(state_size) * 0.125).to(state_type)
    if op in ("conv", "conv_f32"):
        kernel = "gdn_conv1d_silu_bf16_io_v34_sm120" if op == "conv" else "gdn_conv1d_silu_prefill_2d_sm120"
        args = (qkv, (rand(8192, 4) * 0.25).bfloat16())
        tail = (rows,)
    else:
        chunk = {"wy": 64, "recur": 32}.get(op, 16)
        kernel = {64: "gdn_prefill_wy_chunk64_recur_out_sm120",
                  32: "gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120",
                  16: "gdn_prefill_tc_chunk16_recur_v28_sm120"}[chunk]
        chunks, sizes = layout(rows, chunk)
        prep, heads, threads, gate = prep_shape(chunk, op == "wy" and has_kernel(modules[0], WIDE_WY))
        ws = [torch.empty(size, device="cuda", dtype=torch.float32 if chunk == 16 or i == gate else torch.bfloat16)
              for i, size in enumerate(sizes)]
        prepare = modules[0].call(prep, (chunks, heads, 1), threads, qkv,
                                  rand(rows, 32), rand(rows, 32),
                                  (rand(32) * 0.4).bfloat16(), (rand(32) - 2).bfloat16(),
                                  *ws, rows, chunks)
        prepare()
        args = tuple(ws)
        if chunk != 64:
            z = rand(4096 * rows).bfloat16() if chunk == 32 else None
            args += (qkv, z, None)
        tail = (rows, chunks)
    calls = []
    buffers = []
    for i, module in enumerate(modules):
        quad_name = "gdn_recur_quad_chunk32_pro6000_sm120a"
        quad = op == "recur" and has_kernel(module, quad_name)
        paired_name = "gdn_recur_pair_chunk32_pro6000_sm120a"
        paired = op == "recur" and not quad and has_kernel(module, paired_name)
        fused_name = "gdn_conv_f32_pro6000_sm120a"
        fused = op == "conv_f32" and has_kernel(module, fused_name)
        grid, threads, _, _ = sequence_layout(rows, op, paired, quad, fused)
        work = state.clone()
        storage = torch.full((output_size + 32,), 113 + i, device="cuda", dtype=out_type)
        out = storage[16:-16]
        name = quad_name if quad else paired_name if paired else fused_name if fused else kernel
        launch = module.call(name, grid, threads, *args, work, out, *tail)
        update = None
        if op == "conv_f32" and not fused:
            update = module.call("gdn_conv1d_update_state_sm120", (32, 1, 1), 256, qkv, work, rows)
        calls.append(sequence_launch(launch, update))
        buffers.append((work, storage, out))
    for step in range(2):
        if op == "conv_f32" and step:
            qkv.mul_(-0.875)
        for i, (launch, (work, storage, out)) in enumerate(zip(calls, buffers, strict=True)):
            out.view(torch.uint8).fill_(0x36 + i + step)
            launch()
            if torch.cat((storage[:16], storage[-16:])).ne(113 + i).any().item():
                raise ValueError(f"write beyond {op} output at {rows} rows")
            words = (work.view(torch.uint8), out.view(torch.uint8))
            if i == 0:
                if not torch.isfinite(work).all().item() or not torch.isfinite(out).all().item():
                    raise ValueError("non-finite reference state or output")
                reference = words
            else:
                try:
                    checked[i] += sequence_match(reference, words)
                except ValueError as err:
                    raise ValueError(f"{modules[i].path} changed {op} at {rows} rows, step {step}") from err
    return calls


def run(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench
    if min(args.layers, args.rounds, args.repeats) < 1 or len(args.images) < 2:
        raise ValueError("use a reference and a candidate with positive counts")
    tiles.torch = torch
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        modules = [tiles.Module(path, args.pdl) for path in args.images]
        for op in args.op:
            for rows in args.rows:
                checked = [0] * len(modules)
                cases = [layer(torch, modules, rows, op, checked) for _ in range(args.layers)]
                samples = bench(list(zip(*cases, strict=True)), args.layers, args.rounds, args.repeats)
                for i, times in enumerate(samples):
                    print(json.dumps(dict(image=modules[i].path, op=op, rows=rows, seed=args.seed,
                                          pdl=args.pdl, layers=args.layers, bytes=checked[i],
                                          us=statistics.median(times), samples=times)), flush=True)
                del cases


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--op", nargs="+", choices=("conv", "conv_f32", "recur", "wy", "tc16", "tc16_3"), default=["conv", "recur"])
    p.add_argument("--rows", nargs="+", type=int,
                   default=[1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 33, 39, 63, 64, 65, 96, 127,
                            128, 129, 255, 256, 511, 512, 513, 1024, 2048, 4096, 4507, 8192, 10240])
    p.add_argument("--seed", type=int, default=30211)
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--repeats", type=int, default=3)
    run(p.parse_args())
