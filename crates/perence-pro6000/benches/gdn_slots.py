import argparse
import json
import statistics

from expert_tiles import has_kernel
from prefill import verify


def slot_geometry(count, pair=False):
    if not 1 <= count <= 64:
        raise ValueError("invalid multi-slot count")
    return (32, 4 if pair else 8, count), 128


def pointers(base, stride, order):
    slot_geometry(len(order))
    if sorted(order) != list(range(len(order))):
        raise ValueError("invalid slot permutation")
    return [base + (slot + 1) * stride for slot in order]


def compare(reference, actual):
    return sum(verify(before, after) for _, before, after in
               zip(("out", "conv", "state", "tickets"), reference, actual, strict=True))


def slot_activation(bf16, pair=False):
    if pair:
        if bf16:
            return "gdn_decode_slots_pair_bf16_pro6000_sm120a", 16
        return "gdn_decode_slots_pair_pro6000_sm120a", 32
    if bf16:
        return "gdn_decode_multi_slot_bf16io_v34_sm120", 16
    return "gdn_decode_multi_slot_v13_sm120", 32


def layer(torch, modules, rows, checked, bf16):
    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    order = torch.randperm(rows).tolist()

    def table(buf):
        stride = buf.stride(0) * buf.element_size()
        return torch.tensor(pointers(buf.data_ptr(), stride, order), device="cuda", dtype=torch.int64)

    name, bits = slot_activation(bf16)
    pair_name, _ = slot_activation(bf16, True)
    dtype = torch.bfloat16 if bits == 16 else torch.float32
    qkv = (rand(rows, 8192) * 0.125).to(dtype)
    w = (rand(8192, 4) * 0.25).bfloat16()
    a, b = rand(rows, 32), rand(rows, 32)
    log, bias = (rand(32) * 0.4).bfloat16(), (rand(32) - 2.0).bfloat16()
    if rows > 1:
        qkv[rows // 2].zero_()
        a[0, :16] = 23
    conv = rand(rows + 2, 8192 * 3) * 0.125
    state = (rand(rows + 2, 32 * 128 * 128) * 0.125).bfloat16()
    ticket = torch.zeros((rows + 2, 16), dtype=torch.int32, device="cuda")
    ticket[0].fill_(999)
    ticket[-1].fill_(777)
    out = rand(rows + 2, 4096).to(dtype)
    original = (out, conv, state, ticket)
    calls = []
    for module in modules:
        dst, st, ssm, readers = (t.clone() for t in original)
        pair = has_kernel(module, pair_name)
        grid, block = slot_geometry(rows, pair)
        call = module.call(pair_name if pair else name, grid, block,
                           qkv, w, a, b, log, bias, table(ssm), table(st),
                           readers[1:-1], dst[1:-1], rows)
        call.outputs = (dst, st, ssm, readers)
        calls.append(call)
    for step in range(3):
        qkv.mul_(-0.875)
        for i, call in enumerate(calls):
            dst, st, ssm, readers = call.outputs
            dst[1:-1].fill_(float("nan"))
            call()
            if readers.ne(ticket).any().item():
                raise ValueError(f"{modules[i].path} left a reader ticket after step {step}")
            for result, guard in zip(call.outputs, original, strict=True):
                if not result[0].equal(guard[0]) or not result[-1].equal(guard[-1]):
                    raise ValueError(f"{modules[i].path} wrote outside its slots at {rows} rows")
            words = [t.view(torch.uint8) for t in call.outputs]
            if i == 0:
                if not all(torch.isfinite(t).all().item() for t in (dst, st, ssm)):
                    raise ValueError("non-finite reference values")
                reference = words
            else:
                try:
                    checked[i] += compare(reference, words)
                except ValueError as err:
                    raise ValueError(f"{modules[i].path} changed data at step {step}, {rows} slots") from err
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
        for rows in args.rows:
            checked = [0] * len(modules)
            launches = [layer(torch, modules, rows, checked, args.bf16) for _ in range(args.layers)]
            groups = list(zip(*launches, strict=True))
            samples = bench(groups, args.layers, args.rounds, args.repeats)
            for i, times in enumerate(samples):
                print(json.dumps(dict(image=modules[i].path, rows=rows, seed=args.seed,
                                      pdl=args.pdl, bf16=args.bf16, layers=args.layers, bytes=checked[i],
                                      us=statistics.median(times), samples=times)), flush=True)
            del groups, launches


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--rows", nargs="+", type=int,
                   default=[1, 2, 3, 4, 7, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64])
    p.add_argument("--seed", type=int, default=30241)
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--repeats", type=int, default=3)
    run(p.parse_args())
