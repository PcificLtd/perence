import argparse
import json
import statistics


def tied(vocab, k, blocks, block):
    ids = []
    for start in range(block * 8, vocab, blocks * 8):
        ids.extend(range(start, min(start + 8, vocab)))
        if len(ids) >= k:
            break
    return (ids[:32] + [-1] * k)[:k]


def validate(values, ids, expected):
    if ids != expected or values != [0.0 if i >= 0 else float("-inf") for i in expected]:
        raise ValueError("vocabulary ties or padding changed")


def main(args):
    import torch
    import expert_tiles as tiles
    from hyper import bench

    tiles.torch = torch
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        modules = [tiles.Module(path, args.pdl) for path in args.images]
        for vocab in args.vocab:
            weights, scales = tiles.random_packed(vocab, args.width)
            for rows in args.rows:
                x = torch.randn(rows, args.width, device="cuda", dtype=torch.float16)
                if args.ties:
                    x.zero_()
                for k in args.k:
                    count = rows * args.blocks * k
                    calls = []
                    for idx, module in enumerate(modules):
                        scores = torch.full((count,), float("nan"), device="cuda")
                        ids = torch.full((count,), -2, device="cuda", dtype=torch.int32)
                        call = module.call("gemv_nvfp4_lmhead_topk_fast_v19_sm120",
                                           args.blocks, 256, weights, scales, 0.125, x,
                                           vocab, args.width, rows, k, scores, ids)
                        call()
                        calls.append([call])
                        if idx == 0:
                            if args.ties:
                                expected = [i for b in range(args.blocks)
                                            for i in tied(vocab, k, args.blocks, b)]
                                validate(scores.tolist(), ids.tolist(), expected * rows)
                            if (ids < -1).any().item() or (ids >= vocab).any().item():
                                raise ValueError("out-of-range vocabulary entry")
                            if not torch.isfinite(scores[ids >= 0]).all().item():
                                raise ValueError("non-finite vocabulary score")
                            reference = scores.view(torch.uint8), ids
                        elif not (reference[0].equal(scores.view(torch.uint8)) and reference[1].equal(ids)):
                            raise ValueError((module.path, vocab, args.width, rows, k))
                    for m, times in zip(modules, bench(calls, 1, args.rounds, args.repeats), strict=True):
                        print(json.dumps(dict(image=m.path, rows=rows, vocab=vocab, k=k,
                                              width=args.width, ties=args.ties, entries=count,
                                              us=statistics.median(times), samples_us=times)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--vocab", type=int, nargs="+", default=[248320])
    p.add_argument("--width", type=int, choices=range(32, 4097, 32), default=2048)
    p.add_argument("--blocks", type=int, default=376)
    p.add_argument("--rows", type=int, choices=range(1, 9), nargs="+", default=[1, 4, 7, 8])
    p.add_argument("--k", type=int, nargs="+", default=[1, 2, 7, 16, 31, 32])
    p.add_argument("--ties", action="store_true")
    p.add_argument("--pdl", action="store_true")
    p.add_argument("--seed", type=int, default=71817)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--repeats", type=int, default=4)
    main(p.parse_args())
