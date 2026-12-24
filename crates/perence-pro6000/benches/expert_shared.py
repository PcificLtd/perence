import argparse
import json

import expert_tiles as tiles


KERNEL = "shared_down_bf16_tc_gated_v34_sm120"


def grid(rows, columns):
    tiles.require(rows > 0 and columns > 0 and columns % 16 == 0, "invalid shared projection dimensions")
    width = 128 if rows >= 256 and columns % 128 == 0 else 64
    return (columns + width - 1) // width, (rows + 31) // 32, 1


def product(code, scale):
    tiles.require(0 <= code < 16 and 0 <= scale < 127, "invalid finite weight")
    magnitude = (0, 0.5, 1, 1.5, 2, 3, 4, 6)[code & 7]
    exponent, mantissa = divmod(scale, 8)
    factor = (8 + mantissa) * 2**(exponent - 10) if exponent else mantissa / 512
    return (-magnitude if code & 8 else magnitude) * factor


def expected(row, col, width, gated):
    i = (37 * row + 5) % width
    gate = (0.5, 1., 0.)[row % 3] if gated else 1.
    x = (65536, -262144, 2, -0.25)[row % 4]
    return product((col * 7 + i * 3) % 16, (col * 29 + i // 16 * 17) % 127) * x * gate / 8


def fixture(rows, columns, width, gated):
    cols = torch.arange(columns)[:, None]
    codes = (cols * 7 + torch.arange(width) * 3) % 16
    data = (codes[:, ::2] | (codes[:, 1::2] << 4)).byte()
    scales = ((cols * 29 + torch.arange(width // 16) * 17) % 127).byte()
    tokens = torch.arange(rows)
    x = torch.zeros((rows, width))
    x[tokens, (37 * tokens + 5) % width] = torch.tensor([65536., -262144., 2., -0.25])[tokens % 4]
    gate = torch.tensor([0., 128., -128.])[tokens % 3].cuda() if gated else None
    result = [[expected(r, c, width, gated) for c in range(columns)] for r in range(rows)]
    return (data.cuda(), scales.cuda(), 0.125, x.cuda(), gate), torch.tensor(result, device="cuda")


class SharedProjection:
    def __init__(self, module, values):
        self.module = module
        rows, width = values[3].shape
        columns = len(values[0])
        self.out = [torch.empty((rows, columns), device="cuda")]
        self.ops = [module.call(KERNEL, grid(rows, columns), 128, *values, *self.out, rows, columns, width)]


def verify_layer(modules, values, expected_value=None):
    cases = [SharedProjection(module, values) for module in modules]
    cpu = [expected_value] if expected_value is not None else None
    return tiles.verify_projection(cases, ("shared projection",), cpu)


def run(options):
    tiles.torch = torch
    torch.manual_seed(options.seed)
    modules = [tiles.Module(path, options.pdl) for path in options.images]
    checked = 0
    for rows, columns, width in [(1, 16, 64), (15, 80, 128), (16, 144, 512), (17, 128, 576),
                                 (31, 64, 128), (32, 256, 512), (33, 2048, 512), (257, 128, 512)]:
        for gated in (False, True):
            verify_layer(modules, *fixture(rows, columns, width, gated))
            checked += rows * columns
    for rows in options.rows:
        layers = []
        for _ in range(options.layers):
            x = torch.randn((rows, 512), device="cuda")
            x[::17, ::31] *= 2**19
            values = (*tiles.random_packed(2048, 512), 0.125, x, torch.randn(rows, device="cuda"))
            layers.append(verify_layer(modules, values))
        timings = tiles.measure(layers, options.rounds, options.repeats)
        for module, stats in zip(modules, timings, strict=True):
            print(json.dumps(dict(image=module.path, rows=rows, layers=options.layers, seed=options.seed,
                                  kernel=KERNEL, pdl=options.pdl, grid=grid(rows, 2048), threads=128,
                                  cpu_checked_words=checked, exact_words=rows * 2048 * options.layers,
                                  **stats)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--pdl", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", default=[513, 1024, 1952, 2048, 4096, 8192, 10240, 12288])
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=6178)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    tiles.require(len(options.images) > 1, "pass a reference image and at least one candidate")
    tiles.require(min(options.layers, options.rounds, options.repeats, *options.rows) > 0, "counts must be positive")
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        run(options)
