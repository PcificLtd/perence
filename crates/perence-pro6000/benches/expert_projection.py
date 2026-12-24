import argparse
import json

import expert_tiles as tiles


def geometry(module):
    local = "fused_router_and_shared_gate_up_pro6000_sm120a"
    if tiles.has_kernel(module, local):
        return local, 49, 512
    return "fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a", 196, 128


def columns(token):
    return [rank * 512 + token * 37 + rank for rank in range(4)]


def up_code(row, token, rank):
    return (row * 9 + token * 5 + rank * 3) % 16


def shared_weights(token):
    return ((2**26, 1, -2**26, -1), (32, 16, 48, 32), (-32, -16, -48, -32), (1, -1, 2, -2))[token % 4]


def router_value(row, token, rank):
    if row == 255:
        return (2**25, 1, -2**25, -1)[rank]
    return (17 * row + 7 * token + 5 * rank) % 23 - 11


def expected(token):
    fp4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)
    logits = [sum(router_value(row, token, r) for r in range(4)) for row in range(256)]
    hidden = [64 * sum(fp4[up_code(row, token, r)] for r in range(4)) for row in range(512)]
    return logits, hidden, (0.5, 1.0, 0.0, 0.5)[token % 4]


def fixture(rows):
    router = torch.zeros((256, 2048), dtype=torch.bfloat16)
    gate = torch.full((512, 1024), 0x66, dtype=torch.uint8)
    scales = torch.full((512, 128), 56, dtype=torch.uint8)
    up = torch.zeros_like(gate)
    shared = torch.zeros(2048, dtype=torch.bfloat16)
    x = torch.zeros((rows, 2048))
    for token in range(rows):
        for rank, col in enumerate(columns(token)):
            x[token, col] = 1
            shared[col] = shared_weights(token)[rank]
            router[:, col] = torch.tensor([router_value(row, token, rank) for row in range(256)])
            codes = torch.tensor([up_code(row, token, rank) for row in range(512)], dtype=torch.uint8)
            up[:, col // 2] |= codes << ((col & 1) * 4)
    target = [torch.tensor(v, dtype=torch.float32, device="cuda")
              for v in zip(*(expected(i) for i in range(rows)))]
    args = (router.cuda(), gate.cuda(), scales.cuda(), 8.0, up.cuda(), scales.cuda(), 0.5,
            shared.cuda(), x.cuda(), x.half().cuda())
    return args, target


def random_inputs(rows, correlated=False):
    router = torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16)
    shared = torch.randn(2048, device="cuda", dtype=torch.bfloat16) / 64
    x = torch.randn((rows, 2048), device="cuda")
    if correlated:
        x = (x + torch.randn((1, 2048), device="cuda")) * 0.70710678
    return router, *tiles.random_packed(512, 2048), 0.125, *tiles.random_packed(512, 2048), 0.25, shared, x, x.half()


class Projection:
    def __init__(self, module, args):
        rows = len(args[-1])
        self.module = module
        self.out = [torch.empty(shape, dtype=torch.float32, device="cuda")
                    for shape in [(rows, 256), (rows, 512), (rows,)]]
        self.name, self.blocks, self.threads = geometry(module)
        self.ops = [module.call(self.name, self.blocks, self.threads, *args, *self.out, 512, 2048, rows)]


def verify_layer(modules, args, target=None):
    cases = [Projection(module, args) for module in modules]
    return tiles.verify_projection(cases, ("logits", "shared activation", "shared scalar"), target)


def pipeline_words(projection, route):
    tensors = [*projection.out, route.ids, route.route, route.mid]
    return torch.cat([v.view(torch.uint8).flatten() for v in tensors])


def verify_pipeline(projections, weights, activation, column):
    routes = []
    owners = {}
    for stage in projections:
        logits, hidden, scalar = stage.out
        route = tiles.DecodeCase(stage.module, weights, logits, activation, hidden, scalar)
        route.ops[0]()
        route.check()
        route.ops[1]()
        words = pipeline_words(stage, route)
        if not routes:
            reference = words
            shared = route.out.double()
        else:
            tiles.require(torch.equal(words, reference), f"{stage.module.path} eager routing changed bits")
            tiles.require(torch.equal(route.out.view(torch.int32), routes[0].out.view(torch.int32)),
                          f"{stage.module.path} shared contribution changed bits")
        stage.active_count = route.active_count
        owners[route] = stage
        routes.append(route)

    def prepare_graph(route):
        stage = owners[route]
        for value in stage.out:
            value.fill_(float("nan"))
        stage.ops.extend(route.ops)
        route.ops = stage.ops

    stats = tiles.verify_down(routes, [r.route for r in routes], column, shared, prepare_graph)
    for stage, route in zip(projections, routes, strict=True):
        route.check()
        tiles.require(torch.equal(pipeline_words(stage, route), reference),
                      f"{stage.module.path} graph routing changed bits")
    return stats


def run(options):
    tiles.torch = torch
    torch.manual_seed(options.seed)
    modules = [tiles.Module(path, options.pdl) for path in options.images]
    banks = [tiles.expert_weights() for _ in range(options.layers)] if options.pipeline else []
    for rows in options.rows:
        verify_layer(modules, *fixture(rows))
        layers, checks = [], []
        for index in range(options.layers):
            args = random_inputs(rows, options.pipeline and not options.independent)
            if options.pipeline:
                args[0].mul_(1 / 32)
            cases = verify_layer(modules, args)
            if options.pipeline:
                checks.append(verify_pipeline(cases, banks[index], args[-1], (2047 + index * 257) % 2048))
            layers.append(cases)
        timings = tiles.measure(layers, options.rounds, options.repeats)
        for i, (case, stats) in enumerate(zip(layers[0], timings, strict=True)):
            if options.pipeline:
                stats.update(tiles.combine_stats([layer[i] for layer in checks]))
                stats.update(independent=options.independent, exact_slots=8, cpu_checked_slots=8 * options.layers,
                             active_experts=[layer[i].active_count for layer in layers])
            print(json.dumps(dict(image=case.module.path, rows=rows, layers=options.layers, seed=options.seed,
                                  pdl=options.pdl, pipeline=options.pipeline, kernel=case.name,
                                  blocks=case.blocks, threads=case.threads,
                                  cpu_checked_words=rows * 769, exact_activations=rows * 512 * options.layers,
                                  exact_logits=rows * 256 * options.layers, exact_scalars=rows * options.layers,
                                  **stats)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--pdl", action="store_true")
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--seed", type=int, default=6178)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    tiles.require(not options.independent or options.pipeline, "independent inputs require pipeline mode")
    tiles.require(len(options.images) >= 2, "pass a reference image and at least one candidate")
    tiles.require(1 <= min(options.rows) <= max(options.rows) <= 8, "projection requires one to eight rows")
    tiles.require(min(options.layers, options.rounds, options.repeats) > 0, "counts must be positive")
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        run(options)
