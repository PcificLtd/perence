import argparse
import json

import expert_tiles as tiles
from expert_tiles import require


PROJECTED_ROUTER = "moe_router_top8_projected_pro6000_sm120a"
PROJECTED_DOWN = "moe_nvfp4_down_projected_pro6000_sm120a"


def router_widths(modules, legacy=()):
    widths = []
    for module in modules:
        projected = tiles.has_kernel(module, PROJECTED_ROUTER)
        require(projected == tiles.has_kernel(module, PROJECTED_DOWN), "incomplete projected pair")
        widths.append(288 if projected else 256)
    for i in legacy:
        require(0 <= i < len(modules), "invalid fallback image index")
        require(tiles.has_kernel(modules[i], "moe_router_top8_256_fast_hist_v13_sm120")
                and tiles.has_kernel(modules[i], "moe_nvfp4_down_shared_gated_reduce_v14_sm120"),
                "image lacks the ordinary histogram pair")
        widths[i] = 256
    return widths


class DirectCase:
    def __init__(self, module, weights, logits, activation, shared_mid, gate_weight, router_threads=256):
        rows = len(logits)
        self.module = module
        self.ids = torch.empty((rows, 8), device="cuda", dtype=torch.int32)
        self.route = torch.empty_like(self.ids, dtype=torch.float32)
        self.hist = torch.empty(256, device="cuda", dtype=torch.int32)
        self.mid = torch.empty((rows * 8, 512), device="cuda", dtype=torch.bfloat16)
        self.out = torch.empty((rows, 2048), device="cuda", dtype=torch.float32)
        self.down = weights[6:]
        if router_threads == 288:
            self.projected = torch.empty(rows, device="cuda")
            router, down = PROJECTED_ROUTER, PROJECTED_DOWN
            extra = (gate_weight, activation, self.projected)
            projection = (self.projected,)
        else:
            router = "moe_router_top8_256_fast_hist_v13_sm120"
            down = "moe_nvfp4_down_shared_gated_reduce_v14_sm120"
            extra = ()
            projection = (gate_weight, activation)

        def reduce(scale):
            return module.call(down, (256, rows, 1), 256, *self.down, self.ids, self.route, self.mid,
                               *self.down[:2], scale, shared_mid, *projection, self.out)

        self.ops = [
            module.call(router, rows, router_threads, logits, self.ids, self.route, self.hist, rows, *extra),
            module.call("moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120", (128, 8, rows), 128,
                        *weights[:6], self.ids, activation.half(), self.mid),
            reduce(0.25),
        ]
        self.isolate = reduce(0.0)

    def evaluate(self, replay=False):
        self.hist.zero_()
        self.ids.fill_(-1)
        self.route.fill_(float("nan"))
        self.mid.fill_(float("nan"))
        self.out.fill_(float("nan"))
        if hasattr(self, "projected"):
            self.projected.fill_(float("nan"))
        mode = "replay" if replay else "eager"
        context = f"{self.module.path} rows={len(self.ids)} pdl={self.module.pdl} {mode}"
        if replay:
            stream = torch.cuda.current_stream()
            stream.synchronize()
            graph = tiles.capture(self.ops, 1)
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
        else:
            for op in self.ops:
                op()
        faults = []
        for name in ("ids", "route", "mid", "out", "projected"):
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            invalid = (value < 0) | (value >= 256) if name == "ids" else ~torch.isfinite(value)
            if invalid.any():
                indices = invalid.nonzero().tolist()
                faults.append(f"{name} invalid {len(indices)}/{value.numel()} at {indices[:3]}")
        require(not faults, f"{context} {', '.join(faults)}")
        expected = [0] * 256
        for expert in self.ids.flatten().tolist():
            expected[expert] += 1
        require(self.hist.tolist() == expected, f"{context} incorrect expert counts")
        return torch.cat([t.view(torch.uint8).flatten() for t in (self.ids, self.route, self.mid, self.out)])


def verify(cases, logits, column):
    baseline = cases[0]
    saved = logits.clone()
    edge_logits, ids, weights = tiles.route_edges(len(logits))
    edge = logits.new_tensor(edge_logits)
    for pattern in (edge, saved.round(), saved * 100, saved):
        logits.copy_(pattern)
        expected = baseline.evaluate()
        if pattern is edge:
            require(baseline.ids.tolist() == ids, "wrong tied expert")
            require(baseline.route.tolist() == weights, "incorrect routing normalization")
        for case in cases:
            actual = case.evaluate()
            require(torch.equal(actual, expected), f"{case.module.path} direct output changed")
            if pattern is saved:
                require(torch.equal(case.evaluate(replay=True), expected), f"{case.module.path} graph output changed")
    scalar_args = tiles.sample_down(baseline, column)
    original = baseline.route.clone()
    for slot in range(8):
        for case in cases:
            case.route.zero_()
            case.route[:, slot] = original[:, slot]
            case.isolate()
            require(torch.equal(baseline.out.view(torch.int32), case.out.view(torch.int32)),
                    f"{case.module.path} direct slot {slot} changed")
        oracle = tiles.reference_down(*scalar_args[slot], low_first=True)
        actual = baseline.out[-1, column].item()
        require(actual == oracle, f"direct slot {slot} column {column} produced {actual}, CPU produced {oracle}")
    for case in cases:
        case.route.copy_(original)


def shift_gate(source):
    view = torch.empty(source.numel() + 16, dtype=source.dtype, device=source.device)[16:].view_as(source)
    view.copy_(source)
    require(view.data_ptr() % 32 == 16, "failed to construct a half-aligned gate")
    return view


def verify_known_direct(modules, rows, widths):
    ids, weights, logits, x, shared, expected_mid, expected_out = tiles.decode_fixture(rows)
    gate = torch.zeros(2048, device="cuda", dtype=torch.bfloat16)
    for shifted in (False, True):
        if shifted:
            weights[0] = shift_gate(weights[0])
            weights[3] = shift_gate(weights[3])
        reference = None
        for module, threads in zip(modules, widths, strict=True):
            case = DirectCase(module, weights, logits, x, shared, gate, threads)
            context = f"{module.path} rows={rows} shifted={shifted}"
            for replay in (False, True):
                actual = case.evaluate(replay)
                if reference is None:
                    reference = actual
                require(torch.equal(actual, reference), f"{context} changed exact graph output")
                tiles.check_known_decode(case, ids, expected_mid, expected_out, context)
                if hasattr(case, "projected"):
                    require(bool((case.projected == 0.5).all()), f"{context} differs from CPU shared gate")


def images(paths, pdl, reference):
    timed = [tiles.Module(path, pdl) for path in paths]
    checked = [tiles.Module(reference, False), *timed] if reference else timed
    return checked, timed


def run(options):
    tiles.torch = torch
    torch.manual_seed(options.seed)
    checked, timed = images(options.images, options.pdl, options.serial_reference)
    widths = router_widths(timed, options.legacy)
    checked_widths = [256] + widths if options.serial_reference else widths
    banks = [tiles.expert_weights() for _ in range(options.layers)]
    for rows in options.rows:
        verify_known_direct(checked, rows, checked_widths)
        layers = []
        for layer, weights in enumerate(banks):
            logits = tiles.decode_logits(rows, True)
            x = torch.randn((rows, 2048), device="cuda")
            shared = torch.randn((rows, 512), device="cuda")
            gate = torch.randn(2048, device="cuda", dtype=torch.bfloat16) / 64
            cases = [DirectCase(module, weights, logits, x, shared, gate, threads)
                     for module, threads in zip(checked, checked_widths, strict=True)]
            verify(cases, logits, (2047 + 257 * layer) % 2048)
            layers.append(cases[-len(timed):])
        stats = tiles.measure(layers, options.rounds, options.repeats)
        for module, threads, timings in zip(timed, widths, stats, strict=True):
            print(json.dumps(dict(image=module.path, rows=rows, layers=options.layers, seed=options.seed,
                                  pdl=module.pdl, router_threads=threads, serial_reference=options.serial_reference,
                                  cpu_checked_slots=options.layers * 8, cpu_checked_gate_words=rows * 8 * 512,
                                  checked_weight_alignments=[16, 32],
                                  exact_output_words=options.layers * rows * 2048, **timings)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--rows", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--pdl", action="store_true")
    parser.add_argument("--serial-reference")
    parser.add_argument("--legacy", type=int, nargs="+", default=[])
    parser.add_argument("--seed", type=int, default=6178)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    require(args.serial_reference or len(args.images) >= 2, "pass a reference image and at least one candidate")
    require(1 <= min(args.rows) <= max(args.rows) <= 8, "direct benchmark requires one to eight rows")
    require(min(args.layers, args.rounds, args.repeats) > 0, "counts must be positive")
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
