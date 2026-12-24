import argparse
import ctypes as ct
import json
import statistics
import struct


def make_routes(rows, seed):
    rng = torch.Generator().manual_seed(seed)
    scores = torch.randn((rows, 256), generator=rng)
    scores += 0.7 * torch.randn((1, 256), generator=rng)
    scores += 0.4 * torch.randn(((rows + 15) // 16, 256), generator=rng).repeat_interleave(16, 0)[:rows]
    return scores.topk(8, dim=1).indices.int()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_plan(ids, counts, offsets, slots, words, width, blocks=1):
    expected = [0] * 256
    for expert in ids:
        expected[expert] += 1
    require(counts == expected, "wrong expert counts")
    require(sorted(slots) == list(range(len(ids))), "bad slot permutation")
    require([ids[i] for i in slots] == sorted(ids), "slot routed to wrong expert")
    if blocks > 1:
        span = ((len(ids) // 8 + blocks - 1) // blocks) * 8
        for left, right in zip(slots, slots[1:]):
            if ids[left] == ids[right]:
                require(left // span <= right // span, "expert crossed a partition boundary")
    if width == 64:
        require(words[257] == 0, "wrong long plan format")
    compact = words[257] and width == 16
    start = 0
    tile = 0
    for e, count in enumerate(counts):
        require(offsets[e] == start, "wrong expert offset")
        start += count
        if not compact:
            require(words[e] == tile, "wrong tile offset")
        for local in range((count + width - 1) // width):
            if compact:
                require(tile < 512, "too many tiles")
                item = (words[tile >> 1] >> ((tile & 1) * 16)) & 65535
                require(item == e + 256 * local, "wrong expert tile directory")
            tile += 1
    require(words[256] == tile, "wrong tile count")


def decode_logits(rows, independent):
    values = torch.randn((rows, 256), device="cuda")
    common = torch.randn((1, 256), device="cuda")
    return values if independent else values + common


def decode_groups(buf):
    require(len(buf) == 386, "invalid expert scratch size")
    return buf[:1], buf[1:129], buf[129:258], buf[258:]


def check_group(ids, count, active, offsets, entries):
    order = sorted(range(len(ids)), key=ids.__getitem__)
    experts = sorted(set(ids))
    require(count == len(experts), "wrong number of active experts")
    require(active == experts + [-1] * (128 - count), "wrong active experts")
    starts = [i for i, slot in enumerate(order) if not i or ids[slot] != ids[order[i - 1]]]
    require(offsets == starts + [len(ids)] * (129 - count), "wrong expert boundary")
    require(entries == order + [-1] * (128 - len(ids)), "unstable expert permutation")


def kernel_arg(value):
    if isinstance(value, int):
        return ct.c_int(value)
    if isinstance(value, float):
        return ct.c_float(value)
    return ct.c_void_p(None if value is None else value.data_ptr())


def reduction_ok(error, absolute, additions=7):
    return error <= (additions / (2**24 - additions)) * absolute


def atomic_stats(total, against_ref, repeat, error):
    require(0 <= against_ref <= total and 0 <= repeat <= total, "invalid difference count")
    return dict(output_words=total, reference_changed_words=against_ref,
                repeat_changed_words=repeat, max_abs_sum_error=error)


def reference_down(packed, scales, mid, tensor_scale, weight, low_first=False):
    require((len(packed), len(scales), len(mid)) == (256, 32, 512), "wrong down row shape")
    twice_fp4 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
    mid_units = [int(value * 2**133) for value in mid]

    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def bf16_units(x):
        shift = max(1, x.bit_length() - 8)
        rounded = x + (1 << (shift - 1)) - 1 + ((x >> shift) & 1)
        return (rounded >> shift) << shift

    def e4m3(x):
        require(0 <= x < 127, "expected nonnegative finite block scale")
        exponent, mantissa = divmod(x, 8)
        return (1 + mantissa / 8) * 2**(exponent - 7) if exponent else mantissa / 512

    dots = []
    for group in range(32):
        lo = hi = 0
        for index in range(group * 8, group * 8 + 8):
            byte = packed[index]
            lo = bf16_units(lo + twice_fp4[byte & 15] * mid_units[index * 2])
            hi = bf16_units(hi + twice_fp4[byte >> 4] * mid_units[index * 2 + 1])
        dots.append(f32((lo + hi) * 2**-134) * e4m3(scales[group]))
    lanes = [f32(f32(lo) + hi) if low_first else f32(lo + f32(hi)) for lo, hi in zip(dots[::2], dots[1::2])]
    for stride in (8, 4, 2, 1):
        lanes = [f32(lanes[i] + lanes[i + stride]) for i in range(stride)]
    return f32(lanes[0] * f32(weight * tensor_scale))


def sample_down(case, column):
    ids = case.ids[-1].long()
    rows = ids * 2048 + column
    data, scales, tensor_scale = case.down
    args = (data[rows].tolist(), scales[rows].tolist(), case.mid[-8:].tolist(),
            tensor_scale[ids].tolist(), case.route[-1].tolist())
    return list(zip(*args))


def check_reduction(out, exact, absolute, additions=7):
    error = (out.double() - exact).abs()
    require(bool(reduction_ok(error, absolute, additions).all()), f"expert sum exceeds {additions} float additions")
    return error.max().item()


def cuda(status):
    if status:
        raise RuntimeError(f"CUDA driver status {status}")


def has_kernel(module, name):
    fn = ct.c_void_p()
    status = module.lib.cuModuleGetFunction(ct.byref(fn), module.handle, name.encode())
    if status == 500:
        return False
    cuda(status)
    return True


DUAL_PLANNER = "moe_plan_two_widths_pro6000_sm120a"
PREFILL_ROWS = (9, 16, 32, 64, 128, 256, 447, 448, 511, 512, 1024, 1025, 2048,
                4096, 5120, 5121, 6144, 8192, 10240, 12288)
WIDE_DOWN = {1: "moe_w4a4_tma_down_reduce_rtx5090_sm120a",
             2: "moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a",
             4: "moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a"}


def default_wide(modules):
    return [i for i, module in enumerate(modules)
            if has_kernel(module, WIDE_DOWN[1]) and has_kernel(module, WIDE_DOWN[2])]


def planner(module, rows):
    if rows >= 448 and has_kernel(module, DUAL_PLANNER):
        return DUAL_PLANNER, 64, 32
    if rows < 512:
        return "moe_w4a4_group_and_plan_m16_v34_sm120", 16, 1
    return "moe_group_and_plan_tiles_v34_sm120", 64, 1


def decode_down(module):
    name = "moe_nvfp4_down_atomic_pair_pro6000_sm120a"
    if has_kernel(module, name):
        return name, 64
    return "moe_nvfp4_down_atomic_v32_sm120", 32


class LaunchAttribute(ct.Structure):
    _fields_ = [("id", ct.c_uint), ("padding", ct.c_uint), ("value", ct.c_uint64 * 8)]


class LaunchConfig(ct.Structure):
    _fields_ = [("grid", ct.c_uint * 3), ("block", ct.c_uint * 3), ("shared", ct.c_uint),
                ("stream", ct.c_void_p), ("attrs", ct.POINTER(LaunchAttribute)), ("count", ct.c_uint)]


def launch_pdl(lib, fn, grid, threads, stream, params):
    attr = LaunchAttribute(6, 0, (ct.c_uint64 * 8)(1))
    config = LaunchConfig(grid, (threads, 1, 1), 0, stream, ct.pointer(attr), 1)
    cuda(lib.cuLaunchKernelEx(ct.byref(config), fn, params, None))


class Module:
    def __init__(self, path, pdl=False):
        self.pdl = pdl
        self.path = path
        self.lib = ct.CDLL("libcuda.so.1")
        self.handle = ct.c_void_p()
        cuda(self.lib.cuModuleLoad(ct.byref(self.handle), path.encode()))

    def call(self, name, blocks, threads, *values):
        fn = ct.c_void_p()
        cuda(self.lib.cuModuleGetFunction(ct.byref(fn), self.handle, name.encode()))
        args = [kernel_arg(value) for value in values]
        grid = (blocks, 1, 1) if isinstance(blocks, int) else blocks

        def launch():
            params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
            stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
            try:
                if self.pdl:
                    launch_pdl(self.lib, fn, grid, threads, stream, params)
                else:
                    cuda(self.lib.cuLaunchKernel(fn, *grid, threads, 1, 1, 0, stream, params, None))
            except RuntimeError as error:
                raise RuntimeError(f"{self.path} {name} grid={grid} threads={threads} {error}") from error

        launch.inputs = values
        return launch


def random_packed(rows, width):
    data = torch.randint(256, (rows, width // 2), dtype=torch.uint8, device="cuda")
    scales = torch.randint(16, 57, (rows, width // 16), dtype=torch.uint8, device="cuda")
    return data, scales


def expert_weights():
    weights = []
    for n, k in [(512, 2048), (512, 2048), (2048, 512)]:
        weights.extend(random_packed(256 * n, k))
        weights.append(torch.rand(256, device="cuda") * 0.2 + 0.1)
    return weights


class Case:
    def __init__(self, module, ids, weights, x, route, wide, sms):
        rows = len(ids)
        slots = rows * 8
        plan, self.width, self.blocks = planner(module, rows)
        small = self.width == 16
        self.module = module
        self.meta = [torch.empty(n, dtype=torch.int32, device="cuda") for n in [256, 256, slots, 257, 260]]
        counts, starts, sorted_slots, active, tiles = self.meta
        self.mid = [torch.empty((slots, n), dtype=torch.uint8, device="cuda") for n in [256, 32]]
        self.global_scale = torch.empty(slots, dtype=torch.float32, device="cuda")
        self.out = torch.zeros((rows, 2048), dtype=torch.float32, device="cuda")
        self.dual = plan == DUAL_PLANNER
        self.mixed = self.dual and 448 <= rows <= 1024
        short_gate = small or self.mixed
        self.gate_width = 16 if short_gate else 64
        gate = "moe_w4a4_tma_gate_up_swiglu_quant_" + ("m16_" if short_gate else "") + "v34_sm120"
        down = "moe_w4a4_tma_down_reduce_" + ("m16_" if small else "") + "v34_sm120"
        self.strips = 0
        if wide and not small:
            if self.dual and rows >= 8192 and has_kernel(module, WIDE_DOWN[4]):
                self.strips = 4
            else:
                self.strips = 2 if rows > (5120 if self.dual else 10240) else 1
            down = WIDE_DOWN[self.strips]
        down_tiles = active if self.dual else tiles
        gate_plan = (counts, starts, tiles if self.mixed else down_tiles, sorted_slots)
        down_plan = (counts, starts, down_tiles, sorted_slots)
        mid = (*self.mid, self.global_scale)
        self.ops = [
            module.call(plan, self.blocks, 256, ids, counts, starts, sorted_slots, active, tiles, rows),
            module.call(gate, sms * (4 if short_gate else 2), 128 if short_gate else 256,
                        *weights[:6], *gate_plan, *x, *mid, None, None, self.out, rows),
            module.call(down, sms * (4 if small else 3), 128 if small else 256,
                        *weights[6:], *down_plan, route, *mid, self.out),
        ]

    def invalidate(self, poison=255):
        for buf in self.meta:
            buf.zero_()
        for buf in self.mid:
            buf.fill_(poison)
        self.global_scale.fill_(float("nan"))
        self.out.zero_()

    def validate(self, ids, poison):
        self.invalidate(poison)
        self.ops[0]()
        counts, starts, slots, active, tiles = self.meta
        meta = ids.flatten().tolist(), counts.tolist(), starts.tolist(), slots.tolist()
        if self.mixed or not self.dual:
            check_plan(*meta, tiles.tolist(), self.gate_width, self.blocks)
        if self.dual:
            check_plan(*meta, active.tolist() + [0], 64, self.blocks)
        self.ops[1]()
        if self.width == 64:
            require(bool((self.global_scale == 1).all()), "wrong intermediate scale")
        require(bool(self.mid[1].any()), "all intermediate scales are zero")

    def reduce(self):
        self.out.zero_()
        self.ops[-1]()
        return self.out


def prefill_reference(expert, odd):
    fp4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)
    codes = [(i + expert + odd * 5) % 16 for i in range(512)]
    codes = [code if code != 8 else 0 for code in codes]
    packed = [a | (b << 4) for a, b in zip(codes[::2], codes[1::2])]
    scale = 2.0 ** (-3 - expert % 4)
    out = [fp4[codes[(67 * col + 17 * expert) % 512]] * (1 if col % 2 == 0 else -1.5) * scale
           for col in range(2048)]
    return packed, out


def prefill_fixture(rows):
    tokens = torch.arange(rows)
    experts = torch.arange(13)
    ids = ((tokens[:, None] + 5 * torch.arange(8)) % 13).int()
    selected = tokens * 137 % 2048
    x = torch.zeros((rows, 1024), dtype=torch.uint8)
    x[tokens, selected // 2] = (2 << (4 * (selected & 1))).byte()

    channels = experts[:, None] + torch.arange(512)
    pair = (channels % 16) | (((channels + 5) % 16) << 4)
    pair = torch.where((pair & 15) == 8, pair & 240, pair)
    pair = torch.where((pair >> 4) == 8, pair & 15, pair)
    up = pair.byte().unsqueeze(2).expand(-1, -1, 1024).contiguous()
    cols = torch.arange(2048)
    location = (17 * experts[:, None] + 67 * cols) % 512
    values = torch.where(cols % 2 == 0, 2, 11) << (4 * (location & 1))
    down = torch.zeros((13, 2048, 256), dtype=torch.uint8)
    down.scatter_(2, (location // 2).unsqueeze(2), values.byte().unsqueeze(2))

    def scales(*shape):
        return torch.full(shape, 56, dtype=torch.uint8)

    weights = (torch.full_like(up, 0x22), scales(13, 512, 128), torch.full((13,), 32.0),
               up, scales(13, 512, 128), torch.full((13,), 1 / 32),
               down, scales(13, 2048, 32), 0.5 ** (experts % 4).float())
    return ids, weights, (x, scales(rows, 128), torch.ones(rows))


def verify_seeded_prefill(case, expected):
    case.invalidate()
    case.out.fill_(0.5)
    capture(case.ops, 1).replay()
    require(torch.equal(case.out, expected + 0.5), f"{case.module.path} changed the seeded CPU sum on replay")


def verify_prefill_cpu(modules, wide, sms, rows):
    ids, weights, x = prefill_fixture(rows)
    sample = (2 * ids + (torch.arange(rows) % 2)[:, None]).long()
    packed, outputs = zip(*(prefill_reference(i // 2, i % 2) for i in range(26)))
    mid = torch.tensor(packed, dtype=torch.uint8)[sample.flatten()].cuda()
    table = torch.tensor(outputs, dtype=torch.float32)
    route = torch.full((rows, 8), 1 / 8, device="cuda")
    weights = [w.cuda() for w in weights]
    x = [v.cuda() for v in x]
    ids = ids.cuda()
    cases = [Case(m, ids, weights, x, route, i in wide, sms)
             for i, m in enumerate(modules)]
    for case in cases:
        case.validate(ids, 31)
        require(torch.equal(case.mid[0], mid), f"{case.module.path} differs from CPU packed activations")
        require(bool((case.mid[1] == 56).all()), f"{case.module.path} differs from CPU unit scales")
    total = torch.zeros((rows, 2048), dtype=torch.float32)
    for slot in range(8):
        route.zero_()
        route[:, slot] = 1 / 8
        values = table[sample[:, slot]]
        total += values
        expected = values.cuda()
        for case in cases:
            require(torch.equal(case.reduce(), expected), f"{case.module.path} differs from CPU in slot {slot}")
    route.fill_(1 / 8)
    expected = total.cuda()
    for case in cases:
        require(torch.equal(case.reduce(), expected), f"{case.module.path} differs from exact CPU sum")
        verify_seeded_prefill(case, expected)


class DecodeCase:
    def __init__(self, module, weights, logits, activation, shared_mid, shared_gate):
        rows = len(logits)
        self.module = module
        self.ids = torch.empty((rows, 8), dtype=torch.int32, device="cuda")
        self.route = torch.empty_like(self.ids, dtype=torch.float32)
        self.group = decode_groups(torch.empty(386, dtype=torch.int32, device="cuda"))
        self.done = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.mid = torch.empty((rows * 8, 512), dtype=torch.bfloat16, device="cuda")
        self.out = torch.zeros((rows, 2048), dtype=torch.float32, device="cuda")
        self.down = weights[6:]
        down, self.down_grid = decode_down(module)
        self.gate_grid = 64
        self.group_only = module.call("moe_build_expert_groups_v13_sm120", 1, 128, self.ids, *self.group, rows)
        self.router = module.call("moe_router_top8_256_prefill_warp_v34_sm120", (rows + 3) // 4, 128,
                                  logits, self.ids, self.route, rows)
        self.ops = [
            module.call("fused_top8_groups_and_shared_down_v20_sm120", 128 + rows, 128,
                        logits, self.ids, self.route, *self.group, weights[6], weights[7], 0.25,
                        shared_gate, shared_mid, self.out, self.done, rows),
            module.call("moe_nvfp4_gate_up_swiglu_v33_sm120", (self.gate_grid, rows * 8, 1), 256,
                        *weights[:6], *self.group, activation, self.mid),
            module.call(down, (self.down_grid, rows * 8, 1), 256,
                        *weights[6:], *self.group, self.route, self.mid, self.out),
        ]

    def invalidate(self):
        for buf in (self.ids, *self.group):
            buf.zero_()
        for buf in (self.route, self.mid, self.out):
            buf.fill_(float("nan"))

    def check(self):
        count, active, starts, slots = self.group
        self.active_count = count.item()
        check_group(self.ids.flatten().tolist(), self.active_count, active.tolist(), starts.tolist(), slots.tolist())
        require(self.done.item() == 0, "stale router counter")

    def reduce(self):
        self.out.zero_()
        self.ops[-1]()
        return self.out


def known_decode_reference(expert, odd):
    packed, out = prefill_reference(expert, odd)
    fp4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)
    return [fp4[code] for byte in packed for code in (byte & 15, byte >> 4)], out


def decode_fixture(rows):
    ids, weights, _ = prefill_fixture(rows)
    ids = ids.sort(dim=1).values
    tokens = torch.arange(rows)
    sample = 2 * ids + (tokens & 1)[:, None]
    table = [known_decode_reference(i // 2, i % 2) for i in range(26)]
    mid, out = (torch.tensor(group) for group in zip(*table))
    expected_mid = mid[sample.flatten()].bfloat16().cuda()
    expected_out = out[sample].sum(1).cuda()
    logits = torch.full((rows, 256), -1024.0).scatter_(1, ids.long(), 0.0).cuda()
    x = torch.zeros(rows, 2048)
    x[tokens, 137 * tokens % 2048] = 1
    x = x.cuda()
    shared = torch.zeros((rows, 512), device="cuda")
    weights = [v.cuda() for v in weights]
    return ids, weights, logits, x, shared, expected_mid, expected_out


def check_known_decode(case, ids, expected_mid, expected_out, context):
    require(torch.equal(case.ids.cpu(), ids), f"{context} changed exact route")
    require(bool((case.route == 1 / 8).all()), f"{context} changed exact probability")
    require(torch.equal(case.mid, expected_mid), f"{context} differs from CPU gate")
    require(torch.equal(case.out, expected_out), f"{context} differs from CPU output")


def verify_decode_cpu(modules, rows):
    ids, weights, logits, x, shared, expected_mid, expected_out = decode_fixture(rows)
    shared_gate = torch.zeros(rows, device="cuda")
    activation = x.half()
    for module in modules:
        case = DecodeCase(module, weights, logits, activation, shared, shared_gate)
        for replay in (False, True):
            case.invalidate()
            if replay:
                graph = capture(case.ops, 1)
                graph.replay()
            else:
                for op in case.ops:
                    op()
            case.check()
            check_known_decode(case, ids, expected_mid, expected_out, f"{module.path} rows={rows} replay={replay}")


def route_edges(rows):
    require(1 <= rows <= 8, "unsupported route test size")
    logits, ids, weights = [], [], []
    for i in range(rows):
        peaks = {(137 * j + 201 + 17 * i) % 256 for j in range(1 << i)}
        order = sorted(peaks) + sorted(set(range(256)) - peaks)
        logits.append([0 if j in peaks else -1024 for j in range(256)])
        ids.append(order[:8])
        weights.append([1.0 / min(8, len(peaks)) if j in peaks else 0.0 for j in order[:8]])
    return logits, ids, weights


def verify_route_edges(cases, logits):
    saved = logits.clone()
    values, ids, weights = route_edges(len(logits))
    logits.copy_(logits.new_tensor(values))
    for case in cases:
        for op in (case.router, case.ops[0]):
            op()
            require(case.ids.tolist() == ids, "incorrect top-eight tie ordering")
            require(case.route.tolist() == weights, "incorrect top-eight normalization")
        case.check()
    logits.copy_(saved)


def verify_decode(cases, logits, column=None):
    saved = logits.clone()
    uniform = torch.zeros_like(logits)
    patterns = [logits.round(), uniform, logits * 100, saved]
    ref = cases[0]
    for work in patterns:
        logits.copy_(work)
        for case in cases:
            case.router()
            require(torch.equal(ref.ids, case.ids), "prefill router changed experts")
            require(torch.equal(ref.route, case.route), "prefill router changed weights")
        for case in cases:
            case.ops[0]()
            case.check()
            require(torch.equal(ref.ids, case.ids), "decode router changed experts")
            require(torch.equal(ref.route, case.route), "decode router changed weights")
            require(torch.equal(ref.out, case.out), "shared expert output differs")
            case.mid.fill_(float("nan"))
            case.ops[1]()
            require(torch.equal(ref.mid, case.mid), "routed intermediate differs")
            for tensor in case.group:
                tensor.fill_(-2)
            case.group_only()
            case.check()
        if work is saved or (work is uniform and column is not None):
            shared = ref.out.double() if ref.module.pdl else None
            stats = verify_down(cases, [case.route for case in cases], column, shared)
    return stats


def check_graph(case, total, absolute, shared):
    case.invalidate()
    graph = capture(case.ops, 1)
    graph.replay()
    if shared is None:
        check_reduction(case.out, total, absolute, 7)
    else:
        check_reduction(case.out, total + shared, absolute + abs(shared), 8)


def reduce_slot(case, lane, reference=None):
    where = f"{case.module.path} rows={case.out.shape[0]} strips={getattr(case, 'strips', 0)} slot={lane}"
    try:
        out = case.reduce()
        if reference is None:
            require(bool(out.isfinite().all()), f"{where} nonfinite expert output")
        else:
            require(torch.equal(reference.view(torch.int32), out.view(torch.int32)), f"{where} changed expert output")
        return out
    except RuntimeError as error:
        raise RuntimeError(f"{where} reduction failed with {error}") from error


def verify_down(cases, routes, column=None, shared=None, prepare_graph=None):
    total = torch.zeros_like(cases[0].out, dtype=torch.float64)
    absolute = torch.zeros_like(total)
    original = routes[0].clone()
    expected = sample_down(cases[0], column) if column is not None else None
    for lane in range(8):
        for route in routes:
            route.zero_()
            route[:, lane] = original[:, lane]
        ref = reduce_slot(cases[0], lane)
        if expected is not None:
            actual = ref[-1, column].item()
            computed = reference_down(*expected[lane])
            if actual != computed:
                print(json.dumps(dict(column=column, lane=lane, observed=actual, cpu=computed,
                                      sample=expected[lane])), flush=True)
                raise ValueError(f"CPU down mismatch for column {column}, slot {lane}: {actual} vs {computed}")
        for case in cases[1:]:
            reduce_slot(case, lane, ref)
        total += ref.double()
        absolute += ref.double().abs()
    require(bool(absolute.any()), "all routed output is zero")
    for route in routes:
        route.copy_(original)
    baseline = None
    stats = []
    for case in cases:
        out = case.reduce().clone()
        if baseline is None:
            baseline = out
        repeat = case.reduce()
        error = max(check_reduction(t, total, absolute) for t in (out, repeat))
        words = out.view(torch.int32)
        delta = (words != baseline.view(torch.int32)).sum().item()
        noise = (words != repeat.view(torch.int32)).sum().item()
        stats.append(atomic_stats(words.numel(), delta, noise, error))
        if case.module.pdl or prepare_graph is not None:
            if prepare_graph is not None:
                prepare_graph(case)
            check_graph(case, total, absolute, shared)
    return stats


def capture(ops, repeats):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(repeats):
            for op in ops:
                op()
    return graph


def verify_projection(cases, labels, cpu=None):
    reference = None
    for case in cases:
        for replay in (False, True):
            for value in case.out:
                value.fill_(float("nan"))
            if replay:
                capture(case.ops, 1).replay()
            else:
                case.ops[0]()
            for i, (label, value) in enumerate(zip(labels, case.out, strict=True)):
                where = f"{case.module.path} {label} replay={replay}"
                require(bool(value.isfinite().all()), f"{where} nonfinite")
                if cpu is not None:
                    require(torch.equal(value, cpu[i]), f"{where} changed CPU fixture")
                if reference is not None:
                    require(torch.equal(value.view(torch.int32), reference[i]), f"{where} changed bits")
            if reference is None:
                reference = [value.view(torch.int32).clone() for value in case.out]
    return cases


def layer_tasks(layers, decode):
    require(layers and all(len(layer) == len(layers[0]) for layer in layers), "missing image in layer")
    pipelines = list(zip(*layers))
    if len(layers[0][0].ops) == 1:
        return {"all": [[case.ops[0] for case in pipeline] for pipeline in pipelines]}
    labels = ("plan", "gate", "down")
    if len(layers[0][0].ops) == 4:
        labels = ("projection", *labels)
    tasks = {part: [[case.ops[i] for case in pipeline] for pipeline in pipelines]
             for i, part in enumerate(labels)}
    tasks["all"] = [[op for case in pipeline for op in case.ops] for pipeline in pipelines]
    if decode:
        tasks["group"] = [[case.group_only for case in pipeline] for pipeline in pipelines]
        tasks["router"] = [[case.router for case in pipeline] for pipeline in pipelines]
    return tasks


def combine_stats(stats):
    return atomic_stats(sum(s["output_words"] for s in stats),
                        sum(s["reference_changed_words"] for s in stats),
                        sum(s["repeat_changed_words"] for s in stats),
                        max(s["max_abs_sum_error"] for s in stats))


def measure(layers, rounds, repeats):
    cases = layers[0]
    stats = [{} for _ in cases]
    tasks = layer_tasks(layers, isinstance(cases[0], DecodeCase))
    for part, operations in tasks.items():
        graphs = [capture(ops, repeats) for ops in operations]
        samples = [[] for _ in cases]
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for graph in graphs:
            graph.replay()
        for step in range(rounds):
            for i in range(len(cases)):
                k = (i + step) % len(cases)
                begin.record()
                graphs[k].replay()
                end.record()
                end.synchronize()
                samples[k].append(begin.elapsed_time(end) * 1000 / (repeats * len(layers)))
        for result, sample in zip(stats, samples):
            result[part + "_us"] = statistics.median(sample)
            result[part + "_samples_us"] = sample
    return stats


def run(args):
    torch.manual_seed(args.seed)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    modules = [Module(path, args.pdl) for path in args.cubins]
    if args.wide is None:
        args.wide = [] if args.decode else default_wide(modules)
    banks = [expert_weights() for _ in range(args.layers)]
    for rows in args.rows:
        layers = []
        checks = []
        checked_slots = 0
        if args.verify_cpu:
            if args.decode:
                verify_decode_cpu(modules, rows)
                checked_slots = 16 * args.layers
            else:
                verify_prefill_cpu(modules, args.wide, sms, rows)
                checked_slots = rows * 8
        if args.layers > 1:
            torch.manual_seed(args.seed + rows)
        for index, weights in enumerate(banks):
            if args.decode:
                logits = decode_logits(rows, args.independent)
                activation = torch.randn((rows, 2048), device="cuda", dtype=torch.float16)
                shared_mid = torch.randn((rows, 512), device="cuda")
                shared_gate = torch.rand(rows, device="cuda")
                cases = [DecodeCase(m, weights, logits, activation, shared_mid, shared_gate) for m in modules]
                if args.verify_cpu and index == 0:
                    verify_route_edges(cases, logits)
                column = (2047 + index * 257) % 2048 if args.verify_cpu else None
                checks.append(verify_decode(cases, logits, column))
            else:
                ids = make_routes(rows, args.seed + rows + (index << 20)).cuda()
                route = torch.randn((rows, 8), device="cuda").softmax(1)
                x = (*random_packed(rows, 2048), torch.rand(rows, device="cuda") * 0.2 + 0.1)
                cases = [Case(m, ids, weights, x, route, i in args.wide, sms)
                         for i, m in enumerate(modules)]
                for image, case in enumerate(cases):
                    case.validate(ids, image + 31)
                    for lhs, rhs in zip(cases[0].mid, case.mid):
                        require(torch.equal(lhs, rhs), f"{case.module.path} changed {(lhs != rhs).sum().item()} packed bytes")
                checks.append(verify_down(cases, [route]))
            layers.append(cases)
        errors = [combine_stats(group) for group in zip(*checks)]
        results = measure(layers, args.rounds, args.repeats)
        for i, (module, error, result) in enumerate(zip(modules, errors, results)):
            print(json.dumps(dict(rows=rows, image=module.path, wide=i in args.wide, seed=args.seed,
                                  sms=sms, decode=args.decode, layers=args.layers, pdl=args.pdl,
                                  plan_blocks=1 if args.decode else layers[0][i].blocks,
                                  strips=0 if args.decode else layers[0][i].strips,
                                  tile_rows=None if args.decode else layers[0][i].width,
                                  mixed=False if args.decode else bool(layers[0][i].mixed),
                                  gate_tile_rows=None if args.decode else layers[0][i].gate_width,
                                  gate_grid_x=layers[0][i].gate_grid if args.decode else None,
                                  down_grid_x=layers[0][i].down_grid if args.decode else None,
                                  group_grid_y=rows * 8 if args.decode else None,
                                  independent=args.independent if args.decode else None,
                                  active_experts=[layer[i].active_count for layer in layers] if args.decode else None,
                                  exact_intermediate=True, exact_slots=8,
                                  cpu_checked_slots=checked_slots,
                                  cpu_checked_gate_words=rows * 8 * 512 if args.verify_cpu else 0,
                                  **error, **result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cubins", nargs="+")
    parser.add_argument("--wide", nargs="*", type=int)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--decode", action="store_true")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--pdl", action="store_true")
    parser.add_argument("--verify-cpu", action="store_true")
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=6178)
    options = parser.parse_args()
    if options.rows is None:
        options.rows = range(1, 9) if options.decode else PREFILL_ROWS
    require(options.decode or not options.independent, "independent logits require --decode")
    require(not options.decode or max(options.rows) <= 8, "decode router processes up to eight rows")
    require(len(options.cubins) >= 2, "pass reference and candidate cubins")
    require(all(n > 0 for n in [options.layers, options.rounds, options.repeats, *options.rows]), "rows and counts must be positive")
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        run(options)
