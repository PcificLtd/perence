import random
import unittest
from types import SimpleNamespace
from itertools import accumulate

import ctypes as ct

from expert_tiles import check_group, check_plan, kernel_arg, reduction_ok, atomic_stats


class ExpertTiles(unittest.TestCase):
    def test_slot_verification_reports_image_grid_and_lane_for_asynchronous_failure(self):
        import expert_tiles as bench
        from unittest.mock import Mock, patch

        tensor = Mock()
        tensor.shape = (6144, 2048)
        case = SimpleNamespace(module=SimpleNamespace(path="candidate.cubin"), out=tensor, strips=2,
                               reduce=Mock(return_value=tensor))
        context = r"candidate.cubin rows=6144 strips=2 slot=3"
        with patch.object(bench, "torch", Mock(), create=True) as fake:
            case.reduce.side_effect = RuntimeError("launch 715")
            with self.assertRaisesRegex(RuntimeError, context + ".*launch 715"):
                bench.reduce_slot(case, 3)
            case.reduce.side_effect = None
            tensor.isfinite.return_value.all.return_value = False
            with self.assertRaisesRegex(ValueError, context + ".*nonfinite"):
                bench.reduce_slot(case, 3)
            tensor.isfinite.return_value.all.return_value = True
            self.assertIs(bench.reduce_slot(case, 3), tensor)
            fake.equal.side_effect = RuntimeError("async 715")
            with self.assertRaisesRegex(RuntimeError, context + ".*async 715"):
                bench.reduce_slot(case, 3, tensor)
            fake.equal.side_effect = None
            fake.equal.return_value = False
            with self.assertRaisesRegex(ValueError, context + ".*changed"):
                bench.reduce_slot(case, 3, tensor)
            fake.equal.return_value = True
            del case.strips
            self.assertIs(bench.reduce_slot(case, 3, tensor), tensor)

    def test_permutation_and_padding(self):
        for rows in (9, 64, 511, 512, 2048, 10240):
            rng = random.Random(153 + rows)
            ids = [v for _ in range(rows) for v in rng.sample(range(256), 8)]
            width = 16 if rows < 512 else 64
            counts = [0] * 256
            for e in ids:
                counts[e] += 1
            offsets = list(accumulate(counts, initial=0))[:-1]
            tiles = [(n + width - 1) // width for n in counts]
            words = list(accumulate(tiles, initial=0)) + [0, 0, 0]
            slots = sorted(range(len(ids)), key=ids.__getitem__)
            check_plan(ids, counts, offsets, slots, words, width)
            if width == 16:
                packed = [e + i * 256 for e, count in enumerate(tiles) for i in range(count)]
                words[:256] = [0] * 256
                for i, item in enumerate(packed):
                    words[i >> 1] |= item << ((i & 1) * 16)
                words[257] = 1
                check_plan(ids, counts, offsets, slots, words, width)
                words[0] ^= 1
                with self.assertRaises(ValueError):
                    check_plan(ids, counts, offsets, slots, words, width)
                words[0] ^= 1
            slots[0] = slots[1]
            with self.assertRaises(ValueError):
                check_plan(ids, counts, offsets, slots, words, width)

    def test_prefill_reference_has_exact_scales_slots_and_atomic_sums(self):
        import expert_tiles as bench
        import math

        magnitudes = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        self.assertEqual(ct.c_float(1 + math.exp(-32)).value, 1)
        for expert in range(13):
            for odd in (0, 1):
                packed, out = bench.prefill_reference(expert, odd)
                self.assertEqual(len(packed), 256)
                self.assertEqual(len(out), 2048)
                mid = []
                for byte in packed:
                    for code in (byte & 15, byte >> 4):
                        self.assertNotEqual(code, 8)
                        mid.append(magnitudes[code & 7] * (-1 if code >= 8 else 1))
                for i in range(0, 512, 16):
                    self.assertEqual(max(map(abs, mid[i:i + 16])) / 6, 1)
                for column, value in enumerate(out):
                    i = (column * 67 + expert * 17) % 512
                    scale = (1, 0.5, 0.25, 0.125)[expert & 3]
                    self.assertEqual(value, mid[i] * (1 if column % 2 == 0 else -1.5) * scale / 8)
                    self.assertEqual(value * 256, int(value * 256))
        for rows in (511, 512, 513, 640, 1024, 1025, 1536):
            routes = [[(row + 5 * i) % 13 for i in range(8)] for row in range(rows)]
            self.assertTrue(all(len(set(ids)) == 8 for ids in routes))
            self.assertTrue(any(sum(e in ids for ids in routes) % 64 for e in range(13)))

    def test_prefill_graph_preserves_a_nonzero_shared_expert_seed_exactly(self):
        import expert_tiles as bench
        from unittest.mock import Mock, patch

        expected = -23 / 256
        case = SimpleNamespace(module=SimpleNamespace(path="candidate"), ops=[1, 2, 3], out=Mock())
        case.invalidate = lambda: setattr(case.out, "value", 0)
        case.out.fill_.side_effect = lambda v: setattr(case.out, "value", v)

        def replay():
            self.assertEqual(case.out.value, 0.5)
            case.out.value += expected

        gpu = SimpleNamespace(equal=lambda output, reference: output.value == reference)
        with patch.object(bench, "torch", gpu, create=True), patch.object(bench, "capture") as capture:
            capture.return_value.replay.side_effect = replay
            bench.verify_seeded_prefill(case, expected)
            capture.assert_called_once_with(case.ops, 1)
            self.assertEqual(case.out.value, expected + 0.5)
            for invalid in (expected, 0.5, expected + 0.5 + 2**-24):
                capture.return_value.replay.side_effect = lambda: setattr(case.out, "value", invalid)
                with self.assertRaisesRegex(ValueError, "candidate.*seeded"):
                    bench.verify_seeded_prefill(case, expected)

    def test_cpu_down_checks_signed_fp4_bf16_rounding_and_group_scales(self):
        import expert_tiles as bench

        ones = [1.0] * 512
        scales = [56] * 32
        self.assertEqual(bench.reference_down([0x22] * 256, scales, ones, 0.25, 0.5), 64)
        self.assertEqual(bench.reference_down([0xa2] * 256, scales, ones, 1, 1), 0)
        self.assertEqual(bench.reference_down([0x11] * 256, [48, 56] * 16, ones, 1, 1), 192)
        mid = [256, 0, 1, 0, 1] + [0] * 507
        self.assertEqual(bench.reference_down([0x02] * 256, scales, mid, 1, 1), 256)
        self.assertEqual(bench.reference_down([0xfa] * 256, [57] * 32, ones, 1, 1), -2016)
        with self.assertRaises(ValueError):
            bench.reference_down([0x11] * 256, [56] * 31, ones, 1, 1)

    def test_cpu_down_rounds_bf16_fma_only_once_for_sub_ulp_residuals(self):
        import expert_tiles as bench

        for residual in (2**-18, 2**-80, 2**-120):
            packed = [0x02, 0x05] + [0] * 254
            for sign, expected in [(1, 262), (0, 260), (-1, 260)]:
                mid = [sign * residual, 0, 87] + [0] * 509
                self.assertEqual(bench.reference_down(packed, [56] * 32, mid, 1, 1), expected)

    def test_two_row_path_rounds_the_even_product_first(self):
        import expert_tiles as bench

        data = [9] + [0] * 7 + [36] + [0] * 247
        scales = [16, 37] + [0] * 30
        mid = [-0.00106048583984375, -0.2001953125] + [0] * 14 + [0.0007476806640625, -1952] + [0] * 494
        self.assertEqual(bench.reference_down(data, scales, mid, 1, 1), -396.4996643066406)
        self.assertEqual(bench.reference_down(data, scales, mid, 1, 1, low_first=True), -396.49969482421875)

    def test_one_hot_gate_and_down_match_scalar_columns_across_both_nibbles(self):
        import expert_tiles as bench

        magnitude = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        for expert in range(13):
            for odd in (0, 1):
                mid, out = bench.known_decode_reference(expert, odd)
                self.assertEqual((len(mid), len(out)), (512, 2048))
                for channel, value in enumerate(mid):
                    code = (channel + expert + 5 * odd) % 16
                    self.assertEqual(value, (-1 if code >= 8 else 1) * magnitude[code & 7])
                for col in [0, 1, 127, 1513, 2047]:
                    packed = [0] * 256
                    location = (17 * expert + 67 * col) % 512
                    packed[location >> 1] = (2 if col % 2 == 0 else 11) << (4 * (location & 1))
                    for low_first in (False, True):
                        result = bench.reference_down(packed, [56] * 32, mid, 0.5 ** (expert % 4), 1 / 8, low_first)
                        self.assertEqual(result, out[col])

    def test_known_decode_checks_grouped_graph_gate_and_output(self):
        import expert_tiles as bench
        from unittest.mock import MagicMock, patch

        ids, weights, logits, activation, shared, mid, out = [MagicMock() for _ in range(7)]
        gpu = MagicMock()
        gpu.equal.side_effect = lambda left, right: left is right
        case = MagicMock()
        case.ids.cpu.return_value = ids
        case.route.__eq__.return_value = MagicMock()
        case.mid, case.out = mid, out
        case.ops = [MagicMock() for _ in range(3)]
        image = SimpleNamespace(path="test")
        with patch.object(bench, "torch", gpu, create=True), patch.multiple(
                bench, decode_fixture=lambda rows: (ids, weights, logits, activation, shared, mid, out),
                DecodeCase=MagicMock(return_value=case), capture=MagicMock()):
            bench.verify_decode_cpu([image], 8)
            for op in case.ops:
                op.assert_called_once_with()
            bench.capture.assert_called_once_with(case.ops, 1)
            bench.capture.return_value.replay.assert_called_once_with()
            self.assertEqual(case.check.call_count, 2)
            for key in ("mid", "out"):
                def spoil():
                    setattr(case, key, object())
                bench.capture.return_value.replay.side_effect = spoil
                with self.assertRaisesRegex(ValueError, "CPU"):
                    bench.verify_decode_cpu([image], 8)
                case.mid, case.out = mid, out

    def test_shifted_direct_gate_preserves_values_at_exactly_half_alignment(self):
        import direct_experts as direct
        from unittest.mock import MagicMock, patch

        source = MagicMock()
        source.numel.return_value = 4096
        gpu = MagicMock()
        gpu.empty.return_value.__getitem__.return_value.view_as.return_value.data_ptr.return_value = 48
        with patch.object(direct, "torch", gpu, create=True):
            view = direct.shift_gate(source)
        gpu.empty.assert_called_once_with(4112, dtype=source.dtype, device=source.device)
        gpu.empty.return_value.__getitem__.assert_called_once_with(slice(16, None))
        view.copy_.assert_called_once_with(source)
        self.assertEqual(view.data_ptr() % 32, 16)

    def test_extra_serial_reference_validates_candidates_without_affecting_timings(self):
        import direct_experts as direct
        from unittest.mock import patch

        create = lambda path, pdl: (path, pdl)
        with patch.object(direct.tiles, "Module", side_effect=create):
            for pdl in (False, True):
                for serial in (None, "reference"):
                    checked, timed = direct.images(["candidate-a", "candidate-b"], pdl, serial)
                    expected = [("candidate-a", pdl), ("candidate-b", pdl)]
                    self.assertEqual(timed, expected)
                    self.assertEqual(checked, [("reference", False)] + expected if serial else expected)

    def test_direct_replay_diagnoses_each_poisoned_stage_by_image_and_coordinate(self):
        import direct_experts as direct
        from unittest.mock import MagicMock, patch

        for poison in ("ids", "route", "mid", "out"):
            case = direct.DirectCase.__new__(direct.DirectCase)
            case.module = SimpleNamespace(path="expert.cubin", pdl=True)
            case.ops = []
            case.hist = MagicMock()
            case.hist.tolist.return_value = [8] * 2 + [0] * 254
            gpu = MagicMock()
            for name in ("ids", "route", "mid", "out"):
                x = MagicMock()
                x.__len__.return_value = 2 if name != "mid" else 16
                x.flatten.return_value.tolist.return_value = [0, 1] * 8
                x.numel.return_value = 4096
                x.faults.nonzero.return_value.tolist.return_value = [[1, 3], [1, 7]] if name == poison else []
                x.faults.any.return_value = name == poison
                x.__lt__.return_value = MagicMock()
                x.__ge__.return_value = MagicMock()
                x.__lt__.return_value.__or__.return_value = x.faults
                setattr(case, name, x)
            def finite(x):
                mask = MagicMock()
                mask.__invert__.return_value = x.faults
                return mask
            gpu.isfinite.side_effect = finite
            with patch.object(direct, "torch", gpu, create=True), patch.object(direct.tiles, "capture") as capture:
                error = rf"expert.cubin.*rows=2.*pdl=True.*replay.*{poison}.*2/4096.*1, 3"
                with self.assertRaisesRegex(ValueError, error):
                    case.evaluate(replay=True)
                capture.return_value.replay.assert_called_once_with()

    def test_projected_gate_uses_a_matched_pair_and_one_scalar_per_token(self):
        import direct_experts as direct
        from unittest.mock import MagicMock, patch

        router = "moe_router_top8_projected_pro6000_sm120a"
        down = "moe_nvfp4_down_projected_pro6000_sm120a"
        missing = [{router}, {down}]
        with patch.object(direct.tiles, "has_kernel", side_effect=lambda m, n: n in m):
            for image in missing:
                with self.assertRaises(ValueError):
                    direct.router_widths([image])
            self.assertEqual(direct.router_widths([set(), {router, down}]), [256, 288])
            both = {router, down, "moe_router_top8_256_fast_hist_v13_sm120", "moe_nvfp4_down_shared_gated_reduce_v14_sm120"}
            self.assertEqual(direct.router_widths([both, both], [0]), [256, 288])
            for wrong in ([-1], [1], [0]):
                with self.assertRaises(ValueError):
                    direct.router_widths([{router, down}], wrong)

        gpu = MagicMock()
        module = MagicMock()
        inputs = MagicMock()
        with patch.object(direct, "torch", gpu, create=True):
            case = direct.DirectCase(module, range(9), range(2), inputs, 10, 11, 288)
        top8, _, reduction, isolated = (call.args for call in module.call.call_args_list)
        self.assertEqual(top8[:3], (router, 2, 288))
        self.assertEqual(reduction[:3], (down, (256, 2, 1), 256))
        self.assertEqual((len(top8), len(reduction)), (11, 15))
        self.assertEqual(top8[-3:-1], (11, inputs))
        self.assertIs(top8[-1], case.projected)
        self.assertIs(reduction[-2], case.projected)
        self.assertIs(isolated[-2], case.projected)

    def test_direct_router_and_shared_down_launch_the_same_grids_and_inputs_as_the_engine(self):
        import direct_experts as direct
        from unittest.mock import MagicMock, patch

        module = MagicMock()
        gpu = MagicMock()
        gpu.empty.side_effect = lambda *a, **kw: object()
        gpu.empty_like.side_effect = lambda *a, **kw: object()
        inputs = MagicMock()
        with patch.object(direct, "torch", gpu, create=True):
            case = direct.DirectCase(module, tuple(range(9)), range(2), inputs, 10, 11)
        router, gate, down, isolated = (call.args for call in module.call.call_args_list)
        self.assertEqual(router[:3], ("moe_router_top8_256_fast_hist_v13_sm120", 2, 256))
        self.assertEqual(gate[:3], ("moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120", (128, 8, 2), 128))
        self.assertEqual(down[:3], ("moe_nvfp4_down_shared_gated_reduce_v14_sm120", (256, 2, 1), 256))
        self.assertEqual([len(op) - 3 for op in (router, gate, down, isolated)], [5, 9, 13, 13])
        self.assertIs(router[4], gate[9])
        self.assertIs(router[4], down[6])
        self.assertIs(router[5], down[7])
        self.assertIs(gate[-1], down[8])
        self.assertIs(down[-1], case.out)
        self.assertEqual(down[:11], isolated[:11])
        self.assertEqual((down[11], isolated[11]), (0.25, 0.0))
        self.assertEqual(down[12:], isolated[12:])

    def test_default_planner_matches_each_images_production_boundaries_in_any_order(self):
        import expert_tiles as bench
        from unittest.mock import patch

        old = "moe_group_and_plan_tiles_v34_sm120"
        short = "moe_w4a4_group_and_plan_m16_v34_sm120"
        dual = "moe_plan_two_widths_pro6000_sm120a"
        with patch.object(bench, "has_kernel", lambda module, name: module == "new" and name == dual):
            for rows in (9, 128, 256, 447, 448, 511, 512, 1024, 1025, 2049, 12288):
                expected = {"ref": (short, 16, 1) if rows < 512 else (old, 64, 1),
                            "new": (short, 16, 1) if rows < 448 else (dual, 64, 32)}
                for image in ("ref", "new", "new", "ref"):
                    self.assertEqual(bench.planner(image, rows), expected[image])

    def test_mixed_plan_selects_the_matching_prefix_and_block_size_for_each_stage(self):
        import expert_tiles as bench
        from unittest.mock import MagicMock, patch

        gpu = MagicMock()
        gpu.empty.side_effect = lambda *a, **kw: object()
        for rows in (12, 128, 256, 447, 448, 511, 512, 1024, 1025, 1152, 1952, 2048, 12288):
            module = MagicMock()
            with patch.object(bench, "torch", gpu, create=True), patch.object(
                    bench, "has_kernel", side_effect=lambda _, name: name == bench.DUAL_PLANNER):
                case = bench.Case(module, range(rows), tuple(range(9)), (1, 2, 3), 0, True, 188)
            plan, gate, down = (call.args for call in module.call.call_args_list)
            self.assertEqual(case.mixed, 448 <= rows <= 1024)
            self.assertEqual(gate[1:3], (752, 128) if rows <= 1024 else (376, 256))
            self.assertEqual(down[1:3], (752, 128) if rows < 448 else (564, 256))
            self.assertIs(gate[11], case.meta[4 if rows <= 1024 else 3])
            self.assertIs(down[8], case.meta[4 if rows < 448 else 3])
            self.assertEqual(plan[0] == bench.DUAL_PLANNER, rows >= 448)

    def test_plan_checks_the_partition_boundary(self):
        import expert_tiles as bench

        ids = [0] * 24
        counts = [24] + [0] * 255
        offsets = [0] + [24] * 255
        words = [0] + [1] * 256 + [0] * 3
        slots = list(reversed(range(16))) + list(reversed(range(16, 24)))
        bench.check_plan(ids, counts, offsets, slots, words, 64, blocks=2)
        slots[15], slots[16] = slots[16], slots[15]
        with self.assertRaises(ValueError):
            bench.check_plan(ids, counts, offsets, slots, words, 64, blocks=2)

    def test_grid_negotiation_rejects_driver_errors(self):
        import expert_tiles as bench

        status = SimpleNamespace(cuModuleGetFunction=lambda *args: 201)
        with self.assertRaises(RuntimeError):
            bench.planner(SimpleNamespace(lib=status, handle=0), 512)

    def test_decode_grid_keeps_256_threads_in_both_images(self):
        import expert_tiles as bench
        from unittest.mock import MagicMock, patch

        gpu = MagicMock()
        gpu.empty.side_effect = lambda n, **kwargs: range(n) if isinstance(n, int) else object()
        for down in (32, 64):
            module = MagicMock()
            with patch.object(bench, "torch", gpu, create=True), patch.object(bench, "decode_down", return_value=("down", down)):
                bench.DecodeCase(module, range(9), range(7), None, None, None)
                with self.assertRaises(TypeError):
                    bench.DecodeCase(module, range(9), range(7), None, None, None, 512, 256)
            ops = [call.args for call in module.call.call_args_list]
            self.assertEqual(ops[2][1:3], (135, 128))
            self.assertEqual(ops[3][1:3], ((64, 56, 1), 256))
            self.assertEqual(ops[4][1:3], ((down, 56, 1), 256))
            self.assertEqual(len(ops), 5)

    def test_group_buffers_follow_the_runtime_contiguous_scratch_offsets(self):
        import expert_tiles as bench

        self.assertEqual(bench.decode_groups(range(386)), (
            range(1), range(1, 129), range(129, 258), range(258, 386),
        ))
        for wrong in (385, 387):
            with self.assertRaises(ValueError):
                bench.decode_groups(range(wrong))

    def test_decode_grids_require_a_matching_kernel_symbol(self):
        import expert_tiles as bench

        def module(status):
            lib = SimpleNamespace(cuModuleGetFunction=lambda *args: status)
            return SimpleNamespace(lib=lib, handle=0)

        self.assertEqual(bench.decode_down(module(500)), ("moe_nvfp4_down_atomic_v32_sm120", 32))
        self.assertEqual(bench.decode_down(module(0)), ("moe_nvfp4_down_atomic_pair_pro6000_sm120a", 64))
        with self.assertRaises(RuntimeError):
            bench.decode_down(module(201))

    def test_default_hardware_grid_includes_the_6144_two_strip_regression(self):
        import expert_tiles as bench
        from unittest.mock import patch

        single = "moe_w4a4_tma_down_reduce_rtx5090_sm120a"
        double = "moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a"
        modules = ({single, double}, {double}, {single}, set(), {single, double, bench.DUAL_PLANNER})
        with patch.object(bench, "has_kernel", side_effect=lambda module, name: name in module):
            self.assertEqual(bench.default_wide(modules), [0, 4])
        for rows in [447, 448, 1024, 1025, 5120, 5121, 6144, 8192, 10240, 12288]:
            self.assertIn(rows, bench.PREFILL_ROWS)
        self.assertEqual(sorted(set(bench.PREFILL_ROWS)), list(bench.PREFILL_ROWS))

    def test_strip_selection_keeps_the_gate_scale_and_output_buffers(self):
        import expert_tiles as bench
        from unittest.mock import MagicMock, patch

        four = "moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a"
        for dual in (True, False):
            for supported in (True, False):
                symbols = set()
                if dual:
                    symbols.add(bench.DUAL_PLANNER)
                if supported:
                    symbols.add(four)
                rows_to_run = (16, 512, 2048, 5120, 5121, 6144, 7168, 8191, 8192, 8193, 10240, 10241, 12288)
                for rows in rows_to_run:
                    module = MagicMock()
                    gpu = MagicMock()
                    gpu.empty.side_effect = lambda *a, **kw: object()
                    with patch.object(bench, "torch", gpu, create=True), patch.object(
                            bench, "has_kernel", side_effect=lambda _, name: name in symbols):
                        case = bench.Case(module, range(rows), tuple(range(9)), (1, 2, 3), 0, True, 188)
                    _, gate, down = (call.args for call in module.call.call_args_list)
                    expected = 0 if rows == 16 else 1
                    if rows > (5120 if dual else 10240):
                        expected = 2
                    if dual and supported and rows >= 8192:
                        expected = 4
                    self.assertEqual(case.strips, expected)
                    self.assertEqual(down[0] == four, expected == 4)
                    self.assertEqual("2strip" in down[0], expected == 2)
                    self.assertEqual(len(down), 15)
                    self.assertEqual(down[1:3], (752, 128) if rows == 16 else (564, 256))
                    self.assertIs(down[-2], gate[-5])
                    self.assertIs(down[-2], case.global_scale)
                    self.assertIs(down[-1], case.out)

    def test_known_routes_cover_cross_warp_ties_and_underflowed_zeroes(self):
        import expert_tiles as bench

        for rows in range(1, 9):
            logits, ids, weights = bench.route_edges(rows)
            self.assertEqual(len(logits), rows)
            for i, row in enumerate(logits):
                self.assertEqual(len(row), 256)
                self.assertEqual(row.count(0), 1 << i)
                self.assertEqual(set(row), {0, -1024})
                self.assertEqual(ids[i], sorted(range(256), key=lambda j: -row[j])[:8])
                expected = [1.0 if row[j] == 0 else 0.0 for j in ids[i]]
                self.assertEqual(weights[i], [value / sum(expected) for value in expected])
        for rows in (0, 9):
            with self.assertRaises(ValueError):
                bench.route_edges(rows)

    def test_independent_routes_keep_weight_and_activation_sampling_identical(self):
        import expert_tiles as bench
        from unittest.mock import Mock, call, patch

        for independent in (True, False):
            gpu = Mock()
            gpu.randn.side_effect = [17, 11]
            with patch.object(bench, "torch", gpu, create=True):
                self.assertEqual(bench.decode_logits(8, independent), 17 if independent else 28)
            self.assertEqual(gpu.randn.call_args_list, [call((8, 256), device="cuda"), call((1, 256), device="cuda")])

    def test_decode_checks_all_output_slots_for_uniform_routes_before_measuring(self):
        import expert_tiles as bench
        from unittest.mock import MagicMock, patch

        logits, uniform, case = MagicMock(), object(), MagicMock()
        case.module.pdl = False
        state = []
        observed = []
        logits.copy_.side_effect = state.append
        torch = SimpleNamespace(zeros_like=lambda _: uniform, equal=lambda lhs, rhs: lhs is rhs)
        with patch.object(bench, "torch", torch, create=True), patch.object(bench, "verify_down") as check:
            check.side_effect = lambda *args: observed.append(state[-1])
            bench.verify_decode([case], logits, 2047)
        self.assertEqual(observed, [uniform, logits.clone.return_value])
        self.assertIs(state[-1], logits.clone.return_value)

    def test_group_order_and_tail(self):
        for rows in range(1, 17):
            for mod in (1, 8, 31, 256):
                ids = [i * 11 % mod for i in range(rows * 8)]
                active = sorted(set(ids))
                entries = sorted(range(len(ids)), key=ids.__getitem__)
                offsets = [0]
                for e in active:
                    offsets.append(offsets[-1] + ids.count(e))
                count = len(active)
                active += [-1] * (128 - len(active))
                entries += [-1] * (128 - len(entries))
                offsets += [len(ids)] * (129 - len(offsets))
                check_group(ids, count, active, offsets, entries)
                entries[0], entries[1] = entries[1], entries[0]
                with self.assertRaises(ValueError):
                    check_group(ids, count, active, offsets, entries)
                entries[0], entries[1] = entries[1], entries[0]
                offsets[-1] += 1
                with self.assertRaises(ValueError):
                    check_group(ids, count, active, offsets, entries)

    def test_group_tail_rejects_undeclared_metadata(self):
        ids = list(range(8))
        active = ids + [-1] * 120
        starts = ids + [8] * 121
        entries = active.copy()
        for group in ids:
            entries[64 + group] = (0x3f3f3f00 | group) - 2**31
        with self.assertRaisesRegex(ValueError, "unstable expert permutation"):
            check_group(ids, 8, active, starts, entries)

    def test_launch_preserves_scalars_and_pointers(self):
        self.assertEqual(kernel_arg(None).value, None)
        self.assertIsInstance(kernel_arg(8), ct.c_int)
        self.assertIsInstance(kernel_arg(0.2), ct.c_float)
        fake = type("Pointer", (), {"data_ptr": lambda self: 0xABCDEF123456})()
        self.assertEqual(kernel_arg(fake).value, fake.data_ptr())

    def test_launch_failures_include_the_module_kernel_and_driver_status(self):
        import expert_tiles as bench
        from unittest.mock import MagicMock, patch

        lib = MagicMock()
        lib.cuModuleLoad.return_value = lib.cuModuleGetFunction.return_value = 0
        lib.cuLaunchKernel.return_value = lib.cuLaunchKernelEx.return_value = 715
        gpu = MagicMock()
        gpu.cuda.current_stream.return_value.cuda_stream = 1
        with patch.object(bench, "torch", gpu, create=True), patch.object(ct, "CDLL", return_value=lib):
            for use_pdl in (False, True):
                launch = bench.Module("test.cubin", use_pdl).call("down", 564, 256, 1)
                with self.assertRaisesRegex(RuntimeError, r"test.cubin.*down.*715"):
                    launch()

    def test_dependent_launch_uses_the_runtime_driver_configuration(self):
        import expert_tiles as bench

        observed = []

        def launch(config, fn, params, extra):
            cfg = ct.cast(config, ct.POINTER(bench.LaunchConfig)).contents
            observed.append((tuple(cfg.grid), tuple(cfg.block), cfg.shared, cfg.stream, cfg.count,
                             cfg.attrs[0].id, tuple(cfg.attrs[0].value), fn, params, extra))
            return 0

        self.assertEqual(ct.sizeof(bench.LaunchAttribute), 72)
        self.assertEqual(ct.sizeof(bench.LaunchConfig), 56)
        self.assertEqual(bench.LaunchConfig.stream.offset, 32)
        self.assertEqual(bench.LaunchConfig.attrs.offset, 40)
        lib = SimpleNamespace(cuLaunchKernelEx=launch)
        bench.launch_pdl(lib, 25, (64, 56, 1), 256, ct.c_void_p(0x12340000), 99)
        self.assertEqual(observed, [((64, 56, 1), (256, 1, 1), 0, 0x12340000, 1,
                                     6, (1,) + (0,) * 7, 25, 99, None)])
        lib.cuLaunchKernelEx = lambda *args: 801
        with self.assertRaises(RuntimeError):
            bench.launch_pdl(lib, 25, (64, 56, 1), 256, ct.c_void_p(0x12340000), 99)

    def test_replay_invalidates_previous_tile_inputs_before_capture(self):
        import expert_tiles as bench
        from unittest.mock import Mock, patch
        import math

        prefill = bench.Case.__new__(bench.Case)
        prefill.meta = [Mock() for _ in range(5)]
        prefill.mid = [Mock(), Mock()]
        prefill.global_scale = Mock()
        decode = bench.DecodeCase.__new__(bench.DecodeCase)
        decode.ids, decode.route, decode.mid = Mock(), Mock(), Mock()
        decode.group = [Mock() for _ in range(4)]
        for case, shared in ((prefill, None), (decode, 7)):
            case.ops, case.out = [1, 2, 3], Mock()

            def capture(ops, repeats):
                self.assertEqual((ops, repeats), (case.ops, 1))
                if case is prefill:
                    for tensor in case.meta:
                        tensor.zero_.assert_called_once_with()
                    for tensor in case.mid:
                        tensor.fill_.assert_called_once_with(255)
                    self.assertTrue(math.isnan(case.global_scale.fill_.call_args.args[0]))
                    case.out.zero_.assert_called_once_with()
                else:
                    for tensor in (case.ids, *case.group):
                        tensor.zero_.assert_called_once_with()
                    for tensor in (case.mid, case.route, case.out):
                        self.assertTrue(math.isnan(tensor.fill_.call_args.args[0]))
                return Mock()

            with patch.multiple(bench, capture=capture, check_reduction=Mock()):
                bench.check_graph(case, 0, 1, shared)

    def test_graph_replay_checks_the_extra_shared_contribution_only_for_decode(self):
        import expert_tiles as bench
        from unittest.mock import Mock, patch

        delta = 7.5 / 2**24
        self.assertFalse(bench.reduction_ok(delta, 1))
        self.assertTrue(bench.reduction_ok(delta, 1, 8))
        self.assertFalse(bench.reduction_ok(9.0 / 2**24, 1, 8))
        graph = Mock()
        case = SimpleNamespace(ops=[1, 2, 3], out=Mock(), invalidate=Mock())
        with patch.object(bench, "capture", return_value=graph) as capture, patch.object(bench, "check_reduction") as check:
            bench.check_graph(case, 10, 20, None)
            capture.assert_called_once_with(case.ops, 1)
            graph.replay.assert_called_once()
            check.assert_called_once_with(case.out, 10, 20, 7)
            bench.check_graph(case, 10, 20, -3)
            check.assert_called_with(case.out, 7, 23, 8)
            self.assertEqual(case.invalidate.call_count, 2)

    def test_atomic_stats_preserve_raw_differences(self):
        observed = atomic_stats(2048, 41, 27, 0.25)
        self.assertEqual(observed["reference_changed_words"], 41)
        self.assertEqual(observed["repeat_changed_words"], 27)
        self.assertEqual(observed["max_abs_sum_error"], 0.25)
        for invalid in (-1, 2049):
            with self.assertRaises(ValueError):
                atomic_stats(2048, invalid, 0, 0.0)

    def test_reduction_rejects_bad_values(self):
        self.assertTrue(reduction_ok(0, 0))
        self.assertTrue(reduction_ok(2**-23, 1))
        for error in (float("inf"), float("nan"), 1e-5):
            self.assertFalse(reduction_ok(error, 1))

    def test_decode_slot_reduction_runs_only_the_last_operation_in_a_chain(self):
        import expert_tiles as bench
        from unittest.mock import Mock
        case = bench.DecodeCase.__new__(bench.DecodeCase)
        case.ops = [Mock() for _ in range(4)]
        case.out = Mock()
        self.assertIs(case.reduce(), case.out)
        case.out.zero_.assert_called_once()
        case.ops[-1].assert_called_once()
        for op in case.ops[:-1]:
            op.assert_not_called()

    def test_all_finite_nvfp4_products_are_exact_in_half_and_bfloat(self):
        import expert_shared as shared
        import struct

        for code in range(16):
            for scale in range(127):
                value = shared.product(code, scale)
                self.assertEqual(struct.unpack("<e", struct.pack("<e", value))[0], value)
                self.assertEqual(struct.unpack("<I", struct.pack("<f", value))[0] & 65535, 0)
        self.assertEqual(shared.product(7, 126), 2688)
        self.assertEqual(shared.product(9, 1), -2**-10)
        with self.assertRaises(ValueError):
            shared.product(1, 127)

    def test_shared_projection_masks_partial_rows_and_uses_production_geometry(self):
        import expert_shared as shared

        self.assertEqual(shared.grid(10240, 2048), (16, 320, 1))
        self.assertEqual(shared.grid(513, 2048), (16, 17, 1))
        self.assertEqual(shared.grid(255, 2048), (32, 8, 1))
        self.assertEqual(shared.grid(1024, 80), (2, 32, 1))
        for args in [(0, 16), (-1, 16), (17, 15), (17, 0)]:
            with self.assertRaises(ValueError):
                shared.grid(*args)
        for row in range(33):
            for col in range(16):
                val = shared.expected(row, col, 512, False)
                self.assertEqual(shared.expected(row, col, 512, True), val * (0.5, 1., 0.)[row%3])

    def test_router_projection_grid_depends_on_the_exported_kernel(self):
        import expert_projection as projection
        from unittest.mock import patch

        for local in (True, False):
            with patch.object(projection.tiles, "has_kernel", return_value=local):
                name, grid, block = projection.geometry(None)
            if local:
                self.assertEqual((name, grid, block), ("fused_router_and_shared_gate_up_pro6000_sm120a", 49, 512))
            else:
                self.assertEqual((name, grid, block), ("fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a", 196, 128))

    def test_projection_cpu_oracle_samples_both_nibbles_in_all_four_splits(self):
        import expert_projection as projection
        magnitudes = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        positions = set()
        for token in range(8):
            columns = projection.columns(token)
            self.assertEqual([x // 512 for x in columns], [0, 1, 2, 3])
            self.assertEqual({x % 2 for x in columns}, {0, 1})
            self.assertFalse(positions.intersection(columns))
            positions.update(columns)
            logits, hidden, scalar = projection.expected(token)
            self.assertEqual(len(logits), 256)
            self.assertEqual(len(hidden), 512)
            self.assertEqual(scalar, (0.5, 1.0, 0.0, 0.5)[token % 4])
            for row, value in enumerate(hidden):
                codes = [projection.up_code(row, token, r) for r in range(4)]
                up = sum(magnitudes[c & 7] * (-1 if c & 8 else 1) for c in codes)
                self.assertEqual(value, up * 64)
            self.assertTrue(any(hidden))
            self.assertTrue(any(logits))

    def test_projection_reference_breaks_a_serial_sum_and_both_saturated_gates(self):
        import expert_projection as projection

        def f32(value):
            return ct.c_float(value).value

        for token in range(8):
            row = [projection.router_value(255, token, rank) for rank in range(4)]
            shared = projection.shared_weights(token)
            for vector in [row, shared]:
                a, b, c, d = vector
                balanced = f32(f32(a + b) + f32(c + d))
                if vector is row:
                    self.assertEqual(balanced, projection.expected(token)[0][255])
                    self.assertNotEqual(balanced, f32(f32(f32(a + b) + c) + d))
                else:
                    self.assertEqual(balanced, (0, 128, -128, 0)[token % 4])

    def test_projection_pipeline_rotation_keeps_all_four_launches_per_layer(self):
        import expert_tiles as bench
        cases = [[SimpleNamespace(ops=list(range(i, i + 4)))] for i in [0, 4, 8]]
        tasks = bench.layer_tasks(cases, decode=False)
        self.assertEqual(tasks["all"], [list(range(12))])
        for i, name in enumerate(("projection", "plan", "gate", "down")):
            self.assertEqual(tasks[name], [[i, i + 4, i + 8]])

    def test_pipeline_invalidates_dynamic_operands_and_rejects_stale_projection_bits(self):
        import expert_projection as projection
        from unittest.mock import MagicMock, patch
        import math

        def trial(corrupt=False):
            gpu = MagicMock()
            gpu.equal.side_effect = lambda a, b: a is b
            stage = MagicMock()
            stage.module.path = "trial"
            stage.ops = [MagicMock()]
            stage.out = [MagicMock() for _ in range(3)]
            route = MagicMock()
            route.ops = [MagicMock() for _ in range(3)]
            route.group = [MagicMock() for _ in range(4)]
            operations = stage.ops + route.ops
            expected = object()
            replay = object() if corrupt else expected

            def isolate(cases, routes, column, shared, prepare_graph):
                self.assertEqual((cases, routes, column), ([route], [route.route], 42))
                self.assertIs(shared, route.out.double.return_value)
                prepare_graph(route)
                self.assertEqual(route.ops, operations)
                for value in stage.out:
                    self.assertTrue(math.isnan(value.fill_.call_args.args[0]))
                return ["verified"]

            with patch.object(projection, "torch", gpu, create=True), patch.multiple(
                    projection.tiles, DecodeCase=MagicMock(return_value=route), verify_down=isolate), patch.object(
                    projection, "pipeline_words", side_effect=[expected, replay]):
                stats = projection.verify_pipeline([stage], "weights", "x", 42)
                self.assertEqual(stats, ["verified"])
                self.assertEqual(stage.ops, operations)
                self.assertEqual(route.check.call_count, 2)

        trial()
        with self.assertRaisesRegex(ValueError, "trial.*graph.*bits"):
            trial(True)

    def test_projection_checks_every_word_before_and_after_replay(self):
        import expert_tiles as bench
        from unittest.mock import Mock, patch

        for labels in [("shared projection",), ("logits", "shared activation", "shared scalar")]:
            gpu = Mock()
            gpu.equal.return_value = True
            case = SimpleNamespace(module=SimpleNamespace(path="image"), ops=[Mock()],
                                   out=[Mock() for _ in labels])
            graph = Mock()
            with patch.object(bench, "torch", gpu, create=True), patch.object(
                    bench, "capture", return_value=graph):
                cpu = [object() for _ in labels]
                self.assertEqual(bench.verify_projection([case], labels, cpu), [case])
                self.assertEqual(gpu.equal.call_count, 3 * len(labels))
                case.ops[0].assert_called_once()
                graph.replay.assert_called_once()
                for tensor in case.out:
                    self.assertEqual(tensor.fill_.call_count, 2)
                gpu.equal.return_value = False
                with self.assertRaisesRegex(ValueError, "image.*CPU"):
                    bench.verify_projection([case], labels, cpu)
                for i, label in enumerate(labels):
                    gpu.equal.side_effect = [True] * i + [False]
                    with self.assertRaisesRegex(ValueError, f"image {label} replay=True changed bits"):
                        bench.verify_projection([case], labels)
                gpu.equal.side_effect = None
                gpu.equal.return_value = True
                graph.replay.side_effect = lambda: setattr(case.out[-1].isfinite().all, "return_value", False)
                with self.assertRaisesRegex(ValueError, f"image {labels[-1]} replay=True nonfinite"):
                    bench.verify_projection([case], labels)

    def test_projection_rotates_each_layer_once_without_a_separate_plan(self):
        import expert_tiles as bench
        cases = [[SimpleNamespace(ops=[i]), SimpleNamespace(ops=[i + 20])] for i in range(4)]
        tasks = bench.layer_tasks(cases, decode=False)
        self.assertEqual(tasks, {"all": [[0, 1, 2, 3], [20, 21, 22, 23]]})

    def test_rotations_keep_one_image_per_graph_and_preserve_layer_order(self):
        import expert_tiles as bench

        def probe(i):
            return SimpleNamespace(ops=[i, i + 1, i + 2], group_only=i + 3, router=i + 4)

        cases = [[probe(i), probe(100 + i)] for i in [0, 10, 20]]
        tasks = bench.layer_tasks(cases, decode=True)
        self.assertEqual(tasks["all"][0], [0, 1, 2, 10, 11, 12, 20, 21, 22])
        self.assertEqual(tasks["gate"][1], [101, 111, 121])
        self.assertEqual(tasks["group"][0], [3, 13, 23])
        self.assertEqual(tasks["router"][1], [104, 114, 124])
        self.assertNotIn("router", bench.layer_tasks(cases[:1], decode=False))
        with self.assertRaises(ValueError):
            bench.layer_tasks([cases[0], cases[1][:1]], decode=True)

    def test_prefill_rotation_uses_fresh_weights_and_validates_every_layer(self):
        import expert_tiles as bench
        from unittest.mock import MagicMock, patch

        options = SimpleNamespace(seed=17, pdl=False, layers=3, rows=[16], cubins=["ref", "alt"], decode=False,
                                  wide=[], verify_cpu=False,
                                  rounds=1, repeats=1)
        gpu = MagicMock()
        gpu.cuda.get_device_properties.return_value.multi_processor_count = 188
        routes, case, verify, measure = (MagicMock() for _ in range(4))
        case.return_value.gate_width = case.return_value.width = 16
        case.return_value.blocks = 1
        case.return_value.strips = 0
        verify.return_value = [atomic_stats(32768, 0, 0, 0)] * 2
        measure.return_value = [{}, {}]
        with patch.object(bench, "torch", gpu, create=True), patch("builtins.print"), patch.multiple(
                bench, Module=lambda path, pdl: SimpleNamespace(path=path, pdl=pdl), make_routes=routes,
                Case=case, measure=measure, verify_down=verify):
            bench.run(options)
        self.assertEqual(routes.call_count, 3)
        self.assertEqual(len({call.args[1] for call in routes.call_args_list}), 3)
        self.assertEqual(verify.call_count, 3)
        self.assertEqual(len(measure.call_args.args[0]), 3)
        self.assertEqual([c.args[-2:] for c in case.call_args_list], [(False, 188)] * 6)
        banks = [call.args[2] for call in case.call_args_list]
        self.assertEqual(len({id(bank) for bank in banks}), 3)
        for i in range(3):
            self.assertIs(banks[2 * i], banks[2 * i + 1])

    def test_rotations_aggregate_every_comparison_and_keep_worst_error(self):
        import expert_tiles as bench

        a = atomic_stats(2048, 0, 734, 0.0625)
        b = atomic_stats(2048, 641, 82, 0.03125)
        self.assertEqual(bench.combine_stats([a, b]), atomic_stats(4096, 641, 816, 0.0625))

    def test_single_path_module_defaults_to_a_standard_driver_launch(self):
        import expert_tiles as bench
        from unittest.mock import Mock, patch

        lib = Mock()
        lib.cuModuleLoad.return_value = lib.cuModuleGetFunction.return_value = lib.cuLaunchKernel.return_value = 0
        gpu = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=0)))
        with patch.object(bench.ct, "CDLL", return_value=lib), patch.object(bench, "torch", gpu, create=True):
            bench.Module("shared.cubin").call("kernel", 1, 32, 7)()
        lib.cuLaunchKernel.assert_called_once()
        lib.cuLaunchKernelEx.assert_not_called()

    def test_launch_keeps_all_device_inputs_alive(self):
        import expert_tiles as bench
        import weakref

        lib = SimpleNamespace(cuModuleGetFunction=lambda *args: 0)
        module = SimpleNamespace(lib=lib, handle=0)
        data = type("Pointer", (), {"data_ptr": lambda self: 0x1234})()
        reference = weakref.ref(data)
        launch = bench.Module.call(module, "noop", 1, 1, data)
        del data
        self.assertIsNotNone(reference())
        del launch
        self.assertIsNone(reference())


if __name__ == "__main__":
    unittest.main()
