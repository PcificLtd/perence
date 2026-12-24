import unittest

from gdn_prep import equal_outputs, layout


class GdnPrep(unittest.TestCase):
    def test_convolved_preparation_checks_value_channels_and_every_history_word(self):
        source = (b"q", b"k", b"g", b"solve", b"mqk", b"v", b"history")
        self.assertEqual(equal_outputs(source, source, 32, conv=True), sum(map(len, source)))
        for i in range(len(source)):
            corrupt = list(source)
            corrupt[i] = bytes([source[i][0] ^ 0x80]) + source[i][1:]
            with self.assertRaises(ValueError):
                equal_outputs(source, corrupt, 32, conv=True)
        for missing in [source[:-1], source[:-2], source + (b"extra",)]:
            with self.assertRaises(ValueError):
                equal_outputs(missing, missing, 32, conv=True)
        for width in [16, 64]:
            with self.assertRaises(ValueError):
                equal_outputs(source, source, width, conv=True)

    def test_full_blocks_and_partial_tails_have_identical_padding(self):
        sizes = (262144, 262144, 131072, 131072, 2048)
        for rows in [1, 15, 16, 39, 63, 64, 65, 128, 129, 4096, 10240]:
            chunks = (rows + 63) // 64
            self.assertEqual(layout(rows), (chunks, tuple(x * chunks for x in sizes)))
        for rows in [0, -1, 2**31]:
            with self.assertRaises(ValueError):
                layout(rows)

    def test_each_output_must_match_bitwise_including_padding_and_zero_sign(self):
        baseline = (b"\x00\x00", b"u", b"k", b"q", b"\x00\x00\x00\x00")
        self.assertEqual(equal_outputs(baseline, baseline), 9)
        for index in range(5):
            changed = list(baseline)
            changed[index] = changed[index][:-1] + b"\x80"
            with self.assertRaises(ValueError):
                equal_outputs(baseline, changed)
        for incomplete in [(), baseline[:-1], baseline + (b"extra",)]:
            with self.assertRaises(ValueError):
                equal_outputs(incomplete, incomplete)

    def test_long_context_tiles_use_two_values_per_key_head_and_distinct_gates(self):
        for rows in [1, 31, 32, 33, 128, 255, 1024, 10240]:
            chunks = (rows + 31) // 32
            tile = (65536, 65536, 1024, 32768, 32768)
            self.assertEqual(layout(rows, 32), (chunks, tuple(n * chunks for n in tile)))
        for invalid in set(range(129)) - {16, 32, 64}:
            with self.assertRaises(ValueError):
                layout(128, invalid)

    def test_only_wide_wy_images_receive_the_extra_warps(self):
        from gdn_prep import prep_shape
        self.assertEqual(prep_shape(32, False, conv=True),
                         ("gdn_conv_prep32_dual_pro6000_sm120a", 32, 256, 2))
        for chunk, wide in [(16, False), (64, False), (32, True)]:
            with self.assertRaises(ValueError):
                prep_shape(chunk, wide, conv=True)
        self.assertEqual(prep_shape(32, False), ("gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120", 16, 128, 2))
        self.assertEqual(prep_shape(64, False), ("gdn_prefill_wy_chunk64_prep_sm120", 32, 128, 4))
        self.assertEqual(prep_shape(64, True), ("gdn_wy_prep_wide_pro6000_sm120a", 32, 256, 4))
        with self.assertRaises(ValueError):
            prep_shape(32, True)


class GdnGate(unittest.TestCase):
    def test_grouped_heads_cover_every_padded_slot_once(self):
        from gdn_gate import gate_geometry
        for n, padded in [(1, 16), (39, 64), (255, 256), (513, 640),
                          (1025, 1040), (4507, 4512), (10240, 10240)]:
            scales = ((padded + 127) // 128) * 128
            for pro, width in [(False, 1), (True, 8)]:
                m, grid, threads, packed, swz = gate_geometry(n, pro)
                self.assertEqual((m, threads, packed, swz), (padded, width * 32, padded * 2048, scales * 256))
                self.assertEqual(grid, (32 // width, scales, 1))
                self.assertEqual(grid[0] * grid[1] * width, 32 * scales)
        for n in [0, -1, 2**31 - 1]:
            with self.assertRaises(ValueError):
                gate_geometry(n, True)

    def test_packed_activation_and_scale_bytes_use_independent_end_guards(self):
        from gdn_gate import gate_match
        reference = (b"P\x00", b"S\x00")
        self.assertEqual(gate_match(reference, reference), 4)
        for wrong in [(b"P\x80", reference[1]), (reference[0], b"S\x01"),
                      reference[:1], reference + (b"extra",)]:
            with self.assertRaises(ValueError):
                gate_match(reference, wrong)

    def test_float_gate_arguments_include_optional_half_pointer_only_on_six_argument_path(self):
        from gdn_gate import float_signature
        for enhanced in (True, False):
            full = "gdn_gate_f32_pro6000_sm120a" if enhanced else "gdn_rmsnorm_silu_gate_d128"
            dual = "gdn_gate_f16_pro6000_sm120a" if enhanced else "gdn_rmsnorm_silu_gate_fp16_d128"
            self.assertEqual(float_signature(enhanced, False, None, 8), (full, (8,)))
            self.assertEqual(float_signature(enhanced, True, None, 8), (dual, (None, 8)))
            self.assertEqual(float_signature(enhanced, True, 1234, 8), (dual, (1234, 8)))
            with self.assertRaises(ValueError):
                float_signature(enhanced, False, 1234, 8)

    def test_float_gates_cover_the_whole_unpadded_tensor_and_only_whole_warps(self):
        from gdn_gate import float_geometry
        for rows in [1, 4, 8, 39, 64, 65, 91, 127, 255, 256, 384, 512, 10240]:
            for warps in (1, 2, 4, 8):
                grid, block, words = float_geometry(rows, warps)
                self.assertEqual(grid, (32 // warps, rows, 1))
                self.assertEqual(grid[0] * grid[1] * block * 4, words)
                self.assertEqual(words, rows * 4096)
        for rows, warps in [(0, 1), (1, 0), (4, 3), (2, 16), (2**31, 2)]:
            with self.assertRaises(ValueError):
                float_geometry(rows, warps)


class GdnSequence(unittest.TestCase):
    def test_all_state_and_output_rows_include_nontrivial_tail_sizes(self):
        from gdn_sequence import sequence_layout
        for rows in range(1, 133):
            conv = sequence_layout(rows, "conv")
            recur = sequence_layout(rows, "recur")
            self.assertEqual(conv, ((32, (rows + 7) // 8, 1), 256, 3 * 8192, 8192 * rows))
            self.assertEqual(recur, ((16, 32, 1), 64, 32 * 128 * 128, 4096 * rows))
        for rows, op in [(0, "conv"), (1, "prepare"), (-1, "recur"), (2**31, "recur")]:
            with self.assertRaises(ValueError):
                sequence_layout(rows, op)

    def test_float_conv_times_both_old_launches_and_updates_the_same_history(self):
        from gdn_sequence import sequence_layout, sequence_precision, sequence_launch
        for n in [1, 2, 3, 4, 7, 8, 9, 31, 63, 65, 512, 4507, 10240]:
            old = sequence_layout(n, "conv_f32")
            new = sequence_layout(n, "conv_f32", fused=True)
            self.assertEqual(old, ((32, n, 1), 256, 8192 * 3, n * 8192))
            self.assertEqual(new, sequence_layout(n, "conv"))
        self.assertEqual(sequence_precision("conv_f32"), (32, 32, 32))
        with self.assertRaises(ValueError):
            sequence_layout(12, "tc16", fused=True)
        with self.assertRaises(ValueError):
            sequence_layout(12, "conv_f32", paired=True)
        events = []
        old = sequence_launch(lambda: events.append("conv"), lambda: events.append("state"))
        new = sequence_launch(lambda: events.append("both"))
        for fn in (old, new, old):
            fn()
        self.assertEqual(events, ["conv", "state", "both", "conv", "state"])

    def test_recurrent_updates_and_output_both_must_match(self):
        from gdn_sequence import sequence_match
        original = (b"\x00\x80", b"\x02\x03")
        self.assertEqual(sequence_match(original, original), 4)
        for different in [(b"\x00\x00", original[1]), (original[0], b"\x02\x02"), original[:1]]:
            with self.assertRaises(ValueError):
                sequence_match(original, different)

    def test_paired_recurrence_halves_the_grid_and_retains_all_state_and_output_bytes(self):
        from gdn_sequence import sequence_layout
        for n in [1, 31, 32, 39, 65, 512, 1024, 4507, 10240]:
            old = sequence_layout(n, "recur")
            new = sequence_layout(n, "recur", True)
            self.assertEqual(new[:2], ((8, 32, 1), 128))
            self.assertEqual(old[2:], new[2:])
            self.assertEqual(old[0][0] * old[1], new[0][0] * new[1])
        with self.assertRaises(ValueError):
            sequence_layout(128, "conv", True)

    def test_four_value_tiles_cover_the_same_output_with_no_ambiguous_paired_mode(self):
        from gdn_sequence import sequence_layout
        for n in [1, 31, 32, 39, 65, 512, 1024, 4507, 10240]:
            old = sequence_layout(n, "recur")
            new = sequence_layout(n, "recur", quad=True)
            self.assertEqual(new[:2], ((4, 32, 1), 256))
            self.assertEqual(old[2:], new[2:])
            self.assertEqual(old[0][0] * old[1], new[0][0] * new[1])
        for op, paired in [("wy", False), ("recur", True), ("tc16", False), ("conv", True)]:
            with self.assertRaises(ValueError):
                sequence_layout(65, op, paired, True)

    def test_wy_output_uses_four_value_tiles_and_full_width_float_storage(self):
        from gdn_sequence import sequence_layout, sequence_precision
        for rows in [1, 8, 31, 39, 63, 64, 65, 127, 128, 255, 1024, 10240]:
            self.assertEqual(sequence_layout(rows, "wy"), ((32, 4, 1), 128, 32 * 128 * 128, rows * 4096))
        self.assertEqual(sequence_precision("wy"), (32, 16, 32))
        self.assertEqual(sequence_precision("conv"), (16, 32, 16))
        self.assertEqual(sequence_precision("recur"), (16, 16, 16))
        with self.assertRaises(ValueError):
            sequence_layout(16, "wy", True)
        with self.assertRaises(ValueError):
            sequence_layout(2**31 - 32, "wy")


    def test_precise_tc16_uses_float_workspaces_and_both_supported_grids(self):
        from gdn_prep import prep_shape
        from gdn_sequence import sequence_layout, sequence_precision
        self.assertEqual(prep_shape(16, False), ("gdn_prefill_tc_chunk16_prep_v27_sm120", 32, 128, 2))
        with self.assertRaises(ValueError):
            prep_shape(16, True)
        for n in [1, 2, 15, 16, 17, 31, 39, 64, 99, 128, 255, 256, 513, 1024, 4507, 10240]:
            tile = (32768, 32768, 512, 8192, 8192)
            chunks = (n + 15) // 16
            self.assertEqual(layout(n, 16), (chunks, tuple(m * chunks for m in tile)))
            for op, y in [("tc16", 4), ("tc16_3", 3)]:
                self.assertEqual(sequence_layout(n, op), ((32, y, 1), 128, 32 * 128 * 128, n * 4096))
                self.assertEqual(sequence_precision(op), (32, 16, 32))
                with self.assertRaises(ValueError):
                    sequence_layout(n, op, True)


class GdnSlots(unittest.TestCase):
    def test_slots_own_independent_states_and_valid_64_bit_pointers(self):
        from gdn_slots import slot_geometry, pointers
        for count in [1, 2, 7, 8, 16, 31, 32, 63, 64]:
            self.assertEqual(slot_geometry(count), ((32, 8, count), 128))
            base = 2**43
            order = list(reversed(range(count)))
            self.assertEqual(pointers(base, 32768, order), [base + 32768 * (i + 1) for i in order])
        for count in (0, 65, -1):
            with self.assertRaises(ValueError):
                slot_geometry(count)
        for order in [[], [1], [0, 0], [1, 2], [0, 2, -1]]:
            with self.assertRaises(ValueError):
                pointers(0, 1, order)

    def test_convolution_recurrence_tickets_and_output_are_all_required(self):
        from gdn_slots import compare
        reference = [b"out", b"conv", b"state", b"tickets"]
        self.assertEqual(compare(reference, reference), 19)
        for i in range(4):
            with self.assertRaises(ValueError):
                compare(reference, reference[:i] + [b"bad"] + reference[i + 1:])
        with self.assertRaises(ValueError):
            compare(reference, reference[:-1])

    def test_slot_activations_have_separate_symbols_and_buffer_widths(self):
        from gdn_slots import slot_activation
        self.assertEqual(slot_activation(False), ("gdn_decode_multi_slot_v13_sm120", 32))
        self.assertEqual(slot_activation(True), ("gdn_decode_multi_slot_bf16io_v34_sm120", 16))

    def test_pair_slots_use_four_32_element_column_groups_with_either_activation_width(self):
        from gdn_slots import slot_geometry, slot_activation
        self.assertEqual(slot_activation(False, True), ("gdn_decode_slots_pair_pro6000_sm120a", 32))
        self.assertEqual(slot_activation(True, True), ("gdn_decode_slots_pair_bf16_pro6000_sm120a", 16))
        for count in [1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 63, 64]:
            self.assertEqual(slot_geometry(count, True), ((32, 4, count), 128))
        with self.assertRaises(ValueError):
            slot_geometry(65, True)
