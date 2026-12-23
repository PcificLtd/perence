import unittest

from projection import Layout, Stride, compare


class Projection(unittest.TestCase):
    def test_grid_covers_each_tile_once(self):
        self.assertEqual(Layout(2048, 4).launch(), (512, 128))
        self.assertEqual(Layout(2048, 2).launch(), (256, 256))
        self.assertEqual(Layout(2048, 1).launch(), (128, 512))
        self.assertEqual(Layout(1025, 2).launch(), (130, 256))
        with self.assertRaises(ValueError):
            Layout(2048, 3).launch()

    def test_stride_is_not_truncated_to_a_kernel_int(self):
        stride = (1 << 34) + 64
        self.assertEqual(Stride(stride).data_ptr(), stride)

    def test_strict_parity_check(self):
        self.assertEqual(compare([b"\0", b"\x80"], [b"\0", b"\x80"]), 2)
        for case in [[b"\0", b"\0"], [b"\0"], [b"\0", b"\x80", b""]]:
            with self.assertRaises(ValueError):
                compare([b"\0", b"\x80"], case)

    def test_multi_slot_omits_every_convolution_pointer_and_zeroes_stride(self):
        from projection import conv_arguments
        state = object()
        weight = object()
        history = object()
        self.assertEqual(conv_arguments(weight, state, None, True), (None, None, None, Stride(0)))
        for slots in [history, None]:
            self.assertEqual(conv_arguments(weight, state, slots, False),
                             (weight, state, slots, Stride(8192 * 3)))
        with self.assertRaises(ValueError):
            conv_arguments(weight, state, history, True)
