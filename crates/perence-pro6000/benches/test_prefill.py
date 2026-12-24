import unittest

from prefill import footprint, median_bandwidth, mix_layout, verify


class Prefill(unittest.TestCase):
    def test_up_projection_writes_all_scale_tiles_and_only_live_taps(self):
        self.assertEqual(mix_layout(1, 0), (16, 128, 0))
        self.assertEqual(mix_layout(127, 4), (128, 128, 8192))
        self.assertEqual(mix_layout(129, 2), (144, 256, 4096))
        self.assertEqual(mix_layout(513, 3), (528, 640, 6144))
        for size, tap in ((0, 0), (15, -1), (127, 5)):
            with self.assertRaises(ValueError):
                mix_layout(size, tap)

    def test_partial_tiles_keep_distinct_data_and_scale_lengths(self):
        self.assertEqual(footprint(1, 16), (1 * 8192, 16 * 4096, 128 * 512))
        self.assertEqual(footprint(10243, 10256), (10243 * 8192, 10256 * 4096, 10368 * 512))
        for rows, padded in ((0, 0), (19, 16), (-1, 0)):
            with self.assertRaises(ValueError):
                footprint(rows, padded)

    def test_bit_error_is_never_averaged(self):
        self.assertEqual(verify(b"\x00\x00", b"\x00\x00"), 2)
        for changed in (b"\x00\x01", b"\x00", b""):
            with self.assertRaises(ValueError):
                verify(b"\x00\x00", changed)

    def test_bandwidth_counts_unique_bytes_only(self):
        self.assertEqual(median_bandwidth(1000, [2, 2, 100]), 30.976)
