import unittest

from sparse_attention import footprint, blocks


class SparseAttention(unittest.TestCase):
    def test_scale_and_packed_lengths_have_different_alignment(self):
        self.assertEqual(footprint(17, 0), (32, 128, 65536, 32768))
        self.assertEqual(footprint(122, 7), (144, 256, 294912, 65536))
        for rows, offset in ((-1, 4), (0, 0), (1, -1)):
            with self.assertRaises(ValueError):
                footprint(rows, offset)

    def test_selections_are_causal_unique_and_cover_the_final_partial_block(self):
        for pos in (0, 3, 4, 31, 32, 2047, 2052, 65539, 999983):
            for n in (0, 1, 7, 8, 9, 511, 512):
                selected = blocks(pos, n)
                self.assertEqual(len(set(selected)), min(n, pos // 4 + 1))
                self.assertEqual(selected, sorted(set(selected)))
                if n:
                    self.assertEqual(selected[-1], pos // 4)
                    self.assertGreaterEqual(selected[0], 0)
                self.assertEqual(blocks(pos, n), selected)
        for pos, n in ((-1, 1), (2, 513), (2, -1)):
            with self.assertRaises(ValueError):
                blocks(pos, n)
