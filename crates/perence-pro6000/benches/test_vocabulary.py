import unittest

from vocabulary import tied, validate


class Vocabulary(unittest.TestCase):
    def test_lowest_id_wins_across_split_rows_and_padded_last_block(self):
        self.assertEqual(tied(3, 5, 1, 0), [0, 1, 2, -1, -1])
        self.assertEqual(tied(18, 12, 2, 0), [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, -1, -1])
        self.assertEqual(tied(18, 2, 2, 1), [8, 9])
        self.assertEqual(tied(13, 3, 3, 2), [-1] * 3)
        self.assertEqual(tied(248320, 32, 376, 375)[-1], 12031)

    def test_both_padding_and_equal_scores_must_match(self):
        values = [0, 0, float("-inf")]
        ids = [0, 1, -1]
        validate(values, ids, ids)
        for bad in [[1, 0, -1], [0, 1, 2]]:
            with self.assertRaises(ValueError):
                validate(values, bad, ids)
        for bad in [[0, 0, 0], [1, 0, float("-inf")], [0, float("nan"), float("-inf")]]:
            with self.assertRaises(ValueError):
                validate(bad, ids, ids)
