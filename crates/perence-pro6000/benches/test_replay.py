import unittest

from replay import layout, pattern


class Replay(unittest.TestCase):
    def test_rows_are_per_user(self):
        self.assertEqual(layout("16x8"), (16, 8, 128))
        self.assertEqual(layout("64x16"), (64, 16, 1024))
        for case in ("0x2", "16x0", "1x17", "65x4", "4", "4x4x4"):
            with self.assertRaises(ValueError):
                layout(case)

    def test_replay_exercises_every_transition(self):
        self.assertEqual(pattern(5, 4), [0, 1, 2, 3, 4])
        self.assertEqual(pattern(3, 16), [0, 1, 2])
        self.assertEqual(pattern(14, 4), [0, 1, 2, 3, 4] * 2 + [0, 1, 2, 3])
        self.assertEqual(max(pattern(64, 16)), 15)
