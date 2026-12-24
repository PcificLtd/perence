import unittest

from trillium.layout import Gemma, Layout


class LayoutTest(unittest.TestCase):
    def test_original_gemma4_31b(self):
        m = Gemma()
        self.assertEqual(m.layer_types, (False, False, False, False, False, True) * 10)
        self.assertEqual(
            m.projections(False),
            ((16384, 5376), (5376, 8192), (43008, 5376), (5376, 21504)),
        )
        self.assertEqual(
            m.projections(True),
            ((18432, 5376), (5376, 16384), (43008, 5376), (5376, 21504)),
        )
        self.assertEqual(m.matrix_bytes, 29_286_727_680)
        self.assertEqual(m.embedding_bytes, 2_818_572_288)
        self.assertEqual(m.kv_width(False), 4096)
        self.assertEqual(m.kv_width(True), 2048)

    def test_two_cache_pools_track_live_tokens(self):
        fp8 = Layout(1024, 8192)
        bf16 = Layout(1024, 8192, cache="bf16")
        self.assertEqual(fp8.payload_bytes, 1024 * 409600 + 8192 * 40960)
        self.assertEqual(bf16.payload_bytes, fp8.payload_bytes * 2)
        self.assertGreater(fp8.cache_bytes, fp8.payload_bytes)
        self.assertEqual(bf16.cache_bytes, bf16.payload_bytes)
        self.assertLess(fp8.required_bytes, int(31.25 * 2**30))
        self.assertEqual(
            fp8.check(int(31.25 * 2**30)), int(31.25 * 2**30) - fp8.required_bytes
        )
        with self.assertRaisesRegex(MemoryError, "bytes"):
            fp8.check(fp8.required_bytes - 1)
        with self.assertRaises(MemoryError):
            Layout(8192, 131072).check(int(31.25 * 2**30))

    def test_shape_and_dtype_guards(self):
        for args in [(0, 128), (1024, 130), (1024, -128), (1024, 8192, "int4")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Layout(*args)
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            Gemma().check_config({"text_config": {"hidden_size": 4096}})
        with self.assertRaisesRegex(ValueError, "Qwen|model_type"):
            Gemma().check_config({"model_type": "Qwen"})
