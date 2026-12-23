import json
import subprocess
import unittest
import pathlib
import os


class LiveTest(unittest.TestCase):
    def test_inference(self):
        p = pathlib.Path(os.environ["A100_CHECKPOINT"])
        requests = [
            {"text": "The boiling point of water at standard atmospheric pressure is", "tokens": 12},
            {"text": "The boiling point of water at standard atmospheric pressure is", "tokens": 12, "chunk": 1},
            {"text": "def add(a: int, b: int) -> int:\n    return", "tokens": 6},
        ]
        proc = subprocess.run(["target/release/a100-eval", str(p/"qwen.a8"), str(p/"qwen")],
                              input="".join(json.dumps(r)+"\n" for r in requests), text=True, stdout=subprocess.PIPE)
        self.assertEqual(proc.returncode, 0)
        rows = [json.loads(r) for r in proc.stdout.splitlines()]
        self.assertEqual(len(rows),len(requests))
        self.assertEqual(rows[0]["ids"], rows[1]["ids"])
        self.assertRegex(rows[0]["text"], r"(?:100[^CF]*C|212[^CF]*F)")
        self.assertIn("a + b", rows[2]["text"])


    def test_verified_decoding(self):
        p = pathlib.Path(os.environ["A100_CHECKPOINT"])
        prompts = [
            "def euclid(a: int, b: int) -> int:\n    while b:\n        ",
            "Quand la lumière traverse un prisme en verre, ses différentes longueurs d'onde",
            "The outer planets of our solar system in order of increasing distance from the sun are",
        ]
        rows = [dict(text=s, tokens=48, steps=n, fork=5) for s in prompts for n in (0, 3, 7)]
        proc = subprocess.run(["target/release/a100-eval", str(p/"qwen.a8"), str(p/"qwen")],
                              input="".join(json.dumps(r)+"\n" for r in rows), text=True, stdout=subprocess.PIPE, check=True)
        results = [json.loads(r) for r in proc.stdout.splitlines()]
        self.assertEqual(len(results),len(rows))
        for i in range(0, len(results), 3):
            for j in (1,2):
                self.assertEqual(results[i]["ids"], results[i+j]["ids"])
                self.assertGreater(results[i+j]["drafted"], 0)
                self.assertLess(results[i+j]["accepted"], results[i+j]["drafted"])
        self.assertGreater(sum(r["accepted"] for r in results), 0)


if __name__ == "__main__":
    unittest.main()
