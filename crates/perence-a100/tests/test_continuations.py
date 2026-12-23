import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import torch

import continuations as c
import oracle


class Continuations(TestCase):
    def test_every_position_sees_exactly_its_prefix(self):
        seen = []

        class Encoder:
            def encode_ordinary(self, text):
                seen.append(text)
                return [len(seen), *range(10, 34)]

        rows = c.cases(Encoder())
        self.assertEqual(len(set(seen)), 8)
        self.assertEqual(len(rows), 128)
        with TemporaryDirectory() as temp:
            root = Path(temp) / "round"
            c.prepare(root, rows)
            requests = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(requests), len(rows))
            for i, (_, ids, target) in enumerate(rows):
                self.assertEqual(target, 18 + i % 16)
                self.assertEqual(ids, [1 + i // 16, *range(10, target)])
                self.assertEqual(requests[i], dict(ids=ids, tokens=1, logits=str(root / "live" / f"{i:04}.f32")))
            with self.assertRaises(FileExistsError):
                c.prepare(root, rows)

    def test_rejects_unusable_or_duplicate_prefixes(self):
        class Encoder:
            def encode_ordinary(self, text):
                return [7] * width

        for width in (16, 23, 65):
            with self.assertRaises(ValueError):
                c.cases(Encoder())

    def test_rank_ties_prefer_the_lower_token_and_log_probability_is_normalized(self):
        scores = torch.tensor([[0., 0., 0.], [0., math.log(2.), 0.]])
        stats = c.tokens(scores, [2, 1])
        self.assertEqual([i["rank"] for i in stats], [3, 1])
        self.assertEqual([i["predicted"] for i in stats], [0, 1])
        self.assertAlmostEqual(stats[0]["nll_nats"], math.log(3))
        self.assertAlmostEqual(stats[1]["nll_nats"], math.log(2))
        self.assertAlmostEqual(stats[1]["probability"], .5)
        for s, targets in ((scores, [0]), (scores, [0, -1]), (scores + float("nan"), [1, 1])):
            with self.assertRaises(ValueError):
                c.tokens(s, targets)

    def test_live_logits_are_aligned_to_reference_inputs_and_disagreements(self):
        rows = [("code", [1, 2], 4), ("news", [5, 3, 1], 2)]
        live = torch.zeros(2, 12)
        live[0, 4], live[1, 11] = 5., 10.
        ref = live.clone()
        ref[1, 2], ref[1, 11] = 10., 0.
        with TemporaryDirectory() as name, patch.object(oracle, "VOCAB", 12):
            root = Path(name) / "trial"
            c.prepare(root, rows)
            output = root / "engine.jsonl"
            observed = [{"input_ids": ids, "ids": [int(x.argmax())]} for x, (_, ids, _) in zip(live, rows)]
            output.write_text("".join(json.dumps(x) + "\n" for x in observed))
            for i, x in enumerate(live):
                oracle.store(root / "live" / f"{i:04}.f32", oracle.encode(x))
            for label, (mode, reference) in c.REFERENCES.items():
                folder = root / label
                folder.mkdir()
                data = {"math": mode, "reference": reference, "input_sha256": c.identities(rows),
                        "checkpoint_index_sha256": ("b" if label in ("bf16", "int8") else "a") * 64,
                        "output_sha256": [oracle.store(folder / f"{i:04}.f32", oracle.encode(x))
                                          for i, x in enumerate(ref)]}
                (folder / "manifest.json").write_text(json.dumps(data))

            result = c.measure(root, rows, root)
            summary = result["comparisons"]["bf16"]
            self.assertEqual(summary["mismatches"], [1])
            self.assertEqual(summary["largest_kl"], 1)
            self.assertAlmostEqual(summary["top1_agreement"], .5)
            self.assertAlmostEqual(summary["live_minus_reference_nats"], 5.)
            self.assertEqual(result["models"]["live"]["top1_hits"], 1)
            self.assertEqual(result["models"]["bf16"]["top1_hits"], 2)
            self.assertEqual(result["positions"][1]["case"], "news")
            self.assertEqual(result["positions"][1]["position"], 3)
            self.assertEqual(result["positions"][1]["target"], 2)
            self.assertAlmostEqual(result["positions"][1]["live"]["nll_nats"] -
                                   result["positions"][1]["bf16"]["nll_nats"], 10.)

            original = output.read_bytes()
            for key, replacement in (("input_ids", [2, 1]), ("ids", [0]), ("ids", [4, 5])):
                altered = [dict(observed[0], **{key: replacement}), observed[1]]
                output.write_text("".join(json.dumps(x) + "\n" for x in altered))
                with self.assertRaises(ValueError):
                    c.measure(root, rows, root)
            output.write_bytes(original)
            for label in ("int8", "pr18"):
                identity = root / label / "manifest.json"
                raw = identity.read_bytes()
                identity.write_text(json.dumps(dict(json.loads(raw), checkpoint_index_sha256="f" * 64)))
                with self.assertRaises(ValueError):
                    c.measure(root, rows, root)
                identity.write_bytes(raw)
            manifest = root / "bf16" / "manifest.json"
            before = json.loads(manifest.read_bytes())
            for key in ("output_sha256", "input_sha256", "reference", "math"):
                manifest.write_text(json.dumps(dict(before, **{key: None})))
                with self.assertRaises(ValueError):
                    c.measure(root, rows, root)
            manifest.write_text(json.dumps(before))
            (root / "bf16" / "0000.f32").write_bytes(oracle.encode(live[1]))
            with self.assertRaises(ValueError):
                c.measure(root, rows, root)


if __name__ == "__main__":
    main()
