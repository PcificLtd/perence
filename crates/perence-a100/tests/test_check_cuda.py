import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_cuda as checks


class CudaSuite(unittest.TestCase):
    def test_live_target_follows_the_supplied_checkpoint(self):
        from runtime_target import Target

        for board, model, image in [("a100", "INT8", "qwen.a8"), ("h100", "FP8", "qwen.h8")]:
            target = Target({board.upper() + "_CHECKPOINT": "/data"})
            self.assertEqual(target.model, "Qwen4-35B-A3B-" + model)
            args = ["/data/" + image, "/data/qwen"]
            self.assertEqual(target.server(), ["target/release/perence-" + board, *args])
            sub = "examples/" if board == "h100" else ""
            self.assertEqual(target.evaluator(), ["target/release/" + sub + board + "-eval", *args])
        with self.assertRaises(KeyError):
            Target({}).server()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "checks"
        self.built = {}
        self.runs = {}
        self.failure = None
        self.arch = "sm_80"

    def tool(self, args, *, check, stdout, stderr):
        self.assertTrue(check)
        if args[0] == "nvcc":
            binary = Path(args[args.index("-o") + 1])
            self.assertNotIn(self.out, binary.parents)
            self.assertNotIn(binary.stem, self.built)
            self.assertIn(f"-arch={self.arch}", args)
            self.assertIn("-Xptxas=-v", args)
            if binary.stem in {"pages", "verify"}:
                self.assertIn("-lcuda", args)
            self.built[binary.stem] = binary
            binary.touch()
        else:
            self.assertEqual(args[:2], ["cuobjdump", "-sass"])
            self.assertTrue(Path(args[2]).is_file())
            stdout.write(f"{self.arch}\n")

    def measure(self, path, command):
        self.assertEqual(path.parent, self.out / "runs")
        self.assertNotIn(path.name, self.runs)
        self.runs[path.name] = command
        if path.name == "vision_model" or (path.name == "vision" and self.arch == "sm_90a"):
            self.assertIn("model.visual.test 256 2", Path(command[3]).read_text())
        return 17 if path.name == self.failure else 0

    def execute(self, *args):
        with patch.object(checks.subprocess, "run", self.tool), patch.object(checks.record, "measure", self.measure):
            checks.main([str(self.out), *map(str, args)])

    def test_native_checks_are_recorded_with_real_arguments(self):
        self.execute()
        self.assertIn("1x2048x1000053", self.runs["attention_bench"])
        self.assertIn("8192", self.runs["hyper_prompt"])
        self.assertIn("3", self.runs["hyper"])
        self.assertIn("/dev/null", self.runs["vision_rgb"])
        self.assertNotIn("vision_model", self.runs)
        for name, binary in self.built.items():
            self.assertIn(name, self.runs)
            self.assertFalse(binary.exists())
            self.assertEqual((self.out / "profiles" / (name + ".sass")).read_text(), "sm_80\n")
            self.assertTrue((self.out / "builds" / (name + ".log")).is_file())
        with self.assertRaises(FileExistsError):
            self.execute()

    def test_unrelated_sources_cannot_enter_recorded_results(self):
        (self.root / "trial.cu").touch()
        with patch.object(checks, "TESTS", self.root):
            self.execute()
        self.assertNotIn("trial", self.built)
        self.assertIn("experts", self.built)
        self.assertIn("-u", self.runs["experts"])
        self.assertNotIn("-lcublas", (self.out / "builds" / "pages.log").read_text())
        self.assertIn("-lcuda", (self.out / "builds" / "pages.log").read_text())

    def test_failure_reaches_caller_and_cleans_binaries(self):
        self.failure = "graphs"
        with self.assertRaisesRegex(SystemExit, "graphs"):
            self.execute()
        self.assertFalse(any(p.exists() for p in self.built.values()))

    def image(self, signature):
        image = self.root / "packed image"
        tensors = {"model.visual.test": {"offset": 256, "bytes": 2},
                   "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight": {"offset": 4096}}
        header = json.dumps({"tensors": tensors}).encode()
        image.write_bytes(signature + len(header).to_bytes(8, "little") + hashlib.sha256(header).digest() + header)
        return image

    def test_hopper_runs_every_device_test_for_the_fp8_image(self):
        self.arch = "sm_90a"
        image = self.image(b"PRCH8F01")
        self.execute("--hopper", "--image", image)
        sources = checks.TESTS.parents[1] / "perence-h100" / "tests"
        self.assertEqual(set(self.built), {p.stem for p in sources.glob("*.cu")})
        self.assertEqual(set(self.runs), {*self.built, "loading_image"})
        for name in self.built:
            command = (self.out / "builds" / f"{name}.log").read_text()
            self.assertIn(str(sources / f"{name}.cu"), command)
            self.assertIn("-lcuda", command)
            self.assertIn("-lcublas", command)
            self.assertEqual((self.out / "profiles" / f"{name}.sass").read_text(), "sm_90a\n")
        self.assertIn(str(image), self.runs["vision"])
        self.assertEqual(self.runs["loading_image"][1:], [str(image), "4096", "2097152"])
        self.assertFalse(any(p.exists() for p in self.built.values()))
        self.out = self.root / "wrong-arch"
        with self.assertRaises(ValueError):
            self.execute("--image", image)
        image.write_bytes(image.read_bytes()[:-1] + b".")
        self.out = self.root / "bad-header"
        with self.assertRaises(ValueError):
            self.execute("--hopper", "--image", image)

    def test_hopper_without_image_skips_only_the_model_checks(self):
        self.arch = "sm_90a"
        self.execute("--hopper")
        self.assertIn("loading", self.runs)
        self.assertNotIn("vision", self.runs)
        self.assertNotIn("loading_image", self.runs)
        self.assertEqual(len(self.runs), 15)

    def test_image_and_rust_fixture_are_used_without_copying_weights(self):
        image = self.image(b"PRCA8I01")
        rgb = self.root / "input file"
        rgb.write_bytes(b"rgb")
        self.execute("--image", image, "--rgb", rgb)
        redirect = self.runs["vision_rgb"][:-1]
        self.assertEqual(subprocess.check_output([*redirect, "cat"]), b"rgb")
        self.assertIn(str(image), self.runs["vision_model"])
        self.assertEqual(self.runs["loading_image"][1:], [str(image), "4096", "2097152"])
        self.assertEqual(len(self.built), 24)
        self.assertEqual(len(self.runs), 25)
        self.assertTrue(all((checks.TESTS / f"{name}.cu").is_file() for name in self.built))
        self.assertFalse(list(self.out.rglob(image.name)))
        image.write_bytes(image.read_bytes()[:-1] + b".")
        self.out = self.root / "bad"
        with self.assertRaises(ValueError):
            self.execute("--image", image)


if __name__ == "__main__":
    unittest.main()
