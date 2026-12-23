import concurrent.futures
from contextlib import contextmanager
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

from test_live import picture, send

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from natural import parse


class Timing(unittest.TestCase):
    def startup(self, root):
        port = 18721
        model = "Qwen4-35B-A3B-INT8"
        body = json.dumps(dict(model=model, messages=[
            dict(role="system", content="Respond briefly."),
            dict(role="user", content="Cold boot readiness probe.")],
            reasoning_effort="low", max_completion_tokens=16, temperature=0.0,
            stream=True, stream_options=dict(include_usage=True)))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        command = ["target/release/perence-a100", str(root / "qwen.a8"), str(root / "qwen"),
                   "--port", str(port)]
        start = time.perf_counter()
        child = subprocess.Popen(command, text=True, stderr=subprocess.PIPE)
        try:
            status = child.stderr.readline()
            ready = time.perf_counter()
            self.assertTrue(status.startswith("ready_s="), status)
            sent = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            _, row = parse(response, model=model)
            return dict(ready_s=float(status.split()[0].split("=")[1]), observed_ready_s=ready-start,
                        ttft_ms=1000*(row["first"]-sent), first_s=row["first"]-start,
                        cached=row["cached"], completion_tokens=row["completion_tokens"])
        finally:
            conn.close()
            child.terminate()
            child.communicate(timeout=15)
            self.assertEqual(child.returncode, 0)

    def test_process_to_first_token(self):
        sample = self.startup(Path(os.environ["A100_CHECKPOINT"]))
        print(json.dumps(sample))
        self.assertGreater(sample["ready_s"], 0)
        self.assertGreaterEqual(sample["observed_ready_s"], sample["ready_s"])
        self.assertGreater(sample["first_s"], sample["observed_ready_s"])
        self.assertGreater(sample["ttft_ms"], 0)
        self.assertEqual(sample["cached"], 0)
        self.assertGreater(sample["completion_tokens"], 0)

    def test_memory_sharing_at_full_capacity(self):
        root = Path(os.environ["A100_CHECKPOINT"])
        child = subprocess.Popen(["target/release/perence-a100", str(root / "qwen.a8"),
                                  str(root / "qwen"), "--port", "18721"], text=True,
                                 stderr=subprocess.PIPE)
        try:
            status = child.stderr.readline()
            self.assertIn("kv_reserved_bytes=21474836480", status)
            self.assertIn("shortlist=65812", status)
            self.assertIn("chunk=8192", status)
            self.assertIn("index_reserved_bytes=671088640", status)
            self.assertLess(int(re.search(r"device_bytes=(\d+)", status)[1]), 39100000000)
            send("Which city is the capital of Wales?", {"X-Perence-ZDR":"true"}, max_tokens=8)
        finally:
            child.terminate()
            lines = child.communicate(timeout=15)[1]
        self.assertIn("peak_index_bytes=10485760", lines)
        self.assertIn("peak_kv_bytes=335544320", lines)
        self.assertRegex(lines, r"peak_state_bytes=62914560\b")
        self.assertEqual(int(re.search(r"peak_device_bytes=(\d+)", lines)[1]),
                         int(re.search(r"device_bytes=(\d+)", status)[1]))
        self.assertEqual(child.returncode, 0)

    @contextmanager
    def timed(self):
        root = Path(os.environ["A100_CHECKPOINT"])
        with tempfile.TemporaryFile(mode="w+") as log:
            child = subprocess.Popen(["target/release/perence-a100", str(root / "qwen.a8"), str(root / "qwen"),
                                      "--timings", "--port", "18721", "--slots", "4", "--capacity", "8192"],
                                     stderr=log)
            try:
                end = time.monotonic() + 30
                while time.monotonic() < end and child.poll() is None:
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:18721/health", timeout=1):
                            break
                    except OSError:
                        time.sleep(.02)
                if child.poll() is not None:
                    log.seek(0)
                    self.fail(log.read())
                yield log
            finally:
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=15)
            log.seek(0)
            self.lines = log.read()

    def test_disconnect_during_prefill(self):
        source = Path(__file__).resolve().parents[1] / "src" / "weights.rs"
        prompt = "Identify the language used in this extract.\n" + source.read_text()[:17000]
        request = dict(model="Qwen4-35B-A3B-INT8", stream=True, temperature=0, max_tokens=32,
                       messages=[{"role": "user", "content": prompt}])
        with self.timed() as log:
            conn = http.client.HTTPConnection("127.0.0.1", 18721, timeout=30)
            try:
                conn.request("POST", "/v1/chat/completions", json.dumps(request),
                             {"Content-Type":"application/json","X-Perence-ZDR":"true"})
                end = time.monotonic() + 4
                while b"prefill_begin_rows" not in os.pread(log.fileno(), 65536, 0):
                    self.assertLess(time.monotonic(), end)
                    time.sleep(.001)
            finally:
                conn.close()
            start = time.monotonic()
            reply, _ = send("What is the capital of Japan?", max_tokens=10)
            print(f"disconnect recovery {(time.monotonic()-start)*1000:.2f} ms")
            self.assertIn("tokyo", reply.lower())
        records = [json.loads(l) for l in self.lines.splitlines() if l.startswith("{")]
        stops = [r["cancelled_at_layer"] for r in records if "cancelled_at_layer" in r]
        self.assertEqual(len(stops), 1)
        self.assertLess(stops[0], 40)
        self.assertLess(max(r.get("prefill", 0) for r in records), 256)

    def test_concurrent_images_release_encoder_after_input(self):
        def describe(rgb):
            prompt = [{"type":"text","text":"Name the dominant color first. Then write five ways to use it in a landscape painting."},
                      {"type":"image_url","image_url":{"url":picture(rgb)}}]
            return send(prompt,max_tokens=80)[0].lower()
        with self.timed(), concurrent.futures.ThreadPoolExecutor(2) as pool:
            blue, red = pool.map(describe, [bytes([8,27,249]),bytes([246,7,3])])
        self.assertIn("red",red[:100])
        self.assertIn("blue",blue[:100])
        self.assertGreaterEqual(max(json.loads(l).get("batch",0)
                                   for l in self.lines.splitlines() if l.startswith("{")),2)

    def test_mixed_verification_advances_the_next_prompt(self):
        path = Path(__file__).resolve().parents[1] / "src" / "weights.rs"
        excerpt = path.read_text()[:6400]
        a = "Write a six-paragraph guide for a newcomer to the Dutch cycle network, with examples of route signs."
        b = "Read the following file and identify the programming language in one word.\n" + excerpt
        with self.timed(), concurrent.futures.ThreadPoolExecutor(2) as pool:
            one = pool.submit(send, a, {"X-Perence-ZDR":"true"}, max_tokens=156)
            two = pool.submit(send, b, {"X-Perence-Tenant-Id":"rust-test"}, max_tokens=16,
                              temperature=.3,top_k=20,seed=88)
            first, u1 = one.result()
            second, u2 = two.result()
            self.assertTrue(first)
            self.assertIn("rust",second.lower())
            repeat, usage = send(b,{"X-Perence-Tenant-Id":"rust-test"}, max_tokens=1)
            self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], u2["prompt_tokens"])
            self.assertTrue(repeat)
        records = [json.loads(l) for l in self.lines.splitlines() if l.startswith("{")]
        self.assertTrue(any(r.get("mixed_rows",0)>0 for r in records))
        self.assertTrue(any(r.get("mixed_output") for r in records))
        self.assertEqual(sum(r.get("mixed_rows",0) + r.get("prefill",0) for r in records),
                         u1["prompt_tokens"] + u2["prompt_tokens"])
        self.assertEqual(sum(r["emitted"] for r in records),u1["completion_tokens"]+u2["completion_tokens"]+usage["completion_tokens"])

    def test_pack_prompts_keeps_boundaries_and_replays(self):
        questions = [
            "Which planet in our solar system is closest to the sun? Answer with its English name.",
            "Name the language spoken by most inhabitants of Brazil. Give just the language, with no extra words.",
            "How many days are in February in a leap year? Respond with a numeral.",
            "I have a square garden with a fence around the edge. How many sides does the garden have? Write just the number.",
        ]
        with self.timed(), concurrent.futures.ThreadPoolExecutor(4) as pool:
            for n in range(3):
                def generate(i):
                    return send(questions[i], {"X-Perence-Tenant-Id": f"seg{n}.{i}"}, max_tokens=12)
                batch = list(pool.map(generate, range(len(questions))))
                for i, (first, usage) in enumerate(batch):
                    self.assertIn(["mercury", "portuguese", "29", "4"][i], first.lower())
                    again, u = generate(i)
                    self.assertEqual(first, again)
                    self.assertEqual(u["prompt_tokens_details"]["cached_tokens"],usage["prompt_tokens"])
        records = [json.loads(l) for l in self.lines.splitlines() if l.startswith("{")]
        self.assertTrue(any(r.get("packed",0) >= 2 for r in records))

    def test_parallel_schema_and_plain_text(self):
        def task(field, question):
            shape = {"type":"object","properties":{field:{"type":"integer"}},
                     "required":[field],"additionalProperties":False}
            fmt = {"type":"json_schema","json_schema":{"strict":True,"name":"result","schema":shape}}
            answer,_ = send(question, {"X-Perence-ZDR":"true"}, response_format=fmt, max_tokens=96)
            return json.loads(answer)
        marble = "A jar held 18 marbles and you took out 6. How many are left?"
        with self.timed(), concurrent.futures.ThreadPoolExecutor(4) as pool:
            alone = task("left", marble)
            plain = pool.submit(send, "Describe three maintenance tasks for a city bike.", max_tokens=120)
            a = pool.submit(task, "total", "A shopper bought 9 red apples and 4 green apples. Give the total.")
            b = pool.submit(task, "left", marble)
            c = pool.submit(task, "remaining", "There are 24 students in a class, 5 are away. How many are present?")
            self.assertEqual(a.result(), {"total":13})
            self.assertEqual(b.result(), alone)
            self.assertEqual(c.result(), {"remaining":19})
            self.assertTrue(plain.result()[0])
        steps = [json.loads(l) for l in self.lines.splitlines() if l.startswith("{") and '"batch"' in l]
        self.assertTrue(any(0 < r["deferred_rows"] < r["drafted"]+r["batch"] for r in steps))
        self.assertTrue(any(r["deferred_rows"] == 0 for r in steps))

    def test_profile_without_recording_prompt_content(self):
        with self.timed():
            q = "Summarize basic bicycle maintenance for a new rider."
            answer, usage = send(q, {"X-Perence-ZDR": "true"}, max_tokens=22)
        lines = self.lines
        self.assertIn("kv_reserved_bytes=167772160", lines)
        self.assertGreater(int(re.search(r"target_replays=(\d+)", lines)[1]), 0)
        self.assertGreater(int(re.search(r"draft_replays=(\d+)", lines)[1]), 0)
        self.assertRegex(lines, r"peak_kv_bytes=167772160\b")
        self.assertLess(int(re.search(r"device_bytes=(\d+)", lines)[1]), 44 << 30)
        self.assertNotIn(q, lines)
        self.assertNotIn(answer, lines)
        records = [json.loads(l) for l in lines.splitlines() if l.startswith("{")]
        self.assertGreaterEqual(len(records), 2)
        self.assertEqual(sum(r.get("prefill", 0) for r in records), usage["prompt_tokens"])
        self.assertEqual(sum(r.get("emitted", 0) for r in records), usage["completion_tokens"])
        self.assertEqual(sum(r.get("drafted", 0) for r in records),
                         usage["completion_tokens_details"]["accepted_prediction_tokens"] +
                         usage["completion_tokens_details"]["rejected_prediction_tokens"])
        for r in records:
            self.assertGreater(r["elapsed_us"], 0)
            if "batch" in r:
                self.assertEqual(r["batch"], 1)
                self.assertGreaterEqual(r["draft_us"], r["propose_us"]+r["mask_us"])
                if r["drafted"]:
                    self.assertGreater(r["propose_us"], 0)
                self.assertLessEqual(r["accepted"], r["drafted"])
                self.assertGreater(r["target_us"], 0)
                self.assertGreaterEqual(r["elapsed_us"], r["draft_us"] + r["target_us"] +
                                        r["sample_us"] + r["commit_us"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
