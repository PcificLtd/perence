import base64
import concurrent.futures
import json
import os
from pathlib import Path
import struct
import subprocess
import time
import unittest
import urllib.request
import zlib


def send(question, headers=None, **kwargs):
    data = dict(model="Qwen4-35B-A3B-INT8", temperature=0, max_tokens=44, reasoning_effort="none",
                messages=[{"role": "user", "content": question}])
    data.update(kwargs)
    req = urllib.request.Request("http://127.0.0.1:18721/v1/chat/completions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=60) as resp:
        obj = json.load(resp)
        return obj["choices"][0]["message"]["content"], obj["usage"]


def picture(pixel=b"\x08\x1b\xf9"):
    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key+data))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress((b"\0"+pixel*256)*256))
    png += chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


class FullEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["A100_CHECKPOINT"])
        cls.proc = subprocess.Popen(["target/release/perence-a100", str(root/"qwen.a8"), str(root/"qwen"),
                                     "--port", "18721", "--slots", "8", "--capacity", "32768", "--prefixes", "4"])
        cls.addClassCleanup(cls.stop)
        end = time.monotonic()+30
        while time.monotonic()<end and cls.proc.poll() is None:
            try:
                with urllib.request.urlopen("http://127.0.0.1:18721/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(.02)
        raise RuntimeError("server did not start")

    @classmethod
    def stop(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
        cls.proc.wait(timeout=15)

    def test_scope(self):
        prompt = "In the short story about a baker who opens her shop early to watch the sunrise, what is the baker's profession? Reply with a single word."
        a, ua = send(prompt, {"X-Perence-Tenant-Id": "a"})
        b, ub = send(prompt, {"X-Perence-Tenant-Id": "a"})
        c, uc = send(prompt, {"X-Perence-Tenant-Id": "b"})
        d, ud = send(prompt, {"X-Perence-Tenant-Id": "a", "X-Perence-ZDR": "true"})
        self.assertIn("baker", a.lower())
        self.assertEqual([a]*3, [b,c,d])
        cold, warm, private, bypass = [u["prompt_tokens_details"]["cached_tokens"] for u in (ua,ub,uc,ud)]
        self.assertEqual((cold,private,bypass),(0,0,0))
        self.assertEqual(warm,ub["prompt_tokens"])

    def test_fresh_sampling_on_complete_cache_hit(self):
        q = "List three natural dyes made from plants, and give their colors."
        scope = {"X-Perence-Tenant-Id": "dye-workshop"}
        _, cold = send(q, scope, max_tokens=1)
        send("What is the largest mammal?", max_tokens=5)
        params = dict(temperature=.6,top_k=20,top_p=.9,seed=731,max_tokens=20)
        a, warm = send(q, scope, **params)
        b, _ = send(q, {"X-Perence-ZDR": "true"}, **params)
        self.assertTrue(b)
        self.assertEqual(a,b)
        self.assertEqual(warm["prompt_tokens_details"]["cached_tokens"], cold["prompt_tokens"])
        c, cached = send(q, scope, frequency_penalty=0.3, max_tokens=8)
        d, _ = send(q, {"X-Perence-ZDR": "true"}, frequency_penalty=0.3, max_tokens=8)
        self.assertEqual(c,d)
        self.assertEqual(cached["prompt_tokens_details"]["cached_tokens"], cold["prompt_tokens"])

    def test_concurrent(self):
        questions = [("Name the capital city of Peru.","lima"),("Which metal is Au?","gold"),
                     ("What color is a ripe lemon?","yellow"),("Which planet is known as the Red Planet?","mars")]
        with concurrent.futures.ThreadPoolExecutor(len(questions)) as pool:
            values = list(pool.map(send, [q for q,_ in questions]))
        for (text,usage),(_,answer) in zip(values,questions):
            self.assertIn(answer,text.lower())
            self.assertLessEqual(usage["completion_tokens"],44)

    def test_stochastic(self):
        q = "Give two examples of practical uses of graphite."
        params = dict(temperature=.6,top_k=20,top_p=.9,seed=1234,max_tokens=60)
        a, u = send(q, {"X-Perence-ZDR": "true"}, **params)
        b, _ = send(q, {"X-Perence-ZDR": "true"}, **params)
        self.assertTrue(a)
        self.assertEqual(a,b)
        self.assertGreater(u["completion_tokens_details"]["accepted_prediction_tokens"],0)

    def test_json(self):
        schema = {"type":"object","properties":{"total":{"type":"integer"},"currency":{"type":"string"}},
                  "required":["total","currency"],"additionalProperties":False}
        fmt = {"type":"json_schema","json_schema":{"strict":True,"name":"summary","schema":schema}}
        result,_ = send("Add 7 USD to 5 USD and give the total with its ISO currency code.",response_format=fmt,max_tokens=96)
        self.assertEqual(json.loads(result),{"total":12,"currency":"USD"})

    def test_picture(self):
        text,_ = send([{"type":"text","text":"What is the dominant color of the image? Answer in one word."},
                       {"type":"image_url","image_url":{"url":picture()}}])
        self.assertIn("blue",text.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
