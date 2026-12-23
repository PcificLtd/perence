import http.client
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import tempfile
import time
import unittest
from contextlib import ExitStack, closing

from test_live import send


class Evidence(unittest.TestCase):
    def test_stream_must_be_producing_text(self):
        frames = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n', b'\n',
                  b'data: {"choices":[{"delta":{"content":"ok"}}]}\n', b'data: [DONE]\n']
        stream = iter(frames)
        visible(stream)
        with self.assertRaises(AssertionError):
            visible(stream)
        with self.assertRaises(AssertionError):
            visible(iter(frames[:2]))

    def test_split_record_stays_with_the_step_that_started_writing_it(self):
        row = b'{"batch":2,"emitted":7}\n'
        recovery = b'{"prefill":22,"emitted":1}\n'
        for at in range(1, len(row) + 1):
            self.assertEqual(drain(row[:at], row[at:] + recovery), 0)

    def test_two_active_streams_and_bounded_drain(self):
        overlap = b'{"batch":2,"emitted":5}\n'
        single = b'{"batch":1,"emitted":3}\n'
        fresh = b'{"prefill":42,"emitted":1}\n'
        self.assertEqual(drain(overlap, single + fresh), 1)
        self.assertEqual(drain(overlap, fresh), 0)
        for before, after in [(single, fresh), (overlap, single * 3 + fresh),
                              (overlap, single), (overlap, fresh + single)]:
            with self.assertRaises(AssertionError):
                drain(before, after)

def visible(stream):
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise AssertionError("reply stream failed")
        for choice in event["choices"]:
            if choice.get("finish_reason"):
                raise AssertionError("reply ended before cancellation")
            if choice["delta"].get("content"):
                return
    raise AssertionError("no live text")


def drain(before, after):
    def records(data):
        return (json.loads(line) for line in data.splitlines() if line.startswith(b"{"))

    if before and not before.endswith(b"\n"):
        end, _, after = after.partition(b"\n")
        before += end
    if not any(row.get("batch") == 2 and row["emitted"] >= 2 for row in records(before)):
        raise AssertionError("missing simultaneous generation")
    steps = 0
    served = False
    for row in records(after):
        if "batch" in row:
            steps += 1
            if served or steps > 2:
                raise AssertionError("generation continued after disconnect")
        if row.get("prefill") or row.get("mixed_output"):
            served = True
    if not served:
        raise AssertionError("missing fresh work after cancellation")
    return steps


class Isolation(unittest.TestCase):
    def test_delete_with_queued_followup(self):
        root = Path(os.environ["A100_CHECKPOINT"])
        with tempfile.TemporaryFile() as log:
            child = subprocess.Popen(["target/release/perence-a100", str(root / "qwen.a8"),
                                      str(root / "qwen"), "--port", "18721", "--slots", "2",
                                      "--capacity", "16384", "--timings"], stderr=log)
            try:
                deadline = time.monotonic() + 30
                while not os.pread(log.fileno(), 32, 0).startswith(b"ready_s="):
                    self.assertIsNone(child.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                mark, elapsed, deleted = self.exercise(log)
            finally:
                child.terminate()
                child.wait(timeout=15)
            self.assertEqual(child.returncode, 0)
            log.seek(0)
            trace = log.read()
        steps = drain(trace[:mark], trace[mark:])
        print(json.dumps(dict(disconnected=2, decode_steps_after_shutdown=steps,
                              queued_reply_ms=elapsed, deleted_cached_tokens=deleted)))

    def exercise(self, log):
        run = "departure"
        left, right = [{"X-Perence-Tenant-Id": tenant, "X-Perence-Run-Id": run}
                       for tenant in ("morning", "afternoon")]
        bypass = {**left, "X-Perence-ZDR": "true"}
        ask = "Which pier should I use in the morning? Write only the digit."
        messages = [dict(role="user", content="Our ferry departs from pier 6 before noon and pier 2 after noon."),
                    dict(role="assistant", content="I have noted the two departure points."),
                    dict(role="user", content=ask)]

        def check(headers, warm):
            text, usage = send(ask, headers, messages=messages, max_tokens=1)
            self.assertTrue(text)
            self.assertGreater(usage["prompt_tokens"], 16)
            self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"] if warm else 0)
            return text

        expected = check(bypass, False)
        for headers, warm in [(left, False), (left, True), (bypass, False), (right, False), (right, True)]:
            self.assertEqual(check(headers, warm), expected)

        with ExitStack() as stack:
            def connect():
                return stack.enter_context(closing(http.client.HTTPConnection("127.0.0.1", 18721, timeout=20)))

            def request(headers, turns, stream):
                c = connect()
                body = dict(model="Qwen4-35B-A3B-INT8", messages=turns, stream=stream,
                            temperature=0, reasoning_effort="none", max_tokens=2048 if stream else 1)
                c.request("POST", "/v1/chat/completions", json.dumps(body),
                          {"Content-Type": "application/json", **headers})
                return c

            tasks = ["Plan a school garden for each month of the year. Include a lesson, materials and a wet-weather alternative for each month.",
                     "Write a field guide to twenty woodland birds in Britain, with a paragraph each on plumage, song and habitat."]
            peers = [request(h, [dict(role="user", content=q)], True) for h, q in zip((left, right), tasks)]
            streams = [stack.enter_context(c.getresponse()) for c in peers]
            for response in streams:
                self.assertEqual(response.status, 200)
                self.assertIn("no-store", response.headers["Cache-Control"])
                visible(response)
            queued = request(left, messages, False)
            for response in streams:
                visible(response)
            delete = connect()
            delete.request("DELETE", "/v1/cache/run/" + run, headers=left)
            with delete.getresponse() as response:
                self.assertEqual(response.status, 204)
            for response in streams:
                visible(response)
            self.assertFalse(select.select([queued.sock], [], [], 0)[0])
            mark = os.fstat(log.fileno()).st_size
            start = time.perf_counter()
            for c in peers:
                c.sock.shutdown(socket.SHUT_RDWR)
            with queued.getresponse() as response:
                self.assertEqual(response.status, 200)
                reply = json.load(response)
                elapsed = 1000 * (time.perf_counter() - start)
                deleted = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
                self.assertEqual(deleted, 0)
                self.assertEqual(response.headers["X-Perence-Cached-Tokens"], str(deleted))
                self.assertEqual(reply["choices"][0]["message"]["content"], expected)
        self.assertEqual(check(left, False), expected)
        self.assertEqual(check(right, True), expected)
        return mark, elapsed, deleted


if __name__ == "__main__":
    unittest.main(verbosity=2)
