from contextlib import redirect_stdout
from io import StringIO
import json
import sys
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import natural as n


class Characters:
    def encode_ordinary(self, text):
        return list(text)

    def decode(self, ids, **kwargs):
        return "".join(ids)


def stream(content="finished", cached=0, finish="stop"):
    usage = dict(prompt_tokens=40, completion_tokens=3, prompt_tokens_details=dict(cached_tokens=cached),
                 completion_tokens_details=dict(reasoning_tokens=1, accepted_prediction_tokens=1,
                                                rejected_prediction_tokens=4))
    pieces = [dict(role="assistant"), dict(reasoning_content="thinking"),
              dict(content=content[:3]), dict(content=content[3:])]
    data = [dict(choices=[dict(delta=d)]) for d in pieces]
    data += [dict(choices=[dict(delta={}, finish_reason=finish)]), dict(usage=usage, choices=[])]
    return [b": alive\n"] + [b"data: " + json.dumps(x).encode() + b"\n" for x in data] + [b"data: [DONE]\n"]


def parse(lines):
    return n.parse(lines, clock=iter([10., 11., 11.25, 13., 14., 15., 16., 17.]).__next__)


class Natural(unittest.TestCase):
    def test_gemma_sizing_uses_actual_model_template_and_native_budget(self):
        class Gemma:
            def apply_chat_template(self, messages, *, add_generation_prompt, return_dict, enable_thinking, sanitize_control_tokens):
                assert add_generation_prompt and not return_dict and sanitize_control_tokens
                return [3] * ((31 if enable_thinking else 15) + len(messages[0]["content"].strip()))

            def encode(self, text, *, add_special_tokens):
                assert not add_special_tokens
                return list(text)

            def decode(self, ids, *, skip_special_tokens):
                assert not skip_special_tokens
                return "".join(ids)

        enc = n.GemmaTokenizer(Gemma())
        self.assertEqual(enc.size(" Question  ", "low"), 23)
        self.assertEqual(n.overhead(enc, "low"), 15)
        self.assertEqual(n.overhead(enc, "medium"), 31)
        self.assertEqual(enc.decode(enc.encode_ordinary("é/苹"), errors="ignore"), "é/苹")
        self.assertEqual(n.context_grid(enc), (32768, 131072, 262016))
        self.assertEqual(n.context_grid(Characters()), n.CONTEXTS)
        q = n.needle(enc, list("abcdefghijklmnopqrst"*150), 2048, 735, .5)
        self.assertEqual(len(q.text)+31, 2048)
        self.assertEqual(q.effort, "medium")
        direct = n.needle(enc, list("abcdefghijklmnopqrst"*150), 2048, 735, .5, effort="low")
        self.assertEqual(enc.size(direct.text, direct.effort), 2048)
        self.assertEqual(direct.exact, q.exact)
        self.assertEqual(direct.body("example")["reasoning_effort"], "low")
        self.assertEqual(q.limit, direct.limit)

    def test_stream_times_exclude_role_and_usage_frames(self):
        content, row = parse(stream())
        self.assertEqual(content, "finished")
        self.assertEqual(row["first"], 10.)
        self.assertEqual(row["last"], 11.25)
        self.assertEqual(row["visible"], 11.)
        self.assertEqual(row["max_gap_ms"], 1000.)
        self.assertAlmostEqual(row["decode_tps"], 1.6)
        self.assertEqual((row["accepted"], row["drafted"]), (1, 5))
        self.assertNotIn("thinking", json.dumps(row))
        self.assertNotIn("finished", json.dumps(row))

    def test_broken_or_partial_stream_never_becomes_a_success(self):
        data = stream()
        for bad in (data[:-1], data[:-2] + data[-1:], data[:1] + data[-2:],
                    stream(finish=None), [b'data: {"error":{"message":"private"}}\n'] + data,
                    [b"data: malformed\n"] + data):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_private_hits_and_wrong_chat_size_are_reported(self):
        content, row = parse(stream(cached=2))
        case = n.Case("question", size=42, exact="wrong")
        self.assertEqual(set(n.check(case, content, row)), {"cache_leak", "wrong_length", "wrong_answer"})

    def test_strict_json_requires_unique_keys_types_values_and_finish(self):
        case = n.structured(20270419)[0]
        _, row = parse(stream())
        expected = case.fields
        answer = json.dumps(expected)
        self.assertEqual(n.check(case, answer, row), [])
        key = next(k for k, v in expected.items() if isinstance(v, bool))
        for text in [answer[:-1], "{}", json.dumps({**expected, "leak": 1}),
                     json.dumps({**expected, key: int(expected[key])}),
                     json.dumps({**expected, key: not expected[key]}),
                     answer[:-1] + f', "{key}": true}}', "prefix " + answer]:
            self.assertTrue(n.check(case, text, row), text)
        self.assertTrue(n.check(case, answer, dict(row, finish="length")))
        schema = case.body("test")["response_format"]["json_schema"]
        self.assertTrue(schema["strict"])
        self.assertEqual(set(schema["schema"]["required"]), set(expected))
        self.assertNotIn("enum", json.dumps(schema))

    def test_nonoverlapping_needle_has_exact_chat_size_and_one_answer(self):
        tok = Characters()
        ids = list("".join(f"source-{i:05} x{i*i}\n" for i in range(2500)))
        a = n.needle(tok, ids, 4096, 12, .21)
        b = n.needle(tok, ids[4096:], 8192, 12, .83)
        for case in (a,b):
            self.assertEqual(len(tok.encode_ordinary(case.text)) + n.overhead(tok, "medium"), case.size)
            self.assertEqual(case.text.count(case.exact), 1)
            self.assertNotIn(case.exact, case.text[-70:])
        self.assertNotEqual(a.exact, b.exact)
        self.assertNotEqual(a.text[:70], b.text[:70])
        self.assertNotIn("source-00001", b.text)
        with self.assertRaises(ValueError):
            n.needle(tok, ids[:500], 4096, 12, .5)

    def test_one_token_join_gap_moves_excerpt_start_within_same_window(self):
        class Merge(Characters):
            def encode_ordinary(self, text):
                return list(text.replace("x\n\nEnd of archive.", "\n\nEnd of archive."))
        tok = Merge()
        case = n.needle(tok, list("ax"*2048), 4096, 12, .21)
        self.assertEqual(len(tok.encode_ordinary(case.text)) + n.overhead(tok, "medium"), case.size)

    def test_fixed_corpus_and_distinct_ladder(self):
        sources = n.sources()
        self.assertGreater(sum(map(len, sources)), 5_000_000)
        prompts = n.prompts(sources, 20270419)
        self.assertGreaterEqual(len(prompts), sum(n.LEVELS) + 5)
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertEqual(prompts, n.prompts(sources, 20270419))
        self.assertNotEqual(prompts, n.prompts(sources, 20270420))
        self.assertEqual(n.LEVELS, (1, 2, 4, 8, 16, 32, 64))
        self.assertEqual(n.CONTEXTS, (32768, 131072, 262144, 524288, 1000053))

    def test_archive_removes_overlapping_blocks_even_after_reindent(self):
        lines = [f"let sample_{i} = {i};" for i in range(53)]
        raw = "\n".join(lines)
        result = n.archive([raw, "independent excerpt\n" + "\n".join("   " + l for l in lines)])
        self.assertTrue(result.startswith(raw))
        self.assertIn("independent excerpt", result)
        blocks = [s.strip() for s in result.splitlines()]
        keys = [tuple(blocks[i:i+20]) for i in range(len(blocks)-19)]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(result.count("sample_0 "), 1)

    def test_full_wall_time_includes_failed_and_truncated_requests(self):
        _, row = parse(stream())
        row.update(start=9., end=12., errors=[], ttft_ms=1000.)
        failed = dict(start=9., end=15., errors=["HTTP 500"])
        truncated = dict(row, finish="length", end=12.1)
        report = n.summary([row, failed, truncated])
        self.assertEqual((report["failed"], report["truncated"]), (1, 1))
        self.assertEqual(report["wire_tps"], 1.)
        self.assertEqual(report["complete_tps"], .5)
        self.assertEqual(report["wall_s"], 6.)

    def test_speculative_compare_binds_prompt_answer_and_completion(self):
        _, direct = parse(stream())
        direct.update(request="hash", errors=[], accepted=0, drafted=0)
        trial = dict(direct, drafted=5, accepted=1)
        self.assertTrue(n.agrees(direct, trial))
        for change in (dict(drafted=1), dict(request="other"), dict(answer="other"),
                       dict(finish="length"), dict(completion_tokens=4), dict(errors=["invalid"])):
            self.assertFalse(n.agrees(dict(direct, **change), trial))
        self.assertFalse(n.agrees(direct, direct))



    def test_group_selection_cannot_change_prompts(self):
        texts = n.sources()
        levels = dict(n.waves(texts, Characters(), 42, ["single", "concurrency"], n.LEVELS, ()))
        self.assertEqual(len(levels["single"]), 5)
        self.assertEqual(len(levels["concurrency.64"]), 64)
        part = dict(n.waves(texts, Characters(), 42, ["concurrency"], [32], ()))
        self.assertEqual(part["concurrency.32"], levels["concurrency.32"])
        self.assertEqual(len(part), 1)
        for cases in levels.values():
            self.assertTrue(all(c.size == len(c.text)+n.overhead(Characters(), "low") for c in cases))

    def test_server_headers_and_no_raw_log(self):
        class Reply(list):
            status = 200
        with patch.object(n.http.client, "HTTPConnection") as cls:
            request = cls.return_value
            request.getresponse.return_value = Reply(stream())
            row = n.send(n.Case("secret-question"), 8089, "model", "scope")
            self.assertEqual(cls.call_args.args, ("127.0.0.1", 8089))
            method, path, payload, headers = request.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            self.assertTrue(json.loads(payload)["stream_options"]["include_usage"])
            self.assertEqual(headers["X-Perence-ZDR"], "true")
            self.assertNotIn("secret-question", json.dumps(row))
            self.assertEqual(row["errors"], [])
            self.assertEqual((row["effort"], row["limit"], row["cache"]), ("low", 128, "private"))
            self.assertGreater(row["start_unix_ns"], 0)
            request.getresponse.return_value = Reply(stream()[:-1])
            self.assertEqual(n.send(n.Case("q"), 8089, "model", "tenant")["errors"], ["missing_done"])
            request.getresponse.return_value = Reply(stream())
            n.send(n.Case("secret", cache="warm"), 8089, "model", "scope")
            headers = request.request.call_args.args[-1]
            self.assertEqual(headers["X-Perence-Tenant-Id"], "scope")
            self.assertNotIn("X-Perence-ZDR", headers)
            request.getresponse.side_effect = TimeoutError("don't disclose this")
            row = n.send(n.Case("hidden"), 8089, "model", "scope")
            self.assertTrue(row["errors"])
            self.assertNotIn("disclose", json.dumps(row))

    def test_reference_and_draft_compare_cli_and_keep_all_failures(self):
        def fake(case, *args):
            _, row = parse(stream())
            if mode == "direct":
                row.update(drafted=0, accepted=0)
            if mode == "wrong":
                row.update(answer="different")
            row.update(start=9., end=12., errors=[], request=n.digest(case.text.encode()))
            return row
        with tempfile.TemporaryDirectory() as tmp, patch.object(n, "send", fake), redirect_stdout(StringIO()):
            base = ["--groups", "spec", "--port", "18731"]
            path = Path(tmp)
            direct = str(path / "direct.jsonl")
            mode = "direct"
            self.assertEqual(n.main(base + ["--out", direct]), 0)
            with self.assertRaises(FileExistsError):
                n.main(base + ["--out", direct])
            mode = "same"
            self.assertEqual(n.main(base + ["--out", str(path / "same"), "--reference", direct]), 0)
            mode = "wrong"
            wrong = path / "wrong"
            self.assertEqual(n.main(base + ["--out", str(wrong), "--reference", direct]), 1)
            summary = next(r for l in wrong.read_text().splitlines() if (r:=json.loads(l)).get("group") == "spec")
            self.assertEqual(summary["summary"]["failed"], len(summary["rows"]))
            self.assertGreaterEqual(len(summary["rows"]), 5)
            self.assertEqual(summary["summary"]["visible_matches"], 0)
            self.assertEqual(summary["summary"]["reasoning_matches"], len(summary["rows"]))

    def test_complete_answer_budget_requires_all_five_exact_finishes(self):
        def fake(case, *args):
            self.assertEqual(case.limit, 1024)
            _, row = parse(stream(finish=finish))
            if mode == "direct":
                row.update(drafted=0, accepted=0)
            row.update(start=9., end=12., errors=[], request=n.digest(case.text.encode()))
            return row
        with tempfile.TemporaryDirectory() as tmp, patch.object(n, "send", fake), redirect_stdout(StringIO()):
            base = ["--groups", "spec", "--budget", "1024"]
            path = Path(tmp)
            direct = str(path / "direct")
            mode, finish = "direct", "stop"
            self.assertEqual(n.main(base + ["--out", direct]), 0)
            mode = "draft"
            self.assertEqual(n.main(base + ["--out", str(path / "draft"), "--reference", direct]), 0)
            data = json.loads((path / "draft").read_text().splitlines()[-1])
            self.assertEqual(data["summary"]["complete_matches"], 5)
            mode, finish = "direct", "length"
            self.assertEqual(n.main(base + ["--out", str(path / "short")]), 1)

    def test_invalid_usage_and_response_model(self):
        data = stream()
        for field, value in (("total_tokens", 1), ("completion_tokens", -7),
                             ("completion_tokens", True), ("completion_tokens", 1.1),
                             ("prompt_tokens", 0), ("prompt_tokens", "12")):
            meta = json.loads(data[-2][5:])
            meta["usage"][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "invalid_usage"):
                parse(data[:-2] + [b"data: " + json.dumps(meta).encode(), data[-1]])
        wrong = [b'data: {"model":"other","choices":[]}'] + data
        with self.assertRaisesRegex(ValueError, "model_mismatch"):
            n.parse(wrong, model="expected")
        with self.assertRaisesRegex(ValueError, "duplicate_usage"):
            parse(data[:-1] + data[-2:])

    def test_mixed_measurement_requires_actual_overlap_and_counts_errors(self):
        def fake(case, port, model, tenant, barrier=None, first_event=None):
            if first_event:
                barrier.wait(3)
                first_event.set()
                events.append(first_event)
                if case.text == "lost":
                    return dict(start=2., end=4., errors=["transport"])
            else:
                self.assertTrue(all(e.is_set() for e in events))
            _, row = parse(stream())
            row.update(start=13. if case.text == "long" else 9., end=14., errors=[])
            return row
        events = []
        cases = [n.Case(s) for s in ("lost", "early", "long")]
        with patch.object(n, "send", fake):
            report = n.run("mixed", cases, n.argparse.Namespace(port=1,model="test"), {})
        self.assertEqual(report["summary"]["failed"], 2)
        self.assertIn("no_overlap", report["rows"][1]["errors"])

    def test_distinguish_syntax_from_content_and_needle_partial_match(self):
        _, row = parse(stream())
        case = n.structured(8)[0]
        fields = dict(case.fields, city="Different")
        self.assertEqual(n.check(case, json.dumps(fields), row), ["wrong_fields"])
        self.assertTrue(row["schema_valid"])
        self.assertEqual(n.check(case, "{}", row), ["schema_mismatch"])
        self.assertFalse(row["schema_valid"])
        self.assertEqual(n.check(n.Case("x", exact="value"), "extra value", row), ["wrong_answer"])
        self.assertTrue(row["contains_needle"])


if __name__ == "__main__":
    unittest.main()
