from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from replay import cases, compare, visible


def reply(text):
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


class Replay(unittest.TestCase):
    def test_model_override_preserves_the_sampling_settings_and_privacy_header(self):
        import json
        from io import BytesIO
        from unittest.mock import patch

        from replay import run

        request = {"model": "original", "seed": 81, "temperature": 0, "messages": []}
        for args, model in [
            ({}, "Qwen4-35B-A3B-INT8"),
            ({"model": "google/gemma-4-31B-it"}, "google/gemma-4-31B-it"),
        ]:
            with patch("urllib.request.urlopen", return_value=BytesIO(b"{}")) as call:
                self.assertEqual(list(run("http://localhost", [request], **args)), [{}])
                sent = call.call_args.args[0]
                self.assertEqual(json.loads(sent.data), {**request, "model": model})
                self.assertEqual(sent.get_header("X-perence-zdr"), "true")
                self.assertEqual(request["model"], "original")

    def test_unique_inputs_retain_every_historical_answer(self):
        a = {"seed": 3, "temperature": .6, "model": "original"}
        b = {**a, "seed": 7}
        one = reply('{"total":2,"label":"old"}')
        two = reply('{"total":3,"label":"first"}')
        bank = cases([(a, one), (b, two), (dict(reversed(list(a.items()))), two)])
        self.assertEqual([x["request"] for x in bank], [a, b])
        self.assertEqual([len(x["references"]) for x in bank], [2, 1])
        r = compare(bank, [reply('{"label":"new","total":2}'),two])
        self.assertEqual((r["requests"], r["references"]), (2, 3))
        self.assertEqual((r["numeric_equal"],r["structured_equal"]), (2,1))
        self.assertEqual((r["numeric_requests"],r["numeric_fields"]), (2,3))
        self.assertEqual(r["field_mismatches"],{"/total":1,"/label":2})
        self.assertEqual(r["numeric_max_abs_error"],1)
        with self.assertRaises(ValueError):
            compare(bank,[two])

    def test_numeric_coverage_separates_absences_and_value_changes(self):
        bank = cases([({},reply(x)) for x in ('{"a":"ok"}','{"x":7}', '{"x":1,"y":4}')]+
                     [({"seed":1},reply('{"a":"ok"}'))])
        r = compare(bank,[reply('{"x":1}'),reply('{"a":"ok"}')])
        self.assertEqual((r["references"],r["numeric_pairs"],r["numeric_equal"]), (4,3,0))
        self.assertEqual((r["numeric_fields"],r["shared_numeric_fields"],r["values_different"]), (4,2,1))
        self.assertEqual(r["numeric_max_abs_error"],6)
        self.assertEqual(r["missing_or_extra_numbers"],2)

    def test_tool_arguments_and_extra_fields(self):
        def call(name, args):
            return {"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[
                {"id":"call_0","function":{"name":name,"arguments":args}}]}}]}
        t = call("buy", '{"x":11}')
        self.assertEqual(visible(t), [{"name":"buy","arguments":{"x":11}}])
        cases1 = cases([({"seed":1}, t)])
        r = compare(cases1, [call("borrow", '{"x":11,"y":1}')])
        self.assertEqual(r["numeric_equal"],0)
        self.assertEqual(r["field_mismatches"],{"/0/name":1,"/0/arguments/y":1})

    def test_unparseable_replies_and_empty_sets_cannot_pass(self):
        with self.assertRaises(ValueError):
            cases([])
        bank = cases([({}, reply('{"x":1}'))])
        for ans in [reply("invalid"),reply('{"x":NaN}'),reply('{"x":true}'),reply('{"x":1,"x":1}')]:
            r = compare(bank, [ans])
            self.assertEqual((r["structured_equal"],r["numeric_equal"]), (0,0))
            self.assertEqual(r["references"],1)


if __name__ == "__main__":
    unittest.main()
