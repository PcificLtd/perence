from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import unittest
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay import parse


class Grading(unittest.TestCase):
    def test_wrong_answers_can_be_valid(self):
        record = obj(receipt=obj(branch=dict(type="string"), units=dict(type="integer")),
                     state=dict(type="string", enum=["ready", "held"]))
        expected = dict(receipt=dict(branch="Brno", units=12), state="held")
        cases = [(expected, True, True),
                 (dict(expected, state="ready"), True, False),
                 (dict(expected, state="cancelled"), False, False),
                 (dict(expected, receipt=dict(branch="Brno", units=True)), False, False),
                 (dict(expected, receipt=dict(units=12)), False, False),
                 (dict(expected, surplus=None), False, False)]
        for row, valid, exact in cases:
            self.assertEqual(grade(json.dumps(row), record, expected), (True, valid, exact))

    def test_duplicate_keys_nonfinite_and_incomplete_records(self):
        record = obj(values=dict(type="array", items=dict(type="integer")))
        expected = dict(values=[4, 1])
        for raw in ['{"values":[4,1]', '{"values":[4,1],"values":[4,1]}', '{"values":[NaN]}']:
            self.assertEqual(grade(raw, record, expected), (False, False, False))
        self.assertEqual(grade('{"values":[4,true]}', record, expected), (True, False, False))
        self.assertEqual(grade('{"values":[1,4]}', record, expected), (True, True, False))

    def test_truncated_or_substituted_tool_calls(self):
        fn = dict(name="hold", arguments='{"branch":"川崎"}')
        choice = dict(finish_reason="tool_calls", message=dict(tool_calls=[dict(type="function", function=fn)]))
        self.assertEqual(extract(choice, "hold"), fn["arguments"])
        with self.assertRaises(ValueError):
            extract(choice, "drop")
        with self.assertRaises(ValueError):
            extract(dict(choice, finish_reason="length"), "hold")
        with self.assertRaises(ValueError):
            extract(dict(finish_reason="stop", message=dict(content=fn["arguments"])), "hold")

    def test_independent_contracts(self):
        self.assertEqual(len({prompt for _, prompt, _, _ in cases()}), len(cases()))
        for name, _, schema, expected in cases():
            with self.subTest(name=name):
                if schema:
                    self.assertTrue(matches(expected, schema))
                    self.assertNotIn("default", json.dumps(schema))
        self.assertEqual(cases()[0][2], cases()[1][2])
        self.assertNotEqual(cases()[0][3], cases()[1][3])


def obj(**props):
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


def matches(value, schema):
    kind = schema["type"]
    if kind == "object":
        return (isinstance(value, dict) and value.keys() == schema["properties"].keys()
                and all(matches(value[k], s) for k, s in schema["properties"].items()))
    if kind == "array":
        return isinstance(value, list) and all(matches(item, schema["items"]) for item in value)
    return (type(value) is {"integer": int, "string": str, "boolean": bool}[kind]
            and ("enum" not in schema or value in schema["enum"]))


def grade(text, schema, expected):
    try:
        record = parse(text)
    except (TypeError, ValueError):
        return False, False, False
    valid = matches(record, schema)
    return True, valid, valid and record == expected


def extract(choice, tool):
    message = choice["message"]
    if tool is None and choice["finish_reason"] == "stop" and not message.get("tool_calls"):
        return message["content"]
    if tool and choice["finish_reason"] == "tool_calls":
        call, = message["tool_calls"]
        fn = call["function"]
        if call["type"] == "function" and fn["name"] == tool:
            return fn["arguments"]
    raise ValueError("incomplete output or wrong reply kind")


def cases():
    text, number, flag = dict(type="string"), dict(type="integer"), dict(type="boolean")
    stock = obj(bin_id=text, remaining=number, sealed=flag,
                status=dict(type="string", enum=["released", "held", "returned"]))
    return [
        ("dispatch", "An inspector placed bin B7 on hold. The seal is intact. Three of its 19 bolts were "
         "removed for inspection before sealing. Record the current bin inventory and status.", stock,
         dict(bin_id="B7", remaining=16, sealed=True, status="held")),
        ("receiving", "Bin M2 was returned with ten connectors in it. On arrival the clerk broke the seal "
         "and added another four. Report its identifier, total contents, seal condition and return status.",
         stock, dict(bin_id="M2", remaining=14, sealed=False, status="returned")),
        ("rail", "Le train part de Genève, voie 7. Il dessert Lausanne puis Fribourg. "
         "Extrais le départ et les arrêts dans l’ordre, sans traduire les noms.",
         obj(départ=obj(ville=text, voie=number), arrêts=dict(type="array", items=text)),
         dict(départ=dict(ville="Genève", voie=7), arrêts=["Lausanne", "Fribourg"])),
        ("survey", "A survey log shows bed 8 had 13 shoots and bed 2 had 19. "
         "Give each bed with its shoot count, in the order observed.",
         obj(observations=dict(type="array", items=obj(bed=number, shoots=number))),
         dict(observations=[dict(bed=8, shoots=13), dict(bed=2, shoots=19)])),
        ("sensor", "At noon sensor K-91 recorded minus six degrees Celsius, then warmed by two degrees. "
         "Record its code, final Celsius temperature and whether it ended above freezing.",
         obj(sensor=text, final_c=number, above_freezing=flag), dict(sensor="K-91", final_c=-4, above_freezing=False)),
        ("book_room", "Use the booking function to reserve the Maple room for 45 minutes for seven attendees.",
         obj(room=text, minutes=number, attendees=number), dict(room="Maple", minutes=45, attendees=7)),
        ("plain", "What is the chemical symbol for silver? Reply with only the symbol.", None, "Ag")]


def request(case):
    name, prompt, schema, expected = case
    body = dict(model="Qwen4-35B-A3B-INT8", messages=[dict(role="user", content=prompt)],
                temperature=0, reasoning_effort="none", max_completion_tokens=256)
    tool = name if name == "book_room" else None
    if tool:
        fn = dict(name=tool, parameters=schema, description="Reserve a meeting room.")
        body.update(tools=[dict(type="function", function=fn)], tool_choice="required")
    elif schema:
        body["response_format"] = dict(type="json_schema", json_schema=dict(name=name, strict=True, schema=schema))
    req = urllib.request.Request("http://127.0.0.1:18731/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-Perence-ZDR": "true"})
    result = dict(case=name, parsed=None, valid=None, exact=False)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = parse(response.read())
        choice, = data["choices"]
        result.update(tokens=data["usage"]["completion_tokens"], finish=choice["finish_reason"])
        value = extract(choice, tool)
        if schema:
            result["parsed"], result["valid"], result["exact"] = grade(value, schema, expected)
        else:
            result["exact"] = value.strip() == expected
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
        result["error"] = type(error).__name__
    return result


class Live(unittest.TestCase):
    def test_mixed_structured_and_plain(self):
        batch = cases()
        with ThreadPoolExecutor(len(batch)) as pool:
            results = list(pool.map(request, batch))
        print(json.dumps(results), flush=True)
        for row in results:
            with self.subTest(case=row["case"]):
                self.assertTrue(row["exact"], row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
