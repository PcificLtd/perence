import argparse
from collections import Counter
import json
import math
from pathlib import Path
import urllib.error
import urllib.request


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate object key")
    return obj


def parse(text):
    def reject(x):
        raise ValueError(x)
    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def visible(response):
    choice = response["choices"][0]
    msg = choice["message"]
    if choice["finish_reason"] == "tool_calls":
        return [{"name": t["function"]["name"], "arguments": parse(t["function"]["arguments"])}
                for t in msg["tool_calls"]]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete response")
    return parse(msg["content"])


def cases(pairs):
    index = {}
    for req, ans in pairs:
        key = json.dumps(req, sort_keys=True, ensure_ascii=False)
        index.setdefault(key, {"request": req, "references": []})["references"].append(visible(ans))
    if not index:
        raise ValueError("no archived requests")
    return list(index.values())


def fields(value, path=""):
    if isinstance(value, (dict, list)) and value:
        it = value.items() if isinstance(value, dict) else enumerate(value)
        for k, v in it:
            part = str(k).replace("~", "~0").replace("/", "~1")
            yield from fields(v, path + "/" + part)
    else:
        if type(value) == float and not math.isfinite(value):
            raise ValueError("non-finite output")
        yield path, (type(value), value)


def compare(bank, replies):
    diff = Counter()
    summary = dict(requests=len(bank), references=0, parse_errors=0, numeric_requests=0,
                   numeric_fields=0, shared_numeric_fields=0, values_different=0,
                   numeric_pairs=0, numeric_equal=0, structured_equal=0,
                   numeric_max_abs_error=0, missing_or_extra_numbers=0)
    for case, reply in zip(bank, replies, strict=True):
        try:
            got = dict(fields(visible(reply)))
        except (KeyError, IndexError, TypeError, ValueError):
            summary["parse_errors"] += 1
            got = {}
        numeric = False
        for ref in case["references"]:
            want = dict(fields(ref))
            summary["references"] += 1
            summary["structured_equal"] += int(want == got)
            numbers = mismatched = 0
            for path in got.keys() | want.keys():
                a, b = want.get(path), got.get(path)
                if a != b:
                    diff[path] += 1
                na = a is not None and a[0] in (int, float)
                nb = b is not None and b[0] in (int, float)
                if na or nb:
                    numbers += 1
                    mismatched += a != b
                    if na and nb:
                        summary["shared_numeric_fields"] += 1
                        summary["values_different"] += a[1] != b[1]
                        summary["numeric_max_abs_error"] = max(summary["numeric_max_abs_error"], abs(a[1] - b[1]))
                    else:
                        summary["missing_or_extra_numbers"] += 1
            numeric |= numbers > 0
            summary["numeric_pairs"] += int(numbers > 0)
            summary["numeric_fields"] += numbers
            summary["numeric_equal"] += int(numbers > 0 and mismatched == 0)
        summary["numeric_requests"] += int(numeric)
    return {**summary, "field_mismatches": dict(sorted(diff.items()))}


DEFAULT_MODEL = "Qwen4-35B-A3B-INT8"


def run(url, requests, model=DEFAULT_MODEL):
    for req in requests:
        r = urllib.request.Request(url + "/v1/chat/completions",
                                   json.dumps({**req, "model":model}).encode(),
                                   {"Content-Type":"application/json", "X-Perence-ZDR":"true"})
        try:
            with urllib.request.urlopen(r, timeout=180) as response:
                yield json.load(response)
        except urllib.error.HTTPError as err:
            yield {"http_error": err.code}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("extract", "score"):
        sp = sub.add_parser(mode)
        sp.add_argument("file", type=Path)
        sp.add_argument("archives", nargs="+", type=Path)
    sp = sub.add_parser("run")
    sp.add_argument("url")
    sp.add_argument("--model", default=DEFAULT_MODEL)
    sp.add_argument("file", type=Path)
    sp.add_argument("out", type=Path)
    args = p.parse_args()
    if args.mode == "run":
        with args.out.open("x") as f:
            for obj in run(args.url, parse(args.file.read_text()), args.model):
                print(json.dumps(obj), file=f, flush=True)
        return
    bank = cases(pair for path in sorted(args.archives) for pair in parse(path.read_text()))
    if args.mode == "extract":
        with args.file.open("x") as f:
            json.dump([case["request"] for case in bank], f)
    else:
        with args.file.open() as f:
            print(json.dumps(compare(bank, map(parse, f)), indent=2))


if __name__ == "__main__":
    main()
