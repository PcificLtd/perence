import argparse
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

from .layout import REVISION


@dataclass(frozen=True)
class Check:
    id: str
    kind: str
    prompt: str
    answer: str | None
    limit: int


SPLITS = (
    (
        "arc",
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Challenge",
        128,
    ),
    ("gsm", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", 64),
)

WRITING = (
    "Explain how a bicycle freewheel works to a rider who hears it click while coasting. Use plain English.",
    "Une petite bibliothèque souhaite mieux accueillir les enfants malvoyants. Propose trois changements concrets, sans travaux coûteux.",
    "Write a Python function to merge two sorted iterators lazily while preserving duplicates. Show an example with a tie.",
    "A pastry shop has moved our cake collection from noon to 15:30 on Friday. Draft a short text asking if a neighbour can help, without assuming they are free.",
    "城市里为什么有些街道在夜里比附近的公园热得多？请写一段适合中学生阅读的说明。",
    "Explain two ways a randomized trial about screen brightness and sleep could give misleading results despite random assignment.",
    "A street photographer is choosing between a 35 mm and a 50 mm lens for a crowded night market. Describe how the two choices change a photograph.",
    "Write a three-line poem about a departing train. Mention a platform clock exactly once.",
)


def samples(total, count, domain, all_items=False):
    if all_items:
        return range(total)
    return random.Random(f"perence-20261224-{domain}").sample(range(total), count)


def checks(all_items=False):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for kind, repo, revision, split, size in SPLITS:
        path = hf_hub_download(
            repo,
            f"{split}/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=revision,
            token=False,
        )
        corpus = pq.read_table(path).to_pylist()
        for i in samples(len(corpus), size, kind, all_items):
            row = corpus[i]
            question = row["question"].strip()
            if kind == "arc":
                choices = row["choices"]
                lines = [
                    f"{key}. {text}"
                    for key, text in zip(choices["label"], choices["text"], strict=True)
                ]
                prompt = (
                    question
                    + "\n"
                    + "\n".join(lines)
                    + "\nReply with the correct choice label alone."
                )
                yield Check(f"arc:{i}", kind, prompt, row["answerKey"], 16)
            else:
                prompt = (
                    question
                    + "\nShow your calculation briefly. End with #### followed by the final number."
                )
                yield Check(
                    f"gsm:{i}",
                    kind,
                    prompt,
                    row["answer"].split("####")[-1].strip(),
                    512,
                )
    for i, prompt in enumerate(WRITING):
        yield Check(f"writing:{i}", "writing", prompt, None, 384)


def score(check, text):
    if check.kind == "writing":
        return None
    if check.kind == "arc":
        return bool(
            re.fullmatch(
                r"\s*\(?" + re.escape(check.answer) + r"\)?\.?\s*", text, re.IGNORECASE
            )
        )
    if check.kind != "gsm":
        raise ValueError(check.kind)
    m = re.search(
        r"####\s*\$?(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\.?\s*\Z", text
    )
    return bool(
        m and Decimal(m[1].replace(",", "")) == Decimal(check.answer.replace(",", ""))
    )


def settings_key(check, ids):
    payload = [
        REVISION,
        asdict(check),
        ids,
        {"temperature": 0, "thinking": False, "stop": [1, 50, 106]},
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def compare(reference, trial):
    def index(rows):
        mapping = {r["id"]: r for r in rows}
        if not mapping or len(mapping) != len(rows):
            raise ValueError("empty or duplicate quality checks")
        return mapping

    a, b = index(reference), index(trial)
    if a.keys() != b.keys():
        raise ValueError("missing quality checks")
    report = {}
    for key, r in a.items():
        t = b[key]
        if r["key"] != t["key"] or r["kind"] != t["kind"]:
            raise ValueError("prompt or settings differ")
        if r["kind"] == "writing":
            continue
        group = report.setdefault(
            r["kind"], {"n": 0, "reference": 0, "trial": 0, "gained": 0, "lost": 0}
        )
        group["n"] += 1
        group["reference"] += int(r["correct"])
        group["trial"] += int(t["correct"])
        group["gained"] += int(t["correct"] and not r["correct"])
        group["lost"] += int(r["correct"] and not t["correct"])
    return report


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_cases(model, path, all_items=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with path.open("x") as f:
        for q in checks(all_items):
            ids = tok.apply_chat_template(
                [{"role": "user", "content": q.prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            print(
                json.dumps(
                    {"check": asdict(q), "tokens": ids, "key": settings_key(q, ids)},
                    ensure_ascii=False,
                ),
                file=f,
            )


def result(item, text, count):
    q = Check(**item["check"])
    if item["key"] != settings_key(q, item["tokens"]):
        raise ValueError("quality manifest does not match prompt")
    return {
        "id": q.id,
        "kind": q.kind,
        "key": item["key"],
        "text": text,
        "completion_tokens": count,
        "correct": score(q, text),
        "limit": q.limit,
    }


def reference(model_path, source, dest):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    model, tok = load(str(model_path))
    if model.language_model.model.embed_tokens.weight.dtype != mx.bfloat16:
        raise ValueError("expected original BF16 embeddings")
    if set(tok.eos_token_ids) != {1, 50, 106}:
        raise ValueError(f"unexpected stop tokens {tok.eos_token_ids}")
    data = rows(source)
    with dest.open("x") as out:
        for offset in range(0, len(data), 8):
            chunk = data[offset : offset + 8]
            batch = batch_generate(
                model,
                tok,
                [e["tokens"] for e in chunk],
                max_tokens=[e["check"]["limit"] for e in chunk],
                return_token_ids=True,
                verbose=False,
            )
            for item, text, ids in zip(
                chunk, batch.texts, batch.token_ids, strict=True
            ):
                print(
                    json.dumps(result(item, text, len(ids)), ensure_ascii=False),
                    file=out,
                    flush=True,
                )
            print(offset + len(chunk), batch.stats, flush=True)


def run_cases(engine, tokenizer, data, path, chunk, concurrency, draft=0):
    import time

    from .chat import Input
    from .measure import summary, telemetry
    from .schedule import Sampling, Scheduler, greedy
    from .server import Ticket, execute

    scheduler = Scheduler(engine.layout, chunk, concurrency, draft=draft)
    items = {scheduler.submit(x["tokens"], x["check"]["limit"]): x for x in data}
    ticket = Ticket(Input([], [], 1, Sampling(), 0), None, None)
    times = {}
    start = time.perf_counter()
    marker = start
    finished = 0
    with path.open("x") as out:
        while scheduler:
            begin = time.perf_counter()
            batch = scheduler.plan()
            if draft:
                results = execute(engine, batch, [ticket] * len(batch.outputs))
            else:
                results = greedy(engine.run(batch), len(batch.outputs))
            scheduler.commit(batch, results)
            end = time.perf_counter()
            shape = f"{len(batch.step.tokens)}x{len(batch.step.select)}"
            times.setdefault(shape, []).append(end - begin)
            for job in batch.outputs:
                if job.reason:
                    text = tokenizer.decode(job.generated, skip_special_tokens=False)
                    row = result(items[job], text, len(job.generated))
                    row.update(accepted=job.accepted, rejected=job.rejected)
                    print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                    finished += 1
            if end - marker > 10 or finished == len(data):
                print(
                    json.dumps(
                        {
                            "elapsed_s": end - start,
                            "done": finished,
                            "preemptions": scheduler.preemptions,
                            "stats": telemetry(),
                        }
                    ),
                    flush=True,
                )
                marker = end
    print(
        json.dumps({key: summary(values) for key, values in times.items()}), flush=True
    )


def device(args):
    import time

    from tokenizers import Tokenizer

    from .measure import telemetry
    from .server import load_engine

    start = time.perf_counter()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    engine = load_engine(args)
    print(
        json.dumps({"load_s": time.perf_counter() - start, "stats": telemetry()}),
        flush=True,
    )
    run_cases(
        engine,
        tok,
        rows(args.cases),
        args.path,
        args.chunk,
        args.concurrency,
        args.draft if args.assistant else 0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    for command, fields in (
        ("cases", ("model", "path")),
        ("reference", ("model", "cases", "path")),
        ("compare", ("baseline", "trial")),
    ):
        cmd = sub.add_parser(command)
        if command == "cases":
            cmd.add_argument("--all-items", action="store_true")
        for key in fields:
            cmd.add_argument(key, type=Path)
    cmd = sub.add_parser("device")
    for key in ("model", "packed", "cases", "path"):
        cmd.add_argument(key, type=Path)
    for key, default in (
        ("workers", 4),
        ("chunk", 128),
        ("concurrency", 16),
        ("local", 1536),
        ("full", 4096),
    ):
        cmd.add_argument("--" + key, type=int, default=default)
    cmd.add_argument("--compact", action="store_true")
    cmd.add_argument("--context", type=int)
    cmd.add_argument("--assistant", type=Path)
    cmd.add_argument("--draft", type=int, choices=range(1, 8), default=6)
    cmd.add_argument("--cache", choices=("fp8", "bf16"), default="fp8")
    cmd.add_argument("--kernel", choices=("pallas", "xla", "mixed"), default="pallas")
    args = parser.parse_args()
    if args.mode == "cases":
        make_cases(args.model, args.path, args.all_items)
    elif args.mode == "device":
        device(args)
    elif args.mode == "reference":
        reference(args.model, args.cases, args.path)
    else:
        print(json.dumps(compare(rows(args.baseline), rows(args.trial)), indent=2))
