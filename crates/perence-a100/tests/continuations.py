import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

import oracle


PASSAGES = {
    "field_notes": "After three nights of rain the lower path was under water. The ranger moved the trail marker uphill and left a hand-drawn map at the gate for walkers arriving before dawn.",
    "instructions": "Fold the paper lengthwise and mark the centre of each short edge. Open it flat, then draw a line between the marks using the back of a ruler as a guide.",
    "rust": "fn occupied_bins(counts: &[u32]) -> Vec<usize> {\n    counts.iter().enumerate().filter_map(|(i, &n)| (n != 0).then_some(i)).collect()\n}\n",
    "python": "def rainfall(days):\n    samples = [day.mm for day in days if day.mm is not None]\n    return sum(samples) / len(samples) if samples else None\n",
    "french": "Au départ du dernier train, la petite librairie de la gare ferme ses portes. Les voyageurs déposent leurs livres dans une boîte à côté du guichet.",
    "mandarin": "每天早上，修车师傅先把工具按大小排好，再到门口看看有没有人把自行车留在树下等他修理。",
    "german": "Im Herbst prüfen die Nachbarn gemeinsam das Dach der alten Schule. Am Samstag bringen sie neue Ziegel und eine lange Leiter mit.",
    "arabic": "عند غروب الشمس، عاد الصياد إلى الميناء ووضع الشباك على الرصيف حتى تجف.",
}
REFERENCES = {
    "bf16": ("bf16", "BF16 weights"),
    "int8": ("int8", "Independent A100 INT8 arithmetic"),
    "nvfp4": ("bf16", "NVFP4 expert weights dequantized with FP8 lexical table"),
    "pr18": ("pr18", "Perence Blackwell NVFP4 software proxy"),
}


def cases(encoder):
    rows = []
    for label, text in PASSAGES.items():
        ids = encoder.encode_ordinary(text)
        if not 17 <= len(ids) <= 64 or any(type(x) != int or not 0 <= x < oracle.VOCAB for x in ids):
            raise ValueError(f"{label} has invalid tokens or length {len(ids)}")
        rows.extend((label, ids[:i], ids[i]) for i in range(len(ids) - 16, len(ids)))
    if len({tuple(ids) for _, ids, _ in rows}) != len(rows):
        raise ValueError("duplicate prefix")
    return rows


def identities(rows):
    return [oracle.digest(np.asarray(ids, dtype="<i4").tobytes()) for _, ids, _ in rows]


def prepare(root, rows):
    root.mkdir(parents=True)
    (root / "live").mkdir()
    with (root / "requests.jsonl").open("x") as requests:
        for i, (_, ids, _) in enumerate(rows):
            path = root / "live" / f"{i:04}.f32"
            print(json.dumps({"ids": ids, "tokens": 1, "logits": str(path)}), file=requests)


def tokens(scores, targets):
    if (scores.ndim != 2 or len(targets) != len(scores) or not targets or not torch.isfinite(scores).all()
            or any(type(t) != int or not 0 <= t < scores.size(1) for t in targets)):
        raise ValueError("invalid score matrix or target tokens")
    index = torch.tensor(targets)[:, None]
    target = scores.gather(1, index)
    lower = torch.arange(scores.size(1))[None, :] < index
    ranks = 1 + ((scores > target) | ((scores == target) & lower)).sum(1)
    losses = -scores.double().log_softmax(1).gather(1, index).flatten()
    return [{"predicted": int(word), "rank": int(rank), "nll_nats": float(loss), "probability": math.exp(-float(loss))}
            for word, rank, loss in zip(scores.argmax(1), ranks, losses)]


def measure(root, rows, references):
    engine = (root / "engine.jsonl").read_text().splitlines()
    if oracle.parse_prompts(engine) != [ids for _, ids, _ in rows] or len(engine) != len(rows):
        raise ValueError("engine input order or token identities differ")
    targets = [t for _, _, t in rows]
    inputs = identities(rows)
    positions = [{"case": name, "position": len(ids), "target": t, "input_sha256": h}
                 for (name, ids, t), h in zip(rows, inputs)]
    models = {}
    comparisons = {}
    checkpoints = {}

    def add(label, scores):
        stats = tokens(scores, targets)
        loss = math.fsum(s["nll_nats"] for s in stats) / len(stats)
        models[label] = {"mean_nll_nats": loss, "perplexity": math.exp(loss),
                         "top1_hits": sum(s["rank"] == 1 for s in stats),
                         "top10_hits": sum(s["rank"] <= 10 for s in stats)}
        for position, stat in zip(positions, stats):
            position[label] = stat

    live = oracle.read_scores(root / "live", len(rows))
    for line, scores in zip(engine, live):
        ids = json.loads(line)["ids"]
        if (not isinstance(ids, list) or len(ids) != 1 or type(ids[0]) != int or not 0 <= ids[0] < oracle.VOCAB
                or scores[ids[0]] != scores.max()):
            raise ValueError("engine prediction differs from the maximum score")
    add("live", live)
    for label, (mode, source) in REFERENCES.items():
        folder = references / label
        manifest = json.loads((folder / "manifest.json").read_bytes())
        key = "bf16" if label in ("bf16", "int8") else "nvfp4"
        index = manifest.get("checkpoint_index_sha256")
        if (not isinstance(index, str) or not re.fullmatch("[0-9a-f]{64}", index)
                or checkpoints.setdefault(key, index) != index):
            raise ValueError(f"{label} checkpoint identity mismatch")
        ref = oracle.read_scores(folder, len(rows))
        if (manifest.get("math") != mode or manifest.get("reference") != source
                or manifest.get("input_sha256") != inputs
                or manifest.get("output_sha256") != [oracle.digest(oracle.encode(x)) for x in ref]):
            raise ValueError(f"{label} score identity mismatch")
        add(label, ref)
        overall = oracle.compare(ref, live)
        details = overall.pop("per_row")
        for position, detail in zip(positions, details):
            position[label].update(detail)
        comparisons[label] = dict(overall, mismatches=[i for i, d in enumerate(details) if not d["top1"]],
                                  largest_kl=max(range(len(rows)), key=lambda i: details[i]["kl_nats"]),
                                  live_minus_reference_nats=models["live"]["mean_nll_nats"] - models[label]["mean_nll_nats"])
    return {"method": "Fresh causal prefixes. Positions and row indices start at zero. KL is reference to live.",
            "script_sha256": oracle.digest(Path(__file__).read_bytes()),
            "checkpoint_index_sha256": checkpoints,
            "live_sha256": [oracle.digest(oracle.encode(x)) for x in live],
            "models": models, "comparisons": comparisons, "positions": positions}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from natural import tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    rows = cases(tokenizer(args.tokenizer))
    root = args.output.resolve()
    if args.action == "prepare":
        prepare(root, rows)
        print(json.dumps({"passages": len(PASSAGES), "positions": len(rows), "prefix_tokens": sum(len(r[1]) for r in rows)}))
    else:
        summary = measure(root, rows, args.references or root)
        oracle.store(root / "scores.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
        print(json.dumps(summary["models"], allow_nan=False))
        print(json.dumps(summary["comparisons"], allow_nan=False))


if __name__ == "__main__":
    main()
