import argparse
import base64
import hashlib
import http.client
import json
import math
import random
import re
import secrets
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


WINDOW = 20
LEVELS = (1, 2, 4, 8, 16, 32, 64)
CONTEXTS = (32768, 131072, 262144, 524288, 1000053)
DEPTHS = (.36, .71, .19, .83, .5)
GROUPS = ("single", "concurrency", "mixed", "cache", "json", "spec", "needles")
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
           r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def digest(data):
    return hashlib.sha256(data).hexdigest()


class GemmaTokenizer:
    def __init__(self, tok):
        self.tok = tok

    def encode_ordinary(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids, **kwargs):
        return self.tok.decode(ids, skip_special_tokens=False)

    def size(self, text, effort):
        ids = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                           return_dict=False, enable_thinking=effort == "medium",
                                           sanitize_control_tokens=True)
        return len(ids)


def context_grid(enc):
    return (32768, 131072, 262016) if isinstance(enc, GemmaTokenizer) else CONTEXTS


def tokenizer(folder):
    config = folder / "config.json"
    if config.is_file() and json.loads(config.read_text()).get("model_type") == "gemma4":
        from transformers import AutoTokenizer
        return GemmaTokenizer(AutoTokenizer.from_pretrained(folder, local_files_only=True))

    import tiktoken
    ranks = {base64.b64decode(token): int(rank)
             for token, rank in (line.split() for line in (folder / "tiktoken.model").read_bytes().splitlines() if line)}
    added = json.loads((folder / "tokenizer_config.json").read_bytes())["added_tokens_decoder"]
    markers = {item["content"] for item in added.values()}
    if len(ranks) != 248044 or not {"<|im_start|>", "<|im_end|>", "<think>", "</think>"} <= markers:
        raise ValueError("expected the complete Qwen4 tokenizer")
    return tiktoken.Encoding("qwen4", pat_str=PATTERN, mergeable_ranks=ranks, special_tokens={})


def overhead(enc, effort):
    if isinstance(enc, GemmaTokenizer):
        return enc.size("", effort)
    label = {"low": "low", "medium": "high", "none": "off"}[effort]
    parts = ("system\n", f"Reasoning effort is set to {label}.", "\n", "user\n", "\n", "assistant\n")
    return 6 + (effort == "none") + sum(len(enc.encode_ordinary(s)) for s in parts)


def sources():
    root = Path(__file__).resolve().parents[2]
    seen = set()
    texts = []
    for path in sorted(root.glob("qwen4-*/**/*")):
        if path.suffix not in {".rs", ".cu", ".cuh", ".h", ".cpp"} or not path.is_file():
            continue
        if path.resolve() != path or "target" in path.relative_to(root).parts:
            continue
        data = path.read_bytes()
        key = digest(data)
        if key not in seen:
            seen.add(key)
            texts.append(f"{path.relative_to(root)}\n{data.decode()}")
    return texts


def archive(texts):
    seen = set()
    lines = []
    for line in "\n\n".join(texts).splitlines(keepends=True):
        lines.append(line)
        if len(lines) >= WINDOW:
            key = digest("\n".join(part.strip() for part in lines[-WINDOW:]).encode())
            if key in seen:
                del lines[-WINDOW:]
            else:
                seen.add(key)
    return "".join(lines)


@dataclass
class Case:
    text: str
    effort: str = "low"
    limit: int = 128
    size: int | None = None
    exact: str | None = None
    fields: dict | None = None
    cache: str = "private"

    def body(self, model):
        req = dict(model=model, messages=[dict(role="user", content=self.text)],
                   reasoning_effort=self.effort, temperature=0., max_completion_tokens=self.limit,
                   stream=True, stream_options=dict(include_usage=True))
        if self.fields:
            kinds = {bool: "boolean", int: "integer", str: "string"}
            props = {key: dict(type=kinds[type(v)]) for key, v in self.fields.items()}
            schema = dict(type="object", properties=props, additionalProperties=False, required=list(props))
            req["response_format"] = dict(type="json_schema", json_schema=dict(
                name="record", strict=True, schema=schema))
        return req


def needle(enc, ids, size, seed, depth, effort="medium"):
    if len(ids) < size:
        raise ValueError("not enough unused source tokens")
    rng = random.Random(f"{seed}/{size}")
    project = "Project " + "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=6))
    answer = f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{rng.randint(1000000,9999999)}"
    intro = f"{project} has a release note inside this source archive. Find the tracking code.\n\n"
    note = f"\n\nRelease note for {project}. The shipment tracking code is {answer}.\n\n"
    question = f"\n\nEnd of archive. What is the tracking code of {project}? Answer with the code only."
    target = size - overhead(enc, effort)
    count = target - len(enc.encode_ordinary(intro + note + question))
    cut = int(count * depth)
    for start in range(16):
        for _ in range(3):
            text = (intro + enc.decode(ids[start:cut], errors="ignore") + note
                    + enc.decode(ids[cut:start+count], errors="ignore") + question)
            missing = target - len(enc.encode_ordinary(text))
            if not missing and text.count(answer) == 1:
                return Case(text, effort=effort, size=size, exact=answer)
            count += missing
        cut += 17
    raise ValueError(f"cannot produce exact {size}-token prompt")


def structured(seed):
    rng = random.Random(seed)
    batch, lot, size, boxes = rng.sample(range(20, 90), 4)
    return [
        Case(f"Dispatch has {boxes} cartons for Oslo in batch K{batch}. None need chilling. "
             "Extract the city, batch, cartons and chilled flag.", fields=dict(
                 city="Oslo", batch=f"K{batch}", cartons=boxes, chilled=False)),
        Case(f"A return for lot P{lot} is approved. We collected {size} items on Monday and {boxes} "
             "on Tuesday. Record lot, total item count and approval.", fields=dict(
                 lot=f"P{lot}", total=size+boxes, approved=True)),
        Case(f"Fiche de réservation pour Léa. La salle R{size} reçoit {batch} personnes. "
             "Le vidéoprojecteur est nécessaire. Extrais salle, effectif et projecteur.", fields=dict(
                 salle=f"R{size}", effectif=batch, projecteur=True)),
        Case(f"Reconcile tray {lot}. Starting stock was {batch+size}, with {size} sold. "
             "Packing is complete but shipment is pending. Return tray, units left and shipped status.",
             fields=dict(tray=lot, units_left=batch, shipped=False)),
    ]


def prompts(texts, seed):
    items = """What could a teacher use to show how a shadow changes length during the day without taking the class outside?
Our bike shop sold 18 city bikes and twice as many mountain bikes in March. Four customers returned bikes in April. Write a short note distinguishing sales from retained units.
Explain the water cycle to a child who noticed a puddle disappear after lunch.
Plan an evening walk in a city you invent and describe the first sound at each stop.
A coffee roaster tracks roast date and arrival date. What order should the team use to rotate stock for sale?
Write a museum label explaining why the paint on the sheltered side of an old door has faded less.
A community group can hire two rooms for £45 each or a shared hall for £112. Compare the choices for simultaneous classes.
Turn this note into a polite email. The window installation has moved from Friday to Monday because the frame still needs sealing.
Our ferry leaves at 07:35 and takes 110 minutes. A bus from the opposite pier runs at 09:10 and 09:40. Explain the risk of planning for the first bus.
Suggest a way to distinguish a duplicate order from two intentional purchases without collecting new personal data.
Two books have the same title but different translators. Explain how you would cite them in a reading list.
Describe how to measure the volume of an irregular stone using a jar, water and a kitchen measuring cup.
A radio producer has 90 seconds for a local history story. Outline the opening and closing lines.
When is a median a better description of the time to answer a support call than an arithmetic mean?
Explain an eclipse from the viewpoint of someone watching Earth's shadow from the Moon.
List the information a courier needs to complete a pickup when the front office is closed.
Write a SQL query to find members who borrowed a book last year and have borrowed nothing this year. The loans table stores member_id and loan_date.
Which fields should be in a change log when an editor revises a published chart after finding a calculation error?
We have five performers, three evening slots and one rehearsal room. Describe a fair system for assigning rehearsal times.
Compare storing an old photograph on a shelf near a window with keeping it in an album.
Explain the difference between an accent and a dialect using a single English sentence.
Draft two interview questions for an architect who converted a disused railway station into a public library.
A garden has 6 rows of 14 plants. Every third plant needs a new stake. How many should we buy, allowing three spares?
Why might a jazz trio leave silence between two repeated phrases near the end of a song?
Write a short scene about a passenger finding an unsigned postcard inside a secondhand atlas.
Design a pencil-and-paper check that catches a transposed digit in an invoice total.
A store has both a physical shelf and an online catalogue. Outline what needs to happen when the last copy of a book is sold.
Explain what happens to the light from a street lamp when fog makes a halo around it.
A chart has nine categories and three years of values. Suggest a layout that lets a reader trace changes in a single category.
Write a release note for a photo app whose date filters now respect the user's local timezone.
What is the simplest way to test that a calendar export handles a meeting spanning midnight?
Translate this label into Spanish and French. Return the audio guide at the exit and collect your deposit.
A cafe had 95 visitors on a dry Saturday and 76 on a rainy Saturday. Describe the percentage change without assuming causation.
We need to explain why a package appears twice on a delivery report after being transferred to a different driver.
Compare reading a novel in serial instalments with reading it over one weekend.
An office moves three floors upstairs next month. Draft an announcement that includes where visitors should check in.
Explain what happens when someone presses undo after pasting several lines into a shared document.
How would you tell a neighbour that a parcel for them was left with you, without revealing the contents?
Give the reasoning behind the rule that a leap year divisible by 100 must also be divisible by 400.
A chess club wants new members to get time against players of different strengths. Suggest a rotation for eight people.
Describe the difference between a reflection and a rotation by imagining a paper arrow.
What question would you ask first if a mobile app only fails to sync when the screen is asleep?
Explain the role of a control group in a classroom study comparing two revision methods.
Write the opening paragraph of a field journal about mapping a river after a flood.
A bakery makes 24 rolls from 900 grams of flour. Explain how to scale the recipe for 40 rolls.
Suggest two ways a train station could make announcements easier to understand over background noise.
Describe how to compare two routes through a city where the fastest route has several staircases.
Give a Python generator that reads adjacent entries from a stream and returns their differences.
Explique en français comment reconnaître les saisons dans un paysage peint sans regarder le titre du tableau.
Un magasin ferme pour travaux pendant trois jours. Rédige un message court pour les clients qui attendent une commande.
Explica con un ejemplo por qué dos ciudades con la misma temperatura pueden tener sensaciones térmicas distintas.
Una clase prepara una exposición sobre la imprenta. Propón dos preguntas para el público.
Wie würdest du einem Kind erklären, weshalb die Sonne im Winter später aufgeht?
Für einen Lesekreis suchen wir eine faire Abstimmung über das nächste Buch. Beschreibe den Ablauf.
Un treno è in ritardo di venti minuti. Scrivi un breve avviso per chi deve cambiare a Bologna.
Como organizar uma pequena feira de livros usados para que os visitantes encontrem os títulos por tema?
用一个生活中的例子解释为什么水结成冰后体积会变大。
给第一次参观科技馆的学生写一段关于光和颜色的导览词。
駅で忘れ物をした友人に、問い合わせる時に伝えるべきことを説明してください。
사진 전시회에 처음 오는 관람객을 위한 짧은 안내문을 작성해 주세요.
اكتب وصفا قصيرا لمشهد افتتاح مكتبة صغيرة في حي قديم.
Как объяснить разницу между скоростью и ускорением на примере поезда?
बारिश के बाद इंद्रधनुष क्यों दिखाई देता है? किसी बच्चे को समझाइए।
Een school wil de bibliotheek langer openhouden. Welke gegevens heeft de directie nodig om een rooster te maken?""".splitlines()
    tasks = ("Identify an edge case and a test for it.", "Explain this function to a new maintainer.",
             "What assumptions do callers rely on?", "Trace a small input through this implementation.",
             "Describe its data dependencies.", "Suggest one concrete simplification and explain the tradeoff.",
             "Which property should a regression test preserve?", "Describe a misuse a caller should avoid.")
    pattern = r"(?m)^( *)(?:pub(?:\([^)\n]*\))? )?(?:async |unsafe )*fn (\w+)[\s\S]{300,1100}?\n\1\}$"
    blocks = {m[2]: m[0] for text in texts for m in re.finditer(pattern, text)}
    rng = random.Random(seed)
    for i, key in enumerate(rng.sample(sorted(blocks), sum(LEVELS) + 5 - len(items))):
        items.append(f"{tasks[i % len(tasks)]}\n\n{blocks[key]}")
    rng.shuffle(items)
    return items


class StreamError(ValueError):
    pass


def parse(lines, first_event=None, clock=time.perf_counter, model=None):
    content, reasoning, times = [], [], []
    usage = finish = visible = None
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        item = json.loads(data)
        if "error" in item:
            raise StreamError("server_error")
        if model is not None and item.get("model", model) != model:
            raise StreamError("model_mismatch")
        if item.get("usage") is not None:
            if usage is not None:
                raise StreamError("duplicate_usage")
            usage = item["usage"]
        for choice in item.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta", {})
            text = delta.get("content") or ""
            think = delta.get("reasoning_content") or ""
            if text or think:
                times.append(clock())
                if len(times) == 1 and first_event is not None:
                    first_event.set()
                if text and visible is None:
                    visible = times[-1]
                content.append(text)
                reasoning.append(think)
    else:
        raise StreamError("missing_done")
    if finish not in ("stop", "length") or not usage or not times:
        raise StreamError("incomplete_stream")
    count = usage["completion_tokens"]
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    details = usage["completion_tokens_details"]
    accepted = details.get("accepted_prediction_tokens", 0)
    rejected = details.get("rejected_prediction_tokens", 0)
    if (any(type(x) is not int for x in (count, prompt, cached, accepted, rejected))
            or count <= 0 or prompt <= 0 or not 0 <= cached <= prompt or min(accepted, rejected) < 0
            or usage.get("total_tokens", prompt+count) != prompt+count):
        raise StreamError("invalid_usage")
    text = "".join(content)
    span = times[-1] - times[0]
    return text, dict(first=times[0], last=times[-1], visible=visible, finish=finish,
                      answer=digest(text.encode()), reasoning=digest("".join(reasoning).encode()),
                      prompt_tokens=prompt, completion_tokens=count, cached=cached, hit_pct=cached*100/prompt,
                      reasoning_tokens=details.get("reasoning_tokens"), accepted=accepted, drafted=accepted+rejected,
                      decode_tps=(count-1)/span if span else None,
                      max_gap_ms=1000*max((b-a for a, b in zip(times, times[1:])), default=0))


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate_key")
    return dict(pairs)


def check(case, text, row):
    errors = []
    if not text.strip():
        errors.append("empty_content")
    if row["completion_tokens"] > case.limit:
        errors.append("over_budget")
    if case.cache != "warm" and row["cached"]:
        errors.append("cache_leak")
    if case.cache == "warm" and not row["cached"]:
        errors.append("cache_miss")
    if case.size is not None and row["prompt_tokens"] != case.size:
        errors.append("wrong_length")
    if case.exact is not None:
        row["contains_needle"] = case.exact in text
        if text.strip() != case.exact or row["finish"] != "stop":
            errors.append("wrong_answer")
    if case.fields:
        row["schema_valid"] = False
        try:
            result = json.loads(text, object_pairs_hook=unique)
            if (not isinstance(result, dict) or result.keys() != case.fields.keys()
                    or any(type(result[k]) is not type(v) for k, v in case.fields.items())):
                errors.append("schema_mismatch")
            else:
                row["schema_valid"] = row["finish"] == "stop"
                if result != case.fields:
                    errors.append("wrong_fields")
        except ValueError:
            errors.append("invalid_json")
        if row["finish"] != "stop":
            errors.append("incomplete_json")
    return errors


def agrees(direct, trial):
    return bool(direct and not direct["errors"] and not trial["errors"] and not direct["drafted"]
                and trial["drafted"] and all(direct[k] == trial[k] for k in
                    ("request", "answer", "reasoning", "finish", "prompt_tokens", "completion_tokens")))


def summary(rows):
    valid = [r for r in rows if not r["errors"]]
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    stats = dict(requests=len(rows), failed=len(rows)-len(valid), wall_s=wall,
                 truncated=sum(r.get("finish") == "length" for r in rows),
                 wire_tps=sum(r.get("completion_tokens", 0) for r in rows)/wall,
                 complete_tps=sum(r["completion_tokens"] for r in valid if r["finish"] == "stop")/wall,
                 max_gap_ms=max((r["max_gap_ms"] for r in rows if "max_gap_ms" in r), default=None))
    for key in ("ttft_ms", "visible_ms", "decode_tps", "hit_pct"):
        samples = sorted(r[key] for r in rows if r.get(key) is not None)
        if samples:
            stats[key+"_p50"] = statistics.median(samples)
            stats[key+"_p95"] = samples[math.ceil(.95*len(samples))-1]
    return stats


def waves(texts, enc, seed, groups, levels, contexts, book=None, needle_effort="medium"):
    def sized(text, **opts):
        size = enc.size(text, "low") if isinstance(enc, GemmaTokenizer) else len(enc.encode_ordinary(text))+overhead(enc, "low")
        return Case(text, size=size, **opts)

    if "single" in groups or "concurrency" in groups:
        items = prompts(texts, seed)
        if "single" in groups:
            yield "single", [sized(p) for p in items[:5]]
        offset = 5
        for c in LEVELS:
            if "concurrency" in groups and c in levels:
                yield f"concurrency.{c}", [sized(p) for p in items[offset:offset+c]]
            offset += c
    if "mixed" in groups or "needles" in groups:
        source = enc.encode_ordinary(book)
    if "mixed" in groups:
        pos = sum(context_grid(enc))
        if len(source) < pos + 8192:
            raise ValueError("source corpus too short for disjoint mixed workload")
        long = enc.decode(source[pos:pos+8192], errors="ignore")
        yield "mixed", [
            sized("Write a four-paragraph field guide to comparing tree bark in winter, giving examples.", limit=512),
            sized("Outline a half-day workshop on keeping oral histories, including a sample interview.", limit=512),
            sized("Give a concise technical overview of this source excerpt.\n\n" + long),
        ]
    if "cache" in groups:
        code = next(t for t in texts if t.startswith("qwen4-server/src/qwen4_tokenizer.rs\n"))
        prefix = enc.decode(enc.encode_ordinary(code)[:4096], errors="ignore")
        questions = ("What is the role of the byte level ranks?",
                     "Explain the newline splitting strategy.",
                     "How could a duplicate token ID affect decoding?",
                     "What happens to unassigned special tokens?",
                     "Is the fallback split safe on multi-byte characters?",
                     "Why are the special tokens sorted by length?",
                     "Propose a test for a file with malformed base64.",
                     "Which allocations would you measure during startup?")
        yield "cache", [sized(f"{prefix}\n\n{q}", cache="warm" if i else "cold")
                        for i, q in enumerate(questions)]
    if "json" in groups:
        yield "json", structured(seed)
    if "spec" in groups:
        yield "spec", [Case(text) for text in (
            "Write a Rust iterator that skips blank records and preserves line numbers.",
            "In three sentences, explain how a lighthouse marks a submerged reef at night.",
            "Une librairie solde un livre à 18 euros après une réduction de 25 %. Quel était le prix initial ?",
            "用简单的语言解释候鸟为什么会在不同的季节迁徙。",
            "We have 82 seats booked and 7 cancellations. Draft an update for the venue manager.",
        )]
    if "needles" in groups:
        offset = 0
        for size, depth in zip(context_grid(enc), DEPTHS):
            if size in contexts:
                yield f"needles.{size}", [needle(enc, source[offset:offset+size], size, seed, depth, needle_effort)]
            offset += size


def send(case, port, model, tenant, barrier=None, first_event=None):
    data = json.dumps(case.body(model), ensure_ascii=False).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if case.cache == "private":
        headers["X-Perence-ZDR"] = "true"
    else:
        headers["X-Perence-Tenant-Id"] = tenant
    row = dict(request=digest(data), target=case.size, limit=case.limit, effort=case.effort, cache=case.cache)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    if barrier is not None:
        barrier.wait()
    row["start_unix_ns"] = time.time_ns()
    row["start"] = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", data, headers)
        reply = conn.getresponse()
        if reply.status != 200:
            row["errors"] = [f"http_{reply.status}"]
        else:
            text, stats = parse(reply, first_event, model=model)
            row.update(stats)
            row["ttft_ms"] = (row["first"]-row["start"])*1000
            if row["visible"] is not None:
                row["visible_ms"] = (row["visible"]-row["start"])*1000
            row["errors"] = check(case, text, row)
    except StreamError as exc:
        row["errors"] = [str(exc)]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
        row["errors"] = [type(exc).__name__]
    finally:
        row["end"] = time.perf_counter()
        if first_event is not None:
            first_event.set()
        conn.close()
    return row


def run(label, cases, args, baseline):
    params = args.port, args.model, secrets.token_hex(12)
    if label == "mixed" or label.startswith("concurrency."):
        mixed = label == "mixed"
        peers = cases[:-1] if mixed else cases
        barrier = threading.Barrier(len(peers), timeout=30)
        events = [threading.Event() for _ in peers]
        with ThreadPoolExecutor(len(peers)) as pool:
            futures = [pool.submit(send, c, *params, barrier, e) for c, e in zip(peers, events)]
            if mixed:
                for event in events:
                    event.wait()
                long = send(cases[-1], *params)
            rows = [f.result() for f in futures]
        if mixed:
            for peer in rows:
                if not peer.get("first", math.inf) <= long["start"] < peer["last"]:
                    peer["errors"].append("no_overlap")
            rows.append(long)
    else:
        rows = [send(c, *params) for c in cases]
    if label == "spec":
        for row in rows:
            if row["errors"]:
                continue
            if args.reference:
                direct = baseline.get(row["request"], {})
                row["same_visible"] = direct.get("answer") == row["answer"]
                row["same_reasoning"] = direct.get("reasoning") == row["reasoning"]
                if not agrees(direct, row):
                    row["errors"].append("draft_mismatch" if direct else "missing_direct_reference")
            elif row["drafted"]:
                row["errors"].append("missing_direct_reference")
    stats = summary(rows)
    if label == "spec" and args.reference:
        stats["visible_matches"] = sum(r.get("same_visible", False) for r in rows)
        stats["reasoning_matches"] = sum(r.get("same_reasoning", False) for r in rows)
        stats["complete_matches"] = sum(not r["errors"] and r["finish"] == "stop" for r in rows)
    if label == "json":
        stats["schema_valid"] = sum(r.get("schema_valid", False) for r in rows)
    if label == "mixed":
        stats["peer_max_gap_ms"] = max((r["max_gap_ms"] for r in rows[:-1] if "max_gap_ms" in r), default=None)
    if label == "cache":
        stats["warm"] = summary(rows[1:])
    return dict(group=label, summary=stats, rows=rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18731)
    p.add_argument("--model", default="Qwen4-35B-A3B-INT8")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20270419)
    p.add_argument("--needle-effort", choices=("none", "low", "medium"), default="medium")
    p.add_argument("--budget", type=int, help="Override the token limit and require complete answers")
    p.add_argument("--reference", type=Path, help="Output of the direct server's --groups spec pass")
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--levels", nargs="+", type=int, choices=LEVELS, default=LEVELS)
    p.add_argument("--contexts", nargs="+", type=int, choices=(*CONTEXTS, 262016))
    args = p.parse_args(argv)
    if args.budget is not None and args.budget <= 0:
        p.error("the completion budget must be positive")
    texts, enc, baseline = [], None, {}
    if set(args.groups) - {"spec", "json"}:
        if args.tokenizer is None:
            p.error("--tokenizer is required for exact prompt lengths")
        texts = sources()
        enc = tokenizer(args.tokenizer)
    if args.contexts is None:
        args.contexts = context_grid(enc)
    elif not set(args.contexts) <= set(context_grid(enc)):
        p.error("unsupported context size for this model")
    book = archive(texts) if set(args.groups) & {"needles", "mixed"} else None
    if args.reference:
        for line in args.reference.read_text().splitlines():
            report = json.loads(line)
            if report.get("group") == "spec":
                baseline = {r["request"]: r for r in report["rows"]}
    failed = False
    with args.out.open("x") as out:
        manifest = dict(suite="natural", budget=args.budget, seed=args.seed, model=args.model, groups=args.groups, levels=args.levels,
                        contexts=args.contexts, needle_effort=args.needle_effort, depths=dict(zip(context_grid(enc), DEPTHS)), temperature=0., script=digest(Path(__file__).read_bytes()),
                        corpus=digest("\n\n".join(texts).encode()) if texts else None, source_files=len(texts),
                        archive=digest(book.encode()) if book else None, dedup_lines=WINDOW if book else None,
                        tokenizer=digest((args.tokenizer/("tokenizer.json" if isinstance(enc, GemmaTokenizer) else "tiktoken.model")).read_bytes()) if enc else None,
                        reference=digest(args.reference.read_bytes()) if args.reference else None)
        print(json.dumps(manifest), file=out, flush=True)
        for label, cases in waves(texts, enc, args.seed, args.groups, args.levels, args.contexts, book, args.needle_effort):
            if args.budget:
                for case in cases:
                    case.limit = args.budget
            result = run(label, cases, args, baseline)
            print(json.dumps(result), file=out, flush=True)
            print(label, json.dumps(result["summary"]), flush=True)
            stats = result["summary"]
            failed |= bool(stats["failed"] or (args.budget and stats["truncated"]))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
