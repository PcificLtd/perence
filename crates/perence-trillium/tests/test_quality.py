import pytest

from trillium.quality import Check, compare, samples, score, settings_key


def test_marking_needs_one_unambiguous_answer():
    q = Check("arc:1", "arc", "Which property?", "C", 16)
    assert score(q, " C.\n")
    assert score(q, "(c)")
    assert not score(q, "C or B")
    assert not score(q, "I think C.")
    math = Check("gsm:2", "gsm", "How many?", "1320", 384)
    assert score(math, "First 23. Next 535.\n#### 1,320")
    assert not score(math, "1,320 students. #### 535")
    assert not score(math, "#### 1320 or 535")
    assert not score(math, "#### 1320.5")
    assert (
        score(Check("writing:2", "writing", "Tell me something.", None, 256), "One.")
        is None
    )


def test_deterministic_sampling_is_not_first_n_or_with_replacement():
    order = samples(120, 80, "science")
    assert len(order) == len(set(order)) == 80 and min(order) >= 0 and max(order) < 120
    assert order != list(range(80))
    assert samples(120, 80, "science") == order
    assert samples(120, 80, "other") != order


def test_comparison_fails_closed_for_different_prompts_or_settings():
    a = Check("arc:1", "arc", "Read this", "A", 12)
    b = Check("arc:1", "arc", "Read that", "A", 12)
    k = settings_key(a, [10, 20])
    assert k != settings_key(a, [10, 21]) and k != settings_key(b, [10, 20])
    row = {"id": a.id, "kind": "arc", "key": k, "correct": True, "text": "A"}
    other = {**row, "text": "B", "correct": False}
    assert compare([row], [other])["arc"] == {
        "n": 1,
        "reference": 1,
        "trial": 0,
        "gained": 0,
        "lost": 1,
    }
    with pytest.raises(ValueError):
        compare([row], [{**other, "key": "invalid"}])
    with pytest.raises(ValueError):
        compare([row, row], [row, row])
    with pytest.raises(ValueError):
        compare([row], [])


def test_inference_quality_streams_every_case_once_without_prompt_leakage(tmp_path):
    import json

    import numpy as np

    from trillium.layout import Layout
    from trillium.quality import run_cases

    prompts = [[2, 3], [4, 5], [6, 7, 8, 9, 10, 11, 12, 13]]
    pending = []
    for i, ids in enumerate(prompts):
        q = Check(str(i), "arc", "Answer", "C", 4)
        pending.append({"check": vars(q), "key": settings_key(q, ids), "tokens": ids})

    class Device:
        layout = Layout(1024, 1024)

        def run(self, batch):
            scores = np.zeros((len(batch.outputs), 128), "f")
            for i, j in enumerate(batch.outputs):
                assert list(j.prompt) in prompts
                scores[i, 106 if j.generated else 98] = 1
            return scores

    class Tokenizer:
        def decode(self, tokens, skip_special_tokens):
            assert tokens == [98]
            return "C"

    p = tmp_path / "run.jsonl"
    run_cases(Device(), Tokenizer(), pending, p, 4, 2)
    results = [json.loads(line) for line in p.read_text().splitlines()]
    assert len(results) == 3 and all(row["correct"] for row in results)
    assert {row["key"] for row in results} == {row["key"] for row in pending}
    assert all(row["completion_tokens"] == 1 for row in results)


def test_full_split_scoring_uses_all_official_items_once_in_source_order():
    assert list(samples(13, 5, "science", all_items=True)) == list(range(13))
    assert len(samples(13, 5, "science")) == 5
