import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def suite():
    path = (
        Path(__file__).resolve().parents[3]
        / "experiments/runs/exp-046_stage3_h2h_gb10/stage3_h2h_suite.py"
    )
    spec = importlib.util.spec_from_file_location("stage3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_corpus_variants_have_stable_repeat_ids_and_missing_inputs_do_not_fall_back(
    suite,
):
    before = suite.make_text_approx_tokens(128, "demo")
    assert "Clause 0" in before
    suite.CORPUS = {
        "ttft-128-r2": "The first merchant reached Liverpool.",
        "mixed": "A route through the town.",
    }
    assert (
        suite.make_text_approx_tokens(128, "ttft-128-r2")
        == "The first merchant reached Liverpool."
    )
    assert suite.prompt("mixed", "fallback") == "A route through the town."
    with pytest.raises(KeyError):
        suite.make_text_approx_tokens(128, "unknown")


def test_original_stage3_prompts_when_no_variant_selected(suite):
    assert suite.prompt("a", "Original question.") == "Original question."
    assert suite.CORPUS is None
