import jax
import jax.numpy as jnp
import ml_dtypes as md
import numpy as np
from test_model import request
from test_weights import SMALL, make_source

from trillium.layout import Layout
from trillium.model import Engine, embed, logits
from trillium.output import Ranking, propose, rescore
from trillium.schedule import greedy
from trillium.server import shortlist
from trillium.weights import load, pack, quantize


def test_new_head_preserves_input_embedding_and_explicit_byte_count(tmp_path):
    data = make_source(tmp_path)
    pack(tmp_path, tmp_path / "packed", SMALL, with_head=True)
    model = load(
        tmp_path / "packed", SMALL, verify=True, put=jax.device_put, compact=True
    )
    assert isinstance(model.embedding, np.ndarray)
    assert model.embedding.dtype == md.bfloat16
    np.testing.assert_array_equal(model.embedding, data["embed_tokens.weight"])
    assert model.projection.data.dtype == jnp.float8_e4m3fn
    large = Layout(4096, 12288, compact=True)
    expected = large.model.embedding_bytes // 2 - 4 * large.model.vocab
    assert Layout(4096, 12288).required_bytes - large.required_bytes == expected
    assert large.check(33546042880) > 200000000
    engine = Engine(model, Layout(128, 128, "fp8", SMALL, compact=True), "mixed")
    ids = np.arange(25, dtype="i")
    ref = embed(ids, jnp.asarray(model.embedding))
    np.testing.assert_array_equal(engine.embeddings(ids), ref)
    step = request(0, [8, 9, 10], 128, 128)
    out = engine.forward(step)
    assert isinstance(out, Ranking)
    resident = load(tmp_path / "packed", SMALL, put=jax.device_put)
    other = Engine(resident, Layout(128, 128, "fp8", SMALL), "mixed")
    expected = other.forward(step)
    assert greedy(out, 3) == greedy(expected, 3)
    top, ids = shortlist(out)
    ref_top, ref_ids = shortlist(expected)
    np.testing.assert_allclose(top, ref_top, atol=0.00001)
    np.testing.assert_array_equal(ids, ref_ids)


def test_rescoring_uses_original_rows_and_respects_global_token_ids():
    rng = np.random.default_rng(1171)
    embedding = rng.standard_normal((512, 128)).astype(md.bfloat16)
    hidden = jnp.asarray(rng.standard_normal((7, 128)), jnp.bfloat16)
    norm = jnp.asarray(rng.standard_normal(128), jnp.float32)
    select = jnp.array([6, 0, 4])
    x, idx = propose(hidden, select, norm, quantize(embedding), count=128, mode="xla")
    exact = logits(hidden, select, norm, jnp.asarray(embedding))
    ranking = rescore(x, idx, embedding[np.array(idx)])
    assert ranking.scores.shape == (3, 128)
    np.testing.assert_allclose(
        ranking.scores,
        np.take_along_axis(np.asarray(exact), np.asarray(idx), axis=-1),
        atol=2.0e-5,
    )
    assert greedy(ranking, 3) == greedy(exact, 3)
    s, ids = shortlist(ranking)
    ref_s, ref_ids = shortlist(exact)
    np.testing.assert_allclose(s, ref_s, atol=2.0e-5)
    np.testing.assert_array_equal(ids, ref_ids)


def test_ranking_remaps_greedy_ids():
    x = Ranking(
        jnp.array([[3.0, 4.0, 9.0], [4.0, 1.0, 2.0]]),
        jnp.array([[8, 17, 501], [993, 76, 19]]),
    )
    assert greedy(x, 2) == [501, 993]


def test_host_rescoring_original_bf16_rows_and_invalid_input(tmp_path):
    import subprocess
    from pathlib import Path

    import pytest

    from trillium.output import HostHead

    lib = tmp_path / "ranking.so"
    src = Path(__file__).resolve().parent.parent / "ranking.c"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(src),
            "-o",
            str(lib),
        ],
        check=True,
    )
    rng = np.random.default_rng(9127)
    for d in (29, 128, 5376):
        vectors = np.asarray(rng.normal(size=(1024, d)) * 0.01, md.bfloat16)
        x = np.asarray(rng.normal(size=(8, d)), md.bfloat16)
        ids = rng.integers(0, len(vectors), size=(8, 128), dtype=np.int32)
        score = HostHead(vectors, lib)
        result = score(x, ids)
        ref = rescore(jnp.asarray(x), jnp.asarray(ids), vectors[ids])
        np.testing.assert_array_equal(result.ids, ref.ids)
        np.testing.assert_allclose(result.scores, ref.scores, atol=0.00001)
        assert greedy(result, len(x)) == greedy(ref, len(x))
        narrower = score(x[::-1], ids[::-1, ::16])
        np.testing.assert_allclose(
            narrower.scores, result.scores[::-1, ::16], atol=0.00001
        )
        for width in (1, 7, 8, 9, 15, 16, 17):
            pick = ids[:, :width].copy()
            pick[:, -1] = pick[:, 0]
            scores = score(x, pick)
            np.testing.assert_array_equal(scores.scores[:, 0], scores.scores[:, -1])
            np.testing.assert_array_equal(
                scores.scores[:, :-1], result.scores[:, : width - 1]
            )
            pick[-1, -1] = len(vectors)
            with pytest.raises(ValueError):
                score(x, pick)
        with pytest.raises(ValueError):
            score(x, ids[:, :0])
        with pytest.raises(ValueError):
            score(x[:2], ids)
        with pytest.raises(ValueError):
            score(x[:, 1:], ids)
        with pytest.raises(ValueError):
            score(x, ids - 1024)
        with pytest.raises(ValueError):
            score(x, ids + 1024)
        with pytest.raises(ValueError):
            HostHead(vectors[:, ::-1], lib)


def test_host_ranking_tie_break_and_nonfinite_match_device():
    import pytest

    scores = np.array([[2, 3, 3, 3], [1, 1, 0, 0]], "f")
    ids = np.array([[4, 66, 22, 50], [50, 33, 11, 15]], "i")
    assert greedy(Ranking(scores, ids), 2) == [22, 33]
    scores[1, 1] = np.nan
    with pytest.raises(FloatingPointError):
        greedy(Ranking(scores, ids), 2)
    assert greedy(Ranking(scores, ids), 1) == [22]


def test_partitioned_token_ranking_preserves_ties_and_clusters():
    from trillium.output import partitioned_ids

    rng = np.random.default_rng(20261224)
    scores = rng.standard_normal((32, 32768), dtype="f")
    spread = scores.copy()
    spread[:, :128] = np.arange(128) + 1000
    samples = [spread, scores.copy()]
    scores[0, :] = 0
    scores[1, ::256] = np.arange(128) * 40
    scores[2, [123, 2231]] = 901
    scores[3, ::3] = -np.inf
    samples.append(scores)
    run = jax.jit(lambda x: partitioned_ids(x, 128))
    for data in samples:
        result = run(data)
        np.testing.assert_array_equal(result, jax.lax.top_k(data, 128)[1])


def test_large_compact_input_scales_only_the_gathered_rows():
    rng = np.random.default_rng(8490)
    table = rng.normal(size=(192, 5376)).astype(md.bfloat16)
    tokens = rng.integers(0, 192, size=128, dtype="i")
    rows = table[tokens]
    expected = rows * np.asarray(np.sqrt(5376), dtype=md.bfloat16)
    actual = embed(None, jax.device_put(rows))
    np.testing.assert_array_equal(np.asarray(actual).view("u2"), expected.view("u2"))
    np.testing.assert_array_equal(actual, embed(tokens, jax.device_put(table)))


def test_batched_candidates_never_sort_the_full_vocabulary():
    from trillium.output import partitioned_ids

    for n in (8, 32, 64):
        shape = jax.ShapeDtypeStruct((n, 262144), jnp.float32)
        stages = jax.jit(lambda x: partitioned_ids(x, 128)).lower(shape).as_text()
        sorts = [line for line in stages.splitlines() if "top_k" in line]
        assert sorts
        assert all(f"<{n}x262144xf32>" not in line for line in sorts)


def test_equal_scores_on_boundary_choose_earliest_token_even_across_blocks():
    from trillium.output import partitioned_ids

    x = np.zeros((4, 32768), np.float32)
    for i, step in enumerate((31, 64, 127, 255)):
        x[i, ::step] = 1
        x[i, -100:] = 2
        x[i, -1] = 3
    np.testing.assert_array_equal(
        partitioned_ids(jnp.asarray(x), 128),
        jax.lax.top_k(jnp.asarray(x), 128)[1],
    )
