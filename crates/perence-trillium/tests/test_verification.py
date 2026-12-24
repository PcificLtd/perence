import jax.numpy as jnp
import numpy as np
import pytest
from test_weights import SMALL

from trillium.layout import Layout
from trillium.schedule import Scheduler


def ready(s, prompts, limit=30):
    jobs = [s.submit(p, limit) for p in prompts]
    first = s.plan()
    assert first.outputs == jobs and not first.lookahead
    s.commit(first, [20] * len(jobs))
    for j in jobs:
        j.hidden = np.ones(s.layout.model.hidden, dtype=jnp.bfloat16)
    return jobs


def scheduler(**kwargs):
    return Scheduler(Layout(128, 256, model=SMALL), 64, 8, draft=4, **kwargs)


def test_verify_rolls_back_tentative_pages_and_preserves_local_window():
    s = scheduler()
    a, b = ready(s, [list(range(3, 24)), [9, 11]])
    b1 = s.plan()
    assert b1.lookahead == 4 and b1.outputs == [a, b]
    assert b1.step.owners[:10].tolist() == [a.id] * 5 + [b.id] * 5
    assert b1.step.tokens[:10:5].tolist() == [20, 20]
    assert b1.step.positions[:10].tolist() == list(range(21, 26)) + list(range(2, 7))
    assert b1.step.select[:10].tolist() == list(range(10))
    s.commit(b1, [(23,), (41, 42, 43, 44, 45)])
    assert a.cursor == 22 and a.generated == [20, 23]
    assert b.cursor == 7 and b.generated == [20, 41, 42, 43, 44, 45]
    assert (a.accepted, a.rejected, b.accepted, b.rejected) == (0, 4, 4, 0)
    assert sorted(s.local.positions[s.local.owners == a.id]) == list(range(6, 22))
    assert sorted(s.full.positions[s.full.owners == a.id]) == list(range(22))
    b2 = s.plan()
    assert b2.lookahead == 4
    assert b2.step.tokens[:10:5].tolist() == [23, 45]
    s.cancel(a)
    s.commit(b2, [(66,), (40, 41, 106)])
    assert a.reason == "cancelled" and a.generated == [20, 23]
    assert b.reason == "stop" and b.generated[-2:] == [40, 41]
    assert (b.accepted, b.rejected) == (6, 2)
    assert not s and s.local.used == s.full.used == 0


def test_no_proposals_during_prefill_or_for_the_last_output():
    s = scheduler()
    (a,) = ready(s, [[3, 4, 5]], limit=7)
    visitor = s.submit([8, 18, 27, 16], 1)
    batch = s.plan()
    assert not batch.lookahead
    s.commit(batch, [10, 11])
    assert visitor.reason == "length"
    b = s.plan()
    assert b.lookahead == 4
    s.commit(b, [(6, 7, 8)])
    b = s.plan()
    assert b.lookahead == 4
    with pytest.raises(ValueError, match="invalid verification"):
        s.commit(b, [(18, 19, 20)])
    s.commit(b, [(18,)])
    b = s.plan()
    assert not b.lookahead
    s.commit(b, [19])
    assert a.reason == "length" and a.generated == [20, 10, 6, 7, 8, 18, 19]


def test_draft_falls_back_without_room_for_rollback_but_can_verify_host_pages():
    s = Scheduler(Layout(128, 128, model=SMALL, context=512), 128, 8, draft=4)
    jobs = ready(s, [list(range(2, 18)) for _ in range(8)])
    batch = s.plan()
    assert not batch.lookahead
    s.commit(batch, [5] * len(jobs))
    for a in jobs[1:]:
        s.cancel(a)
    for _ in range(120):
        if not s:
            break
        b = s.plan()
        s.commit(b, [(6,)] if b.lookahead else [6])
    assert not s
    s = Scheduler(Layout(128, 128, model=SMALL, context=512), 256, 1, draft=4)
    ready(s, [[17] * 130])
    assert s.plan().lookahead == 4


@pytest.mark.parametrize("depth", [-1, 8])
def test_bad_draft_depth_fails_before_work(depth):
    with pytest.raises(ValueError, match="draft"):
        Scheduler(Layout(128, 256, model=SMALL), 64, 8, draft=depth)


@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
def test_verifier_matches_one_step_attention_for_each_prefix(dtype):
    from trillium.kernels import activated
    from trillium.model import History, cached_attention, mask, verified_history
    from trillium.pages import Cache

    rng = np.random.default_rng(412)

    def rand(shape):
        return jnp.asarray(rng.standard_normal(shape) * 0.32, jnp.bfloat16)

    q, k, v = [rand(shape) for shape in ((8, 4, 128), (8, 2, 128), (8, 2, 128))]
    all_kv = rand((128, 4, 128))
    if dtype == "fp8":
        packed, scale = activated(all_kv)
        cache = Cache(packed.reshape(128, -1), scale.T.astype(q.dtype))
    else:
        cache = Cache(all_kv.reshape(128, -1), None)
    users = np.full(128, -1, "i")
    users[:20] = 4
    users[20:40] = 7
    slots = np.array([47, 55, 70, 48, 41, 44, 61, 128], "i")
    ids = np.array([4, 4, 4, 4, 7, 7, 7, -1], "i")
    positions = np.array([20, 21, 22, 23, 20, 21, 22, 0], "i")
    images = np.full(8, -1, "i")
    old = History(users.copy(), np.arange(128, dtype="i") % 20, slots)
    post = verified_history(old, ids, positions)
    assert not np.any(old.owners[40:] >= 0)
    allowed = mask(ids, positions, images, post, 16, verify=True)
    assert np.flatnonzero(allowed[2][128:]).tolist() == [2]
    assert allowed[2, 47] and allowed[2, 55] and not allowed[2, 70]
    assert not allowed[7].any()
    block, _ = cached_attention(
        q, k, v, cache, slots, allowed, fused=True, interpret=True, verify=True
    )
    for i in range(7):
        rows = slice(i, i + 1)
        one = mask(ids[rows], positions[rows], images[rows], old, 16)
        expected, cache = cached_attention(
            q[rows],
            k[rows],
            v[rows],
            cache,
            slots[rows],
            one,
            fused=True,
            interpret=True,
        )
        np.testing.assert_array_equal(expected[0], block[i])
        old.owners[slots[i]] = ids[i]
        old.positions[slots[i]] = positions[i]


def test_sampling_draws_only_until_first_disagreement_or_stop():
    from types import SimpleNamespace

    from trillium.schedule import Sampling
    from trillium.server import Ticket, choose

    s = scheduler()
    jobs = ready(s, [[2, 3], [2, 6]])
    b = s.plan()
    b.step.tokens[1:5] = [4, 5, 6, 7]
    b.step.tokens[6:10] = [8, 106, 11, 12]
    rng1 = np.random.default_rng(180)
    rng2 = np.random.default_rng(180)

    def ticket(rng):
        return Ticket(SimpleNamespace(sampling=Sampling(0.2, 0.95)), rng, None)

    logits = np.full((32, 128), -88, "f")
    logits[np.arange(10), [4, 5, 88, 7, 63, 8, 106, 11, 12, 61]] = 20
    logits[10:, 3] = 20
    selected = choose(logits, b, [ticket(rng1), ticket(rng2)])
    assert selected == [(4, 5, 88), (8, 106)]
    for rng, n in ((rng1, 3), (rng2, 2)):
        expected = np.random.default_rng(180)
        expected.random(n)
        assert rng.random() == expected.random()
    s.commit(b, selected)
    assert jobs[0].generated == [20, 4, 5, 88]
    assert jobs[1].generated == [20, 8]


def test_assisted_engine_and_direct_return_same_tokens_and_stop(tmp_path):
    from types import SimpleNamespace

    import jax
    from test_assistant import create_fixture
    from test_weights import make_source

    from trillium.assistant import load_assistant
    from trillium.model import Engine
    from trillium.schedule import Sampling
    from trillium.server import Ticket, execute, usage
    from trillium.weights import load, pack

    target = tmp_path / "target"
    target.mkdir()
    make_source(target)
    fixture = tmp_path / "assistant"
    fixture.mkdir()
    create_fixture(fixture)
    assistant = load_assistant(fixture, SMALL)
    pack(target, tmp_path / "packed", SMALL, with_head=True)
    weights = load(tmp_path / "packed", SMALL, put=jax.device_put, compact=True)
    layout = Layout(128, 256, model=SMALL, compact=True)

    def run(depth):
        engine = Engine(
            weights, layout, "mixed", assistant=assistant if depth else None
        )
        s = Scheduler(layout, 64, 8, draft=depth)
        jobs = [s.submit(p, 19) for p in ([4, 6, 10], [11, 14, 24, 13, 21, 18])]
        tickets = {
            j: Ticket(
                SimpleNamespace(sampling=Sampling()), np.random.default_rng(863), None
            )
            for j in jobs
        }
        while s:
            b = s.plan()
            tokens = execute(engine, b, [tickets[j] for j in b.outputs])
            if b.lookahead:
                assert np.any(b.step.tokens[1:5] > 0)
            s.commit(b, tokens)
        return jobs

    direct = run(0)
    accelerated = run(4)
    for a, b in zip(direct, accelerated, strict=True):
        assert (a.generated, a.reason) == (b.generated, b.reason)
        assert b.accepted + b.rejected > 0
        report = usage(b, 0)["completion_tokens_details"]
        assert (
            report["accepted_prediction_tokens"] == b.accepted
            and report["rejected_prediction_tokens"] == b.rejected
        )


class PerfectGuesser:
    layout = Layout(1024, 1024, compact=True)
    assistant = True

    def run(self, batch):
        from trillium.model import Evaluated

        outputs = np.full((len(batch.step.select), 128), -30, "f")
        if batch.lookahead:
            batch.step.tokens[1:4] = [36, 37, 38]
            outputs[np.arange(4), [36, 37, 38, 106]] = 12
        else:
            outputs[:, 35] = 12
        return Evaluated(outputs, np.zeros((len(outputs), 32), jnp.bfloat16))


def test_assisted_server_streams_each_verified_piece_before_stop():
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer
    from test_server import Renderer, body, consume

    from trillium.server import Service, application

    async def run():
        service = Service(PerfectGuesser(), Renderer(), draft=3)
        async with TestClient(
            TestServer(application(service), handler_cancellation=True)
        ) as client:
            r = await client.post(
                "/v1/chat/completions",
                json=body(stream=True, stream_options={"include_usage": True}),
            )
            chunks = await consume(r)
            assert [
                c["delta"]["content"]
                for x in chunks
                for c in x["choices"]
                if "content" in c["delta"]
            ] == list("BCDE")
            assert (
                chunks[-1]["usage"]["completion_tokens_details"][
                    "accepted_prediction_tokens"
                ]
                == 3
            )
            assert chunks[-1]["usage"]["completion_tokens"] == 4
            assert service.steps == 2

    asyncio.run(run())


def test_assisted_quality_uses_the_same_verification_loop(tmp_path):
    import json

    from trillium.quality import Check, run_cases, settings_key

    class Tokenizer:
        def decode(self, tokens, skip_special_tokens):
            assert tokens == [35, 36, 37, 38]
            return "B"

    ids = [3, 4, 5]
    case = Check("a", "arc", "Answer", "B", 20)
    data = [{"check": vars(case), "key": settings_key(case, ids), "tokens": ids}]
    out = tmp_path / "results.jsonl"
    run_cases(PerfectGuesser(), Tokenizer(), data, out, 64, 1, draft=3)
    result = json.loads(out.read_text())
    assert result["correct"] and result["completion_tokens"] == 4
    assert result["accepted"] == 3 and result["rejected"] == 0


def test_assistant_capacity_reserves_working_space_before_upload():
    from trillium.assistant import check_capacity

    chip = 33546042880
    with pytest.raises(ValueError, match="compact"):
        check_capacity(Layout(1024, 1024), chip)
    with pytest.raises(MemoryError):
        check_capacity(Layout(4096, 8192, compact=True), chip)
    assert check_capacity(Layout(2048, 8192, compact=True), chip) > 600000000


@pytest.mark.parametrize(
    "n,depth,width",
    [
        (1, 6, 1),
        (2, 6, 4),
        (3, 6, 4),
        (4, 6, 4),
        (5, 5, 8),
        (6, 4, 8),
        (7, 3, 8),
        (8, 3, 8),
        (9, 6, 16),
        (10, 5, 16),
        (11, 4, 16),
        (12, 4, 16),
        (13, 3, 16),
        (16, 3, 16),
        (17, 2, 32),
        (21, 2, 32),
        (22, 1, 32),
        (28, 1, 32),
        (32, 1, 32),
        (33, 0, 0),
    ],
)
def test_assistant_keeps_all_verified_rows_in_one_tile(n, depth, width, monkeypatch):
    from types import SimpleNamespace

    from trillium.assistant import Assistant

    s = Scheduler(Layout(3072, 8192, model=SMALL), 128, 64, draft=6)
    jobs = ready(s, [[3, 4]] * n)
    batch = s.plan()
    assert batch.lookahead == depth
    if depth == 0:
        return
    assert len(batch.step.tokens) == (64 if n > 8 else 32 if n > 1 else 8)

    def proposals(ids, hidden, positions, cache, masks, *args, model, count):
        assert count == depth
        assert ids.shape == positions.shape == (width,)
        assert hidden.shape == (width, SMALL.hidden)
        for mask in masks:
            assert mask.shape == (width, 1024)
            assert np.all(mask[:n].sum(axis=1) == 2)
            assert not np.any(mask[n:])
        return np.arange(width * depth, dtype="i").reshape(width, depth)

    monkeypatch.setattr("trillium.assistant.draft", proposals)
    engine = SimpleNamespace(
        layout=s.layout, cache=(None, None), weights=SimpleNamespace(projection=None)
    )
    fill = Assistant.expand(None, engine, batch)
    assert np.all(batch.step.tokens[: n * (depth + 1)].reshape(n, -1)[:, 1:] == 0)
    fill()
    tokens = batch.step.tokens
    live = n * (depth + 1)
    grid = tokens[:live].reshape(n, depth + 1)
    np.testing.assert_array_equal(grid[:, 0], np.full(n, 20))
    np.testing.assert_array_equal(grid[:, 1:], np.arange(n * depth).reshape(n, depth))
    assert not np.any(tokens[live:])
    s.commit(batch, [(7,)] * n)
    assert all(j.generated == [20, 7] for j in jobs)


def test_distant_active_slot_disables_cross_attention_trimming(monkeypatch):
    from types import SimpleNamespace

    from trillium.assistant import Assistant

    s = Scheduler(Layout(3072, 8192, model=SMALL), 128, 32, draft=6)
    (j,) = ready(s, [[3, 4]])
    batch = s.plan()
    batch.step.full.owners[2048] = j.id

    def proposals(ids, hidden, positions, cache, masks, *args, model, count):
        assert masks[0].shape == (1, 3072)
        assert masks[1].shape == (1, 8192)
        assert masks[1][0, 2048]
        return np.ones((1, count), dtype="i")

    monkeypatch.setattr("trillium.assistant.draft", proposals)
    engine = SimpleNamespace(
        layout=s.layout, cache=(None, None), weights=SimpleNamespace(projection=None)
    )
    Assistant.expand(None, engine, batch)


def test_both_attention_masks_are_submitted_before_draft_readback(
    tmp_path, monkeypatch
):
    from test_model import small_engine

    from trillium import model

    engine = small_engine(tmp_path)
    sched = Scheduler(engine.layout, 64, 8, draft=4)
    ready(sched, [[7, 12, 14, 9]])
    batch = sched.plan()
    calls = []
    prepare = model.prepare
    embeddings = engine.embeddings

    def traced(*args, **kwargs):
        calls.append(kwargs["full"])
        return prepare(*args, **kwargs)

    def readback():
        assert calls == [False, True]
        calls.append("ready")
        batch.step.tokens[1:5] = [11, 12, 13, 14]

    def embed(ids):
        assert calls[-1] == "ready"
        assert ids[:5].tolist() == [20, 11, 12, 13, 14]
        calls.append("embedded")
        return embeddings(ids)

    monkeypatch.setattr(model, "prepare", traced)
    monkeypatch.setattr(engine, "embeddings", embed)
    engine.forward(batch.step, fill_draft=readback)
    assert calls == [False, True, "ready", "embedded"]


def test_nearby_limit_only_ends_its_own_verification_and_sampling():
    from types import SimpleNamespace

    from trillium.schedule import Sampling
    from trillium.server import Ticket, choose

    s = scheduler()
    jobs = ready(s, [[3, 4], [5, 6]])
    jobs[0].limit = 2
    b = s.plan()
    assert b.lookahead == 4
    b.step.tokens[1:5] = [7, 8, 9, 10]
    b.step.tokens[6:10] = [21, 22, 23, 24]
    logits = np.full((len(b.step.select), 128), -100, "f")
    logits[np.arange(10), [7, 8, 9, 10, 11, 21, 22, 23, 24, 25]] = 20
    tickets = [
        Ticket(
            SimpleNamespace(sampling=Sampling(0.2, 0.9)),
            np.random.default_rng(26),
            None,
        )
        for _ in jobs
    ]
    outcome = choose(logits, b, tickets)
    assert outcome == [(7,), (21, 22, 23, 24, 25)]
    reference = np.random.default_rng(26)
    reference.random()
    assert tickets[0].rng.random() == reference.random()
    with pytest.raises(ValueError, match="verification"):
        s.commit(b, [(7, 8), outcome[1]])
    s.commit(b, outcome)
    assert jobs[0].reason == "length" and jobs[0].generated == [20, 7]
    assert jobs[1].generated == [20, 21, 22, 23, 24, 25]
    assert not np.any(s.local.owners == jobs[0].id)
    assert not np.any(s.full.owners == jobs[0].id)
    assert s.plan().lookahead == 4
