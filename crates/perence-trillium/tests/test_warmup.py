import pytest

from trillium.layout import Layout


def test_shape_plan_limits_memory_and_covers_every_page():
    from trillium.warmup import shapes

    cfg = Layout(3072, 8192, compact=True, context=262144)
    ops = list(shapes(cfg, 512, 6))
    assert len(ops) == len(set(ops))
    assert ("block", False, 8, 1, 1024, False) in ops
    assert ("block", True, 8, 8, 4096, True) in ops
    assert ("block", True, 32, 32, 8192, True) in ops
    assert ("block", False, 128, 128, 3072, False) in ops
    assert ("paged", True, 512, 512, 8192, False) in ops
    assert not any(
        x[4] > 8192 or x[2] > 512 or not x[1] and x[0] == "paged" for x in ops
    )
    base = list(shapes(Layout(1024, 4096), 128, 0))
    assert not any(x[0] == "paged" or x[5] for x in base)
    assert ("block", True, 256, 256, 4096, False) in shapes(Layout(1024, 4096), 129, 0)


def test_precompile_is_shape_only_and_preserves_live_cache(tmp_path):
    import jax
    from test_model import small_engine

    from trillium.warmup import lower

    e = small_engine(tmp_path)
    for task in [
        ("block", True, 8, 1, 128, False),
        ("block", False, 32, 32, 128, True),
        ("paged", True, 128, 128, 128, False),
    ]:
        for p in lower(e, task):
            assert p.compile().memory_analysis() is not None
    assert all(not a.is_deleted() for a in jax.tree.leaves((e.weights, e.cache)))


def test_compile_only_requires_persistent_cache_before_loading(monkeypatch):
    from types import SimpleNamespace

    import jax

    from trillium import server
    from trillium.server import main

    monkeypatch.setattr(
        server, "load_engine", lambda *a: pytest.fail("cannot load without cache")
    )
    monkeypatch.setattr(
        server, "startup", lambda *a: pytest.fail("cannot start while compiling")
    )
    prior = jax.config.jax_compilation_cache_dir
    jax.config.update("jax_compilation_cache_dir", None)
    try:
        with pytest.raises(ValueError, match="JAX_COMPILATION_CACHE_DIR"):
            main(SimpleNamespace(compile_only=True))
    finally:
        jax.config.update("jax_compilation_cache_dir", prior)


def test_precompile_includes_each_draft_size(tmp_path):
    import jax
    from test_assistant import create_fixture
    from test_weights import SMALL, make_source

    from trillium.assistant import load_assistant
    from trillium.model import Engine
    from trillium.warmup import warmup
    from trillium.weights import load, pack

    model = tmp_path / "model"
    model.mkdir()
    make_source(model)
    draft = tmp_path / "draft"
    draft.mkdir()
    create_fixture(draft)
    pack(model, tmp_path / "packed", SMALL, with_head=True)
    engine = Engine(
        load(tmp_path / "packed", SMALL, put=jax.device_put, compact=True),
        Layout(128, 128, model=SMALL, compact=True),
        "mixed",
        load_assistant(draft, SMALL),
    )
    events = []
    warmup(engine, 128, 6, 2, lambda **event: events.append(event))
    actual = {tuple(e["shape"]) for e in events}
    assert actual.issuperset(
        {
            ("draft", 1, 6),
            ("draft", 4, 6),
            ("draft", 8, 3),
            ("draft", 16, 3),
            ("draft", 32, 1),
        }
    )
    assert len(actual) == len(events)
    assert all(max(e["scratch"]) >= 0 for e in events)


def test_prepare_warms_short_and_full_proposals_without_duplicates():
    from trillium.warmup import draft_shapes

    full = list(draft_shapes(Layout(3072, 8192, compact=True), 6))
    assert len(full) == len(set(full)) == 22
    assert ("draft", 8, 5) in full
    assert ("draft_short", 8, 4) in full
    assert ("draft", 16, 6) in full
    assert ("draft_short", 16, 5) in full
    assert ("draft", 16, 4) in full
    assert ("draft_short", 32, 2) in full
    assert ("draft_short", 1, 6) in full
    assert ("draft", 4, 6) in full
    assert not list(draft_shapes(Layout(3072, 8192), 0))


def test_compilation_plan_covers_partial_transfers_rejected_drafts_and_output():
    from trillium.warmup import shapes

    layout = Layout(3072, 8192, compact=True, context=8192 + 4096 + 128)
    ops = list(shapes(layout, 512, 6))
    assert len(set(ops)) == len(ops)
    assert ("spill", True, 32, 32, 4096, True) in ops
    assert ("spill", True, 32, 32, 128, True) in ops
    assert ("spill", True, 32, 0, 4096, False) in ops
    assert ("spill", True, 512, 0, 4096, False) in ops
    assert ("spill", True, 64, 64, 4096, True) in ops
    assert ("block", False, 64, 64, 3072, True) in ops
    assert ("head", False, 64, 64, 0, False) in ops
    assert not any(op[0] == "spill" and op[2] > 64 and op[5] for op in ops)
    assert ("head", False, 512, 1, 0, False) in ops
    assert ("head", False, 8, 8, 0, False) in ops
    assert ("head", False, 128, 32, 0, False) in ops
    assert not any(op[0] == "head" and op[2] < op[3] for op in ops)


@pytest.mark.parametrize("cache", ["bf16", "fp8"])
def test_spilled_kernel_accepts_tentative_page_rows(tmp_path, cache):
    from test_model import small_engine

    from trillium.warmup import lower

    e = small_engine(tmp_path, cache)
    for task in [
        ("spill", True, 32, 32, 128, True),
        ("spill", True, 8, 0, 128, False),
        ("head", False, 128, 8, 0, False),
    ]:
        for code in lower(e, task):
            assert code.compile().memory_analysis() is not None


def test_records_are_written_on_the_caller_thread(monkeypatch):
    import threading
    from types import SimpleNamespace

    import trillium.warmup as prime

    ident = threading.get_ident()

    def record(**_):
        assert threading.get_ident() == ident

    monkeypatch.setattr(prime, "lower", lambda engine, step: [])
    prime.warmup(SimpleNamespace(layout=Layout(128, 128)), 128, 0, 3, record)


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
def test_streaming_history_never_invalidates_prebuilt_programs(
    tmp_path, monkeypatch, precision
):
    import jax
    import numpy as np
    from test_weights import SMALL, make_source

    from trillium import model
    from trillium.schedule import Scheduler
    from trillium.warmup import lower
    from trillium.weights import load, pack

    make_source(tmp_path)
    pack(tmp_path, tmp_path / "packed", SMALL, with_head=True)
    layout = Layout(128, 128, precision, SMALL, compact=True, context=512)
    weights = load(tmp_path / "packed", SMALL, put=jax.device_put, compact=True)
    engine = model.Engine(weights, layout, "mixed")
    ops = [
        ("block", False, 8, 8, 128, True),
        ("paged", True, 8, 8, 128, True),
        ("spill", True, 8, 8, 128, True),
        ("head", False, 8, 8, 0, False),
    ]
    programs = [x.as_text() for op in ops for x in lower(engine, op)]
    queue = Scheduler(layout, 128, 4, draft=4)
    job = queue.submit([17] * 129, 24)
    initial = queue.plan()
    assert not initial.outputs
    engine.run(initial)
    queue.commit(initial, [])
    b = queue.plan()
    engine.run(b)
    queue.commit(b, [32])
    job.hidden = np.ones(32)
    seen = []

    def observe(fn):
        def call(*args, **kwargs):
            seen.append(fn.lower(*args, **kwargs).as_text())
            return fn(*args, **kwargs)

        return call

    for name in ("paged_start", "accumulate", "paged_end", "propose"):
        monkeypatch.setattr(model, name, observe(getattr(model, name)))
    engine.blocks[False, True] = observe(engine.blocks[False, True])
    for _ in range(2):
        b = queue.plan()
        assert b.lookahead == 4

        def fill(step=b.step):
            step.tokens[1:5] = [33, 34, 35, 36]

        engine.forward(b.step, fill_draft=fill)
        queue.commit(b, [(33,)])
    assert len(seen) == 10
    assert [t.split(" attributes")[0] for t in seen if t not in programs] == []


def test_opt_in_preload_runs_before_the_port_opens(monkeypatch):
    from types import SimpleNamespace

    from trillium import server, warmup

    events = []
    engine = SimpleNamespace(layout=Layout(1024, 4096))
    options = SimpleNamespace(
        compile_only=False,
        preload=True,
        workers=6,
        assistant="draft",
        draft=6,
        chunk=128,
        prefill=512,
        queue=32,
        concurrency=32,
        local_cache=False,
        realtime=False,
        port=8000,
    )

    def boot(_):
        events.append("load")
        return engine, object()

    def build(e, prefill, depth, workers, log):
        assert e is engine
        events.append((prefill, depth, workers))

    monkeypatch.setattr(server, "startup", boot)
    monkeypatch.setattr(warmup, "warmup", build)
    monkeypatch.setattr(server.web, "run_app", lambda *a, **kw: events.append("open"))
    monkeypatch.setattr(server, "telemetry", dict)
    server.main(options)
    assert events == ["load", (512, 6, 6), "open"]
    options.preload = False
    events.clear()
    server.main(options)
    assert events == ["load", "open"]


def test_large_host_gathers_are_scaled_on_device_before_traffic():
    from trillium.warmup import shapes

    def rows(compact, draft):
        return {
            n
            for kind, _, n, *_ in shapes(
                Layout(3072, 8192, compact=compact), 512, draft
            )
            if kind == "embed"
        }

    assert rows(True, 6) == {64, 128, 256, 384, 512}
    assert rows(True, 0) == {128, 256, 384, 512}
    assert not rows(False, 0)


def test_packed_history_preload_only_for_eligible_sizes(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import jax
    import jax.numpy as jnp

    from trillium import warmup
    from trillium.pages import Cache

    layout = Layout(3072, 8192, compact=True, context=262144)
    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    data = jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn, sharding=sharding)
    scales = jax.ShapeDtypeStruct((8, 8192), jnp.bfloat16, sharding=sharding)
    engine = SimpleNamespace(
        layout=layout,
        cache=[None, Cache(data, scales)],
        weights=SimpleNamespace(layers=[None, None]),
        mode="pallas",
    )
    for name in ("accumulate", "advance"):
        monkeypatch.setattr(warmup, name, MagicMock(), raising=False)

    def compile_count(rows, n):
        return len(warmup.lower(engine, ("spill", True, rows, 0, n, False)))

    assert compile_count(1024, 4096) == 4
    assert compile_count(512, 4096) == 1
    assert compile_count(1024, 1024) == 1
    engine.mode = "mixed"
    assert compile_count(1024, 4096) == 1
    assert warmup.advance.lower.call_count == 1
    state, query, page = warmup.advance.lower.call_args.args
    assert state.shape == (4, 8192, 768)
    assert query.shape == (4, 1024, 8, 512)
    assert page.data.shape == (4096, 4096)


def test_private_history_relocation_is_precompiled_for_both_pools(tmp_path):
    from test_model import small_engine

    from trillium.warmup import lower, shapes

    model = small_engine(tmp_path, "fp8")
    ops = [op for op in shapes(model.layout, 128, False) if op[0] == "relocate"]
    assert [op[1] for op in ops] == [False, True]
    for op in ops:
        assert lower(model, op)[0].compile().memory_analysis()


def test_relocation_uses_same_device_placement_during_serving_and_preload(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import numpy as np
    from test_model import small_engine

    from trillium import model

    engine = small_engine(tmp_path)
    seen = []

    def transfer(cache, order):
        seen.append(order.committed)
        assert order.sharding == cache.data.sharding
        return cache

    batch = SimpleNamespace(
        moves=(np.arange(128, dtype="i"),) * 2, lookahead=0, patches=[], step=None
    )
    monkeypatch.setattr(model, "relocate", transfer)
    monkeypatch.setattr(engine, "forward", lambda *args: None)
    engine.run(batch)
    assert seen == [True, True]
