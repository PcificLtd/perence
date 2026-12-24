import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trillium.model import attention


@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 3e-6), (jnp.bfloat16, 0.009)])
def test_online_attention_matches_dense_across_pages_and_empty_rows(dtype, tol):
    from trillium.pages import attend, join, normalize

    rng = np.random.default_rng(7007)
    q, k, v = [
        jnp.asarray(rng.normal(size=s), dtype)
        for s in [(7, 8, 128), (310, 2, 128), (310, 2, 128)]
    ]
    mask = rng.random((7, 310)) > 0.5
    mask[0, :] = False
    mask[1, :130] = False
    mask[2, 128:] = False
    mask[3] = False
    mask[3, [0, 128, 256]] = True
    mask = jnp.asarray(mask)
    ref = attention(q, k, v, mask)
    pages = [
        attend(q, k[i : i + 128], v[i : i + 128], mask[:, i : i + 128])
        for i in range(0, 310, 128)
    ]
    for result in [join(join(*pages[:2]), pages[2]), join(pages[0], join(*pages[1:]))]:
        out = normalize(result, dtype)
        assert out.shape == q.shape and out.dtype == dtype
        np.testing.assert_array_equal(out[0], 0)
        assert jnp.isfinite(out).all()
        np.testing.assert_allclose(
            np.asarray(out, "f"), np.asarray(ref, "f"), atol=tol, rtol=tol
        )


def test_online_attention_merge_remains_finite_with_distant_log_scales():
    from trillium.pages import attend, join, normalize

    q = jnp.ones((1, 4, 128), jnp.bfloat16)
    one = jnp.ones((256, 2, 128), jnp.bfloat16)
    mask = jnp.ones((1, 256), bool)
    first = attend(q, one * 10, one * 6, mask)
    second = attend(q, one * -10, one * 7, mask)
    out = jax.jit(normalize, static_argnums=(1,))(join(first, second), q.dtype)
    np.testing.assert_array_equal(out, 6)


@pytest.mark.parametrize("dtype", ["fp8", "bf16"])
def test_bounded_host_pages_match_large_device_cache_through_rollover(tmp_path, dtype):
    from test_model import request
    from test_weights import SMALL, make_source

    from trillium.layout import Layout
    from trillium.model import Engine
    from trillium.schedule import Scheduler, greedy
    from trillium.weights import load, pack

    make_source(tmp_path)
    pack(tmp_path, tmp_path / "packed", SMALL)
    weights = jax.device_put(load(tmp_path / "packed", SMALL))
    original = Engine(weights, Layout(128, 512, dtype, SMALL), "mixed")
    layout = Layout(128, 128, dtype, SMALL, context=512)
    small = Engine(weights, layout, "mixed")
    assert layout.required_bytes == Layout(128, 128, dtype, SMALL).required_bytes
    assert (
        layout.required_bytes + layout.host_cache_bytes
        == original.layout.required_bytes
    )
    rng = np.random.default_rng(9942)
    ids = rng.integers(2, 128, 389).tolist()
    step = request(0, ids, 128, 512)._replace(select=np.asarray([len(ids) - 1], "i"))
    gold = original.forward(step)
    sched = Scheduler(layout, 32, 4)
    first = sched.submit(ids, 2, scope="a")
    while sched:
        batch = sched.plan()
        out = small.run(batch)
        if first in batch.outputs and not first.generated:
            np.testing.assert_allclose(out[0], gold[0], atol=0.004, rtol=0.004)
        sched.commit(batch, [77] * len(batch.outputs))
    assert first.generated == [77, 77]
    assert all(c.data.shape[0] == 128 for c in small.cache)
    second = sched.submit([*ids, 77, 66], 1, scope="a")
    b = sched.plan()
    assert second.cached == 390
    new = request(0, [*ids, 77, 66], 128, 512)._replace(select=np.asarray([390], "i"))
    expected = original.forward(new)
    out = small.run(b)
    np.testing.assert_allclose(out, expected, atol=0.004, rtol=0.004)
    sched.commit(b, greedy(out, 1))
    assert second.reason
    with pytest.raises(ValueError):
        sched.submit([7] * 512, 2)


def test_spilled_cache_isolated_across_interleaved_users(tmp_path):
    from test_model import request
    from test_weights import SMALL, make_source

    from trillium.layout import Layout
    from trillium.model import Engine
    from trillium.schedule import Scheduler
    from trillium.weights import load, pack

    make_source(tmp_path)
    pack(tmp_path, tmp_path / "packed", SMALL)
    weights = jax.device_put(load(tmp_path / "packed", SMALL))
    ref = Engine(weights, Layout(128, 512, "fp8", SMALL), "mixed")
    layout = Layout(128, 128, "fp8", SMALL, context=512)
    engine = Engine(weights, layout, "mixed")
    sched = Scheduler(layout, 64, 4)
    rng = np.random.default_rng(2454)
    prompts = [rng.integers(2, 128, n).tolist() for n in (87, 200, 150)]
    expected = [ref.forward(request(0, x, 128, 512))[-1] for x in prompts]
    jobs = [sched.submit(x, 4) for x in prompts]
    visited = set()
    while sched:
        batch = sched.plan()
        out = engine.run(batch)
        for i, j in enumerate(batch.outputs):
            if not j.generated:
                np.testing.assert_allclose(
                    out[i], expected[jobs.index(j)], atol=0.004, rtol=0.004
                )
                visited.add(j)
        sched.commit(batch, [11] * len(batch.outputs))
    assert visited == set(jobs)


@pytest.mark.parametrize("context", [0, 127, 129, 262272])
def test_bad_spill_capacities_fail_before_loading(context):
    from trillium.layout import Layout

    with pytest.raises(ValueError):
        Layout(1024, 1024, context=context)


def test_unused_long_context_does_not_construct_float8_objects_for_every_slot(
    monkeypatch,
):
    from trillium import pages
    from trillium.layout import Layout

    original = np.zeros

    def checked(shape, dtype):
        assert np.issubdtype(dtype, np.unsignedinteger)
        return original(shape, dtype)

    monkeypatch.setattr(pages.np, "zeros", checked)
    layout = Layout(1024, 1024, context=1152)
    archive = pages.Archive(layout)
    assert not archive.pages
    page = archive.empty(0)
    assert 10 * (page.data.nbytes + page.scale.nbytes) == layout.host_cache_bytes
    assert page.data.dtype == jnp.float8_e4m3fn
    assert not np.any(page.data)


@pytest.mark.parametrize(
    "rows,resident",
    [
        (1, False),
        (32, False),
        (128, False),
        (512, False),
        (512, True),
        (1024, False),
    ],
)
def test_page_dispatch_avoids_out_of_memory_on_wide_resident_step(
    monkeypatch, rows, resident
):
    from trillium import pages

    def fused_call(q, data, scale, current, allowed, **options):
        assert options["partial"]
        assert (current is not None) == resident
        return "fused"

    monkeypatch.setattr(pages, "flash", fused_call)
    monkeypatch.setattr(pages, "attend", lambda *args: "dense")
    q = jnp.zeros((rows, 2, 128), jnp.bfloat16)
    cache = pages.Cache(jnp.zeros((128, 256), q.dtype), None)
    current = q if resident else None
    allowed = jnp.ones((rows, 128 + (rows if resident else 0)), bool)
    actual = pages.page_attention(q, cache, current, allowed, "pallas")
    assert actual == "fused"
    assert pages.page_attention(q, cache, current, allowed, "mixed") == "dense"


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
def test_immutable_pages_are_pinned_once_and_released_when_unowned(precision):
    from trillium.layout import Layout
    from trillium.model import History
    from trillium.pages import Archive, Cache

    a = Archive(Layout(1024, 128, precision, context=512), pinned=True)
    assert not a.pages
    users = np.full(512, -1, "i")
    slots = np.arange(128, 280, dtype="i")

    def prepare(write):
        return a.split(
            History(users, np.arange(512, dtype="i"), write), np.array([7], "i")
        )

    def encoded(rows, value):
        data = jnp.full(
            (rows, 4096),
            value,
            jnp.float8_e4m3fn if precision == "fp8" else jnp.bfloat16,
        )
        scale = jnp.full((8, rows), 0.25, jnp.bfloat16) if precision == "fp8" else None
        return Cache(data, scale)

    segments, updates = prepare(slots)
    assert not segments
    a.store(5, updates, encoded(len(slots), 2))
    users[slots] = 7
    segments, _ = prepare(np.array([1], "i"))
    assert len(segments) == 2
    result = a.read(5, segments[0])
    pinned = a.pages[0][5]
    assert pinned.data.sharding.memory_kind == "pinned_host"
    assert result.data.sharding.memory_kind == "device"
    assert a.read(5, segments[0]).data.shape == (128, 4096)
    assert a.pages[0][5] is pinned
    np.testing.assert_array_equal(result.data, 2)
    np.testing.assert_array_equal(a.read(5, segments[1]).data[:24], 2)
    assert isinstance(a.pages[128][5].data, np.ndarray)
    users[132] = -1
    segments, updates = prepare(np.array([132], "i"))
    a.store(5, updates, encoded(1, 5))
    users[132] = 7
    result = a.read(5, prepare(np.array([0], "i"))[0][0])
    np.testing.assert_array_equal(result.data[4], 5)
    np.testing.assert_array_equal(result.data[5], 2)
    np.testing.assert_array_equal(pinned.data[4], 2)
    if precision == "fp8":
        np.testing.assert_array_equal(result.scale, 0.25)
    users[slots] = 17
    prepare(np.array([0], "i"))
    assert len(a.pages) == 2
    users[slots] = -1
    prepare(np.array([0], "i"))
    assert not a.pages


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
def test_transactional_spill_across_page_boundaries_matches_direct_tentative_and_rollback(
    tmp_path, precision
):
    from test_weights import SMALL, make_source

    from trillium.layout import Layout
    from trillium.model import Engine
    from trillium.schedule import Scheduler
    from trillium.weights import load, pack

    make_source(tmp_path)
    pack(tmp_path, tmp_path / "packed", SMALL)
    weights = jax.device_put(load(tmp_path / "packed", SMALL))
    layout = Layout(128, 128, precision, SMALL, context=512)
    rng = np.random.default_rng(165)
    prompt = rng.integers(2, 128, 126).tolist()
    tokens = rng.integers(3, 49, 149).tolist()

    def start(depth):
        engine = Engine(weights, layout, "mixed")
        q = Scheduler(layout, 128, 1, draft=depth)
        j = q.submit(prompt, len(tokens))
        b = q.plan()
        engine.run(b)
        q.commit(b, [tokens[0]])
        j.hidden = np.ones(SMALL.hidden, jnp.bfloat16)
        return engine, q, j

    direct, normal, real = start(0)
    trial, spec, job = start(6)
    reference = []
    while len(real.generated) < len(tokens):
        b = normal.plan()
        reference.append(np.asarray(direct.run(b))[0])
        normal.commit(b, [tokens[len(real.generated)]])
    transitions = []
    while len(job.generated) <= len(tokens) - 7:
        b = spec.plan()
        assert b.lookahead == 6
        offset = len(job.generated) - 1

        def fill(b=b, offset=offset):
            b.step.tokens[1:7] = tokens[offset + 1 : offset + 7]

        prediction = np.asarray(trial.forward(b.step, fill_draft=fill))
        np.testing.assert_allclose(
            prediction[:7], reference[offset : offset + 7], atol=0.003, rtol=0.003
        )
        length = 3 if offset < 5 else 7
        transitions.append((job.cursor - 1, (job.cursor - 1) // 128))
        spec.commit(b, [tuple(tokens[offset + 1 : offset + 1 + length])])
        assert spec.full.used == job.cursor
        assert not np.any(spec.full.owners[job.cursor :] >= 0)
    assert {n for _, n in transitions} == {0, 1, 2}


def test_draft_reads_only_resident_owners_when_pages_are_spilled(monkeypatch):
    from types import SimpleNamespace

    from test_weights import SMALL

    from trillium.assistant import Assistant
    from trillium.layout import Layout
    from trillium.model import new_cache
    from trillium.schedule import Scheduler

    layout = Layout(128, 128, model=SMALL, compact=True, context=512)
    q = Scheduler(layout, 256, 1, draft=3)
    job = q.submit([7] * 170, 30)
    b = q.plan()
    q.commit(b, [24])
    job.hidden = np.ones(SMALL.hidden, jnp.bfloat16)
    b = q.plan()
    assert b.lookahead == 3
    engine = SimpleNamespace(
        layout=layout,
        cache=[new_cache(layout, full) for full in (False, True)],
        weights=SimpleNamespace(projection=True),
    )

    def draft(ids, hidden, positions, cache, masks, weights, table, *, model, count):
        assert masks[1].shape == (1, 128) and np.all(masks[1])
        assert masks[0].shape == (1, 128) and masks[0].sum() == SMALL.window
        return np.array([[26, 27, 28]], "i")

    monkeypatch.setattr("trillium.assistant.draft", draft)
    fill = Assistant(None, None, None, None, None).expand(engine, b)
    assert b.step.tokens[:4].tolist() == [24, 0, 0, 0]
    fill()
    assert b.step.tokens[:4].tolist() == [24, 26, 27, 28]


@pytest.mark.parametrize(
    "cache,rows,budget",
    [
        ("fp8", 8, 16),
        ("bf16", 8, 8),
        ("fp8", 512, 16),
        ("bf16", 384, 8),
        ("fp8", 1024, 4),
        ("bf16", 1024, 2),
    ],
)
def test_transfer_depth_reserves_scratch_and_accounts_for_cache_width(
    cache, rows, budget
):
    from trillium.layout import Layout
    from trillium.pages import Archive

    archive = Archive(
        Layout(3072, 8192, cache, compact=True, context=262144), pinned=False
    )
    assert archive.transfer_depth(rows) == budget
    data = archive.empty(0)
    sizes = data.data.nbytes + (data.scale.nbytes if data.scale is not None else 0)
    assert budget * sizes <= (260 if rows <= 512 else 65) * 1024**2


def test_previous_page_remains_waitable_after_attention_state_is_reused():
    from trillium.flash import Partial
    from trillium.pages import Cache, accumulate, normalize

    x = jnp.zeros((2, 4), jnp.float32)
    q = jnp.ones((2, 4, 16), jnp.bfloat16)
    state = Partial(x - 1e30, x, jnp.zeros(q.shape, jnp.float32))
    page = Cache(jnp.ones((128, 32), jnp.bfloat16), None)
    args = (
        q,
        page,
        jnp.zeros(2, jnp.int32),
        jnp.arange(2) + 128,
        jnp.zeros(128, jnp.int32),
        jnp.arange(128),
    )
    state, marker = accumulate(state, *args, mode="xla")
    state, _ = accumulate(state, *args, mode="xla")
    marker.block_until_ready()
    assert marker.shape == () and float(marker) == 16
    np.testing.assert_array_equal(normalize(state, jnp.bfloat16), q)


@pytest.mark.parametrize(
    "n,live", [(64, 0), (64, 51), (128, 128), (512, 490), (1024, 1024)]
)
def test_aliased_fp8_updates_preserve_other_pages_and_every_bit(n, live):
    from trillium.pages import page_map, update_pages

    rng = np.random.default_rng(8377)
    rows = 1152
    a = rng.integers(0, 256, (rows, 128), dtype="u1").view(jnp.float8_e4m3fn)
    b = rng.integers(0, 256, (n, 128), dtype="u1").view(jnp.float8_e4m3fn)
    ids = np.full(n, rows, dtype=np.int32)
    order = rng.choice(n, live, replace=False)
    ids[order] = rng.choice(rows, live, replace=False)
    plan = page_map(ids, rows)
    np.testing.assert_array_equal(plan[1 : 1 + plan[0]], np.unique(ids[order] // 32))
    f = jax.jit(lambda x, i, y, z: update_pages(x, i, y, z, interpret=True))
    out = f(jnp.array(a), jnp.array(ids), jnp.array(b), jnp.array(plan))
    a[ids[order]] = b[order]
    np.testing.assert_array_equal(np.asarray(out).view("u1"), a.view("u1"))
    ops = jax.make_jaxpr(update_pages)(
        out, jnp.asarray(ids), jnp.array(b), jnp.array(plan)
    ).jaxpr.eqns
    assert not any(
        eq.primitive.name == "bitcast_convert_type"
        and eq.invars[0].aval.shape == a.shape
        for eq in ops
    )


def test_page_plan_rejects_two_writers_to_the_same_live_slot():
    from trillium.pages import page_map

    with pytest.raises(ValueError):
        page_map(np.array([17, 129, 17, 256, 256], "i"), 256)


def test_cache_writes_schedule_only_supported_device_shapes():
    from trillium.pages import plan_size

    for n in (8, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024):
        assert plan_size("pallas", "fp8", n, 3072) == min(96, n) + 1
        assert plan_size("pallas", "bf16", n, 3072) == 0
        assert plan_size("xla", "fp8", n, 3072) == 0
    for n in (1, 112, 1152):
        assert plan_size("pallas", "fp8", n, 3072) == 0


def test_grouped_cache_updates_match_data_and_scales_including_offloaded_rows(
    monkeypatch,
):
    from trillium import model
    from trillium.pages import Cache, PageWrite, page_map, update_pages

    rng = np.random.default_rng(2477)
    cache = Cache(
        jnp.zeros((256, 1024), jnp.float8_e4m3fn), jnp.zeros((8, 256), jnp.bfloat16)
    )
    slots = rng.choice(384, 64, replace=False).astype("i")
    k, v = jnp.asarray(rng.normal(size=(2, 64, 4, 128)), jnp.bfloat16)
    ref = model.update_cache(cache, slots, k, v)
    planned = PageWrite(slots, page_map(slots, 256))
    calls = []

    def patch(*args):
        calls.append(1)
        return update_pages(*args, interpret=True)

    monkeypatch.setattr(model, "update_pages", patch)
    result = model.update_cache(cache, planned, k, v)
    assert calls == [1]
    for before, after in zip(
        jax.tree.leaves(ref), jax.tree.leaves(result), strict=True
    ):
        np.testing.assert_array_equal(before, after)


def test_skip_only_pages_visible_to_every_active_query():
    from itertools import product

    from trillium.pages import whole

    rng = np.random.default_rng(5461)
    for a in product([-1, 0, 1], repeat=2):
        for b in product([-1, 0, 1], repeat=3):
            ids = np.array(a)
            old = np.array(b)
            for _ in range(8):
                where = rng.integers(0, 6, 2)
                previous = rng.integers(0, 6, 3)
                target = (
                    (ids[:, None] >= 0)
                    & (ids[:, None] == old[None, :])
                    & (where[:, None] > previous[None, :])
                )
                assert whole(ids, where, old, previous) == target.all()


def test_full_pages_stop_before_the_first_mixed_or_current_page():
    from trillium.layout import Layout
    from trillium.model import History
    from trillium.pages import Archive

    size = 4096
    ids = np.full(11 * size, 2, np.int32)
    positions = np.arange(len(ids), dtype=np.int32)
    h = History(ids, positions, np.empty(0, np.int32))
    archive = Archive(Layout(3072, size, compact=True, context=len(ids)), pinned=False)
    q = np.full(1024, 2, np.int32)
    where = np.arange(len(q), dtype=np.int32) + len(ids)

    def eligibility():
        pages, _ = archive.split(h, q, positions=where)
        return [p.owners is None for p in pages]

    short = History(ids[: 8 * size], positions[: 8 * size], h.write)
    assert all(
        p.owners is not None for p in archive.split(short, q, positions=where)[0]
    )
    assert eligibility() == [True] * 10
    ids[9 * size + 7] = 3
    assert eligibility() == [True] * 8 + [False] * 2
    ids[9 * size + 7] = 2
    ids[2 * size + 7] = 3
    assert eligibility() == [False] * 10
    ids[2 * size + 7] = 2
    positions[size] = where[0]
    assert eligibility() == [False] * 10
    positions[size] = size
    q[0] = -1
    assert eligibility() == [False] * 10
    assert all(p.owners is not None for p in archive.split(h, q)[0])


@pytest.mark.parametrize("fp8", [True, False])
def test_packed_history_matches_online_merge_for_every_page(fp8):
    from trillium.flash import flash, pack_history, unpack_history
    from trillium.kernels import activated
    from trillium.pages import Cache, join

    rng = np.random.default_rng(10924)
    q = jnp.asarray(rng.normal(size=(256, 16, 128)) * 0.35, jnp.bfloat16)

    def page():
        kv = jnp.asarray(rng.normal(size=(256, 4, 128)) * 0.25, jnp.bfloat16)
        if fp8:
            x, s = activated(kv)
            return Cache(x.reshape(256, -1), s.T.astype(jnp.bfloat16))
        return Cache(kv.reshape(256, -1), None)

    active = jnp.array(rng.random((256, 256)) > 0.78)
    ref = flash(q, *page(), None, active, block=128, interpret=True, partial=True)
    state, query = pack_history(ref, q, 2)
    for _ in range(3):
        kv = page()
        ref = join(
            ref,
            flash(
                q,
                *kv,
                None,
                jnp.ones_like(active),
                block=128,
                interpret=True,
                partial=True,
            ),
        )
        state = flash(query, *kv, None, None, block=128, interpret=True, carry=state)
        for a, b in zip(unpack_history(state, 16), ref, strict=True):
            np.testing.assert_allclose(
                np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-6
            )
