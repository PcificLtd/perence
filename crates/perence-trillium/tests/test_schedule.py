import numpy as np
import pytest
from test_model import request, small_engine
from test_weights import SMALL

from trillium.layout import Layout
from trillium.schedule import Image, Sampling, Scheduler, greedy, sample


def scheduler(chunk=32, concurrency=8):
    return Scheduler(Layout(128, 128, model=SMALL), chunk, concurrency)


def finish(s):
    for _ in range(256):
        if not s:
            return
        batch = s.plan()
        s.commit(batch, [10] * len(batch.outputs))
    pytest.fail("request starvation")


def test_prefill_yields_to_every_decode_and_slots_advance_once():
    s = scheduler(8)
    a = s.submit([2, 3], 4)
    batch = s.plan()
    assert batch.outputs == [a] and batch.step.select[0] == 1
    assert np.all(batch.step.local.owners == -1)
    assert batch.step.local.write[2:].tolist() == [128] * (len(batch.step.tokens) - 2)
    s.commit(batch, [7])
    b = s.submit(list(range(20, 50)), 3)
    for idx in range(3):
        batch = s.plan()
        step = batch.step
        assert batch.outputs == [a] and step.tokens[0] == [7, 9, 9][idx]
        assert step.positions[0] == 2 + idx
        assert np.count_nonzero(step.owners == b.id) == 7
        assert np.count_nonzero(step.local.owners == a.id) == 2 + idx
        s.commit(batch, [9])
    assert a.reason == "length" and a.generated == [7, 9, 9, 9]
    finish(s)
    assert b.reason == "length"
    assert np.all(s.local.owners == -1) and np.all(s.full.owners == -1)


def test_reclaim_disconnect_during_step_and_waiting():
    s = scheduler(concurrency=1)
    a = s.submit([3, 4], 4, scope="private")
    b = s.submit([2, 3], 5)
    c = s.submit([6, 7], 1)
    batch = s.plan()
    s.cancel(b)
    s.cancel(a)
    s.cancel(a)
    s.commit(batch, [54])
    assert not a.generated and a.reason == b.reason == "cancelled"
    assert not s.parked
    assert not np.any(s.local.owners == a.id)
    batch = s.plan()
    assert batch.outputs == [c]
    s.commit(batch, [106])
    assert not s and c.reason == "stop" and not c.generated


def test_prefix_reuse_exact_divergent_scoped_and_disabled():
    s = scheduler()
    a = s.submit([2, 3, 4, 5], 3, scope="one")
    finish(s)
    assert a.id in s.parked
    b = s.submit([2, 3, 4, 5], 2, scope="two")
    finish(s)
    assert b.cached == 0
    c = s.submit([2, 3, 4, 5], 1)
    finish(s)
    assert c.cached == 0 and c.id not in s.parked
    d = s.submit([2, 3, 4, 5], 1, scope="one")
    batch = s.plan()
    assert d.cached == 3
    np.testing.assert_array_equal(
        batch.step.full.positions[batch.step.full.owners == d.id], [0, 1, 2]
    )
    assert batch.step.tokens[0] == 5 and batch.step.positions[0] == 3
    s.commit(batch, [106])
    e = s.submit([2, 3, 27], 1, scope="one")
    finish(s)
    assert e.cached == 2


def test_no_partial_history_when_sliding_window_has_overwritten_prefix():
    s = scheduler(16)
    a = s.submit(range(2, 42), 3, scope="x")
    finish(s)
    assert np.count_nonzero(s.local.owners == a.id) == SMALL.window
    b = s.submit(range(2, 40), 1, scope="x")
    finish(s)
    assert b.cached == 0
    c = s.submit([*range(2, 40), 31, 32], 1, scope="x")
    finish(s)
    assert c.cached == 38


def test_pressure_replays_only_unfinished_history_and_preserves_order():
    s = scheduler(64)
    jobs = [s.submit(range(2, 43), 31, scope="a") for _ in range(5)]
    finish(s)
    assert s.preemptions > 0
    for job in jobs:
        assert job.generated == [10] * 31 and job.reason == "length"
    assert len(s.parked) <= 2


def test_image_span_not_split_between_steps():
    s = scheduler(8)
    rows = np.ones((6, SMALL.hidden), "f")
    a = s.submit(range(20), 2, scope="one", images=(Image(4, rows),))
    first = s.plan()
    assert not first.outputs and np.count_nonzero(first.step.owners >= 0) == 4
    assert not first.patches
    s.commit(first, [])
    second = s.plan()
    assert second.step.images[:6].tolist() == [0] * 6
    assert second.patches[0][0] == 0
    np.testing.assert_array_equal(second.patches[0][1], rows)
    s.commit(second, [])
    finish(s)
    assert a.id not in s.parked


def test_over_capacity_bad_token_and_bad_images_fail_before_execution():
    s = scheduler()
    for prompt, count in (([], 1), ([0], 0), ([-1], 1), ([128], 1), ([0] * 128, 2)):
        with pytest.raises(ValueError):
            s.submit(prompt, count)
    with pytest.raises(ValueError):
        s.submit(range(8), 2, images=(Image(6, np.ones((6, 32))),))
    with pytest.raises(ValueError):
        s.submit(range(8), 2, images=(Image(0, np.ones((6, 10))),))
    assert not s


def test_scheduled_chunks_match_single_prompt_across_rollover(tmp_path):
    engine = small_engine(tmp_path, "fp8")
    s = scheduler(8)
    ids = list(range(2, 39))
    ref = np.array(engine.forward(request(0, ids, 128, 128)))[-1]
    a = s.submit(ids, 1)
    s.submit([7, 8, 9], 2)
    while s:
        batch = s.plan()
        logits = engine.forward(batch.step)
        if a in batch.outputs:
            np.testing.assert_allclose(
                logits[batch.outputs.index(a)], ref, atol=0.002, rtol=0.002
            )
        tokens = greedy(logits, len(batch.outputs))
        s.commit(batch, tokens)
    assert a.generated == [int(ref.argmax())]


def test_sampler_reproducible_nucleus_and_nonfinite_rejected():
    values = np.array([10.0, 9.0, 3.0, 0.0])
    indices = np.array([22, 55, 14, 7])
    assert sample(values, indices, Sampling(0, 1), np.random.default_rng()) == 22
    assert all(
        sample(values, indices, Sampling(1, 0.5), np.random.default_rng(i)) == 22
        for i in range(20)
    )

    def draws():
        r = np.random.default_rng(314)
        return [sample(values, indices, Sampling(1, 0.95), r) for _ in range(70)]

    assert draws() == draws() and set(draws()) == {22, 55}
    with pytest.raises(ValueError):
        Sampling(-1, 1)
    with pytest.raises(ValueError):
        Sampling(1, 0)
    with pytest.raises(FloatingPointError):
        greedy(np.array([[np.nan, 2]]), 1)


def test_admission_leaves_room_for_active_replies_and_still_batches_short_ones():
    s = Scheduler(Layout(1024, 2048), 128, 16)
    jobs = [s.submit(range(2, 122), 80) for _ in range(8)]
    peak = 0
    while s:
        b = s.plan()
        peak = max(peak, len(b.outputs))
        s.commit(b, [106 if len(j.generated) == 25 else 99 for j in b.outputs])
    assert peak >= 5 and s.preemptions == 0
    assert all(j.generated == [99] * 25 for j in jobs)


def test_extended_history_snapshot_stays_small_until_spill_and_shrinks_after_cancel():
    s = Scheduler(Layout(128, 128, model=SMALL, context=4096), 128, 8)
    a = s.submit([11] * 385, 2)
    for expected in (128, 128, 256, 384):
        b = s.plan()
        assert len(b.step.full.owners) == expected
        assert (b.step.full.write[b.step.owners < 0] == 4096).all()
        s.commit(b, [8] * len(b.outputs))
    s.cancel(a)
    s.submit([3, 4], 1)
    b = s.plan()
    assert len(b.step.full.owners) == 128
    assert np.all(b.step.full.owners == -1)
    assert b.step.full.write[:2].tolist() == [0, 1]


def test_prompt_tail_retention_preserves_shared_long_prefix_and_reclaims_under_pressure():
    s = Scheduler(Layout(128, 512, model=SMALL), 32, 16, retain=16)
    original = list(range(2, 82))
    a = s.submit(original + [41, 42, 43], 5, scope="one")
    finish(s)
    assert np.count_nonzero(s.local.owners == a.id) == 32
    b = s.submit(original + [51, 52, 53], 4, scope="one")
    batch = s.plan()
    assert b.cached == len(original)
    assert batch.step.positions[0] == 80
    s.commit(batch, [11])
    c = s.submit(original + [51], 5, scope="two")
    for i in range(7):
        s.submit(list(range(10, 31)), 4, scope=str(i))
    finish(s)
    assert not c.cached
    assert b.generated == [11, 10, 10, 10]
    assert len(s.parked) >= 1


def test_reclaimed_history_cannot_be_reused_if_a_needed_row_has_expired():
    s = Scheduler(Layout(128, 512, model=SMALL), 32, 8, retain=16)
    first = s.submit(list(range(2, 82)), 26, scope="one")
    finish(s)
    assert len(s.parked) == 1 and first.reason == "length"
    next_job = s.submit(list(range(2, 82)), 1, scope="one")
    s.plan()
    assert next_job.cached == 0


def test_large_prompt_runs_wide_only_when_it_does_not_delay_an_active_decoder():
    s = Scheduler(Layout(1024, 4096), 128, 16, prefill=512)
    large = s.submit(list(range(2, 1902)), 2)
    first = s.plan()
    assert len(first.step.tokens) == 512 and large.cursor == 512
    s.commit(first, [])
    visitor = s.submit([18, 19, 20], 3)
    for i in range(3):
        b = s.plan()
        assert len(b.step.tokens) == 128
        assert b.outputs == [visitor] and b.step.owners[0] == visitor.id
        s.commit(b, [25])
    assert visitor.generated == [25] * 3
    again = s.plan()
    assert len(again.step.tokens) == 512
    s.commit(again, [])
    finish(s)


def test_short_requests_cannot_starve_a_long_prompt_in_mixed_arrivals():
    s = Scheduler(Layout(4096, 8192), 128, 8, prefill=512)
    big = s.submit(list(range(3, 1513)), 1)
    for _ in range(8):
        small = s.submit(list(range(10, 82)), 1)
        pos = big.cursor
        b = s.plan()
        assert small in b.outputs
        assert big.cursor > pos
        s.commit(b, [33] * len(b.outputs))
    finish(s)


def test_reject_prefill_smaller_than_decode_budget():
    with pytest.raises(ValueError):
        Scheduler(Layout(1024, 2048), 128, 8, prefill=64)


def test_scoped_and_private_requests_survive_mixed_cancellations_and_capacity_pressure():
    rng = np.random.default_rng(208)
    s = Scheduler(Layout(1024, 2048, context=8192), 128, 8, retain=256, prefill=512)
    requests = []
    for tick in range(750):
        if tick < 60:
            prompt = ([2, 4, 9] * 400)[: rng.integers(2, 1200)]
            requests.append(
                s.submit(
                    prompt,
                    int(rng.integers(2, 25)),
                    scope=str(tick % 5) if tick % 3 else None,
                )
            )
        if not s:
            break
        batch = s.plan()
        assert 0 < np.count_nonzero(batch.step.owners >= 0) <= 512
        if tick % 6 == 5 and len(s.active) > 1:
            s.cancel(list(s.active.values())[-1])
        for job in s.active.values():
            local = s.local.positions[s.local.owners == job.id]
            assert set(range(max(0, job.cursor - 1024), job.cursor)) <= set(local)
            assert np.count_nonzero(s.full.owners == job.id) == job.cursor
        s.commit(batch, [23] * len(batch.outputs))
    assert not s
    assert all(
        j.reason == "cancelled" or j.generated == [23] * j.limit for j in requests
    )


def test_admission_keeps_short_and_long_decodes_running_through_sliding_pressure():
    s = Scheduler(Layout(3072, 8192, context=262144), 128, 32, prefill=512, draft=6)
    rng = np.random.default_rng(541612)
    jobs = [
        s.submit(
            [7] * int(rng.integers(25, 70) if i % 2 else rng.integers(211, 550)),
            int(rng.integers(80, 129)),
        )
        for i in range(49)
    ]
    peak = 0
    for _ in range(1200):
        if not s:
            break
        streaming = {j for j in jobs if j.generated and not j.reason}
        b = s.plan()
        assert streaming.issubset(b.outputs)
        peak = max(peak, len(b.outputs))
        values = []
        for j in b.outputs:
            j.hidden = True
            values.append(
                (9,) * min(1 + j.id % 5, b.lookahead + 1, j.limit - len(j.generated))
                if b.lookahead
                else 9
            )
        s.commit(b, values)
    assert s.preemptions == 0 and peak >= 7 and not s
    assert all(j.generated == [9] * j.limit for j in jobs)


def test_optional_prefix_retention_cannot_disable_verified_decode():
    s = Scheduler(
        Layout(3072, 8192, context=262144), 128, 8, prefill=512, draft=6, retain=1024
    )
    a = s.submit([5] * 2500, 25, scope="one")
    b = s.submit([8] * 1900, 25, scope="two")
    for _ in range(64):
        batch = s.plan()
        if all(j.generated for j in (a, b)):
            assert batch.lookahead == 6
            assert set(batch.outputs) == {a, b}
            s.commit(batch, [(12, 13, 106)] * 2)
            break
        for j in batch.outputs:
            j.hidden = True
        s.commit(batch, [8] * len(batch.outputs))
    assert a.reason == b.reason == "stop"
    assert not s


def test_divergent_header_does_not_evict_cached_conversation_on_disconnect():
    s = Scheduler(Layout(3072, 8192), 128, 2, retain=1024)
    header = [2, 3, 4, 5]
    transcript = header + [9] * 57
    first = s.submit(transcript, 1, scope="one")
    finish(s)
    other = s.submit(header + [7] * 31, 100, scope="one")
    b = s.plan()
    s.commit(b, [9])
    s.cancel(other)
    assert first.id in s.parked
    replay = s.submit(transcript, 1, scope="one")
    finish(s)
    assert replay.cached == 60


@pytest.mark.parametrize("dtype", ["fp8", "bf16"])
def test_idle_prefix_cannot_displace_private_history_and_still_replays(tmp_path, dtype):
    engine = small_engine(tmp_path, dtype)
    scheduler = Scheduler(engine.layout, 32, 4, retain=16)
    prompt = list(range(5, 18))
    first = scheduler.submit(prompt, 1, "shared")
    batch = scheduler.plan()
    initial = np.asarray(engine.run(batch))
    scheduler.commit(batch, [20])
    for repeat in range(2):
        private = scheduler.submit([13, 12, 11, 10, 9, 8], 1)
        batch = scheduler.plan()
        assert batch.outputs == [private]
        for pool in (batch.step.local, batch.step.full):
            np.testing.assert_array_equal(pool.write[:6], np.arange(6))
            assert np.all(pool.owners[: SMALL.window] == -1)
            assert np.count_nonzero(pool.owners == first.id) == len(prompt)
        engine.run(batch)
        scheduler.commit(batch, [9])
        assert all((order is None) == bool(repeat) for order in batch.moves)
    same = scheduler.submit(prompt, 1, "shared")
    batch = scheduler.plan()
    assert same.cached == len(prompt) - 1
    np.testing.assert_allclose(engine.run(batch)[0], initial[0], atol=0.002, rtol=0.002)
    scheduler.commit(batch, [20])


def test_make_room_moves_only_resident_slots_and_never_drops_owners():
    from trillium.schedule import Pool

    rng = np.random.default_rng(732)
    for occupied in (0, 1, 128, 365, 512, 1024, 1456, 2043, 2048):
        pool = Pool(4096, resident=2048)
        places = rng.choice(pool.base, occupied, replace=False)
        pool.owners[places] = rng.integers(1, 8, occupied)
        pool.positions[places] = np.arange(occupied)
        pool.owners[-1] = 9
        pool.positions[-1] = 12345
        pool.used = 4096
        before = pool.owners.copy(), pool.positions.copy()
        moves = pool.make_room(1024)
        gap = min(1024, pool.base - occupied)
        assert np.all(pool.owners[:gap] == -1)
        if moves is not None:
            np.testing.assert_array_equal(np.sort(moves), np.arange(pool.base))
        for old, new in zip(before, (pool.owners, pool.positions), strict=True):
            expected = old.copy()
            if moves is not None:
                expected[: pool.base] = old[moves]
            np.testing.assert_array_equal(new, expected)
        assert pool.make_room(1024) is None


def test_long_reply_burst_keeps_streams_running_without_replaying_them():
    s = Scheduler(Layout(3072, 8192, context=262144), 128, 32, prefill=1024, draft=6)
    jobs = [s.submit([11] * (70 + i * 2), 8192) for i in range(17)]
    peak = 0
    for _ in range(2000):
        if not s:
            break
        streaming = {j for j in jobs if j.generated and not j.reason}
        b = s.plan()
        assert streaming.issubset(b.outputs)
        peak = max(peak, len(b.outputs))
        values = []
        for j in b.outputs:
            remaining = 451 - len(j.generated)
            j.hidden = True
            new = (5,) * min(3, remaining) if remaining else (106,)
            values.append(new[: 1 + b.lookahead] if b.lookahead else new[0])
        s.commit(b, values)
    assert not s and peak >= 5 and not s.preemptions
    assert all(j.reason == "stop" and j.generated == [5] * 451 for j in jobs)


@pytest.mark.parametrize("left", [1, 2, 3, 5, 6, 7])
def test_short_tail_uses_verified_output_until_last_word(left):
    s = Scheduler(Layout(1024, 1024), draft=6)
    j = s.submit([5] * 17, 1 + left, scope="session")
    first = s.plan()
    j.hidden = True
    s.commit(first, [19])
    batch = s.plan()
    assert batch.lookahead == (6 if left > 1 else 0)
    s.commit(batch, [(22,) * left if left > 1 else 22])
    assert j.generated == [19] + [22] * left and j.reason == "length"
    for pool in (s.local, s.full):
        kept = pool.positions[pool.owners == j.id]
        assert sorted(kept.tolist()) == list(range(j.end - 1))


def test_verified_tail_respects_capacity_and_eos():
    for length in (992, 1021):
        s = Scheduler(Layout(1024, 1024), draft=6)
        j = s.submit([8] * length, 3, scope="session")
        while not j.generated:
            batch = s.plan()
            j.hidden = True
            s.commit(batch, [8] * len(batch.outputs))
        batch = s.plan()
        assert batch.lookahead == (6 if length == 992 else 0)
        s.commit(batch, [(106,) if batch.lookahead else 106])
        assert j.generated == [8] and j.reason == "stop"
        assert np.count_nonzero(s.full.owners == j.id) == length + 1


@pytest.mark.parametrize(
    "scope,shared,capacity,recovered",
    [
        ("a", 2350, 16384, True),
        ("a", 4, 16384, False),
        ("b", 2350, 16384, False),
        (None, 2350, 16384, False),
        ("a", 2350, 8192, False),
    ],
)
def test_edit_and_revert_reuses_only_complete_same_scope_history(
    scope, shared, capacity, recovered
):
    s = Scheduler(
        Layout(3072, 8192, context=capacity), 128, 8, prefill=1024, draft=6, retain=1024
    )
    base = [4] * 4900
    previous = s.submit(base + [10] * 39, 32, "a")
    finish(s)
    changed = base.copy()
    changed[shared] = 37
    edit = s.submit(changed + [18] * 39, 32, scope)
    finish(s)
    assert edit.cached == 0
    assert (previous.id in s.parked) == recovered
    if recovered:
        retained = s.local.positions[s.local.owners == previous.id]
        assert 1024 + 128 <= len(retained) < 2048
        assert set(retained) == set(
            range(previous.cursor - len(retained), previous.cursor)
        )
    restored = s.submit(base + [27] * 28, 32, "a")
    batch = s.plan()
    assert restored.cached == (len(base) if recovered else 0)
    if recovered:
        for history, count in ((batch.step.full, len(base)), (batch.step.local, 1024)):
            live = history.positions[history.owners == restored.id]
            assert set(range(len(base) - count, len(base))).issubset(set(live))
            assert max(live) < len(base)
    s.commit(batch, [9] * len(batch.outputs))
    finish(s)
    assert s.preemptions == 0


@pytest.mark.parametrize("dtype", ["fp8", "bf16"])
def test_reverting_a_spilled_edit_matches_fresh_logits(tmp_path, dtype):
    from trillium.model import Engine

    baseline = small_engine(tmp_path, dtype)
    layout = Layout(128, 128, dtype, SMALL, context=512)
    engine = Engine(baseline.weights, layout, "mixed")
    reference = Engine(baseline.weights, Layout(128, 512, dtype, SMALL), "mixed")
    s = Scheduler(layout, 32, 4, retain=112)
    rng = np.random.default_rng(4572)
    initial = rng.integers(2, 128, 191).tolist()
    edited = initial.copy()
    edited[65] = (edited[65] + 1) % 128
    for prompt, expected in ((initial, 0), (edited, 0), (initial[:-4] + [1, 2], 187)):
        job = s.submit(prompt, 1, scope="tenant")
        while s:
            batch = s.plan()
            result = engine.run(batch)
            if batch.outputs:
                assert job.cached == expected
                gold = reference.forward(request(0, prompt, 128, 512))[-1]
                np.testing.assert_allclose(result[0], gold, rtol=0.004, atol=0.004)
            s.commit(batch, [9] * len(batch.outputs))
