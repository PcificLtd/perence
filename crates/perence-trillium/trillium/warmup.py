import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp

from .assistant import draft
from .flash import Partial, pack_history, unpack_history
from .layout import PROPOSAL_WIDTHS, proposal_shape
from .model import History, paged_end, paged_start, prepare, relocate
from .output import embed, logits, propose
from .pages import Cache, PageWrite, accumulate, advance, packable, plan_size
from .schedule import bucket


def shapes(layout, prefill, assisted):
    for full in (False, True):
        yield ("relocate", full, 0, 0, 0, False)
    kinds = [(8, 1, False), (8, 8, False), (32, 32, False)]
    if assisted:
        kinds += [(8, 8, True), (32, 32, True), (64, 64, True)]
    kinds += [(i, i, False) for i in range(128, bucket(prefill) + 1, 128)]
    for rows, write, verify in kinds:
        for full, cap in ((False, layout.local), (True, layout.full)):
            for read in sorted({min(i, cap) for i in (1024, 4096, cap)}):
                yield ("block", full, rows, write, read, verify)
        if layout.extent > layout.full:
            yield ("paged", True, rows, write, layout.full, verify)
    page = min(4096, layout.full)
    cold = layout.extent - layout.full
    for rows in sorted({n for n, _, _ in kinds}):
        if layout.compact and rows >= 64:
            yield ("embed", False, rows, 0, 0, False)
        for selected in (64,) if rows == 64 else (1, 8, 32):
            if selected <= rows:
                yield ("head", False, rows, selected, 0, False)
        for count in sorted({min(page, cold), cold % page} - {0}):
            yield ("spill", True, rows, 0, count, False)
            if assisted and rows <= 64:
                yield ("spill", True, rows, rows, count, True)


def draft_shapes(layout, depth):
    if depth:
        plans = (proposal_shape(n, depth) for n in range(1, PROPOSAL_WIDTHS[-1] + 1))
        for shape in dict.fromkeys(plans):
            yield ("draft", *shape)
            if max(layout.local, layout.full) > 1024:
                yield ("draft_short", *shape)


def lower(engine, step):
    shape = jax.ShapeDtypeStruct
    layout = engine.layout
    if step[0] in ("draft", "draft_short"):
        _, n, depth = step
        ids = shape((n,), jnp.int32)
        hidden = shape((n, layout.model.hidden), jnp.bfloat16)
        lengths = (layout.local, layout.full)
        if step[0] == "draft_short":
            lengths = tuple(min(cap, 1024) for cap in lengths)
        masks = tuple(shape((n, cap), jnp.bool_) for cap in lengths)
        return [
            draft.lower(
                ids,
                hidden,
                ids,
                engine.cache[-2:],
                masks,
                engine.assistant,
                engine.weights.projection,
                model=layout.model,
                count=depth,
            )
        ]
    kind, full, n, w, read, verify = step
    model = engine.layout.model
    layer = engine.weights.layers[-1 if full else -2]
    cache = engine.cache[-1 if full else -2]
    placed = partial(shape, sharding=cache.data.sharding)
    if kind == "relocate":
        return [relocate.lower(cache, placed((len(cache.data),), jnp.int32))]
    x = placed((n, model.hidden), jnp.bfloat16)
    if kind == "embed":
        return [embed.lower(None, x)]
    if kind == "head":
        select = shape((w,), jnp.int32)
        weights = engine.weights
        if layout.compact:
            return [
                propose.lower(
                    x,
                    select,
                    weights.norm,
                    weights.projection,
                    count=min(model.vocab, 128),
                    mode=engine.mode,
                )
            ]
        return [logits.lower(x, select, weights.norm, weights.embedding)]
    d = model.head_size(full)
    ids = shape((n,), jnp.int32)
    old = shape((read,), jnp.int32)
    write = shape((w,), jnp.int32)
    s = placed((n, model.heads), jnp.float32)
    vector = placed((n, model.heads, d), jnp.float32)
    state = Partial(s, s, vector)
    if kind == "spill":

        def fragment(count):
            return Cache(
                placed((count, cache.data.shape[1]), cache.data.dtype),
                None
                if cache.scale is None
                else placed((cache.scale.shape[0], count), cache.scale.dtype),
            )

        updates = (write, fragment(w)) if verify else None
        q = placed(vector.shape, jnp.bfloat16)
        programs = [
            accumulate.lower(
                state,
                q,
                fragment(read),
                ids,
                ids,
                old,
                old,
                updates,
                mode=engine.mode,
            )
        ]
        if (
            engine.mode == "pallas"
            and not verify
            and packable(n, read, layout.extent - layout.full)
        ):
            groups = model.global_heads
            ratio = model.heads // groups
            packed = placed((groups, n * ratio, d + 256), jnp.float32)
            query = placed((groups, n, ratio, d), jnp.bfloat16)
            programs.extend(
                (
                    pack_history.lower(state, q, groups),
                    advance.lower(packed, query, fragment(read)),
                    unpack_history.lower(packed, model.heads),
                )
            )
        return programs
    length = plan_size(engine.mode, layout.cache, w, len(cache.data))
    if length:
        write = PageWrite(write, shape((length,), jnp.int32))
    trig = shape((n, 1, d // 2), jnp.float32)
    args = (
        x,
        layer,
        cache,
        write,
        (trig, trig),
        shape((n, n + read), jnp.bool_),
    )
    if kind == "block":
        return [
            engine.blocks[full, verify].lower(*args),
            prepare.lower(
                ids,
                ids,
                ids,
                History(old, old, write),
                model=model,
                full=full,
                verify=verify,
            ),
        ]
    return [
        paged_start.lower(*args, model=model, mode=engine.mode, verify=verify),
        paged_end.lower(x, layer, state, mode=engine.mode),
    ]


def warmup(engine, prefill, depth, workers, log):
    ops = list(shapes(engine.layout, prefill, depth))
    ops.extend(draft_shapes(engine.layout, depth))

    def build(op):
        start = time.monotonic()
        scratch = [
            p.compile().memory_analysis().temp_size_in_bytes for p in lower(engine, op)
        ]
        return {
            "event": "compile",
            "shape": op,
            "scratch": scratch,
            "seconds": time.monotonic() - start,
        }

    with ThreadPoolExecutor(workers) as pool:
        for event in pool.map(build, ops):
            log(**event)
