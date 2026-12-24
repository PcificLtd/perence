from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax import pallas as pl
from jax.pallas import tpu as pltpu

from .flash import Partial, flash
from .kernels import gemma_jit


def attend(q, k, v, allowed):
    t, h, d = q.shape
    g = k.shape[1]
    scores = jnp.einsum(
        "thgd,shd->thgs",
        q.reshape(t, g, h // g, d),
        k,
        preferred_element_type=jnp.float32,
    )
    keep = allowed[:, None, None, :]
    scores = jnp.where(keep, scores, -1e30)
    maximum = jnp.max(scores, axis=-1)
    weights = jnp.where(keep, jnp.exp(scores - maximum[..., None]), 0)
    total = jnp.sum(weights, axis=-1)
    values = jnp.einsum(
        "thgs,shd->thgd",
        weights,
        v.astype(jnp.float32),
        preferred_element_type=jnp.float32,
    )
    return Partial(maximum.reshape(t, h), total.reshape(t, h), values.reshape(t, h, d))


def join(left, right):
    maximum = jnp.maximum(left.maximum, right.maximum)
    a, b = jnp.exp(left.maximum - maximum), jnp.exp(right.maximum - maximum)
    return Partial(
        maximum,
        a * left.total + b * right.total,
        a[..., None] * left.values + b[..., None] * right.values,
    )


def normalize(partial, dtype):
    return (partial.values / jnp.maximum(partial.total[..., None], 1)).astype(dtype)


class Cache(NamedTuple):
    data: jax.Array
    scale: jax.Array | None


def unpack(cache, width, n):
    packed = cache.data[:n].reshape(n, -1, width)
    if cache.scale is None:
        return packed
    return packed.astype(jnp.bfloat16) * cache.scale[:, :n].T[..., None]


class Segment(NamedTuple):
    start: int
    owners: jax.Array | None
    positions: jax.Array | None
    full: bool
    write: jax.Array | None


PACK_MINIMUM = 8 * 4096


def packable(rows, size, cold):
    return rows == 1024 and size == 4096 and cold >= PACK_MINIMUM


def whole(owners, positions, users, previous):
    return bool(
        owners[0] >= 0
        and np.all(owners == owners[0])
        and np.all(users == owners[0])
        and previous.max() < positions.min()
    )


class Archive:
    def __init__(self, layout, pinned=True):
        self.start = layout.full
        self.end = layout.extent
        self.size = min(self.start, 4096)
        self.pages = {}
        self.width = 2 * layout.model.kv_width(True)
        self.scales = 2 * layout.model.global_heads if layout.cache == "fp8" else 0
        self.host = None
        if self.start < self.end and pinned:
            target = jax.devices()[0]
            self.host = jax.sharding.make_single_device_sharding(
                target, memory_kind="pinned_host"
            )
            self.device = jax.sharding.make_single_device_sharding(
                target, memory_kind="device"
            )

    def transfer_depth(self, rows):
        depth = 16 if rows <= 512 else 4
        return depth if self.scales else depth // 2

    def empty(self, start):
        n = min(self.size, self.end - self.start - start)
        if self.scales:
            return Cache(
                np.zeros((n, self.width), np.uint8).view(jnp.float8_e4m3fn),
                np.zeros((self.scales, n), np.uint16).view(jnp.bfloat16),
            )
        return Cache(np.zeros((n, self.width), np.uint16).view(jnp.bfloat16), None)

    def reclaim(self, previous):
        for start in list(self.pages):
            i = self.start + start
            if i >= len(previous) or not np.any(previous[i : i + self.size] >= 0):
                del self.pages[start]

    def split(self, history, owners, verify=False, positions=None):
        if self.start == self.end:
            return (), None
        active = np.unique(owners[owners >= 0])
        slices = []
        self.reclaim(history.owners)
        first = slice(self.start, self.start + PACK_MINIMUM)
        packed = (
            positions is not None
            and not verify
            and packable(len(owners), self.size, len(history.owners) - self.start)
            and whole(
                owners, positions, history.owners[first], history.positions[first]
            )
        )
        for i in range(self.start, len(history.owners), self.size):
            users = history.owners[i : i + self.size]
            if np.isin(users, active).any():
                write = None
                if verify:
                    slots = history.write - i
                    selected = (slots >= 0) & (slots < len(users))
                    if selected.any():
                        write = jax.device_put(np.where(selected, slots, len(users)))
                previous = history.positions[i : i + self.size]
                packed = packed and (
                    i < first.stop
                    or (
                        len(users) == self.size
                        and whole(owners, positions, users, previous)
                    )
                )
                slices.append(
                    Segment(
                        i - self.start,
                        None if packed else jax.device_put(users),
                        None if packed else jax.device_put(previous),
                        write is None and bool(np.all(users >= 0)),
                        write,
                    )
                )
        selected = (history.write >= self.start) & (history.write < self.end)
        if not selected.any():
            return slices, None
        return slices, (selected, history.write[selected] - self.start)

    def read(self, layer, page):
        layers = self.pages.setdefault(page.start, {})
        if page.write is not None and layer not in layers:
            layers[layer] = self.empty(page.start)
        cache = layers[layer]
        if self.host and page.full and isinstance(cache.data, np.ndarray):
            cache = jax.device_put(cache, self.host, may_alias=False)
            layers[layer] = cache
        return jax.device_put(cache, self.device if self.host else None)

    def store(self, layer, indices, encoded):
        selected, slots = indices
        data, scale = jax.device_get(encoded)
        starts = slots // self.size * self.size
        offsets = np.flatnonzero(selected)
        for start in np.unique(starts):
            layers = self.pages.setdefault(int(start), {})
            cache = layers.get(layer)
            if cache is None:
                cache = self.empty(int(start))
            elif not isinstance(cache.data, np.ndarray):
                cache = jax.tree.map(lambda x: np.array(x, copy=True), cache)
            layers[layer] = cache
            keep = starts == start
            src = offsets[keep]
            dst = slots[keep] - start
            cache.data[dst] = data[src]
            if scale is not None:
                cache.scale[:, dst] = scale[:, src]


def together(cache, current, allowed):
    old = unpack(cache, current.shape[-1], allowed.shape[1] - len(current))
    return jnp.split(jnp.concatenate((old, current), axis=0), 2, axis=1)


def page_attention(q, cache, current, allowed, mode):
    if mode == "pallas":
        return flash(q, cache.data, cache.scale, current, allowed, partial=True)
    if current is not None:
        k, v = together(cache, current, allowed)
    else:
        k, v = jnp.split(unpack(cache, q.shape[-1], allowed.shape[1]), 2, axis=1)
    return attend(q, k, v, allowed)


@partial(gemma_jit, donate_argnums=(0,), static_argnames=("mode",))
def accumulate(
    state, q, cache, owners, positions, old_users, old_positions, updates=None, *, mode
):
    if updates is not None:
        slots, encoded = updates
        cache = Cache(
            patch(cache.data, slots, encoded.data, 0),
            None
            if cache.scale is None
            else patch(cache.scale, slots, encoded.scale, 1),
        )
    allowed = (
        (owners[:, None] >= 0)
        & (owners[:, None] == old_users[None, :])
        & (positions[:, None] > old_positions[None, :])
    )
    result = join(state, page_attention(q, cache, None, allowed, mode))
    return result, result.maximum[0, 0]


@partial(gemma_jit, donate_argnums=(0,))
def advance(state, query, page):
    data = flash(query, page.data, page.scale, None, None, carry=state)
    return data, data[0, 0, 0]


def patch(state, indices, values, axis):
    if len(indices) == 1:
        return jax.lax.cond(
            indices[0] < state.shape[axis],
            lambda current: jax.lax.dynamic_update_slice_in_dim(
                current, values, indices[0], axis=axis
            ),
            lambda current: current,
            state,
        )
    if axis == 0:
        return state.at[indices].set(values, mode="drop")
    return state.at[:, indices].set(values, mode="drop")


class PageWrite(NamedTuple):
    slots: jax.Array
    pages: jax.Array


def plan_size(mode, cache, n, capacity):
    if mode != "pallas" or cache != "fp8" or n > 1024:
        return 0
    if n in (8, 32, 64) or n > 0 and n % 128 == 0:
        return min(n, capacity // 32) + 1
    return 0


def page_map(indices, capacity):
    live = indices[indices < capacity]
    if np.any(live < 0) or len(np.unique(live)) != len(live):
        raise ValueError("cache updates require distinct live slots")
    pages = np.unique(live // 32)
    plan = np.zeros(min(len(indices), capacity // 32) + 1, dtype=np.int32)
    plan[0] = len(pages)
    plan[1 : len(pages) + 1] = pages
    return plan


def update_pages(data, indices, changes, schedule, interpret=False):
    n, dim = data.shape
    block = 32
    width = max(128, len(changes))
    ids = jnp.pad(indices, (0, width - len(indices)), constant_values=n)[None, :]
    updates = jnp.pad(
        lax.bitcast_convert_type(changes, jnp.int8), ((0, width - len(changes)), (0, 0))
    )

    def kernel(pages, before, slots, patch, out):
        start = pages[1 + pl.program_id(0)] * block
        select = (jnp.arange(block, dtype=jnp.int32)[:, None] + start) == slots[...]
        valid = jnp.any(select, axis=1, keepdims=True)
        new = lax.dot_general(
            select.astype(jnp.int8),
            patch[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        out[...] = jnp.where(
            valid,
            lax.bitcast_convert_type(new.astype(jnp.int8), data.dtype),
            before[...],
        )

    tile = pl.BlockSpec((block, dim), lambda i, pages: (pages[i + 1], 0))
    complete = pl.BlockSpec((width, dim), lambda i, pages: (0, 0))
    rowids = pl.BlockSpec((1, width), lambda i, pages: (0, 0))
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(data.shape, data.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(schedule[0],),
            in_specs=[tile, rowids, complete],
            out_specs=tile,
        ),
        input_output_aliases={1: 0},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=32 * 1024**2, dimension_semantics=(pltpu.PARALLEL,)
        ),
        interpret=interpret,
        name="gemma4_kv_update",
    )(schedule, data, ids, updates)
