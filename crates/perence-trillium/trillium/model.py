import math
from collections import deque
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .flash import flash, pack_history, unpack_history
from .kernels import activated, dense, gated, gelu_product, gemma_jit
from .output import HostHead, embed, logits, propose, rescore, rms
from .pages import (
    Archive,
    Cache,
    PageWrite,
    accumulate,
    advance,
    normalize,
    page_attention,
    page_map,
    patch,
    plan_size,
    together,
    update_pages,
)


class Evaluated(NamedTuple):
    logits: tuple
    hidden: np.ndarray


class History(NamedTuple):
    owners: np.ndarray
    positions: np.ndarray
    write: np.ndarray | PageWrite


class Step(NamedTuple):
    tokens: np.ndarray
    owners: np.ndarray
    positions: np.ndarray
    images: np.ndarray
    local: History
    full: History
    select: np.ndarray


def decode_tile(step):
    if len(step.tokens) != 1:
        return step
    return step._replace(
        tokens=np.pad(step.tokens, (0, 7)),
        owners=np.pad(step.owners, (0, 7), constant_values=-1),
        positions=np.pad(step.positions, (0, 7)),
        images=np.pad(step.images, (0, 7), constant_values=-1),
    )


def live_history(history, owners):
    cap = len(history.owners)
    if cap <= 1024:
        return history
    active = np.unique(owners[owners >= 0])
    live = np.flatnonzero(np.isin(history.owners, active))
    end = int(live[-1]) + 1 if len(live) else 0
    n = min(cap, 1024 if end <= 1024 else 4096 if end <= 4096 else cap)
    return History(history.owners[:n], history.positions[:n], history.write)


def phases(positions, width, full):
    half = width // 2
    count = half // 4 if full else half
    base = 1e6 if full else 1e4
    freq = np.zeros(half, dtype=np.float32)
    freq[:count] = base ** (-np.arange(count, dtype=np.float64) / half)
    theta = positions[:, None, None].astype(jnp.float32) * jnp.asarray(freq)
    return jnp.cos(theta), jnp.sin(theta)


def rotate(x, trig):
    c, s = (a.astype(x.dtype) for a in trig)
    left, right = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((left * c - right * s, right * c + left * s), axis=-1)


def verified_history(history, owners, positions):
    committed = history.owners.copy()
    offsets = history.positions.copy()
    live = owners >= 0
    slots = history.write[live]
    if (
        np.any(slots < 0)
        or np.any(slots >= len(committed))
        or np.any(committed[slots] >= 0)
    ):
        raise ValueError("verification requires unoccupied slots")
    committed[slots] = owners[live]
    offsets[slots] = positions[live]
    return History(committed, offsets, history.write)


def mask(owners, positions, images, history, window, verify=False):
    own = jnp.concatenate((history.owners, owners))
    pos = jnp.concatenate((history.positions, positions))
    valid = (owners[:, None] >= 0) & (owners[:, None] == own[None])
    diff = positions[:, None] - pos[None]
    if verify:
        past = jnp.arange(len(own)) < len(history.owners)
        causal = jnp.where(past, diff > 0, diff == 0)
    else:
        causal = diff >= 0
    if window is not None:
        group = jnp.concatenate((jnp.full_like(history.owners, -1), images))
        same_image = (images[:, None] >= 0) & (group[None] == images[:, None])
        causal = (causal | same_image) & (diff < window)
    return causal & valid


def attention(q, k, v, allowed):
    rows, heads, d = q.shape
    groups = k.shape[1]
    query = q.reshape(rows, groups, heads // groups, d)
    scores = jnp.einsum("thgd,shd->htgs", query, k, preferred_element_type=jnp.float32)
    keep = allowed[None, :, None, :]
    scores = jnp.where(keep, scores, -1e30)
    prob = jnp.where(keep, jax.nn.softmax(scores, axis=-1), 0)
    attended = jnp.einsum(
        "htgs,shd->thgd",
        prob,
        v.astype(jnp.float32),
        preferred_element_type=jnp.float32,
    )
    return attended.reshape(q.shape).astype(q.dtype)


def new_cache(layout, full):
    device = jax.devices()[0]
    m = layout.model
    capacity = layout.full if full else layout.local
    shape = (capacity, 2 * m.kv_width(full))
    if layout.cache == "bf16":
        return Cache(jnp.zeros(shape, jnp.bfloat16, device=device), None)
    return Cache(
        jnp.zeros(shape, jnp.float8_e4m3fn, device=device),
        jnp.zeros((m.kv_heads(full) * 2, capacity), jnp.bfloat16, device=device),
    )


@partial(gemma_jit, donate_argnums=(0,))
def relocate(cache, order):
    return Cache(
        jnp.take(cache.data, order, axis=0, mode="clip"),
        None
        if cache.scale is None
        else jnp.take(cache.scale, order, axis=1, mode="clip"),
    )


def update_cache(cache, write, k, v):
    pages = None
    if isinstance(write, PageWrite):
        write, pages = write
    new = jnp.concatenate((k, v), axis=1)
    if cache.scale is not None:
        data, scales = activated(new)
        scales = scales.astype(jnp.bfloat16)
        new = data.astype(jnp.bfloat16) * scales[..., None]
        scales = scales[: len(write)].T
        out_scale = patch(cache.scale, write, scales, 1)
    else:
        data = new
        out_scale = scales = None
    encoded = Cache(data[: len(write)].reshape(len(write), -1), scales)
    out = (
        update_pages(cache.data, write, encoded.data, pages)
        if pages is not None
        else patch(cache.data, write, encoded.data, 0)
    )
    return Cache(out, out_scale), new, encoded


def cached_attention(
    q, k, v, cache, write, allowed, *, fused, interpret=False, verify=False
):
    state, current, _ = update_cache(cache, write, k, v)
    if verify:
        cache = state
    if fused:
        context = flash(
            q,
            cache.data,
            cache.scale,
            current,
            allowed,
            interpret=interpret,
        )
    else:
        context = attention(q, *together(cache, current, allowed), allowed)
    return context, state


def project(h, layer, trig, *, model, full, mode):
    rows = h.shape[0]
    d = model.head_size(full)
    n_kv = model.kv_heads(full)
    qkv = dense(rms(h, layer.norms[0]), layer.qkv, mode).reshape(rows, -1, d)
    q = qkv[:, : model.heads]
    k = qkv[:, model.heads : model.heads + n_kv]
    v = k if full else qkv[:, model.heads + n_kv :]
    q = rotate(rms(q, layer.q_norm), trig)
    k = rotate(rms(k, layer.k_norm), trig)
    return q, k, rms(v)


def finish_block(h, layer, context, mode):
    rows = len(h)
    h = h + rms(dense(context.reshape(rows, -1), layer.out, mode), layer.norms[1])
    x = rms(h, layer.norms[2])
    if mode == "pallas" and rows >= 256 and layer.up.data.shape == (43008, 5376):
        product = gated(x, layer.up)
    else:
        product = gelu_product(*jnp.split(dense(x, layer.up, mode), 2, axis=-1))
    h = h + rms(dense(product, layer.down, mode), layer.norms[3])
    return h * layer.scalar.astype(h.dtype)


def block(h, layer, cache, write, trig, allowed, *, model, full, mode, verify=False):
    q, k, v = project(h, layer, trig, model=model, full=full, mode=mode)
    context, cache = cached_attention(
        q, k, v, cache, write, allowed, fused=mode == "pallas", verify=verify
    )
    return finish_block(h, layer, context, mode), cache


@partial(gemma_jit, static_argnames=("model", "mode", "verify"), donate_argnums=(2,))
def paged_start(h, layer, cache, write, trig, allowed, *, model, mode, verify=False):
    q, k, v = project(h, layer, trig, model=model, full=True, mode=mode)
    state, current, encoded = update_cache(cache, write, k, v)
    return (
        q,
        state,
        page_attention(q, state if verify else cache, current, allowed, mode),
        encoded,
    )


@partial(gemma_jit, static_argnames=("mode",))
def paged_end(h, layer, partial, *, mode):
    return finish_block(h, layer, normalize(partial, h.dtype), mode)


@partial(gemma_jit, static_argnames=("model", "full", "verify"))
def prepare(owners, positions, images, history, *, model, full, verify=False):
    return (
        phases(positions, model.head_size(full), full),
        mask(
            owners,
            positions,
            images,
            history,
            None if full else model.window,
            verify=verify,
        ),
    )


class Engine:
    def __init__(self, weights, layout, mode="pallas", assistant=None):
        if assistant is not None and not layout.compact:
            raise ValueError("assistant requires compact head")
        self.assistant = assistant
        self.weights = weights
        self.layout = layout
        self.mode = mode
        if layout.compact != (weights.projection is not None):
            raise ValueError("output head differs from memory layout")
        lib = Path(__file__).with_name("ranking.so")
        self.rank = (
            HostHead(weights.embedding, lib)
            if layout.compact and lib.is_file()
            else None
        )
        model = layout.model
        if len(weights.layers) != len(model.layer_types):
            raise ValueError("wrong number of layers")
        self.archive = Archive(layout)
        self.cache = [new_cache(layout, full) for full in model.layer_types]
        self.blocks = {
            (full, verify): gemma_jit(
                partial(block, model=model, full=full, mode=mode, verify=verify),
                donate_argnums=(2,),
            )
            for full in (False, True)
            for verify in (False, True)
        }

    def embeddings(self, tokens):
        if self.layout.compact:
            table = self.weights.embedding
            rows = table[np.asarray(tokens)]
            if len(rows) >= 64:
                return embed(None, jax.device_put(rows, self.cache[0].data.sharding))
            values = rows * np.asarray(math.sqrt(table.shape[-1]), dtype=table.dtype)
        else:
            values = embed(tokens, self.weights.embedding)
        return jax.device_put(values, self.cache[0].data.sharding)

    def history(self, history, owners):
        slots = history.write
        capacity = len(history.owners)
        if plan_size(self.mode, self.layout.cache, len(slots), capacity):
            history = history._replace(
                write=PageWrite(slots, page_map(slots, capacity))
            )
        return live_history(history, owners)

    def forward(self, step, embeddings=None, fill_draft=None):
        verify = fill_draft is not None
        if verify:
            step = step._replace(
                local=verified_history(step.local, step.owners, step.positions),
                full=verified_history(step.full, step.owners, step.positions),
            )
        if self.mode == "pallas":
            step = decode_tile(step)
        tokens = step.tokens
        if embeddings is not None:
            h = jnp.pad(embeddings, ((0, len(tokens) - len(embeddings)), (0, 0)))
        elif not verify:
            h = self.embeddings(tokens)
        pages, indices = self.archive.split(
            step.full,
            step.owners,
            verify,
            step.positions if self.mode == "pallas" else None,
        )
        whole_pages = next(
            (i for i, page in enumerate(pages) if page.owners is not None), len(pages)
        )
        n = self.layout.full
        resident = History(
            step.full.owners[:n], step.full.positions[:n], step.full.write
        )
        step = jax.device_put(
            step._replace(
                tokens=None,
                local=self.history(step.local, step.owners),
                full=self.history(resident, step.owners),
            )
        )
        model = self.layout.model
        info = {}
        for full, history in ((False, step.local), (True, step.full)):
            info[full] = (
                history.write,
                *prepare(
                    step.owners,
                    step.positions,
                    step.images,
                    history,
                    model=model,
                    full=full,
                    verify=verify,
                ),
            )
        if verify:
            fill_draft()
            h = self.embeddings(tokens)
        pending = []
        depth = self.archive.transfer_depth(len(h))
        inflight = deque()
        for i, full in enumerate(model.layer_types):
            layer = self.weights.layers[i]
            if not full or (not pages and indices is None):
                h, self.cache[i] = self.blocks[full, verify](
                    h, layer, self.cache[i], *info[full]
                )
                continue
            q, self.cache[i], state, write = paged_start(
                h,
                layer,
                self.cache[i],
                *info[True],
                model=model,
                mode=self.mode,
                verify=verify,
            )
            if indices is not None:
                jax.tree.map(lambda a: a.copy_to_host_async(), write)
                pending.append((i, write))
            if whole_pages:
                state, query = pack_history(state, q, model.global_heads)
            for index, page in enumerate(pages):
                if len(inflight) == depth:
                    inflight.popleft().block_until_ready()
                cold = self.archive.read(i, page)
                if index < whole_pages:
                    state, marker = advance(state, query, cold)
                    if index + 1 == whole_pages:
                        state = unpack_history(state, model.heads)
                else:
                    state, marker = accumulate(
                        state,
                        q,
                        cold,
                        step.owners,
                        step.positions,
                        page.owners,
                        page.positions,
                        None if page.write is None else (page.write, write),
                        mode=self.mode,
                    )
                inflight.append(marker)
            h = paged_end(h, layer, state, mode=self.mode)
        for i, write in pending:
            self.archive.store(i, indices, write)
        if not len(step.select):
            return None
        if self.layout.compact:
            x, ids = propose(
                h,
                step.select,
                self.weights.norm,
                self.weights.projection,
                count=min(model.vocab, 128),
                mode=self.mode,
            )
            if self.rank is not None:
                result = self.rank(x, ids)
            else:
                result = rescore(x, ids, self.weights.embedding[np.asarray(ids)])
            if self.assistant is not None:
                return Evaluated(result, np.asarray(x))
            return result
        return logits(h, step.select, self.weights.norm, self.weights.embedding)

    def run(self, batch):
        if any(order is not None for order in batch.moves):
            moves = jax.device_put(batch.moves, self.cache[0].data.sharding)
            for i, full in enumerate(self.layout.model.layer_types):
                if moves[full] is not None:
                    self.cache[i] = relocate(self.cache[i], moves[full])
        if batch.lookahead:
            return self.forward(
                batch.step, fill_draft=self.assistant.expand(self, batch)
            )
        embeddings = None
        if batch.patches:
            embeddings = self.embeddings(batch.step.tokens)
            for start, image in batch.patches:
                embeddings = lax.dynamic_update_slice_in_dim(
                    embeddings, jnp.asarray(image, embeddings.dtype), start, axis=0
                )
        return self.forward(batch.step, embeddings)
