import ctypes
import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import ml_dtypes as md
import numpy as np
from jax import lax

from .kernels import activated, dot, gemma_jit, tiled_dot


class Ranking(NamedTuple):
    scores: jax.Array
    ids: jax.Array


def rms(x, weight=None):
    a = x.astype(jnp.float32)
    a *= lax.rsqrt(jnp.mean(a * a, axis=-1, keepdims=True) + 1e-6)
    if weight is not None:
        a *= weight
    return a.astype(x.dtype)


@gemma_jit
def embed(tokens, embedding):
    scale = jnp.asarray(math.sqrt(embedding.shape[-1]), dtype=embedding.dtype)
    rows = embedding if tokens is None else embedding[tokens]
    return rows * scale


@gemma_jit
def logits(hidden, select, norm, embedding):
    x = rms(hidden[select], norm)
    return jnp.tanh(dot(x, embedding) / 30.0) * 30.0


def partitioned_ids(values, count):
    rows = len(values)
    width = 128
    blocks = values.reshape(rows, -1, width)
    peaks = jnp.max(blocks, axis=-1)
    keep = jnp.sort(lax.top_k(peaks, count)[1], axis=1)
    selected = jnp.take_along_axis(blocks, keep[:, :, None], axis=1)
    local = lax.top_k(selected.reshape(rows, -1), count)[1]
    groups = jnp.take_along_axis(keep, local // width, axis=1)
    return groups * width + local % width


@partial(gemma_jit, static_argnames=("count", "mode"))
def propose(hidden, select, norm, head, *, count, mode):
    x = rms(hidden[select], norm)
    if mode == "pallas":
        a, scale = activated(x)
        rows = len(x)
        height = 64 if rows == 64 else 32
        padded = jnp.pad(a, ((0, -rows % height), (0, 0)))
        y = tiled_dot(padded, head.data, (height, 1024, 5376))[:rows] * scale[:, None]
    else:
        y = dot(x, head.data.astype(x.dtype))
    values = y * head.scale
    if len(x) >= 8 and values.shape[1] == 262144:
        return x, partitioned_ids(values, count)
    return x, lax.top_k(values, count)[1]


@gemma_jit
def rescore(hidden, ids, rows):
    values = jnp.einsum("bh,bnh->bn", hidden, rows, preferred_element_type=jnp.float32)
    return Ranking(jnp.tanh(values / 30.0) * 30.0, ids)


class HostHead:
    def __init__(self, table, library):
        if (
            table.ndim != 2
            or table.dtype != md.bfloat16
            or not table.flags.c_contiguous
        ):
            raise ValueError("expected contiguous BF16 embeddings")
        self.table = table
        self.rank = ctypes.CDLL(str(library)).rank_bf16
        self.rank.restype = ctypes.c_int
        self.rank.argtypes = [
            np.ctypeslib.ndpointer(dtype=d, ndim=2, flags="C_CONTIGUOUS")
            for d in (np.uint16, np.uint16, np.int32, np.float32)
        ] + [ctypes.c_size_t] * 4

    def __call__(self, hidden, ids):
        x, ids = map(np.ascontiguousarray, jax.device_get((hidden, ids)))
        if (
            ids.ndim != 2
            or ids.dtype != np.int32
            or x.shape != (len(ids), self.table.shape[1])
            or x.dtype != md.bfloat16
        ):
            raise ValueError("invalid shortlist arrays")
        values = np.empty(ids.shape, np.float32)
        if self.rank(
            x.view(np.uint16),
            self.table.view(np.uint16),
            ids,
            values,
            *ids.shape,
            self.table.shape[1],
            len(self.table),
        ):
            raise ValueError("token outside output table")
        return Ranking(np.tanh(values / 30) * 30, ids)
