from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.pallas import tpu as pltpu

gemma_jit = partial(jax.jit, compiler_options={"xla_allow_excess_precision": False})


def activated(x):
    values = x.astype(jnp.float32)
    peak = jnp.max(jnp.abs(values), axis=-1)
    bound = jnp.where(
        peak > 0, jnp.maximum(peak, 448 * jnp.finfo(jnp.float32).tiny), 448
    )
    return (values * 448 / bound[..., None]).astype(jnp.float8_e4m3fn), bound / 448


def dot(a, b):
    return lax.dot_general(
        a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def tiled_dot(a, b, tile, interpret=False):
    m, k = a.shape
    n, width = b.shape
    bm, bn, bk = tile
    if width != k:
        raise ValueError("contracting dimensions differ")
    if min(tile) <= 0 or m % bm or n % bn or k % bk:
        raise ValueError("inexact matrix tile")

    def kernel(x, w, out, acc):
        @pl.when(pl.program_id(2) == 0)
        def zero():
            acc[...] = jnp.zeros((bm, bn), jnp.float32)

        acc[...] += dot(x[...], w[...])

        @pl.when(pl.program_id(2) == k // bk - 1)
        def store():
            out[...] = acc[...]

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid=(m // bm, n // bn, k // bk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, r: (i, r)),
            pl.BlockSpec((bn, bk), lambda i, j, r: (j, r)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, r: (i, j)),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=56 * 1024**2 if bm >= 512 else None,
            dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY),
        ),
        interpret=interpret,
        name="gemma4_dense",
    )(a, b)


_ROWS = (32, 128, 256, 512, 1024)
_TILES = {
    (16384, 5376): (
        (1024, 5376),
        (1024, 5376),
        (2048, 1792),
        (1024, 5376),
        (1024, 5376),
    ),
    (5376, 8192): ((2688, 2048), (768, 4096), (1792, 2048), (768, 8192), (768, 8192)),
    (18432, 5376): ((2048, 2688), (768, 5376), (768, 5376), (1536, 5376), (1536, 5376)),
    (5376, 16384): (
        (896, 4096),
        (1792, 2048),
        (1792, 2048),
        (256, 16384),
        (1792, 4096),
    ),
    (43008, 5376): ((3584, 1792), (768, 5376), (768, 5376), (2048, 5376), (1536, 5376)),
    (5376, 21504): ((896, 5376), (768, 5376), (768, 5376), (256, 21504), (1792, 5376)),
}


def tile_for(m, n, k):
    if (n, k) in _TILES:
        if m == 64:
            bn, bk = _TILES[n, k][0]
            return (64, min(bn, 3072), bk)
        i = next((i for i, rows in enumerate(_ROWS) if m <= rows), -1)
        return (_ROWS[i], *_TILES[n, k][i])
    bm = 32 if m <= 32 else 128 if m <= 128 else 256
    bn = next(v for v in (1024, 1792, 768, 512, 256, 128) if n % v == 0)
    bk = next(v for v in (2048, 1792, 1024, 768, 512, 256, 128) if k % v == 0)
    return bm, bn, bk


def dense(x, w, mode, interpret=False, tile=None):
    flat = x.reshape(-1, x.shape[-1])
    if mode == "bf16":
        return dot(flat, w).astype(x.dtype).reshape(*x.shape[:-1], -1)
    if mode == "mixed":
        acc = dot(flat, w.data.astype(flat.dtype))
    else:
        a, scale = activated(flat)
        if mode == "pallas":
            m = a.shape[0]
            tile = tile or tile_for(m, *w.data.shape)
            padded = jnp.pad(a, ((0, -m % tile[0]), (0, 0)))
            acc = tiled_dot(padded, w.data, tile, interpret)[:m]
        elif mode == "xla":
            acc = dot(a, w.data)
        else:
            raise ValueError("unknown projection kernel")
        acc = acc * scale[:, None]
    return (acc * w.scale).astype(jnp.bfloat16).reshape(*x.shape[:-1], -1)


def gelu_product(gate, up):
    return jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(up.dtype) * up


def gated(x, w, interpret=False):
    rows, width = x.shape
    cols, k = w.data.shape
    bm = next((t for t in _ROWS if t >= rows), _ROWS[-1])
    bn = 1024
    if cols % (2 * bn) or k != width:
        raise ValueError("inexact gate tile")
    n = cols // 2
    a, scale = activated(x)
    a = jnp.pad(a, ((0, -rows % bm), (0, 0)))
    xs = jnp.broadcast_to(jnp.pad(scale, ((0, -rows % bm),))[:, None], (len(a), 128))
    ws = w.scale[None, :]

    def kernel(x, s, gate, g, up, u, out):
        scales = jnp.tile(s[...], (1, bn // 128))

        def project(w, t):
            return (dot(x[...], w[...]) * scales * t[...]).astype(jnp.bfloat16)

        out[...] = gelu_product(project(gate, g), project(up, u))

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((len(a), n), jnp.bfloat16),
        grid=(len(a) // bm, n // bn),
        in_specs=[
            pl.BlockSpec((bm, k), lambda i, t: (i, 0)),
            pl.BlockSpec((bm, 128), lambda i, t: (i, 0)),
            pl.BlockSpec((bn, k), lambda i, t: (t, 0)),
            pl.BlockSpec((1, bn), lambda i, t: (0, t)),
            pl.BlockSpec((bn, k), lambda i, t: (t + n // bn, 0)),
            pl.BlockSpec((1, bn), lambda i, t: (0, t + n // bn)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, t: (i, t)),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=80 * 1024**2,
            dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
        ),
        interpret=interpret,
        name="gemma4_gate",
    )(a, xs, w.data, ws, w.data, ws)[:rows]
