from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.pallas import tpu as pltpu

from .kernels import dot, gemma_jit


class Partial(NamedTuple):
    maximum: jax.Array
    total: jax.Array
    values: jax.Array


def attention_tile(rows, ratio, n):
    if ratio not in (2, 8):
        raise ValueError("unsupported attention tile")
    m = next((i for i in (1024, 512, 256) if rows * ratio >= i), 128)
    width = 16 if rows <= 16 else m // ratio
    block = next(
        (i for i in (4096, 2048, 1024, 512, 256, 128) if n % i == 0 and i * m <= 2**21),
        128,
    )
    return width, block


@partial(gemma_jit, static_argnums=(2,))
def pack_history(state, q, groups):
    rows, heads, _ = q.shape
    ratio = heads // groups

    def pack(a):
        return a.reshape(rows, groups, ratio, -1).transpose(1, 0, 2, 3)

    def extra(v):
        return jnp.broadcast_to(pack(v), (groups, rows, ratio, 128))

    data = jnp.concatenate(
        (pack(state.values), extra(state.maximum), extra(state.total)), axis=-1
    )
    return data.reshape(groups, rows * ratio, -1), pack(q)


@partial(gemma_jit, static_argnums=(1,))
def unpack_history(state, heads):
    groups, height, width = state.shape
    ratio = heads // groups
    values = (
        state.reshape(groups, height // ratio, ratio, width)
        .transpose(1, 0, 2, 3)
        .reshape(-1, heads, width)
    )
    return Partial(values[..., -256], values[..., -128], values[..., :-256])


def flash(
    q,
    data,
    scale,
    current,
    allowed,
    block=None,
    interpret=False,
    partial=False,
    carry=None,
):
    if carry is None:
        rows, heads, d = q.shape
        groups = data.shape[1] // (d * 2)
        ratio = heads // groups
        n = allowed.shape[1] - (rows if current is not None else 0)
        query = q.reshape(rows, groups, ratio, d).transpose(1, 0, 2, 3)
    else:
        groups, rows, ratio, d = q.shape
        query = q
        n = len(data)
    qt, tuned = attention_tile(rows, ratio, n)
    block = min(n, tuned if block is None else block)
    if block <= 0 or n % block or block % 128 or d % 128:
        raise ValueError("unsupported attention tile")
    length = ((rows + 127) // 128) * 128
    pad = -rows % qt
    m = qt * ratio
    batches = (rows + pad) // qt
    query = query.reshape(groups, rows * ratio, d)
    if carry is None:
        query = jnp.pad(query, ((0, 0), (0, pad * ratio), (0, 0)))
        keep = jnp.pad(
            allowed.astype(jnp.int32),
            ((0, pad), (0, length - rows if current is not None else 0)),
        )
    elif pad or current is not None or allowed is not None:
        raise ValueError("inexact whole-page attention")
    if scale is None:
        scale = jnp.ones((2 * groups, n), q.dtype)

    def kernel(
        qref,
        kr,
        vr,
        k_scale,
        v_scale,
        old_mask,
        *refs,
    ):
        out, maxbuf, sumbuf, acc = refs[-4:]

        def include(keys, values, mask, ks, vs, first):
            width = keys.shape[0]
            valid = (
                True
                if mask is None
                else (
                    jnp.broadcast_to(mask[:, None, :], (qt, ratio, width)).reshape(
                        m, width
                    )
                    != 0
                )
            )
            logits = dot(qref[...], keys.astype(q.dtype))
            if ks is not None:
                logits = logits * ks.astype(jnp.float32)
            logits = jnp.where(valid, logits, -1.0e30)
            maximum = jnp.broadcast_to(jnp.max(logits, axis=1, keepdims=True), (m, 128))
            if not first:
                maximum = jnp.maximum(maxbuf[...], maximum)
            probability = jnp.where(
                valid, jnp.exp(logits - jnp.tile(maximum, (1, width // 128))), 0
            )
            total = jnp.broadcast_to(
                jnp.sum(probability, axis=1, keepdims=True), (m, 128)
            )
            if vs is not None:
                probability = probability * vs.astype(jnp.float32)
            value = lax.dot_general(
                probability.astype(q.dtype),
                values.astype(q.dtype),
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if not first:
                alpha = jnp.exp(maxbuf[...] - maximum)
                total += sumbuf[...] * alpha
                value += acc[...] * jnp.tile(alpha, (1, d // 128))
            maxbuf[...] = maximum
            sumbuf[...] = total
            acc[...] = value

        @pl.when(pl.program_id(2) == 0)
        def first():
            if current is None:
                maxbuf[...] = jnp.full((m, 128), -1.0e30, jnp.float32)
                sumbuf[...] = jnp.zeros((m, 128), jnp.float32)
                acc[...] = jnp.zeros((m, d), jnp.float32)
            else:
                k_now, v_now, new_mask = refs[:3]
                include(k_now[...], v_now[...], new_mask[...], None, None, True)

        include(
            kr[...],
            vr[...],
            old_mask[...] if carry is None else None,
            k_scale[...],
            v_scale[...],
            False,
        )

        @pl.when(pl.program_id(2) == n // block - 1)
        def finish():
            if carry is not None:
                old, mx, tot = jnp.split(old_mask[...], (d, d + 128), axis=1)
                peak = jnp.maximum(mx, maxbuf[...])
                a, b = jnp.exp(mx - peak), jnp.exp(maxbuf[...] - peak)
                merged = (
                    jnp.tile(a, (1, d // 128)) * old
                    + jnp.tile(b, (1, d // 128)) * acc[...]
                )
                out[...] = jnp.concatenate(
                    (merged, peak, a * tot + b * sumbuf[...]), axis=-1
                )
            elif partial:
                out[...] = jnp.concatenate((acc[...], maxbuf[...], sumbuf[...]), axis=1)
            else:
                inv = lax.reciprocal(jnp.maximum(sumbuf[...], 1))
                out[...] = (acc[...] * jnp.tile(inv, (1, d // 128))).astype(q.dtype)

    def old(offset):
        return pl.BlockSpec((block, d), lambda h, t, b: (b, h + offset))

    def now(offset):
        return pl.BlockSpec((None, length, d), lambda h, t, b: (h + offset, 0, 0))

    def factor(offset):
        return pl.BlockSpec((None, 1, block), lambda h, t, b: (h + offset, 0, b))

    queries = pl.BlockSpec((None, m, d), lambda h, t, b: (h, t, 0))
    scales = scale[:, None, :]
    width = d + 256 if partial or carry is not None else d
    output = pl.BlockSpec((None, m, width), lambda h, t, b: (h, t, 0))
    extra_specs = []
    extra = []
    if current is not None:
        fresh = jnp.pad(
            current.transpose(1, 0, 2), ((0, 0), (0, length - rows), (0, 0))
        )
        extra = [fresh, fresh, keep[:, n:]]
        extra_specs = [
            now(0),
            now(groups),
            pl.BlockSpec((qt, length), lambda h, t, b: (t, 0)),
        ]
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(
            (*query.shape[:-1], width), jnp.float32 if width > d else q.dtype
        ),
        grid=(groups, batches, n // block),
        in_specs=[
            queries,
            old(0),
            old(groups),
            factor(0),
            factor(groups),
            output
            if carry is not None
            else pl.BlockSpec((qt, block), lambda h, t, b: (t, b)),
            *extra_specs,
        ],
        out_specs=output,
        input_output_aliases={5: 0} if carry is not None else {},
        scratch_shapes=[pltpu.VMEM((m, dim), jnp.float32) for dim in (128, 128, d)],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=82 * 1024**2 if m > 128 else None,
            dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY),
        ),
        interpret=interpret,
        name="gemma4_stream_attention",
    )(
        query,
        data,
        data,
        scales,
        scales,
        keep[:, :n] if carry is None else carry,
        *extra,
    )
    if carry is not None:
        return out
    out = (
        out.reshape(groups, rows + pad, ratio, width)
        .transpose(1, 0, 2, 3)
        .reshape(rows + pad, heads, width)[:rows]
    )
    if partial:
        return Partial(out[..., d], out[..., d + 128], out[..., :d])
    return out
