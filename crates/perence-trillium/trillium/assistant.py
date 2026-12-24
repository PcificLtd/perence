import json
import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open

from .flash import flash
from .kernels import activated, dense, dot, gemma_jit, tiled_dot
from .layout import proposal_shape
from .model import attention, finish_block, phases, rotate
from .output import rms
from .pages import unpack
from .weights import GEMMA, Linear, _source, quantize


class CrossLayer(NamedTuple):
    query: jax.Array | Linear
    out: jax.Array | Linear
    up: jax.Array | Linear
    down: jax.Array | Linear
    norms: jax.Array
    q_norm: jax.Array
    scalar: jax.Array


class Assistant(NamedTuple):
    pre: jax.Array
    layers: tuple[CrossLayer, ...]
    norm: jax.Array
    post: jax.Array
    table: jax.Array | Linear

    def expand(self, engine, batch):
        b = batch.step
        n = len(batch.outputs)
        cols = 1 + batch.lookahead
        width, _ = proposal_shape(n, batch.lookahead)
        rows = np.minimum(np.arange(width), n - 1) * cols
        positions = b.positions[rows]
        ids = b.owners[rows]
        masks = []
        model = engine.layout.model
        for history in (b.local, b.full):
            capacity = engine.layout.local if history is b.local else engine.layout.full
            keep = ids[:, None] == history.owners[None, :capacity]
            if history is b.local:
                keep &= positions[:, None] - history.positions[None, :] <= model.window
            keep[n:] = False
            masks.append(keep)
        if not any(mask[:, 1024:].any() for mask in masks):
            masks = [mask[:, :1024] for mask in masks]
        candidates = draft(
            b.tokens[rows],
            np.stack([j.hidden for j in batch.outputs])[rows // cols],
            positions,
            engine.cache[-2:],
            tuple(masks),
            self,
            engine.weights.projection,
            model=model,
            count=batch.lookahead,
        )

        def fill():
            b.tokens[: n * cols].reshape(n, cols)[:, 1:] = np.asarray(candidates)[:n]

        return fill


def check_capacity(layout, available, *, fp8=False):
    if not layout.compact:
        raise ValueError("assistant needs --compact")
    size = 487_559_688 if fp8 else 939_037_192
    spare = layout.check(available - size)
    if spare < 512 * 1024**2:
        raise MemoryError("assistant and cache leave insufficient scratch space")
    return spare


def load_assistant(path, model=GEMMA, *, fp8=False):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    text = cfg["text_config"]
    expected = {
        "num_attention_heads": model.heads,
        "head_dim": model.local_dim,
        "global_head_dim": model.global_dim,
        "num_key_value_heads": model.local_heads,
        "num_global_key_value_heads": model.global_heads,
        "num_kv_shared_layers": 4,
        "sliding_window": model.window,
        "vocab_size": model.vocab,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    }
    if (
        cfg.get("model_type") != "gemma4_assistant"
        or cfg.get("backbone_hidden_size") != model.hidden
        or cfg.get("use_ordered_embeddings")
        or any(text.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("assistant does not match target")
    h = text["hidden_size"]
    intermediate = text["intermediate_size"]
    with (
        safe_open(path / "model.safetensors", framework="numpy") as f,
        ThreadPoolExecutor(8) as pool,
    ):

        def read(name, *shape):
            return _source(f.get_tensor, name, shape)

        def project(x):
            return quantize(x, pool=pool) if fp8 else x

        def layer(i):
            d = model.head_size(i == 3)
            q = d * model.heads

            def get(name, *shape):
                return read(f"model.layers.{i}.{name}", *shape)

            return CrossLayer(
                project(get("self_attn.q_proj.weight", q, h)),
                project(get("self_attn.o_proj.weight", h, q)),
                project(
                    np.concatenate(
                        [
                            get("mlp." + name + "_proj.weight", intermediate, h)
                            for name in ("gate", "up")
                        ]
                    )
                ),
                project(get("mlp.down_proj.weight", h, intermediate)),
                np.stack(
                    [
                        get(s + "_layernorm.weight", h)
                        for s in (
                            "input",
                            "post_attention",
                            "pre_feedforward",
                            "post_feedforward",
                        )
                    ]
                ),
                get("self_attn.q_norm.weight", d),
                get("layer_scalar", 1),
            )

        return jax.device_put(
            Assistant(
                read("pre_projection.weight", h, 2 * model.hidden),
                tuple(layer(i) for i in range(4)),
                read("model.norm.weight", h),
                read("post_projection.weight", model.hidden, h),
                project(read("model.embed_tokens.weight", model.vocab, h)),
            )
        )


def candidate_scores(x, table, interpret=False):
    if not isinstance(table, Linear):
        return dot(x, table)
    a, scale = activated(x)
    padded = jnp.pad(a, ((0, -len(a) % 32), (0, 0)))
    scores = tiled_dot(padded, table.data, (32, 4096, a.shape[1]), interpret)
    return scores[: len(a)] * scale[:, None] * table.scale


def proposal_context(q, cache, allowed, fused, interpret=False):
    if fused:
        return flash(q, cache.data, cache.scale, None, allowed, interpret=interpret)
    old = unpack(cache, q.shape[-1], allowed.shape[1])
    return attention(q, *jnp.split(old, 2, axis=1), allowed)


def predict(hidden, embeddings, positions, cache, masks, weights, model):
    mode = "pallas" if isinstance(weights.table, Linear) else "bf16"
    h = dense(jnp.concatenate((embeddings, hidden), axis=-1), weights.pre, "bf16")
    for i, layer in enumerate(weights.layers):
        full = i == 3
        trig = phases(positions, model.head_size(full), full)
        q = dense(rms(h, layer.norms[0]), layer.query, mode).reshape(
            len(h), model.heads, -1
        )
        q = rotate(rms(q, layer.q_norm), trig)
        context = proposal_context(q, cache[full], masks[full], mode == "pallas")
        h = finish_block(h, layer, context, mode)
    x = rms(h, weights.norm)
    return dense(x, weights.post, "bf16"), candidate_scores(x, weights.table)


def lookup(data, ids):
    if len(ids) != 1:
        return data[ids]
    tile = jax.lax.dynamic_slice_in_dim(data, ids[0] // 32 * 32, 32)
    return jax.lax.dynamic_slice_in_dim(
        jax.lax.optimization_barrier(tile), ids[0] % 32, 1
    )


@partial(gemma_jit, static_argnames=("model", "count"))
def draft(ids, hidden, positions, cache, masks, weights, table, *, model, count):
    scale = jnp.asarray(math.sqrt(model.hidden), jnp.bfloat16)

    def step(carry, _):
        tokens, state = carry
        rows = (
            lookup(table.data, tokens).astype(jnp.float32) * table.scale[tokens, None]
        )
        inputs = rows.astype(jnp.bfloat16) * scale
        state, logits = predict(state, inputs, positions, cache, masks, weights, model)
        next_ids = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        return (next_ids, state), next_ids

    return jax.lax.scan(step, (ids, hidden), None, length=count)[1].T
