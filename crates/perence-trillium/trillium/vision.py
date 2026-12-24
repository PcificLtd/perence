import base64
import io
import json
from collections import deque
from concurrent.futures import CancelledError
from functools import partial
from itertools import batched
from pathlib import Path
from threading import Lock
from typing import NamedTuple

import jax
import jax.numpy as jnp
import ml_dtypes as md
import numpy as np
from jax import lax
from jax import pallas as pl
from PIL import Image as Picture
from PIL import ImageOps, UnidentifiedImageError

from .kernels import dot, gemma_jit
from .model import rotate
from .output import rms
from .schedule import Image


def read_image(url):
    mime, _, payload = url.partition(",")
    if mime not in {
        "data:image/png;base64",
        "data:image/jpeg;base64",
        "data:image/webp;base64",
    }:
        raise ValueError("expected a PNG, JPEG or WebP data URL")
    try:
        with Picture.open(
            io.BytesIO(base64.b64decode(payload, validate=True)),
            formats=["PNG", "JPEG", "WEBP"],
        ) as image:
            if image.width * image.height > 16_777_216:
                raise ValueError("oversize image")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Picture.DecompressionBombError) as e:
        raise ValueError("invalid image") from e


def patches(tokens, rows, tok):
    indices = [i for i, t in enumerate(tokens) if t == tok.image_token_id]
    if len(indices) != len(rows):
        raise ValueError("image count differs from chat template")
    images = []
    result = []
    left = 0
    for i, embedding in zip(indices, rows, strict=True):
        result.extend(tokens[left:i])
        result.append(tok.boi_token_id)
        images.append(Image(len(result), embedding))
        result.extend([tok.image_token_id] * len(embedding))
        result.append(tok.eoi_token_id)
        left = i + 1
    result.extend(tokens[left:])
    return result, images


class ViewLayer(NamedTuple):
    qkv: np.ndarray
    out: np.ndarray
    up: np.ndarray
    down: np.ndarray
    norms: np.ndarray
    q_norm: np.ndarray
    k_norm: np.ndarray


def view_layer(get):
    def matrix(name):
        return get(name + "_proj.linear.weight")

    return ViewLayer(
        np.concatenate([matrix("self_attn." + k) for k in "qkv"]),
        matrix("self_attn.o"),
        np.concatenate([matrix("mlp." + k) for k in ("gate", "up")]),
        matrix("mlp.down"),
        np.stack(
            [
                get(k + "_layernorm.weight")
                for k in (
                    "input",
                    "post_attention",
                    "pre_feedforward",
                    "post_feedforward",
                )
            ]
        ),
        get("self_attn.q_norm.weight"),
        get("self_attn.k_norm.weight"),
    )


def group_patches(positions, num, k):
    points = positions[(positions >= 0).all(axis=-1)]
    if len(points) != num * k * k or not np.array_equal(
        points, positions[: len(points)]
    ):
        raise ValueError("inconsistent spatial padding")
    w, h = points.max(axis=0) + 1
    if (
        w % k
        or h % k
        or w * h != len(points)
        or len(np.unique(points[:, 0] + w * points[:, 1])) != len(points)
    ):
        raise ValueError("invalid spatial patch grid")
    groups = points[:, 0] // k + (w // k) * (points[:, 1] // k)
    return np.argsort(groups, kind="stable").reshape(num, k * k).astype("i")


def axial(positions, d):
    freq = jnp.asarray(
        100 ** (-np.arange(d // 4, dtype=np.float64) / (d // 4)), jnp.float32
    )
    theta = positions[:, None, :, None].astype(jnp.float32) * freq
    return jnp.cos(theta).astype(jnp.bfloat16), jnp.sin(theta).astype(jnp.bfloat16)


def view_attention(q, k, v, valid, interpret=False):
    n, heads, d = q.shape
    count = 128 if n <= 128 else 256
    width = ((d + 127) // 128) * 128

    def prepare(x):
        return jnp.pad(x.transpose(1, 0, 2), ((0, 0), (0, 0), (0, width - d)))

    shape = (heads, n, width)
    bias = jnp.where(jnp.arange(n) < valid, 0.0, -1e30)[None, :]

    def attend(query, key, value, offset, out):
        z = dot(query[...], key[...]) + offset[...]
        numer = jnp.exp(z - jnp.max(z, axis=-1, keepdims=True))
        prob = (numer / jnp.sum(numer, axis=-1, keepdims=True)).astype(q.dtype)
        context = lax.dot_general(
            prob,
            value[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        out[...] = context.astype(q.dtype)

    queries = pl.BlockSpec((None, count, width), lambda h, r: (h, r, 0))
    keys = pl.BlockSpec((None, n, width), lambda h, r: (h, 0, 0))
    result = pl.pallas_call(
        attend,
        out_shape=jax.ShapeDtypeStruct(shape, q.dtype),
        grid=(heads, n // count),
        in_specs=[queries, keys, keys, pl.BlockSpec((1, n), lambda h, r: (0, 0))],
        out_specs=queries,
        interpret=interpret,
        name="gemma4_vision_attention",
    )(prepare(q), prepare(k), prepare(v), bias)
    return result[:, :, :d].transpose(1, 0, 2)


def linear(x, w):
    return dot(x, w).astype(x.dtype)


@partial(gemma_jit, static_argnames=("interpret",))
def visual_block(h, layer, trig, valid, *, interpret=False):
    d = layer.q_norm.shape[0]
    rows = len(h)
    parts = linear(rms(h, layer.norms[0]), layer.qkv).reshape(rows, 3, -1, d)

    def xy(x, scale):
        return rotate(rms(x, scale).reshape(rows, -1, 2, d // 2), trig).reshape(x.shape)

    q = xy(parts[:, 0], layer.q_norm)
    k = xy(parts[:, 1], layer.k_norm)
    v = rms(parts[:, 2])
    out = view_attention(q, k, v, valid, interpret)
    h = h + rms(linear(out.reshape(rows, -1), layer.out), layer.norms[1])
    gate, up = jnp.split(linear(rms(h, layer.norms[2]), layer.up), 2, -1)
    x = jax.nn.gelu(gate.astype("float32"), approximate=True).astype(h.dtype) * up
    return h + rms(linear(x, layer.down), layer.norms[3])


@gemma_jit
def features(pixels, xy, table, weight):
    x = pixels.astype(jnp.bfloat16)
    hidden = linear((x - 0.5) * 2, weight)
    points = table[0, xy[:, 0]] + table[1, xy[:, 1]]
    return hidden + points, axial(xy, 72)


def ensure_active(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError


def vision_layers(inputs, layers, cancel=None):
    pending = deque()
    depth = 4 if len(inputs) < 3 else 3
    states = [h for h, _, _ in inputs]
    for layer in layers:
        if len(pending) == depth:
            jax.block_until_ready(pending.popleft())
        ensure_active(cancel)
        weights = jax.device_put(layer)
        states = [
            visual_block(h, weights, trig, valid)
            for h, (_, trig, valid) in zip(states, inputs, strict=True)
        ]
        pending.append(states[-1])
    return states


@gemma_jit
def pool(h, groups, bias, scale, projection):
    patches = h[groups].astype(jnp.float32).mean(axis=1).astype(h.dtype)
    x = (
        patches.astype("float32") * h.shape[-1] ** 0.5 - bias.astype("float32")
    ) * scale.astype("float32")
    return linear(rms(x.astype(h.dtype)), projection)


class Vision:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = Lock()
        self.ready = False

    def _load(self):
        from contextlib import ExitStack

        from safetensors import safe_open
        from transformers.models.gemma4.image_processing_pil_gemma4 import (
            Gemma4ImageProcessorPil,
        )

        self.processor = Gemma4ImageProcessorPil.from_pretrained(
            self.path, local_files_only=True
        )
        index = json.loads((self.path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        with ExitStack() as stack:
            files = {}

            def get(k):
                name = "model." + k
                shard = index[name]
                if Path(shard).name != shard:
                    raise ValueError("invalid vision shard")
                if shard not in files:
                    files[shard] = stack.enter_context(
                        safe_open(self.path / shard, framework="numpy")
                    )
                return files[shard].get_tensor(name)

            self.projection = get("embed_vision.embedding_projection.weight")
            self.bias = get("vision_tower.std_bias")
            self.scale = get("vision_tower.std_scale")
            self.table = get("vision_tower.patch_embedder.position_embedding_table")
            self.input = get("vision_tower.patch_embedder.input_proj.weight")
            self.layers = tuple(
                view_layer(lambda k, i=i: get(f"vision_tower.encoder.layers.{i}.{k}"))
                for i in range(27)
            )
        self.ready = True

    def _group(self, batch, cancel):
        ensure_active(cancel)
        inputs, groups = [], []
        table = jax.device_put(self.table[:, :840])
        weight = jax.device_put(self.input)
        for pixels, positions, size in batch:
            num = int(size)
            indices = group_patches(positions, num, 3)
            groups.append((np.pad(indices, ((0, 280 - num), (0, 0))), num))
            pos = np.maximum(positions, 0).astype("i")
            h, trig = features(
                np.pad(pixels, ((0, 2560 - len(pixels)), (0, 0))),
                np.pad(pos, ((0, 2560 - len(pos)), (0, 0))),
                table,
                weight,
            )
            inputs.append((h, trig, num * 9))
        hidden = vision_layers(inputs, self.layers, cancel)
        ensure_active(cancel)
        for h, (indices, num) in zip(hidden, groups, strict=True):
            rows = np.asarray(pool(h, indices, self.bias, self.scale, self.projection))[
                :num
            ]
            if (
                rows.shape != (num, 5376)
                or rows.dtype != md.bfloat16
                or not np.isfinite(rows).all()
            ):
                raise ValueError("invalid image embeddings")
            yield rows

    def project(self, images, cancel=None):
        with self.lock:
            ensure_active(cancel)
            if not self.ready:
                self._load()
            ensure_active(cancel)
            data = self.processor(images=images, return_tensors="np")
            inputs = zip(
                data.pixel_values,
                data.image_position_ids,
                data.num_soft_tokens_per_image,
                strict=True,
            )
            return [
                rows
                for batch in batched(inputs, 3)
                for rows in self._group(batch, cancel)
            ]
