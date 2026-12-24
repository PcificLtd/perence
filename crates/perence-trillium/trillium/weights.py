import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import ml_dtypes as md
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .layout import Gemma

FP8 = md.float8_e4m3fn
BF16 = md.bfloat16
GEMMA = Gemma()


class Linear(NamedTuple):
    data: np.ndarray
    scale: np.ndarray


class Layer(NamedTuple):
    qkv: Linear
    out: Linear
    up: Linear
    down: Linear
    norms: np.ndarray
    q_norm: np.ndarray
    k_norm: np.ndarray
    scalar: np.ndarray


class Weights(NamedTuple):
    embedding: np.ndarray
    norm: np.ndarray
    layers: tuple[Layer, ...]
    projection: Linear | None = None


def quantize(matrix, *, pool=None):
    rows, cols = matrix.shape
    values = np.empty((rows, cols), FP8)
    scale = np.empty(rows, np.float32)
    block = max(1, 2**21 // cols)

    def convert(start):
        part = slice(start, start + block)
        x = matrix[part].astype(np.float32)
        peak = np.abs(x).max(axis=1)
        if not np.isfinite(peak).all():
            raise ValueError("weights must be finite")
        bound = np.where(
            peak > 0, np.maximum(peak, 448 * np.finfo(np.float32).tiny), 448
        )
        scale[part] = bound / 448
        x *= 448
        x /= bound[:, None]
        values[part] = x

    starts = range(0, rows, block)
    if pool and rows > block:
        list(pool.map(convert, starts))
    else:
        for offset in starts:
            convert(offset)
    return Linear(values, scale)


def dequantize(linear):
    return linear.data.astype(np.float32) * linear.scale[:, None]


def _source(read, name, shape):
    a = read(name)
    if a.dtype != BF16 or a.shape != shape:
        raise ValueError(f"{name}: expected BF16 {shape}, got {a.dtype} {a.shape}")
    return a


def read_layer(read, model, full):
    h, d = model.hidden, model.head_size(full)
    q, kv = model.heads * d, model.kv_width(full)
    m = model.intermediate

    def projection(*items):
        chunks = [
            quantize(_source(read, name + ".weight", shape)) for name, shape in items
        ]
        if len(chunks) == 1:
            return chunks[0]
        return Linear(*(np.concatenate(xs) for xs in zip(*chunks)))

    def norm(name, n):
        a = _source(read, name, (n,)).astype(np.float32)
        if not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite")
        return a

    qkv = [("self_attn.q_proj", (q, h)), ("self_attn.k_proj", (kv, h))]
    if not full:
        qkv.append(("self_attn.v_proj", (kv, h)))
    names = (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    )
    return Layer(
        projection(*qkv),
        projection(("self_attn.o_proj", (h, q))),
        projection(("mlp.gate_proj", (m, h)), ("mlp.up_proj", (m, h))),
        projection(("mlp.down_proj", (h, m))),
        np.stack([norm(name + ".weight", h) for name in names]),
        norm("self_attn.q_norm.weight", d),
        norm("self_attn.k_norm.weight", d),
        norm("layer_scalar", 1),
    )


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _path(i):
    return "shared.safetensors" if i < 0 else f"layer-{i:02d}.safetensors"


def pack(source, target, model=GEMMA, workers=4, with_head=False):
    start = time.monotonic()
    source, target = Path(source), Path(target)
    model.check_config(json.loads((source / "config.json").read_text()))
    mapping = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = set(mapping.values())
    if any(
        Path(s).name != s or not s.endswith(".safetensors") or (source / s).is_symlink()
        for s in shards
    ):
        raise ValueError("invalid checkpoint shard")
    target.mkdir(mode=0o700)
    with ExitStack() as stack:
        readers = {
            s: stack.enter_context(safe_open(source / s, framework="numpy"))
            for s in shards
        }

        def tensor(name):
            key = "model.language_model." + name
            return readers[mapping[key]].get_tensor(key)

        def convert(i):
            if i < 0:
                shared = _source(
                    tensor, "embed_tokens.weight", (model.vocab, model.hidden)
                )
                final = _source(tensor, "norm.weight", (model.hidden,)).astype(
                    np.float32
                )
                if not np.isfinite(final).all() or not np.isfinite(shared).all():
                    raise ValueError("shared weights must be finite")
                tensors = {"embedding": shared.view(np.uint16), "norm": final}
            else:
                layer = read_layer(
                    lambda key: tensor(f"layers.{i}.{key}"), model, model.layer_types[i]
                )
                tensors = {}
                for k, v in layer._asdict().items():
                    if isinstance(v, Linear):
                        tensors[k] = v.data.view(np.uint8)
                        tensors[k + "_scale"] = v.scale
                    else:
                        tensors[k] = v
            path = target / _path(i)
            save_file(tensors, path)
            return path.name, _digest(path)

        with ThreadPoolExecutor(workers) as pool:
            hashes = dict(pool.map(convert, range(-1, len(model.layer_types))))
    if with_head:
        hashes.update(add_head(target, workers))
    manifest = {"format": "perence-e4m3fn-v1", "model": asdict(model), "sha256": hashes}
    tmp = target / "pending"
    tmp.write_text(json.dumps(manifest, sort_keys=True))
    tmp.rename(target / "manifest.json")
    print(
        json.dumps(
            {
                "pack_s": time.monotonic() - start,
                "bytes": sum((target / n).stat().st_size for n in hashes),
                "workers": workers,
            }
        ),
        flush=True,
    )


def add_head(target, workers):
    embedding = mapped(target / _path(-1))["embedding"].view(BF16)
    path = target / "output.safetensors"
    with ThreadPoolExecutor(workers) as pool:
        pieces = list(
            pool.map(quantize, np.array_split(embedding, min(len(embedding), workers)))
        )
    save_file(
        {
            "data": np.concatenate([p.data for p in pieces]).view(np.uint8),
            "scale": np.concatenate([p.scale for p in pieces]),
        },
        path,
    )
    return {path.name: _digest(path)}


def mapped(path):
    if path.is_symlink():
        raise ValueError("invalid packed shard")
    types = {"F32": np.float32, "U8": np.uint8, "U16": np.uint16}
    result = {}
    with safe_open(path, framework="numpy") as f:
        buf = np.memmap(path, dtype=np.uint8, mode="r")
        offset = 8 + int.from_bytes(buf[:8], "little")
        for name in f.offset_keys():
            tensor = f.get_slice(name)
            dtype = types.get(tensor.get_dtype())
            if dtype is None:
                raise ValueError("invalid packed tensor type")
            shape = tensor.get_shape()
            value = np.frombuffer(
                buf, dtype=dtype, offset=offset, count=math.prod(shape)
            ).reshape(shape)
            result[name] = value
            offset += value.nbytes
        if offset != buf.nbytes:
            raise ValueError("incomplete packed shard")
    return result


def load(target, model=GEMMA, verify=False, put=lambda x: x, workers=2, compact=False):
    target = Path(target)
    manifest = json.loads((target / "manifest.json").read_text())
    if manifest.get("format") != "perence-e4m3fn-v1" or manifest.get("model") != asdict(
        model
    ):
        raise ValueError("incompatible packed model")

    def read(i):
        path = target / _path(i)
        if verify and _digest(path) != manifest["sha256"][path.name]:
            raise ValueError(f"{path.name} checksum mismatch")
        t = mapped(path)
        if i < 0:
            embedding = t["embedding"].view(BF16)
            if not compact:
                return put(embedding), put(t["norm"]), None
            output = target / "output.safetensors"
            if output.name not in manifest["sha256"] or (
                verify and _digest(output) != manifest["sha256"][output.name]
            ):
                raise ValueError(
                    "expected a verified compact projection, pack with --with-head"
                )
            head = mapped(output)
            return (
                embedding,
                put(t["norm"]),
                Linear(put(head["data"].view(FP8)), put(head["scale"])),
            )

        def matrix(k):
            return Linear(put(t[k].view(FP8)), put(t[k + "_scale"]))

        return Layer(
            *(matrix(k) for k in Layer._fields[:4]),
            *(put(t[k]) for k in Layer._fields[4:]),
        )

    with ThreadPoolExecutor(workers) as pool:
        parts = pool.map(read, range(-1, len(model.layer_types)))
        embedding, norm, projection = next(parts)
        return Weights(embedding, norm, tuple(parts), projection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--with-head", action="store_true")
    args = parser.parse_args()
    pack(args.source, args.target, workers=args.workers, with_head=args.with_head)
