import argparse
import contextlib
import hashlib
import json
import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F


PREFIX = "model.language_model."
EOS = 248044
VOCAB = 248320


def parse_prompts(stream):
    rows = []
    for line in stream:
        if not line.strip() or line.startswith("ready_s="):
            continue
        obj = json.loads(line)
        ids = obj.get("input_ids") if isinstance(obj, dict) else None
        if (not isinstance(ids, list) or not ids or len(ids) > 2048
                or obj.get("prompt_tokens", len(ids)) != len(ids)
                or any(type(i) != int or not 0 <= i < VOCAB for i in ids)):
            raise ValueError(f"expected a complete, valid prompt of 1 to 2048 tokens at row {len(rows)}")
        rows.append(ids)
    if not rows:
        raise ValueError("empty input")
    return rows


class Batch:
    def __init__(self, prompts, device):
        self.prompts = prompts
        self.ids = torch.tensor([i for p in prompts for i in p], device=device)
        self.size = len(prompts)
        self.width = max(map(len, prompts))
        self.pos = torch.tensor([i for p in prompts for i in range(len(p))], device=device)
        lengths = torch.tensor(list(map(len, prompts)), device=device)
        ends = lengths.cumsum(0)
        self.last = ends - 1
        col = torch.arange(self.width, device=device)
        starts = (ends - lengths)[:, None]
        self.padded = torch.minimum(starts + col, self.last[:, None]).flatten()
        self.valid = (col < lengths[:, None]).flatten().nonzero().flatten()

    def pad(self, x):
        return x.index_select(0, self.padded).reshape(self.size, self.width, *x.shape[1:])

    def pack(self, x):
        return x.flatten(0, 1).index_select(0, self.valid)


def unpack(packed, scales, global_scales):
    if (packed.dtype != torch.uint8 or packed.ndim != 3 or packed.size(-1) % 8
            or scales.shape != (*packed.shape[:2], packed.shape[2] // 8)
            or scales.dtype != torch.float8_e4m3fn or global_scales.numel() != packed.size(0)):
        raise ValueError("invalid expert quantization geometry")
    values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=packed.device)
    values = torch.cat((values, -values))
    codes = torch.arange(256, device=packed.device)
    table = torch.stack((values[codes % 16], values[codes // 16]), dim=-1)
    blocks = F.embedding(packed.int(), table).reshape(*scales.shape, 16)
    factor = scales.float() * global_scales.float().view(-1, 1, 1)
    return blocks.mul_(factor.unsqueeze(-1)).flatten(-2)


def ngram_ids(prompts, factors, sizes, offsets):
    contexts = []
    for prompt in prompts:
        previous = second = EOS
        for token in prompt:
            contexts.append((token, previous, second))
            second, previous = (EOS, EOS) if token == EOS else (previous, token)
    current, previous, second = (torch.tensor(contexts, dtype=torch.long) * factors).unbind(-1)
    pair = current ^ previous
    mixed = torch.stack((pair, pair ^ second), -1).repeat_interleave(sizes.numel() // 2, dim=-1)
    return mixed.remainder(sizes) + offsets


def normalize(x, weight, group=None):
    y = x.float().unflatten(-1, (-1, group or x.shape[-1]))
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (y.flatten(-2) * (1 + weight.float())).to(x.dtype)


def causal(x, kernel, batch, dilation=1):
    padded = batch.pad(x).transpose(1, 2)
    y = F.conv1d(padded, kernel, groups=x.shape[1], dilation=dilation,
                 padding=(kernel.shape[-1] - 1) * dilation)
    return F.silu(batch.pack(y[:, :, :batch.width].transpose(1, 2)))


def recurrent(q, k, v, log_decay, rate):
    def unit(x):
        x = x.float()
        x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return x.repeat_interleave(v.size(2) // x.size(2), dim=2)

    query = unit(q) / math.sqrt(q.size(-1))
    key = unit(k)
    decay = log_decay.float().exp()
    gain = rate.float().unsqueeze(-1)
    state = torch.zeros((v.size(0), v.size(2), k.size(-1), v.size(-1)), device=v.device)
    out = []
    for t in range(v.size(1)):
        state = state * decay[:, t, :, None, None]
        direction = key[:, t].unsqueeze(-1)
        prediction = (state * direction).sum(-2)
        update = gain[:, t] * (v[:, t].float() - prediction)
        state = state + direction * update.unsqueeze(-2)
        out.append((state * query[:, t].unsqueeze(-1)).sum(-2))
    return torch.stack(out, dim=1).to(q.dtype)


def rotate(x, positions):
    freq = 1. / (10000000. ** (torch.arange(32, device=x.device).float() / 32))
    phase = positions[:, None, None].float() * freq
    sine, cosine = phase.sin().to(x.dtype), phase.cos().to(x.dtype)
    a, b, rest = x.split([32, 32, x.size(-1) - 64], dim=-1)
    return torch.cat([a * cosine - b * sine, b * cosine + a * sine, rest], dim=-1)


def attend(q, k, v, batch):
    repeat = q.size(1) // k.size(1)
    q = batch.pad(q).transpose(1, 2)
    k = batch.pad(k).transpose(1, 2).repeat_interleave(repeat, dim=1)
    v = batch.pad(v).transpose(1, 2).repeat_interleave(repeat, dim=1)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    mask = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
    prob = scores.masked_fill(mask, -torch.inf).softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    return batch.pack((prob @ v).transpose(1, 2))


def expert_rows(x, weights, choices, project, *attributes, ranked=False):
    if not ranked:
        choices, order = choices.sort(dim=1)
        weights = weights.gather(1, order)
    experts, inverse, counts = choices.flatten().unique(sorted=True, return_inverse=True, return_counts=True)
    width = int(counts.max())
    index = inverse.argsort(stable=True)
    rank = torch.arange(index.numel(), device=x.device) - (counts.cumsum(0) - counts)[inverse[index]]
    dst = inverse[index] * width + rank
    src = index // choices.size(1)

    def group(values):
        work = values.new_zeros((experts.numel() * width, values.shape[-1]))
        work.index_copy_(0, dst, values.index_select(0, src))
        return work.unflatten(0, (-1, width))

    results = project(experts.tolist(), group(x), *map(group, attributes))
    assigned = torch.empty_like(results.flatten(0, 1)[:index.numel()])
    assigned.index_copy_(0, index, results.flatten(0, 1).index_select(0, dst))
    terms = assigned.reshape(*choices.shape, x.shape[-1])
    out = torch.zeros_like(x)
    for y, gain in zip(terms.unbind(1), weights.unsqueeze(-1).unbind(1)):
        if ranked:
            out.addcmul_(y, gain)
        else:
            out.add_(y * gain)
    return out


def compare(reference, measured):
    if (reference.shape != measured.shape or reference.ndim != 2 or not reference.numel()
            or not torch.isfinite(reference).all() or not torch.isfinite(measured).all()):
        raise ValueError("logits must be finite, nonempty, and have the same row and vocabulary counts")
    a, b = reference.double(), measured.double()
    diff = a - b
    p, q = a.log_softmax(-1), b.log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1)
    cosine = F.cosine_similarity(a, b)
    hits = a.argmax(-1).eq(b.argmax(-1))
    k = min(10, a.size(1))

    def highest(scores):
        return scores.argsort(dim=1, descending=True, stable=True)[:, :k].contiguous()

    overlap = (highest(a)[:, :, None] == highest(b)[:, None, :]).any(-1).double().mean(1)
    return {
        "rows": len(a),
        "vocab": a.size(1),
        "mean_cosine": float(cosine.mean()),
        "min_cosine": float(cosine.min()),
        "mean_kl_nats": float(kl.mean()),
        "max_kl_nats": float(kl.max()),
        "top1_agreement": float(hits.double().mean()),
        "top10_overlap": float(overlap.mean()),
        "rmse": float(diff.square().mean().sqrt()),
        "relative_l2": float(diff.norm() / a.norm().clamp_min(1e-30)),
        "max_abs": float(diff.abs().max()),
        "per_row": [{"cosine": float(c), "kl_nats": float(d), "top1": bool(hit), "top10_overlap": float(o)}
                    for c, d, hit, o in zip(cosine, kl, hits, overlap)]
    }


class Reference:
    attention = staticmethod(attend)
    delta = staticmethod(recurrent)
    attributes = ()
    trace = None
    ranked = False

    def __init__(self, tensor, device, dtype, nvfp4):
        self.cpu = tensor
        self.device = device
        self.dtype = dtype
        self.nvfp4 = nvfp4

    def weight(self, name):
        return self.cpu(name).to(device=self.device, dtype=self.dtype)

    def linear(self, x, name):
        return F.linear(x, self.weight(name + ".weight"))

    def retained(self, x, p):
        return x

    def mix(self, x, p, inject):
        norm = normalize(x, self.weight(p + "hc_norm.weight"), x.size(-1) // 4)
        low = F.silu(self.linear(norm, p + "input_mix_weight_down") / 4)
        gain = self.linear(low, p + "input_mix_weight_up").sigmoid()
        norm = self.retained(norm, p)
        mixed = (gain * norm).unflatten(-1, (4, -1)).mean(-2)
        if inject:
            return mixed, 2 * (self.linear(norm, p + "block_inject_weight") / 4).sigmoid()
        return mixed

    def lexicon(self, prompts, p):
        indices = ngram_ids(prompts, self.cpu(p + "layer_multipliers"),
                            self.cpu(p + "ngram_heads_vocab_sizes"), self.cpu(p + "ngram_heads_offsets"))
        n = indices.shape[0]
        ids = indices.flatten()
        p += "ngram_embedding."
        scale = self.cpu(p + "weight_scale").item() if self.nvfp4 else 1.
        height, dim = self.cpu(p + "shard_0.weight").shape
        embeddings = torch.empty((len(ids), dim), dtype=torch.float32)
        for i in (ids // height).unique().tolist():
            selected = (ids // height == i).nonzero().flatten()
            source = self.cpu(f"{p}shard_{i}.weight")
            selected_ids = ids.index_select(0, selected).remainder(height)
            raw = source.view(torch.uint8).index_select(0, selected_ids).view(source.dtype)
            embeddings.index_copy_(0, selected, raw.float() * scale)
        return embeddings.view(n, -1).to(device=self.device, dtype=self.dtype)

    def ple(self, x, p, batch):
        embeds = self.lexicon(batch.prompts, p + "ple_embedding.")
        keys = normalize(self.linear(embeds, p + "key_proj"), self.weight(p + "norm_key.weight"), 2048)
        queries = normalize(x, self.weight(p + "norm_query.weight"), 2048)
        gate = (keys * queries).unflatten(-1, (4, 2048)).sum(-1) / math.sqrt(2048.)
        gate = (gate.sign() * gate.abs().clamp_min(1e-6).sqrt()).sigmoid()
        values = self.linear(embeds, p + "value_proj")
        gated = (gate.unsqueeze(-1) * values.unsqueeze(1)).flatten(1)
        conv = normalize(gated, self.weight(p + "norm_conv.weight"), 2048)
        return gated + causal(conv, self.weight(p + "conv1d.weight"), batch, 3)

    def gdn(self, x, p, batch):
        qkv = causal(self.linear(x, p + "in_proj_qkv"), self.weight(p + "conv1d.weight"), batch)
        if self.trace:
            self.trace(p + "conv", qkv)
        q, k, v = batch.pad(qkv).unflatten(-1, (64, 128)).split([16, 16, 32], dim=2)
        dt = self.linear(x, p + "in_proj_a").float() + self.weight(p + "dt_bias")
        decay = -self.weight(p + "A_log").float().exp() * F.softplus(dt)
        beta = self.linear(x, p + "in_proj_b").sigmoid()
        y = batch.pack(self.delta(q, k, v, batch.pad(decay), batch.pad(beta)))
        if self.trace:
            self.trace(p + "mid", y.flatten(1))
        normalized = y.float() * torch.rsqrt(y.float().square().mean(-1, keepdim=True) + 1e-6)
        scaled = normalized.to(y.dtype) * self.weight(p + "norm.weight")
        gate = self.linear(x, p + "in_proj_z").float().sigmoid()
        return self.linear((scaled.flatten(1) * gate).to(x.dtype), p + "out_proj")

    def qsa(self, x, p, batch):
        q, gates = self.linear(x, p + "q_proj").unflatten(-1, (16, 512)).chunk(2, -1)
        k = self.linear(x, p + "k_proj").unflatten(-1, (2, 256))
        v = self.linear(x, p + "v_proj").unflatten(-1, (2, 256))
        q = rotate(normalize(q, self.weight(p + "q_norm.weight")), batch.pos)
        k = rotate(normalize(k, self.weight(p + "k_norm.weight")), batch.pos)
        y = self.attention(q, k, v, batch) * gates.sigmoid()
        return self.linear(y.flatten(1), p + "o_proj")

    def packed(self, p, ids, name, separate=False):
        def stack(suffix):
            return torch.stack([self.cpu(f"{p}{i}.{name}.{suffix}") for i in ids]).to(self.device)
        scales = stack("weight_scale_2")
        w = unpack(stack("weight"), stack("weight_scale"), torch.ones_like(scales) if separate else scales)
        return (w, scales.view(-1, 1, 1)) if separate else w.to(self.dtype)

    def experts(self, p, ids, x):
        def original(name):
            selected = self.cpu(p + name).index_select(0, torch.tensor(ids))
            return selected.to(device=self.device, dtype=self.dtype)

        if self.nvfp4:
            packed = partial(self.packed, p, ids)
            g = x @ packed("gate_proj").transpose(-1, -2)
            u = x @ packed("up_proj").transpose(-1, -2)
            down = packed("down_proj")
        else:
            g, u = (x @ original("gate_up_proj").transpose(-1, -2)).chunk(2, -1)
            down = original("down_proj")
        return (F.silu(g) * u) @ down.transpose(-1, -2)

    @staticmethod
    def route(logits):
        routing = logits.float().softmax(-1)
        weights, choices = routing.topk(8, dim=-1)
        return (weights / weights.sum(-1, keepdim=True)).to(logits.dtype), choices

    def mlp(self, x, p):
        weights, choices = self.route(self.linear(x, p + "gate"))
        if self.trace:
            self.trace(p + "ids", choices)
            self.trace(p + "routing", weights)
        result = expert_rows(x, weights, choices, partial(self.experts, p + "experts."),
                             *self.attributes, ranked=self.ranked)
        gate = self.linear(x, p + "shared_expert.gate_proj")
        up = self.linear(x, p + "shared_expert.up_proj")
        shared = self.linear(F.silu(gate) * up, p + "shared_expert.down_proj")
        gain = self.linear(x, p + "shared_expert_gate").sigmoid()
        return result.addcmul_(shared, gain) if self.ranked else result + gain * shared

    def run(self, prompts, observe):
        batch = Batch(prompts, self.device)
        embed = self.cpu(PREFIX + "embed_tokens.weight").index_select(0, batch.ids.cpu())
        streams = embed.to(device=self.device, dtype=self.dtype).repeat(1, 4)
        for i in range(40):
            p = f"{PREFIX}layers.{i}."
            if i == 1:
                streams = streams + self.ple(streams, p + "ple.", batch)
            if self.trace and i < 2:
                self.trace(p + "input", streams)
            x, gate = self.mix(streams, p + "attn_hyper_connection.", True)
            if i % 4 == 3:
                y = self.qsa(x, p + "self_attn.", batch)
            else:
                y = self.gdn(x, p + "linear_attn.", batch)
            streams = self.retained(streams, p) + (y[:, None] * gate[..., None]).flatten(1)
            if self.trace:
                self.trace(p + "attn_residual", streams)
            x, gate = self.mix(streams, p + "mlp_hyper_connection.", True)
            y = self.mlp(x, p + "mlp.")
            streams = self.retained(streams, p) + (y[:, None] * gate[..., None]).flatten(1)
            if self.trace:
                self.trace(p + "mlp.output", y)
                self.trace(p + "residual", streams)
            if observe is not None:
                observe(i, streams.index_select(0, batch.last))
        last = self.mix(streams.index_select(0, batch.last), PREFIX + "hyper_connection_mixer.", False)
        return self.linear(last, "lm_head").float().cpu()


class Trace:
    def __init__(self, directory, prompts, layers, rows, device):
        if (not layers or not rows or layers != sorted(set(layers)) or rows != sorted(set(rows))
                or min(layers) < 0 or max(layers) >= 40 or min(rows) < 0 or max(rows) >= len(prompts)):
            raise ValueError("trace layers and prompt indices must be in range, unique and sorted")
        self.directory = directory
        self.layers = set(layers)
        indices = [i in rows for i, prompt in enumerate(prompts) for _ in prompt]
        self.indices = torch.tensor(indices, device=device).nonzero().flatten()
        self.manifest = {"prompt_indices": rows, "lengths": [len(prompts[i]) for i in rows],
                         "layers": layers, "format": "unpadded token-major little-endian float32", "files": {}}

    def __call__(self, name, value):
        if not name.startswith(PREFIX + "layers."):
            return
        layer, stage = name.removeprefix(PREFIX + "layers.").split(".", 1)
        if int(layer) not in self.layers:
            return
        filename = f"trace-{int(layer):02}-{stage}.f32"
        selected = value.index_select(0, self.indices)
        sha = store(self.directory / filename, encode(selected))
        self.manifest["files"][filename] = {"shape": list(selected.shape), "sha256": sha}


def int8_rows(x, weights, intermediate=False):
    x = x.float()
    peak = x.abs().amax(-1, keepdim=True)
    scale = torch.where(peak > 0., (peak.double() / 127.).float(), 1.)
    if not weights and not intermediate:
        scale.clamp_min_(torch.finfo(torch.float32).tiny)
    values = x / scale if weights else x * scale.reciprocal()
    return values.round_().clamp_(-127, 127).to(torch.int8), scale


def int8_dot(q, w):
    if q.size(-1) != w.size(-1) or q.dtype != torch.int8 or w.dtype != torch.int8:
        raise ValueError("INT8 products require signed byte inputs of equal width")
    parts = ((a.float() @ b.float().mT).int() for a, b in zip(q.split(1024, -1), w.split(1024, -1)))
    total = next(parts)
    for part in parts:
        total.add_(part)
    return total


class Int8(Reference):
    ranked = True
    assumptions = [
        "Independent A100 INT8 arithmetic reference using original BF16 weights. Fresh text prompts and final-token logits.",
        "Symmetric row scales, ties to even, INT32 sum of exact partial products. A 1024-element signed byte dot fits the 24 significant bits of FP32.",
        "BF16 for sensitive projections and attention cache, FP32 residuals and recurrent state. Different summation order and transcendental approximations can affect expert selection.",
    ]

    def __init__(self, tensor, device):
        super().__init__(tensor, device, torch.float32, False)

    @staticmethod
    def route(logits):
        ids = logits.argsort(dim=-1, descending=True, stable=True)[..., :8]
        return logits.gather(-1, ids).softmax(-1), ids

    @staticmethod
    def attention(q, k, v, batch):
        return attend(q, k.bfloat16().float(), v.bfloat16().float(), batch)

    def project(self, x, source, expert, name=None):
        q, xs = int8_rows(x, False, expert and name is not None and name.endswith("down_proj"))
        if self.trace and name and name.endswith((".in_proj_qkv", ".q_proj", ".o_proj", ".out_proj",
                                                 ".shared_expert.gate_proj", ".shared_expert.down_proj")):
            self.trace(name + ".input", x)
            self.trace(name + ".q", q)
            self.trace(name + ".scale", xs)
        grouped = source.ndim == 3
        tile = 32 if grouped else 8192
        chunks = []
        for start in range(0, len(source), tile):
            rows = slice(start, start + tile) if grouped else slice(None)
            part = source[start:start + tile]
            w, ws = int8_rows(part.to(self.device), True)
            acc = int8_dot(q[rows], w).float()
            chunks.append((acc * ws.mT) * xs[rows] if expert else acc * (xs[rows] * ws.mT))
        return torch.cat(chunks, dim=0 if grouped else -1)

    def linear(self, x, name):
        expert = ".mlp.shared_expert." in name
        if (expert or name == "lm_head" or ".self_attn." in name
                or name.endswith((".in_proj_qkv", ".in_proj_z", ".out_proj"))):
            out = self.project(x, self.cpu(name + ".weight"), expert, name)
        else:
            if self.trace and name.endswith(".input_mix_weight_down"):
                self.trace(name + ".input", x)
            if not name.endswith(".shared_expert_gate"):
                x = x.bfloat16().float()
            out = super().linear(x, name)
        if self.trace:
            self.trace(name, out)
        return out

    def experts(self, p, ids, x):
        indices = torch.tensor(ids)

        def project(name, z):
            selected = self.cpu(p + name).index_select(0, indices)
            return self.project(z, selected, True, name)

        g, u = project("gate_up_proj", x).chunk(2, -1)
        return project("down_proj", F.silu(g) * u)


def fp4(x):
    a = x.abs()
    unit = torch.where(a < 2., .5, torch.where(a < 4., 1., 2.))
    return ((a / unit).round() * unit).clamp_max_(6.).copysign_(x)


def fp8(x):
    return x.clamp(-448., 448.).to(torch.float8_e4m3fn).float()


def matrix_scale(w):
    peak = w.abs().amax()
    return torch.where(peak > 0., (peak.double() / 384.).float(), 1.)


def scaled_blocks(x, g, matrix=False):
    blocks = x.float().unflatten(-1, (-1, 16))
    peak = blocks.abs().amax(-1)
    if matrix:
        raw = peak / (6. * g)
    else:
        raw = peak * (1. / 6.) * torch.where(g > 0., g.reciprocal(), 0.)
    scales = fp8(raw)
    effective = scales * g
    inv = torch.where(effective > (0. if matrix else 1e-30), effective.reciprocal(), 0.)
    return (fp4(blocks * inv.unsqueeze(-1)) * scales.unsqueeze(-1)).flatten(-2)


def activation(x, wide, scale):
    g = torch.where(wide, scale, 1.)
    return torch.where(wide, scaled_blocks(x, g), x.half().float()), g


def fp8_cache(x):
    peak = x.abs().amax(-1, keepdim=True)
    inv = torch.where(peak > 1e-30, 448. / peak, 0.)
    return fp8(x * inv) * (peak * (1. / 448.))


class Pr18(Reference):
    @staticmethod
    def route(logits):
        p = logits.softmax(-1)
        ids = p.argsort(dim=-1, descending=True, stable=True)[..., :8]
        selected = p.gather(-1, ids)
        return selected / selected.sum(-1, keepdim=True), ids

    @staticmethod
    def check_lengths(prompts):
        if max(map(len, prompts)) >= 64:
            raise ValueError("PR 18 proxy only covers short prompts below 64 tokens")

    assumptions = [
        "Software model of PR 18 (419d3475). Fresh, single-request text prefill with last-token scoring. No captured RTX logits.",
        "Blackwell launcher defaults. Dense matrix scale max/384, NVFP4 E2M1 blocks of 16 with E4M3 scales, published routed expert bytes. Sensitive projections retain BF16.",
        "BF16 residual storage after layer 0 from 32 tokens, FP8 key and value cache with one scale per token and head.",
        "Linear attention uses the recurrent rule below 8 tokens and a single BF16-rounded triangular solve for 8 to 63 tokens.",
        "FP32 matmul approximates native instruction order, FP16 partial sums, reductions, fused nonlinearities and cuBLASLt plan selection.",
        "No speculative draft, prefix reuse, co-batching, long-context kernels or representation of device-specific fallback paths.",
    ]

    def __init__(self, tensor, device, prompts, w4a16=False):
        super().__init__(tensor, device, torch.float32, True)
        self.check_lengths(prompts)
        self.length = torch.tensor([len(p) for p in prompts for _ in p], device=device)[:, None]
        self.attributes = (self.length,)
        self.short = torch.tensor([i for i, p in enumerate(prompts) if len(p) < 8], dtype=torch.long, device=device)
        self.w4a16 = w4a16
        self.assumptions = self.assumptions + ([
            "Diagnostic override. Every four-bit weight projection uses FP16 activations, unlike the stock Blackwell build."
        ] if w4a16 else [
            "FP16 on small projections and final scoring. W4A4 at 9+ tokens for eligible projections, with scale 1/16 on dense inputs.",
            "Routed expert input scale max/2688 or reused 1/16 in BF16 residual layers. Unit intermediate scale for M16 routed experts.",
        ])

    def retained(self, x, p):
        if p.startswith((PREFIX + "layers.0.", PREFIX + "hyper_connection_mixer.")):
            return x
        return torch.where(self.length >= 32, x.bfloat16().float(), x)

    def linear(self, x, name):
        w = self.weight(name + ".weight")
        first = name.startswith(PREFIX + "layers.0.")
        if name.endswith(".block_inject_weight"):
            return F.linear(x, w)
        if name.endswith((".mlp.gate", ".in_proj_a", ".in_proj_b", ".shared_expert_gate")):
            x = self.retained(x, name) if name.endswith(".shared_expert_gate") else torch.where(
                self.length >= 8, x.bfloat16().float(), x)
            return F.linear(x, w)
        if self.w4a16 or name == "lm_head" or name.startswith(PREFIX + "hyper_connection_mixer."):
            z, ag = x.half().float(), 1.
        else:
            wide = self.length >= 9
            scale = .0625
            if name.endswith(".input_mix_weight_up"):
                wide = (self.length >= 32) & (not first)
            elif name.endswith(".attn_hyper_connection.input_mix_weight_down"):
                if first or name.startswith(PREFIX + "layers.1."):
                    wide = (self.length >= 32) & (not first)
            elif name.endswith(".shared_expert.down_proj"):
                scale = (x.abs().amax(-1, keepdim=True) * (1. / 2688.)).clamp_min(1.)
            z, ag = activation(x, wide, scale)
        g = matrix_scale(w)
        parts = [F.linear(z, scaled_blocks(part, g, matrix=True)) for part in w.split(4096)]
        return torch.cat(parts, -1) * (g * ag)

    def experts(self, p, ids, x, length):
        def project(name, z, ag):
            w, wg = self.packed(p, ids, name, separate=True)
            return (z @ w.transpose(-1, -2)) * (wg * ag)

        scale = x.abs().amax(-1, keepdim=True) * (1. / 2688.)
        if not p.startswith(PREFIX + "layers.0."):
            scale = torch.where(length >= 32, .0625, scale)
        wide = (length >= 9) & (not self.w4a16)
        z, ag = activation(x, wide, scale)
        mid = F.silu(project("gate_proj", z, ag)) * project("up_proj", z, ag)
        return project("down_proj", *activation(mid, wide, 1.))

    def delta(self, q, k, v, log_decay, rate):
        if v.size(1) < 8:
            return recurrent(q, k, v, log_decay, rate)

        def unit(x):
            z = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
            return z.bfloat16().float().transpose(1, 2).repeat_interleave(v.size(2) // x.size(2), dim=1)

        key = unit(k)
        query = unit(q)
        beta = rate.transpose(1, 2).unsqueeze(-1)
        logs = log_decay.transpose(1, 2).cumsum(-1).unsqueeze(-1)
        decay = (logs - logs.mT).tril().exp().tril()
        lower = (beta * decay * (key @ key.mT)).tril(-1)
        eye = torch.eye(v.size(1), device=v.device).expand_as(lower)
        inv = torch.linalg.solve_triangular(lower, eye, upper=False, unitriangular=True)
        value = (v.transpose(1, 2) * beta).bfloat16().float()
        updates = (inv.bfloat16().float() @ value).bfloat16().float()
        scores = ((query @ key.mT) * decay).bfloat16().float()
        out = (scores @ updates).transpose(1, 2) / math.sqrt(q.size(-1))
        if self.short.numel():
            rows = [x[:, :7].index_select(0, self.short) for x in (q, k, v, log_decay, rate)]
            out[:, :7].index_copy_(0, self.short, recurrent(*rows))
        return out

    def attention(self, q, k, v, batch):
        wide = self.length[:, None] >= 8

        def stage(x):
            return batch.pad(torch.where(wide, x.bfloat16().float(), x)).transpose(1, 2)

        repeat = q.size(1) // k.size(1)
        q = stage(q)
        k = stage(fp8_cache(k)).repeat_interleave(repeat, dim=1)
        v = stage(fp8_cache(v)).repeat_interleave(repeat, dim=1)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        causal_mask = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
        scores.masked_fill_(causal_mask, -torch.inf)
        out = torch.zeros_like(q)
        total = torch.zeros_like(scores[..., :1])
        peak = torch.full_like(total, -torch.inf)
        use_bf16 = batch.pad(wide).transpose(1, 2)
        for s, values in zip(scores.split(32, -1), v.split(32, -2)):
            prev = peak
            peak = peak.maximum(s.amax(-1, keepdim=True))
            factor = (prev - peak).exp()
            prob = (s - peak).exp()
            total = total * factor + prob.sum(-1, keepdim=True)
            out = out * factor + torch.where(use_bf16, prob.bfloat16().float(), prob) @ values
        return batch.pack((out / total).transpose(1, 2))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(x):
    return x.float().cpu().numpy().astype("<f4", copy=False).tobytes()


def store(path, raw):
    with path.open("xb") as output:
        output.write(raw)
    return digest(raw)


def read_scores(directory, count):
    files = [directory / f"{i:04}.f32" for i in range(count)]
    if any(path.stat().st_size != VOCAB * 4 for path in files):
        raise ValueError("invalid comparison score file size")
    return torch.from_numpy(np.stack([np.fromfile(path, dtype="<f4") for path in files]))


@torch.inference_mode()
def main(argv=None):
    def indices(raw):
        return [int(value) for value in raw.split(",")]

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input")
    parser.add_argument("output", type=Path)
    parser.add_argument("--math", choices=("bf16", "fp32", "int8", "pr18", "pr18-w4a16"), default="bf16",
                        help="pr18 models fresh prompts of 1 to 63 tokens. pr18-w4a16 isolates activation rounding.")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--trace-layers", type=indices, help="comma-separated INT8 layer indices")
    parser.add_argument("--trace-rows", type=indices, help="comma-separated zero-based input indices for tracing")
    args = parser.parse_args(argv)
    if ((args.trace_layers is None) != (args.trace_rows is None)
            or (args.trace_layers and args.math != "int8")):
        raise ValueError("supply --trace-layers and --trace-rows together with --math int8")
    if args.threads < 1:
        raise ValueError("positive CPU thread count required")
    if args.input == "-":
        prompts = parse_prompts(sys.stdin)
    else:
        with Path(args.input).open() as stream:
            prompts = parse_prompts(stream)
    inputs = [digest(np.asarray(row, dtype="<i4").tobytes()) for row in prompts]
    measured = None
    if args.compare is not None:
        measured = read_scores(args.compare, len(prompts))
        manifest = args.compare / "manifest.json"
        if manifest.is_file():
            data = json.loads(manifest.read_bytes())
            if "input_sha256" in data and data["input_sha256"] != inputs:
                raise ValueError("comparison prompt identities differ")
    index = (args.checkpoint / "model.safetensors.index.json").read_bytes()
    files = json.loads(index)["weight_map"]
    nvfp4 = PREFIX + "layers.0.mlp.experts.0.gate_proj.weight" in files
    proxy = args.math.startswith("pr18")
    if args.math == "int8" and nvfp4:
        raise ValueError("INT8 validation requires the original BF16 checkpoint")
    if proxy:
        if not nvfp4:
            raise ValueError("PR 18 requires the NVFP4 checkpoint with per-expert scales")
        Pr18.check_lengths(prompts)
    if not nvfp4 and PREFIX + "layers.0.mlp.experts.gate_up_proj" not in files:
        raise ValueError("unknown checkpoint layout")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.bfloat16 if args.math == "bf16" else torch.float32
    metadata = {
        "reference": "NVFP4 expert weights dequantized with FP8 lexical table" if nvfp4 else "BF16 weights",
        "math": args.math,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "checkpoint_index_sha256": digest(index),
        "input_sha256": inputs,
        "lengths": list(map(len, prompts)),
        "logits": "little-endian float32, one full vocabulary per file",
    }
    probes = {}

    def observe(layer, value):
        filename = f"layer-{layer:02}.f32"
        probes[filename] = store(args.output / filename, encode(value))

    start = time.monotonic()
    with contextlib.ExitStack() as stack:
        handles = {}

        def tensor(name):
            file = files[name]
            if file not in handles:
                path = args.checkpoint / file
                if path.parent != args.checkpoint:
                    raise ValueError("invalid shard filename")
                handles[file] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            return handles[file].get_tensor(name)

        if proxy:
            model = Pr18(tensor, "cuda", prompts, args.math == "pr18-w4a16")
            label = "W4A16 activation diagnostic" if model.w4a16 else "Perence Blackwell NVFP4 software proxy"
            metadata.update(reference=label, assumptions=model.assumptions,
                            perence_commit="419d34757d92d1a54c6e163e44e436399f422703")
        elif args.math == "int8":
            model = Int8(tensor, "cuda")
            metadata.update(reference="Independent A100 INT8 arithmetic", assumptions=model.assumptions)
            if args.trace_layers:
                model.trace = Trace(args.output, prompts, args.trace_layers, args.trace_rows, "cuda")
                metadata["trace"] = model.trace.manifest
        else:
            model = Reference(tensor, "cuda", dtype, nvfp4)
        logits = model.run(prompts, observe if args.probes else None)
    metadata["elapsed_s"] = time.monotonic() - start
    metadata["peak_tensor_bytes"] = torch.cuda.max_memory_allocated()
    if tuple(logits.shape) != (len(prompts), VOCAB) or not torch.isfinite(logits).all():
        raise ValueError("unexpected reference logits")
    metadata["output_sha256"] = [store(args.output / f"{i:04}.f32", encode(row)) for i, row in enumerate(logits)]
    if probes:
        metadata["post_layer_final_token_sha256"] = probes
    if measured is not None:
        metadata["compared_sha256"] = [digest(encode(row)) for row in measured]
        metadata["comparison"] = compare(logits, measured)
    store(args.output / "manifest.json", (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode())
    report = {"reference": metadata["reference"], "math": args.math, "rows": len(prompts),
              "elapsed_s": metadata["elapsed_s"], "peak_tensor_bytes": metadata["peak_tensor_bytes"]}
    report.update({k: v for k, v in metadata.get("comparison", {}).items() if k != "per_row"})
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
