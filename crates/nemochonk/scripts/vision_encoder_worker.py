#!/usr/bin/env python3
import base64
import io
import ipaddress
import json
import math
import socket
import struct
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PATCH_SIZE = 14
MERGE_SIZE = 2
MAX_IMAGE_SIZE = 1540
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
MAX_DECODED_PIXELS = 25_000_000
ROPE_THETA = 10000.0
NUM_LAYERS = 30
NUM_HEADS = 16
HEAD_DIM = 128

Image.MAX_IMAGE_PIXELS = MAX_DECODED_PIXELS


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def precompute_2d_rope(h_patches: int, w_patches: int, device: torch.device):
    freqs = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM))
    freqs_h = freqs[0::2]
    freqs_w = freqs[1::2]
    pos_h = torch.arange(h_patches, device=device, dtype=torch.float32)
    pos_w = torch.arange(w_patches, device=device, dtype=torch.float32)
    grid_h, grid_w = torch.meshgrid(pos_h, pos_w, indexing="ij")
    ang_h = torch.outer(grid_h.reshape(-1), freqs_h)
    ang_w = torch.outer(grid_w.reshape(-1), freqs_w)
    angles = torch.cat([ang_h, ang_w], dim=-1)
    return torch.cos(angles), torch.sin(angles)


def apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack([out1, out2], dim=-1).flatten(-2).to(x.dtype)


def _validate_public_host(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    if not host:
        raise ValueError("missing hostname in image_url")
    infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    if not infos:
        raise ValueError("unable to resolve image_url host")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"blocked non-public image_url address: {ip}")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch_public_image_bytes(url: str, max_redirects: int = 3) -> bytes:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    current = url
    for _ in range(max_redirects + 1):
        _validate_public_host(current)
        req = urllib.request.Request(current, headers={"User-Agent": "Perence-NemoChonk/1.0"})
        try:
            with opener.open(req, timeout=15) as resp:
                raw = resp.read(MAX_DOWNLOAD_BYTES + 1)
                if len(raw) > MAX_DOWNLOAD_BYTES:
                    raise ValueError("remote image exceeds 20 MiB limit")
                return raw
        except urllib.error.HTTPError as err:
            if err.code in (301, 302, 303, 307, 308):
                loc = err.headers.get("Location")
                if not loc:
                    raise ValueError("redirect missing Location header") from err
                current = urllib.parse.urljoin(current, loc)
                if not (current.startswith("http://") or current.startswith("https://")):
                    raise ValueError("redirect to non-http(s) scheme blocked") from err
                continue
            raise
    raise ValueError("too many redirects fetching remote image")


def load_image_from_url(url: str) -> Image.Image:
    if url.startswith("data:"):
        if len(url) > (MAX_DOWNLOAD_BYTES * 4) // 3 + 256:
            raise ValueError("data: image_url exceeds 20 MiB limit")
        _, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
        if len(raw) > MAX_DOWNLOAD_BYTES:
            raise ValueError("decoded image exceeds 20 MiB limit")
        return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    if url.startswith("http://") or url.startswith("https://"):
        raw = _fetch_public_image_bytes(url)
        return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    raise ValueError("unsupported image_url scheme; only data: and http(s):// are permitted")


class PixtralVisionEncoder:
    def __init__(self, weights_path: Path, device: str = "cuda"):
        self.device = torch.device(device)
        raw = load_file(str(weights_path), device=device)
        self.w = {k: v.to(dtype=torch.bfloat16, device=self.device) for k, v in raw.items()}
        del raw
        self.mean = torch.tensor(CLIP_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.rope_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _preprocess(self, img: Image.Image) -> tuple[torch.Tensor, int, int]:
        w, h = img.size
        if max(w, h) > MAX_IMAGE_SIZE:
            scale = MAX_IMAGE_SIZE / float(max(w, h))
            w = max(PATCH_SIZE * MERGE_SIZE, int(round(w * scale)))
            h = max(PATCH_SIZE * MERGE_SIZE, int(round(h * scale)))
        unit = PATCH_SIZE * MERGE_SIZE
        new_w = min((MAX_IMAGE_SIZE // unit) * unit, max(unit, int(math.ceil(w / unit)) * unit))
        new_h = min((MAX_IMAGE_SIZE // unit) * unit, max(unit, int(math.ceil(h / unit)) * unit))
        if (new_w, new_h) != img.size:
            img = img.resize((new_w, new_h), Image.BICUBIC)
        arr = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).reshape(new_h, new_w, 3)
        x = arr.to(device=self.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        x = (x - self.mean) / self.std
        return x.to(torch.bfloat16), new_h // PATCH_SIZE, new_w // PATCH_SIZE

    @torch.inference_mode()
    def encode(self, url: str) -> tuple[int, int, bytes]:
        img = load_image_from_url(url)
        pix, hp, wp = self._preprocess(img)

        conv_w = self.w["vision_encoder.patch_conv.weight"]
        conv_b = self.w.get("vision_encoder.patch_conv.bias")
        x = F.conv2d(pix, conv_w, bias=conv_b, stride=PATCH_SIZE)
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = rms_norm(x, self.w["vision_encoder.ln_pre.weight"], 1e-5)

        key = (hp, wp)
        rope = self.rope_cache.get(key)
        if rope is None:
            rope = precompute_2d_rope(hp, wp, self.device)
            if len(self.rope_cache) < 64:
                self.rope_cache[key] = rope
        cos, sin = rope
        bsz, n_tok, dim = x.shape

        for i in range(NUM_LAYERS):
            p = f"vision_encoder.transformer.layers.{i}"
            h = rms_norm(x, self.w[f"{p}.attention_norm.weight"], 1e-5)
            q = F.linear(h, self.w[f"{p}.attention.wq.weight"]).view(bsz, n_tok, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            k = F.linear(h, self.w[f"{p}.attention.wk.weight"]).view(bsz, n_tok, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            v = F.linear(h, self.w[f"{p}.attention.wv.weight"]).view(bsz, n_tok, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            q = apply_2d_rope(q, cos, sin)
            k = apply_2d_rope(k, cos, sin)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            attn = attn.transpose(1, 2).contiguous().view(bsz, n_tok, dim)
            x = x + F.linear(attn, self.w[f"{p}.attention.wo.weight"])

            h = rms_norm(x, self.w[f"{p}.ffn_norm.weight"], 1e-5)
            gate = F.silu(F.linear(h, self.w[f"{p}.feed_forward.w1.weight"]))
            up = F.linear(h, self.w[f"{p}.feed_forward.w3.weight"])
            x = x + F.linear(gate * up, self.w[f"{p}.feed_forward.w2.weight"])

        x = rms_norm(x, self.w["pre_mm_projector_norm.weight"], 1e-5)
        mh, mw = hp // MERGE_SIZE, wp // MERGE_SIZE
        img_feat = x.view(1, hp, wp, -1).permute(0, 3, 1, 2).contiguous()
        x_unfolded = F.unfold(img_feat, kernel_size=MERGE_SIZE, stride=MERGE_SIZE)
        x_merged = x_unfolded.transpose(1, 2).squeeze(0).contiguous()
        x_merged = F.linear(
            x_merged,
            self.w["patch_merger.merging_layer.weight"],
            self.w.get("patch_merger.merging_layer.bias"),
        )

        x_proj = F.linear(
            x_merged,
            self.w["vision_language_adapter.w_in.weight"],
            self.w.get("vision_language_adapter.w_in.bias"),
        )
        x_proj = F.gelu(x_proj, approximate="tanh")
        out = F.linear(
            x_proj,
            self.w["vision_language_adapter.w_out.weight"],
            self.w.get("vision_language_adapter.w_out.bias"),
        ).to(torch.bfloat16).contiguous()
        raw_bytes = out.view(torch.uint16).cpu().numpy().tobytes()
        return mh, mw, raw_bytes

    @torch.inference_mode()
    def warmup(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (28, 28), color=(128, 128, 128)).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self.encode(f"data:image/png;base64,{b64}")
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()


def main():
    weights_path = Path(sys.argv[1])
    encoder = PixtralVisionEncoder(weights_path, device="cuda")
    encoder.warmup()
    sys.stderr.write(f"PIXTRAL_VISION_READY: {weights_path}\n")
    sys.stderr.flush()
    stdout_bin = sys.stdout.buffer

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            mh, mw, payload = encoder.encode(req["url"])
            stdout_bin.write(struct.pack("<III", 0, mh, mw))
            stdout_bin.write(payload)
            stdout_bin.flush()
        except Exception as exc:
            sys.stderr.write(f"PIXTRAL_VISION_ERR: {exc}\n")
            sys.stderr.flush()
            stdout_bin.write(struct.pack("<III", 1, 0, 0))
            stdout_bin.flush()


if __name__ == "__main__":
    main()
