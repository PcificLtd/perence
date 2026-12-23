import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from oracle import Int8, PREFIX


def check_layer(model, directory, layer):
    def read(name, width):
        path = directory / f"{name}-{layer:02}.f32"
        if not path.stat().st_size or path.stat().st_size % (width * 4):
            raise ValueError(f"invalid capture size for {path}")
        return torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(-1, width)).to(model.device)

    full = layer % 4 == 3
    prefix = f"{PREFIX}layers.{layer}." + ("self_attn." if full else "linear_attn.")
    x, gate = read("attn", 2048), read("gate", 4096)
    qkv = read("qkv", 9216 if full else 12288)
    spec = [("q_proj", 8192), ("k_proj", 512), ("v_proj", 512)] if full else [
        ("in_proj_qkv", 8192), ("in_proj_z", 4096)]
    results = {}

    def check(name, source, actual):
        expected = model.linear(source, prefix + name)
        if (expected.shape != actual.shape or len(source) != len(x)
                or not torch.isfinite(actual).all() or not torch.isfinite(expected).all()):
            raise ValueError(f"nonfinite or incompatible capture for {prefix + name}")
        diff = expected.view(torch.int32) != actual.view(torch.int32)
        results[name] = {"values": diff.numel(), "different": int(diff.sum()),
                         "max_abs": float((expected - actual).abs().amax())}

    for (name, _), part in zip(spec, qkv.split([width for _, width in spec], 1)):
        check(name, x, part)
    check("o_proj" if full else "out_proj", gate, read("proj", 2048))
    return {"layer": layer, "rows": len(x), "projections": results}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]

    def tensor(name):
        path = args.checkpoint / index[name]
        if path.parent != args.checkpoint:
            raise ValueError("invalid shard filename")
        with safe_open(path, framework="pt", device="cpu") as shard:
            return shard.get_tensor(name)

    model = Int8(tensor, args.device)
    checks = [check_layer(model, args.captures, i) for i in args.layers]
    different = sum(s["different"] for c in checks for s in c["projections"].values())
    print(json.dumps({"layers": checks, "different": different, "device": args.device}, allow_nan=False))
    if different:
        raise AssertionError(f"{different} projection values differ from independently quantized INT8")


if __name__ == "__main__":
    main()
