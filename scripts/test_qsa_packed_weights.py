"""Compare the 30 packed Qwen4 attention indexer tensors with the source checkpoint."""

import json
import sys
from pathlib import Path


def read_header(stream):
    return json.loads(stream.read(int.from_bytes(stream.read(8), "little")))


def check_indexer(image, checkpoint):
    weights = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with image.open("rb") as packed:
        assert packed.read(8) == b"Q4BIN001"
        header = read_header(packed)
        tensors = {t["name"]: t for t in header["tensors"]}
        for layer in range(3, 40, 4):
            for part in ("index_qk_proj", "q_layernorm", "k_layernorm"):
                name = f"model.language_model.layers.{layer}.self_attn.indexer.{part}.weight"
                assert name in tensors, f"missing packed tensor {name}"
                tensor = tensors[name]
                with (checkpoint / weights[name]).open("rb") as shard:
                    src = read_header(shard)[name]
                    start, end = src["data_offsets"]
                    shard.seek(start, 1)
                    assert tensor["shape"] == src["shape"], name
                    assert tensor["dtype"] == "Bf16" and src["dtype"] == "BF16", name
                    assert tensor["len"] == end - start, name
                    packed.seek(header["data_offset"] + tensor["offset"])
                    data = packed.read(tensor["len"])
                    assert len(data) == end - start and data == shard.read(end - start), name


if __name__ == "__main__":
    check_indexer(Path(sys.argv[1]), Path(sys.argv[2]))
    print("All 30 packed indexer tensors match the checkpoint.")
