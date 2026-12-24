import json
from pathlib import Path

import ml_dtypes as md
import numpy as np
import pytest
from safetensors.numpy import save_file

from trillium.layout import Gemma
from trillium.weights import FP8, dequantize, load, pack, quantize, read_layer

SMALL = Gemma(32, 64, 4, 2, 1, 8, 16, 16, 128, 1, 1)


def sample_layer(m, full, rng):
    def weight(*shape):
        return (rng.normal(size=shape) * 0.1).astype(md.bfloat16)

    h, d, q, k = (
        m.hidden,
        m.head_size(full),
        m.heads * m.head_size(full),
        m.kv_width(full),
    )
    values = {
        "input_layernorm.weight": weight(h),
        "post_attention_layernorm.weight": weight(h),
        "pre_feedforward_layernorm.weight": weight(h),
        "post_feedforward_layernorm.weight": weight(h),
        "self_attn.q_norm.weight": weight(d),
        "self_attn.k_norm.weight": weight(d),
        "layer_scalar": weight(1),
        "self_attn.q_proj.weight": weight(q, h),
        "self_attn.k_proj.weight": weight(k, h),
        "self_attn.o_proj.weight": weight(h, q),
        "mlp.up_proj.weight": weight(m.intermediate, h),
        "mlp.gate_proj.weight": weight(m.intermediate, h),
        "mlp.down_proj.weight": weight(h, m.intermediate),
    }
    if not full:
        values["self_attn.v_proj.weight"] = weight(k, h)
    return values


def make_source(root, model=SMALL):
    rng = np.random.default_rng(30)
    config = {
        "hidden_size": model.hidden,
        "intermediate_size": model.intermediate,
        "num_attention_heads": model.heads,
        "num_key_value_heads": model.local_heads,
        "num_global_key_value_heads": model.global_heads,
        "head_dim": model.local_dim,
        "global_head_dim": model.global_dim,
        "sliding_window": model.window,
        "vocab_size": model.vocab,
        "num_hidden_layers": len(model.layer_types),
        "layer_types": [
            "full_attention" if f else "sliding_attention" for f in model.layer_types
        ],
        "attention_k_eq_v": True,
        "attention_bias": False,
        "enable_moe_block": False,
        "tie_word_embeddings": True,
        "num_kv_shared_layers": 0,
        "hidden_activation": "gelu_pytorch_tanh",
        "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1e6,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
        },
    }
    (root / "config.json").write_text(
        json.dumps({"text_config": config, "model_type": "gemma4"})
    )
    data = {
        "embed_tokens.weight": rng.normal(size=(model.vocab, model.hidden)).astype(
            md.bfloat16
        ),
        "norm.weight": np.ones(model.hidden, dtype=md.bfloat16),
    }
    for i, f in enumerate(model.layer_types):
        data.update(
            {f"layers.{i}.{k}": v for k, v in sample_layer(model, f, rng).items()}
        )
    weights = {f"model.language_model.{k}": v for k, v in data.items()}
    parts = [dict(list(weights.items())[i::2]) for i in (0, 1)]
    files = [f"part-{i}.safetensors" for i in (0, 1)]
    mapping = {}
    for part, path in zip(parts, files):
        save_file(part, root / path)
        mapping.update({k: path for k in part})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )
    return data


def test_fp8_roundtrip():
    src = np.array(
        [
            [0, 0, 0, 0],
            [2.5, -3.25, 0.1, 0.01],
            [100, 0, 1, -20],
            [1e-10, 2e-11, 4e-11, 6e-12],
        ],
        np.float32,
    )
    linear = quantize(src)
    assert linear.data.dtype == md.float8_e4m3fn == FP8
    assert linear.scale.shape == (4,)
    assert np.isfinite(linear.scale).all() and (linear.scale > 0).all()
    np.testing.assert_allclose(dequantize(linear), src, rtol=0.063, atol=1e-14)
    np.testing.assert_array_equal(
        np.abs(linear.data.astype("f")).max(axis=-1), [0, 448, 448, 448]
    )
    for invalid in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match="finite"):
            quantize(np.array([[invalid]]))


@pytest.mark.parametrize("full", [False, True])
def test_attn_projection_order_and_norm_precision(full):
    weights = sample_layer(SMALL, full, np.random.default_rng(9))
    layer = read_layer(weights.__getitem__, SMALL, full)
    groups = ["q", "k"] if full else ["q", "k", "v"]
    expected = np.concatenate([weights[f"self_attn.{g}_proj.weight"] for g in groups])
    assert layer.qkv.data.shape == SMALL.projections(full)[0]
    np.testing.assert_allclose(
        dequantize(layer.qkv), expected.astype("f"), rtol=0.063, atol=2e-6
    )
    np.testing.assert_array_equal(layer.norms[0], weights["input_layernorm.weight"])
    np.testing.assert_array_equal(layer.scalar, weights["layer_scalar"])
    weights["self_attn.q_proj.weight"] = np.ones((1, 2), dtype=md.bfloat16)
    with pytest.raises(ValueError, match="q_proj"):
        read_layer(weights.__getitem__, SMALL, full)


def test_pack_round_trip_two_shards_and_tamper(tmp_path: Path):
    data = make_source(tmp_path)
    target = tmp_path / "packed"
    pack(tmp_path, target, SMALL, workers=2)
    weights = load(target, SMALL, verify=True)
    np.testing.assert_array_equal(weights.embedding, data["embed_tokens.weight"])
    assert weights.embedding.dtype == md.bfloat16
    assert len(weights.layers) == 2
    assert weights.layers[1].qkv.data.dtype == md.float8_e4m3fn
    np.testing.assert_array_equal(
        weights.layers[0].down.data,
        quantize(data["layers.0.mlp.down_proj.weight"]).data,
    )
    with pytest.raises(FileExistsError):
        pack(tmp_path, target, SMALL)
    part = next(target.glob("*.safetensors"))
    with part.open("r+b") as f:
        f.seek(-1, 2)
        old = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([old[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        load(target, SMALL, verify=True)


def test_refuses_partial_pack_and_bad_path(tmp_path):
    make_source(tmp_path)
    path = tmp_path / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["weight_map"]["model.language_model.layers.1.self_attn.o_proj.weight"] = (
        "../part-0.safetensors"
    )
    path.write_text(json.dumps(index))
    target = tmp_path / "bad"
    with pytest.raises(ValueError, match="shard"):
        pack(tmp_path, target, SMALL, workers=1)
    assert not (target / "manifest.json").exists()


def test_weight_loader_keeps_host_pages_read_only_and_views_the_pack_directly(tmp_path):
    from trillium.weights import mapped

    data = make_source(tmp_path)
    target = tmp_path / "packed"
    pack(tmp_path, target, SMALL, with_head=True)
    weights = load(target, SMALL, compact=True)
    np.testing.assert_array_equal(weights.embedding, data["embed_tokens.weight"])
    for value in (
        weights.embedding,
        weights.norm,
        weights.layers[0].qkv.data,
        weights.projection.scale,
    ):
        assert not value.flags.writeable
        assert value.flags.c_contiguous
    for item in target.glob("*.safetensors"):
        page = mapped(item)
        assert all(np.shares_memory(array, array.base) for array in page.values())
    with pytest.raises(ValueError, match="shard"):
        (tmp_path / "link.safetensors").symlink_to(target / "shared.safetensors")
        mapped(tmp_path / "link.safetensors")
    unsupported = tmp_path / "f64.safetensors"
    save_file({"data": np.ones((2, 128), np.float64)}, unsupported)
    with pytest.raises(ValueError, match="type"):
        mapped(unsupported)


def test_parallel_conversion_covers_last_rows_and_propagates_nonfinite_inputs():
    from concurrent.futures import ThreadPoolExecutor

    x = (
        np.random.default_rng(2908)
        .standard_normal((4157, 1024), dtype="f")
        .astype(md.bfloat16)
    )
    x[2048] = 0
    x[4096] = np.float32(2e-36)
    serial = quantize(x)
    with ThreadPoolExecutor(3) as pool:
        threaded = quantize(x, pool=pool)
        np.testing.assert_array_equal(threaded.data.view("u1"), serial.data.view("u1"))
        np.testing.assert_array_equal(
            threaded.scale.view("u4"), serial.scale.view("u4")
        )
        x[-1, -1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            quantize(x, pool=pool)
