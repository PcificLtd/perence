import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trillium.vision import (
    axial,
    group_patches,
    view_attention,
    view_layer,
    visual_block,
)


def test_pooling_is_spatial_not_consecutive_and_skips_padding():
    points = np.array(
        [[x, y] for y in range(3) for x in range(6)] + [[-1, -1]] * 7, "i"
    )
    groups = group_patches(points, 2, 3)
    assert groups.shape == (2, 9)
    assert set(groups[0]) == {0, 1, 2, 6, 7, 8, 12, 13, 14}
    assert set(groups[1]) == {3, 4, 5, 9, 10, 11, 15, 16, 17}
    with pytest.raises(ValueError):
        group_patches(points, 3, 3)
    points[0] = points[1]
    with pytest.raises(ValueError):
        group_patches(points, 2, 3)


def test_pallas_visual_attention_includes_future_and_excludes_padding():
    q, k, v = [
        jax.random.normal(jax.random.key(i), (256, 2, 72)).astype(jnp.bfloat16)
        for i in range(3)
    ]
    enabled = 211
    output = view_attention(q, k, v, enabled, interpret=True)
    scores = jnp.einsum(
        "thd,shd->hts", q, k[:enabled], preferred_element_type=jnp.float32
    )
    ref = jnp.einsum(
        "hts,shd->thd", jax.nn.softmax(scores, -1).astype(v.dtype), v[:enabled]
    )
    assert output.shape == q.shape and output.dtype == q.dtype
    np.testing.assert_allclose(
        output.astype("f"), ref.astype("f"), atol=0.016, rtol=0.015
    )


def test_axial_patch_coordinates_with_separate_xy_frequencies():
    pos = jnp.array([[5, 9], [0, 3]])
    cosine, sine = axial(pos, 72)
    assert cosine.shape == (2, 1, 2, 18)
    for axis in range(2):
        angles = np.array(pos[:, axis, None]) / (100 ** (np.arange(18) / 18))[None]
        np.testing.assert_allclose(
            cosine[:, 0, axis, :].astype("f"), np.cos(angles), atol=0.0021
        )
        np.testing.assert_allclose(
            sine[:, 0, axis, :].astype("f"), np.sin(angles), atol=0.0021
        )


def test_vision_layer_matches_transformers_with_original_weights():
    import torch
    from transformers import Gemma4VisionConfig
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4VisionEncoderLayer,
        Gemma4VisionRotaryEmbedding,
    )

    torch.manual_seed(913)
    cfg = Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        num_hidden_layers=1,
        rope_parameters={"rope_type": "axial", "rope_theta": 100.0},
    )
    cfg._attn_implementation = "eager"
    layer = Gemma4VisionEncoderLayer(cfg, 0).eval().to(torch.bfloat16)
    weights = view_layer(
        lambda key: layer.state_dict()[key].float().numpy().astype(jnp.bfloat16)
    )
    states = torch.randn((1, 128, 32), dtype=torch.bfloat16)
    coords = torch.tensor([[[i % 16, i // 16] for i in range(128)]])
    phase = Gemma4VisionRotaryEmbedding(cfg)(states, coords)
    with torch.inference_mode():
        ref = layer(
            states, attention_mask=None, position_embeddings=phase, position_ids=coords
        )[0]
    data = jnp.asarray(states[0].float().numpy(), jnp.bfloat16)
    y = visual_block(
        data, weights, axial(jnp.array(coords[0].numpy()), 8), 128, interpret=True
    )
    np.testing.assert_allclose(
        np.asarray(y).astype("f"), ref.float().numpy(), atol=0.13, rtol=0.045
    )
    assert (
        np.linalg.norm(y.astype("f") - ref.float().numpy())
        / np.linalg.norm(ref.float().numpy())
        < 0.027
    )


@pytest.mark.parametrize("count", [1, 2, 3])
def test_layer_upload_once_per_photo_group_with_bounded_transfers(monkeypatch, count):
    from trillium import vision

    live = set()
    transfers = []

    def put(i):
        live.add(i)
        assert len(live) <= (4 if count < 3 else 3)
        transfers.append(i)
        return i

    def apply(h, i, trig, valid):
        assert i in live and i == len(h)
        assert trig + 17 == valid
        return h + ((trig, i),)

    def wait(h):
        assert h[-1][0] == count - 1
        live.remove(h[-1][1])

    monkeypatch.setattr(vision.jax, "device_put", put)
    monkeypatch.setattr(vision, "visual_block", apply)
    monkeypatch.setattr(vision.jax, "block_until_ready", wait)
    result = vision.vision_layers([((), i, 17 + i) for i in range(count)], range(27))
    assert result == [tuple((i, j) for j in range(27)) for i in range(count)]
    assert transfers == list(range(27))


def test_on_chip_position_lookup_matches_host_patches():
    from trillium.vision import features, linear

    rng = np.random.default_rng(791)
    pixels = rng.random((128, 12), dtype=np.float32)
    pos = rng.integers(0, 48, size=(128, 2), dtype=np.int32)
    table = rng.normal(size=(2, 48, 64)).astype(jnp.bfloat16)
    weight = rng.normal(size=(64, 12)).astype(jnp.bfloat16)
    points = table[0, pos[:, 0]] + table[1, pos[:, 1]]
    hidden = linear((jnp.asarray(pixels, jnp.bfloat16) - 0.5) * 2, weight)
    states, trig = features(pixels, pos, table, weight)
    np.testing.assert_array_equal(states, hidden + points)
    np.testing.assert_array_equal(trig, axial(pos, 72))


def test_image_abort_stops_future_layer_uploads(monkeypatch):
    import threading
    from concurrent.futures import CancelledError

    from trillium import vision

    signal = threading.Event()
    transfers = []

    def layer(h, weight, trig, mask):
        signal.set()
        return h

    monkeypatch.setattr(vision.jax, "device_put", transfers.append)
    monkeypatch.setattr(vision, "visual_block", layer)
    with pytest.raises(CancelledError):
        vision.vision_layers([(3, 2, 1)], range(27), signal)
    assert transfers == [0]
    lazy = vision.Vision(".")
    monkeypatch.setattr(
        lazy, "_load", lambda: pytest.fail("loaded for a departed user")
    )
    with pytest.raises(CancelledError):
        lazy.project([], signal)
