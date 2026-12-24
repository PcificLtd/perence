import json

import jax
import jax.numpy as jnp
import ml_dtypes as md
import numpy as np
import pytest
from test_weights import SMALL, make_source

from trillium.layout import Layout
from trillium.model import Engine, History, Step, attention, mask, phases, rms, rotate
from trillium.weights import load, pack


def empty(n):
    return np.full(n, -1, dtype=np.int32)


def request(start, tokens, local, full, owner=0):
    pos = np.arange(start, start + len(tokens), dtype=np.int32)
    own = np.full(len(tokens), owner, dtype=np.int32)

    def history(cap, window):
        prev = empty(cap)
        old = np.arange(max(0, start - window + 1), start, dtype=np.int32)
        prev[old % cap] = old
        return History(np.where(prev >= 0, owner, -1).astype("i"), prev, pos % cap)

    return Step(
        np.array(tokens, "i"),
        own,
        pos,
        empty(len(tokens)),
        history(local, SMALL.window),
        history(full, full),
        np.arange(len(tokens), dtype="i"),
    )


def small_engine(root, dtype="bf16"):
    if not (root / "packed").exists():
        make_source(root)
        pack(root, root / "packed", SMALL)
    weights = load(root / "packed", SMALL)
    return Engine(jax.device_put(weights), Layout(128, 128, dtype, SMALL), "mixed")


def test_rotary_matches_noncontiguous_proportional_pairs():
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 16)
    inv = 1 / (1e6 ** (np.arange(0, 4, 2) / 16))
    c = np.cos(7 * inv)
    s = np.sin(7 * inv)
    expected = x.copy()
    expected[:, :, :2] = x[:, :, :2] * c - x[:, :, 8:10] * s
    expected[:, :, 8:10] = x[:, :, 8:10] * c + x[:, :, :2] * s
    y = rotate(jnp.asarray(x), phases(jnp.array([7]), 16, True))
    np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        rms(jnp.ones((4, 8)) * 2, jnp.arange(8)),
        np.broadcast_to(np.arange(8), (4, 8)),
        atol=2e-6,
    )


def test_local_window_bidirectional_images_and_isolation():
    owners = jnp.array([0, 0, 0, 0, 1, -1])
    pos = jnp.array([2, 3, 4, 5, 0, 0])
    images = jnp.array([-1, 9, 9, -1, 9, -1])
    old = History(jnp.array([0, 0, 1, -1]), jnp.array([0, 1, 2, -1]), jnp.arange(6))
    local = mask(owners, pos, images, old, 3)
    full = mask(owners, pos, images, old, None)
    assert np.flatnonzero(local[0]).tolist() == [0, 1, 4]
    assert np.flatnonzero(local[1]).tolist() == [1, 4, 5, 6]
    assert np.flatnonzero(full[1]).tolist() == [0, 1, 4, 5]
    assert np.flatnonzero(local[3]).tolist() == [5, 6, 7]
    assert np.flatnonzero(local[4]).tolist() == [8]
    assert not local[5].any()


def test_grouped_attention_no_inverse_sqrt_scale_and_no_leak():
    rng = np.random.default_rng(223)
    q, k, v = [
        rng.normal(size=shape).astype("f")
        for shape in ((3, 4, 16), (9, 2, 16), (9, 2, 16))
    ]
    allowed = np.array(
        [[1, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 1, 0, 0], [0] * 9], bool
    )
    out = np.array(
        attention(jnp.array(q), jnp.array(k), jnp.array(v), jnp.array(allowed))
    )
    for t in range(2):
        for head in range(4):
            scores = k[allowed[t], head // 2] @ q[t, head]
            prob = np.exp(scores - scores.max())
            ref = prob @ v[allowed[t], head // 2] / prob.sum()
            np.testing.assert_allclose(out[t, head], ref, atol=2e-6)
    assert np.isfinite(out).all()
    assert not out[2].any()


@pytest.mark.parametrize("dtype,tol", [("bf16", 0.002), ("fp8", 0.002)])
def test_split_decode_matches_unsplit_and_cache_aliasing(tmp_path, dtype, tol):
    engine = small_engine(tmp_path, dtype)
    ids = list(range(2, 25))
    expected = np.asarray(engine.forward(request(0, ids, 128, 128)))
    assert np.isfinite(expected).all()
    assert expected.max() <= 30 and expected.min() >= -30
    actual = []
    for start, count in ((0, 7), (7, 14), (21, 1), (22, 1)):
        actual.append(
            np.asarray(
                engine.forward(request(start, ids[start : start + count], 128, 128))
            )
        )
    np.testing.assert_allclose(np.concatenate(actual), expected, atol=tol, rtol=tol)
    for state in engine.cache:
        assert state.data.dtype == (
            jnp.bfloat16 if dtype == "bf16" else jnp.float8_e4m3fn
        )
        assert (state.scale is None) == (dtype == "bf16")


def test_batch_cannot_attend_to_other_user_or_padding(tmp_path):
    engine = small_engine(tmp_path, "fp8")
    one = request(0, [6, 28, 14], 128, 128)
    ref = np.asarray(engine.forward(one))
    batch = request(0, [27, 56, 6, 28, 14, 0], 128, 128)._replace(
        owners=np.array([0, 0, 1, 1, 1, -1], "i"),
        positions=np.array([0, 1, 0, 1, 2, 0], "i"),
        select=np.array([2, 3, 4], "i"),
    )
    np.testing.assert_allclose(engine.forward(batch), ref, atol=0.002, rtol=0.002)


def test_entire_stack_matches_transformers_with_the_same_projection_weights(tmp_path):
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    from trillium.weights import dequantize

    engine = small_engine(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())["text_config"]
    cfg.update(
        model_type="gemma4_text",
        hidden_size_per_layer_input=0,
        use_bidirectional_attention=None,
        use_double_wide_mlp=False,
    )
    config = Gemma4TextConfig(**cfg)
    config._attn_implementation = "eager"
    hf = Gemma4ForCausalLM(config).eval().to(dtype=torch.bfloat16)
    m = SMALL

    def put(dest, src):
        dest.data.copy_(torch.from_numpy(np.array(src, dtype=np.float32)))

    put(hf.model.embed_tokens.weight, engine.weights.embedding)
    put(hf.model.norm.weight, engine.weights.norm)
    for block, layer, full in zip(
        hf.model.layers, engine.weights.layers, m.layer_types
    ):
        width = m.heads * m.head_size(full)
        qkv = dequantize(jax.device_get(layer.qkv))
        a = block.self_attn
        put(a.q_proj.weight, qkv[:width])
        put(a.k_proj.weight, qkv[width : width + m.kv_width(full)])
        if not full:
            put(a.v_proj.weight, qkv[width + m.kv_width(full) :])
        put(a.o_proj.weight, dequantize(jax.device_get(layer.out)))
        put(a.q_norm.weight, layer.q_norm)
        put(a.k_norm.weight, layer.k_norm)
        gate, up = np.split(dequantize(jax.device_get(layer.up)), 2)
        put(block.mlp.gate_proj.weight, gate)
        put(block.mlp.up_proj.weight, up)
        put(block.mlp.down_proj.weight, dequantize(jax.device_get(layer.down)))
        for norm, weight in zip(
            (
                block.input_layernorm,
                block.post_attention_layernorm,
                block.pre_feedforward_layernorm,
                block.post_feedforward_layernorm,
            ),
            layer.norms,
        ):
            put(norm.weight, weight)
        put(block.layer_scalar, layer.scalar)
    ids = [2, 23, 42, 11, 75, 56, 33, 31, 88, 60, 42, 26, 4, 11, 63, 7, 12, 21, 16]
    with torch.inference_mode():
        ref = (
            hf(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
        )
    actual = np.array(engine.forward(request(0, ids, 128, 128)), np.float32)
    assert np.linalg.norm(actual - ref) / np.linalg.norm(ref) < 0.035
    assert (actual.argmax(-1) == ref.argmax(-1)).mean() > 0.90


def test_patched_embeddings_enter_layer_zero_without_rescaling(tmp_path):
    from trillium.model import embed
    from trillium.schedule import Image, Scheduler

    engine = small_engine(tmp_path)
    s = Scheduler(engine.layout, 8, 2)
    patch = np.ones((2, SMALL.hidden), md.bfloat16)
    s.submit([2, 3, 4, 5, 6], 1, images=[Image(1, patch)])
    batch = s.plan()
    embeddings = embed(batch.step.tokens, engine.weights.embedding).at[1:3].set(patch)
    expected = engine.forward(batch.step, embeddings)
    np.testing.assert_allclose(engine.run(batch), expected)


def test_only_matching_live_history_is_read_even_when_writes_extend_above_it():
    from trillium.model import live_history

    own, pos = empty(8192), empty(8192)
    own[[14, 377, 1500, 4903]] = [1, 4, 16, 21]
    write = np.array([1222, 7050, 8192], "i")
    history = History(own, pos, write)
    for users, size in (
        ([1, 4, -1], 1024),
        ([1, 4, 16], 4096),
        ([21, 16, -1], 8192),
        ([30, -1, -1], 1024),
    ):
        cut = live_history(history, np.asarray(users, "i"))
        np.testing.assert_array_equal(cut.owners, own[:size])
        np.testing.assert_array_equal(cut.positions, pos[:size])
        np.testing.assert_array_equal(cut.write, write)


@pytest.mark.parametrize("dtype", ["fp8", "bf16"])
def test_reading_short_history_does_not_trim_or_redirect_cache_writes(tmp_path, dtype):
    make_source(tmp_path)
    pack(tmp_path, tmp_path / "packed", SMALL)
    weights = load(tmp_path / "packed", SMALL)
    engine = Engine(jax.device_put(weights), Layout(1536, 1536, dtype, SMALL), "mixed")
    ids = [6, 28, 14, 18]
    ref = engine.forward(request(0, ids, 1536, 1536))
    early = request(0, ids[:3], 1536, 1536)
    far = early.full._replace(write=np.array([1, 1450, 1370], "i"))
    engine.forward(early._replace(local=far, full=far))
    late = request(3, ids[3:], 1536, 1536)
    past = History(empty(1536), empty(1536), np.array([1371], "i"))
    past.owners[far.write] = 0
    past.positions[far.write] = [0, 1, 2]
    out = engine.forward(late._replace(local=past, full=past))
    np.testing.assert_allclose(out[0], ref[-1], atol=0.002, rtol=0.002)


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
def test_single_token_uses_verifier_row_layout_with_one_real_write(precision):
    from trillium.model import decode_tile, new_cache, update_cache

    single = request(4, [9], 128, 128)
    step = decode_tile(single)
    assert step.tokens.tolist() == [9] + [0] * 7
    assert step.positions.tolist() == [4] + [0] * 7
    assert step.owners.tolist() == [single.owners[0]] + [-1] * 7
    assert step.images.tolist() == [-1] * 8
    assert step.select.tolist() == [0]
    assert step.local.write.tolist() == step.full.write.tolist() == [4]
    multi = request(0, [9, 8, 7, 6], 128, 128)
    assert decode_tile(multi) is multi
    layout = Layout(128, 128, precision, model=SMALL)
    cache = new_cache(layout, False)
    x = jnp.ones((8, SMALL.local_heads, SMALL.local_dim), jnp.bfloat16)
    out, current, encoded = update_cache(cache, step.local.write, x, 2 * x)
    assert current.shape[0] == 8
    assert encoded.data.shape == (1, 2 * SMALL.kv_width(False))
    assert np.flatnonzero(np.any(np.asarray(out.data), axis=1)).tolist() == [4]
    if precision == "fp8":
        assert encoded.scale.shape == (2 * SMALL.local_heads, 1)
        assert np.flatnonzero(np.any(np.asarray(out.scale), axis=0)).tolist() == [4]
