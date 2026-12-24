import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_weights import SMALL

from trillium.pages import Cache


def create_fixture(path):
    import torch
    from safetensors.torch import save_file
    from transformers import (
        Gemma4AssistantConfig,
        Gemma4AssistantForCausalLM,
        Gemma4TextConfig,
    )

    torch.manual_seed(851)
    text = Gemma4TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=8,
        global_head_dim=16,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        sliding_window=16,
        vocab_size=128,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        num_kv_shared_layers=4,
        use_bidirectional_attention=None,
        use_double_wide_mlp=False,
        attention_k_eq_v=True,
        final_logit_softcapping=None,
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1e6,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
        },
    )
    config = Gemma4AssistantConfig(text_config=text, backbone_hidden_size=32)
    config._attn_implementation = "eager"
    hf = Gemma4AssistantForCausalLM(config).eval().to(dtype=torch.bfloat16)
    config_dict = config.to_dict()
    config_dict["text_config"].update(
        global_head_dim=SMALL.global_dim, num_global_key_value_heads=SMALL.global_heads
    )
    (path / "config.json").write_text(json.dumps(config_dict))
    save_file(
        {k: t for k, t in hf.state_dict().items() if k != "lm_head.weight"},
        str(path / "model.safetensors"),
    )
    return hf


def test_same_position_cross_attention_matches_gemma_assistant(tmp_path):
    import torch

    from trillium.assistant import load_assistant, predict

    hf = create_fixture(tmp_path)
    rng = np.random.default_rng(79)

    def rand(shape):
        return jnp.asarray(rng.standard_normal(shape) * 0.3, jnp.bfloat16)

    def tensor(a):
        return torch.from_numpy(np.array(a, "f")).to(torch.bfloat16)

    weights = load_assistant(tmp_path, SMALL)
    assert weights.table.shape == (128, 32)
    batch, n = 2, 12
    embeddings = rand((batch, 32))
    hidden = rand((batch, 32))
    pos = jnp.array([7, 11], jnp.int32)
    masks = jnp.arange(n)[None, :] <= pos[:, None]
    shared = {}
    cache = []
    for full in [False, True]:
        k, v = [
            rand((n, SMALL.kv_heads(full), SMALL.head_size(full))) for _ in range(2)
        ]
        cache.append(Cache(jnp.concatenate((k, v), axis=1).reshape(n, -1), None))
        shared["full_attention" if full else "sliding_attention"] = tuple(
            tensor(x).transpose(0, 1)[None].repeat(batch, 1, 1, 1) for x in (k, v)
        )
    with torch.no_grad():
        expected = hf(
            inputs_embeds=tensor(jnp.concatenate((embeddings, hidden), -1))[:, None, :],
            position_ids=tensor(pos).long()[:, None],
            attention_mask=tensor(masks).long(),
            shared_kv_states=shared,
        )
    fn = jax.jit(lambda h, x: predict(h, x, pos, cache, (masks, masks), weights, SMALL))
    next_h, logits = fn(hidden, embeddings)
    for actual, orig in [
        (next_h, expected.last_hidden_state),
        (logits, expected.logits),
    ]:
        ref = orig.float().numpy()[:, 0]
        assert np.linalg.norm(np.array(actual, "f") - ref) / np.linalg.norm(ref) < 0.04
        np.testing.assert_array_equal(actual.argmax(-1), ref.argmax(-1))


def test_assistant_requires_matching_target_before_data_is_loaded(tmp_path):
    from trillium.assistant import load_assistant

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4_assistant",
                "backbone_hidden_size": 1536,
                "text_config": {},
            }
        )
    )
    with pytest.raises(ValueError, match="assistant"):
        load_assistant(tmp_path)


@pytest.mark.parametrize("tokens", [[0], [31], [32], [127], [37, 1, 0, 127]])
def test_draft_lookup_preserves_tile_layout_and_vocabulary_boundaries(tokens):
    from trillium.assistant import lookup

    data = jnp.asarray(
        np.random.default_rng(261).normal(size=(128, 256)), jnp.float8_e4m3fn
    )
    ids = jnp.array(tokens, dtype=jnp.int32)
    result = jax.jit(lookup)(data, ids)
    np.testing.assert_array_equal(result, np.asarray(data)[tokens])
    if len(tokens) == 1:
        program = jax.make_jaxpr(lookup)(data, ids)
        first_slice = next(
            eq for eq in program.jaxpr.eqns if eq.primitive.name == "dynamic_slice"
        )
        assert first_slice.params["slice_sizes"] == (32, 256)


def test_packed_proposer_keeps_sensitive_boundaries_in_bfloat_and_halves_table(
    tmp_path,
):
    from trillium.assistant import load_assistant
    from trillium.weights import quantize

    create_fixture(tmp_path)
    w = load_assistant(tmp_path, SMALL)
    q = load_assistant(tmp_path, SMALL, fp8=True)
    for key in ("pre", "post", "norm"):
        np.testing.assert_array_equal(getattr(w, key), getattr(q, key))
    assert q.pre.dtype == q.post.dtype == jnp.bfloat16
    pairs = [(w.table, q.table)]
    for a, b in zip(w.layers, q.layers, strict=True):
        pairs.extend(
            (getattr(a, k), getattr(b, k)) for k in ("query", "out", "up", "down")
        )
        for key in ("norms", "q_norm", "scalar"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    for base, packed in pairs:
        ref = quantize(np.asarray(base))
        assert packed.data.dtype == jnp.float8_e4m3fn
        np.testing.assert_array_equal(packed.data, ref.data)
        np.testing.assert_array_equal(packed.scale, ref.scale)
    assert sum(x.nbytes for x in jax.tree.leaves(q)) < sum(
        x.nbytes for x in jax.tree.leaves(w)
    )


@pytest.mark.parametrize("rows", [1, 5, 16])
def test_fp8_proposal_logits_match_native_dot(rows):
    from trillium.assistant import candidate_scores
    from trillium.kernels import activated, dot
    from trillium.weights import quantize

    rng = np.random.default_rng(674)
    inp = jnp.asarray(rng.normal(size=(rows, 1024)), jnp.bfloat16)
    w = quantize(rng.standard_normal((4096, 1024), dtype="f"))
    a, s = activated(inp)
    expected = dot(a, w.data) * s[:, None] * w.scale
    actual = candidate_scores(inp, w, interpret=True)
    np.testing.assert_allclose(expected, actual, rtol=1e-4, atol=0.0003)


def test_proposer_capacity_guard_uses_the_actual_selected_format():
    from trillium.assistant import check_capacity
    from trillium.layout import Layout

    chip = 33546042880
    layout = Layout(3072, 8192, compact=True)
    with pytest.raises(MemoryError):
        check_capacity(layout, chip)
    assert (
        check_capacity(layout, chip, fp8=True)
        == chip - 487559688 - layout.required_bytes
    )
    with pytest.raises(MemoryError):
        check_capacity(Layout(4096, 8192, compact=True), chip, fp8=True)


@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "n,d,ratio", [(1, 256, 2), (4, 256, 2), (8, 512, 8), (16, 512, 8)]
)
def test_flash_proposal_preserves_attention(dtype, n, d, ratio):
    from trillium.assistant import proposal_context
    from trillium.kernels import activated
    from trillium.model import attention
    from trillium.pages import Cache, unpack

    rng = np.random.default_rng(362)
    data = jnp.array(rng.normal(size=(256, 4, d)), jnp.bfloat16)
    q = jnp.array(rng.normal(size=(n, 2 * ratio, d)) * 0.25, jnp.bfloat16)
    if dtype == "fp8":
        data, s = activated(data)
        scale = s.astype(jnp.bfloat16).T
    else:
        scale = None
    cache = Cache(data.reshape(256, -1), scale)
    allowed = jnp.array((np.arange(128)[None, :] % n) == np.arange(n)[:, None])
    k, v = jnp.split(unpack(cache, d, 128), 2, 1)
    ref = attention(q, k, v, allowed).astype(jnp.float32)
    chosen = proposal_context(q, cache, allowed, True, interpret=True).astype(
        jnp.float32
    )
    err = np.linalg.norm(chosen - ref) / np.linalg.norm(ref)
    assert err < 0.03
    assert jnp.isfinite(chosen).all()
