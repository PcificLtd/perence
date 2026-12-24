import jax.numpy as jnp
import numpy as np
import pytest

from trillium.kernels import activated
from trillium.model import attention


@pytest.mark.parametrize(
    "rows, ratio, fp8",
    [
        (1, 2, True),
        (17, 2, True),
        (11, 8, False),
        (32, 8, True),
        (128, 8, True),
        (256, 2, True),
        (129, 2, False),
    ],
)
def test_tiled_attention_cache_aliasing_image_mask_and_last_empty_tile(
    rows, ratio, fp8
):
    from trillium.flash import flash

    rng = np.random.default_rng(909)
    d = 128
    groups = 2
    past = 384

    def array(n, h):
        return jnp.asarray(rng.normal(size=(n, h, d)) * 0.3, jnp.bfloat16)

    q = array(rows, ratio * groups)
    state = array(past, 2 * groups)
    current = array(rows, 2 * groups)
    if fp8:
        data, scale = activated(state)
        scale = scale.astype(q.dtype)
        state = data.astype(q.dtype) * scale[..., None]
        scale = scale.T
    else:
        data = state
        scale = None
    keys, values = jnp.split(jnp.concatenate((state, current), axis=0), 2, axis=1)
    packed = data.reshape(past, -1)
    mask = rng.random((rows, past + rows)) > 0.7
    mask[0] = False
    mask[0, past] = True
    if rows > 1:
        mask[-1] = False
        mask[1, 128:] = False
        mask[2, :past] = False
        mask[3, :] = False
        mask[3, 128:133] = True
    mask = jnp.array(mask)
    ref = attention(q, keys, values, mask)
    actual = flash(q, packed, scale, current, mask, block=128, interpret=True)
    assert actual.shape == ref.shape and actual.dtype == ref.dtype
    assert jnp.isfinite(actual).all()
    np.testing.assert_allclose(
        np.asarray(actual, "f"), np.asarray(ref, "f"), atol=0.004, rtol=0.008
    )
    np.testing.assert_array_equal(actual[0], ref[0])
    if rows > 1:
        np.testing.assert_array_equal(actual[-1], 0)


@pytest.mark.parametrize("n", [1, 8, 32])
def test_bounded_updates_drop_padding_without_overwriting_last_live_slot(n):
    import jax

    from trillium.pages import patch

    rng = np.random.default_rng(404)
    for a, axis in [(rng.normal(size=(192, 256)), 0), (rng.normal(size=(8, 192)), 1)]:
        x = jnp.asarray(a, jnp.bfloat16)
        v = jnp.asarray(rng.normal(size=(n, 256) if axis == 0 else (8, n)), x.dtype)
        for shift in (0, 192, 5):
            ids = jnp.arange(n, dtype=jnp.int32) * 7 + shift
            expected = (
                x.at[ids].set(v, mode="drop")
                if axis == 0
                else x.at[:, ids].set(v, mode="drop")
            )
            actual = jax.jit(patch, static_argnums=3)(x, ids, v, axis)
            np.testing.assert_array_equal(expected, actual)


@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
def test_fused_step_reads_old_slot_before_overwrite_and_respects_mask_limit(dtype):
    from trillium.model import cached_attention
    from trillium.pages import Cache

    rng = np.random.default_rng(5274)
    q, k, v = [
        jnp.asarray(rng.normal(size=s) * 0.12, jnp.bfloat16)
        for s in ((8, 4, 128), (8, 2, 128), (8, 2, 128))
    ]
    old = jnp.asarray(rng.normal(size=(384, 4, 128)) * 0.12, q.dtype)
    if dtype == "bf16":
        cache = Cache(old.reshape(384, -1), None)
    else:
        data, scales = activated(old)
        cache = Cache(data.reshape(384, -1), scales.T.astype(q.dtype))
    write = jnp.array([129, 130, 384, 0, 383, 17, 19, 380], jnp.int32)
    allowed = (
        jnp.zeros((8, 256 + 8), bool)
        .at[0, 0]
        .set(True)
        .at[1, 129]
        .set(True)
        .at[2:, 128:260]
        .set(True)
    )
    ref, ref_cache = cached_attention(q, k, v, cache, write, allowed, fused=False)
    actual, new_cache = cached_attention(
        q, k, v, cache, write, allowed, fused=True, interpret=True
    )
    np.testing.assert_array_equal(ref_cache.data, new_cache.data)
    if dtype == "fp8":
        np.testing.assert_array_equal(ref_cache.scale, new_cache.scale)
    np.testing.assert_allclose(
        np.asarray(ref, "f"), np.asarray(actual, "f"), atol=0.004, rtol=0.01
    )
    np.testing.assert_allclose(
        np.asarray(ref[0, 0], "f"), np.asarray(old[0, 2], "f"), atol=0.015, rtol=0.05
    )


@pytest.mark.parametrize("nrows", [1, 32, 128])
def test_pallas_merges_resident_and_spilled_pages_before_normalizing(nrows):
    from trillium.flash import flash
    from trillium.pages import join, normalize

    rng = np.random.default_rng(707)
    q = jnp.asarray(rng.normal(size=(nrows, 16, 128)) * 0.24, jnp.bfloat16)
    history = jnp.asarray(rng.normal(size=(512, 4, 128)) * 0.24, jnp.bfloat16)
    current = jnp.asarray(rng.normal(size=(nrows, 4, 128)) * 0.24, jnp.bfloat16)
    data, scales = activated(history)
    scales = scales.astype(q.dtype)
    raw = data.reshape(512, -1)
    keys, values = jnp.split(
        jnp.concatenate((data.astype(q.dtype) * scales[..., None], current)), 2, axis=1
    )
    mask = rng.random((nrows, 512 + nrows)) > 0.4
    if nrows > 1:
        mask[0, 256:512] = False
        mask[1, :] = False
        mask[2, :256] = False
        mask[2, 512:] = False
    mask = jnp.asarray(mask)
    first = flash(
        q,
        raw[:256],
        scales[:256].T,
        current,
        jnp.concatenate((mask[:, :256], mask[:, 512:]), axis=1),
        block=128,
        partial=True,
        interpret=True,
    )
    next_page = flash(
        q,
        raw[256:],
        scales[256:].T,
        None,
        mask[:, 256:512],
        block=128,
        partial=True,
        interpret=True,
    )
    result = normalize(join(first, next_page), q.dtype)
    expected = attention(q, keys, values, mask)
    np.testing.assert_allclose(
        np.asarray(result, "f"), np.asarray(expected, "f"), rtol=0.01, atol=0.003
    )
    if nrows > 1:
        np.testing.assert_array_equal(result[1], 0)


@pytest.mark.parametrize(
    "rows,ratio,n,expected",
    [
        (8, 2, 3072, (16, 1024)),
        (8, 8, 8192, (16, 4096)),
        (32, 2, 1024, (64, 1024)),
        (64, 8, 4096, (64, 4096)),
        (128, 8, 4096, (128, 2048)),
        (512, 8, 1024, (128, 1024)),
        (128, 2, 3072, (128, 1024)),
        (512, 2, 3072, (512, 1024)),
        (1024, 2, 4096, (512, 2048)),
        (256, 8, 128, (128, 128)),
    ],
)
def test_tile_sizes_bound_intermediate_memory(rows, ratio, n, expected):
    from trillium.flash import attention_tile

    width, block = attention_tile(rows, ratio, n)
    assert (width, block) == expected
    assert n % block == 0 and width * ratio * block <= 2**21
