import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trillium.kernels import activated, dense, tiled_dot
from trillium.weights import dequantize, quantize


def test_activation_scales_protect_small_rows():
    x = np.array([[0.0, 0], [-0.00002, 0.000003], [7.0, -1290.0]], np.float32)
    a, scale = activated(jnp.asarray(x))
    host = quantize(x)
    assert a.dtype == jnp.float8_e4m3fn
    np.testing.assert_array_equal(a, host.data)
    np.testing.assert_allclose(scale, host.scale, rtol=1e-6)


@pytest.mark.parametrize("kernel", ["pallas", "xla", "mixed"])
@pytest.mark.parametrize("rows", [1, 33, 128])
def test_dense_matches_fp32_accumulation(kernel, rows):
    rng = np.random.default_rng(83)
    x = jnp.asarray(rng.standard_normal((rows, 768)), jnp.bfloat16)
    weights = quantize(rng.standard_normal((512, 768)) * 0.03)
    a = np.asarray(x).astype("f")
    src = a if kernel == "mixed" else dequantize(quantize(a))
    expected = src @ dequantize(weights).T
    actual = jax.jit(lambda a, b: dense(a, b, kernel, interpret=True))(x, weights)
    assert actual.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        actual.astype("float32"), expected, atol=0.002, rtol=0.006
    )


def test_pallas_accumulates_multiple_tiles_and_guards_bad_shapes():
    rng = np.random.default_rng(37)
    a = jnp.array(rng.integers(-7, 7, (32, 512)), jnp.float8_e4m3fn)
    b = jnp.array(rng.integers(-7, 7, (512, 512)), jnp.float8_e4m3fn)
    y = tiled_dot(a, b, (32, 256, 256), interpret=True)
    np.testing.assert_array_equal(y, a.astype("f") @ b.astype("f").T)
    with pytest.raises(ValueError, match="tile"):
        tiled_dot(a, b, (32, 384, 256), interpret=True)
    with pytest.raises(ValueError, match="contract"):
        tiled_dot(a, b[:, :256], (32, 256, 256), interpret=True)


def test_full_shape_choices_from_measured_trillium_tiles():
    from trillium.kernels import tile_for

    assert tile_for(1, 43008, 5376) == (32, 3584, 1792)
    assert tile_for(8, 16384, 5376) == (32, 1024, 5376)
    assert tile_for(128, 43008, 5376) == (128, 768, 5376)
    assert tile_for(128, 5376, 8192) == (128, 768, 4096)
    assert tile_for(256, 16384, 5376) == (256, 2048, 1792)
    assert tile_for(1, 5376, 8192) == (32, 2688, 2048)
    assert tile_for(512, 16384, 5376) == (512, 1024, 5376)
    assert tile_for(512, 43008, 5376) == (512, 2048, 5376)
    assert tile_for(1024, 43008, 5376) == (1024, 1536, 5376)
    assert tile_for(1024, 5376, 21504) == (1024, 1792, 5376)


def test_compile_path_keeps_bfloat_rounding_with_scalar_and_batched_rows():
    from trillium.kernels import gemma_jit

    assert gemma_jit.keywords["compiler_options"]["xla_allow_excess_precision"] is False

    @gemma_jit
    def rounded(x):
        return x.astype(jnp.bfloat16).astype(jnp.float32)

    x = jnp.linspace(-30, 30, 5376)
    ref = np.asarray(x).astype(jnp.bfloat16).astype("f")
    for rows in (1, 8, 32):
        np.testing.assert_array_equal(
            rounded(jnp.broadcast_to(x, (rows, 5376)))[0], ref
        )


def test_wider_verification_preserves_the_order_of_each_matrix_sum():
    from trillium.kernels import tile_for
    from trillium.layout import Gemma

    for full in (False, True):
        for n, k in Gemma().projections(full):
            bm, bn, bk = tile_for(64, n, k)
            assert bm == 64 and n % bn == 0 and k % bk == 0
            assert bk == tile_for(32, n, k)[2]


@pytest.mark.parametrize("rows", [256, 315, 512, 1024])
def test_fused_gate_matches_original_bfloat_rounding(rows):
    from trillium.kernels import gated, gemma_jit

    rng = np.random.default_rng(9941)
    x = rng.standard_normal((rows, 256), dtype="f").astype(jnp.bfloat16)
    x[0] = 0
    weights = quantize(rng.standard_normal((2048, 256), dtype="f") * 0.112)

    @gemma_jit
    def reference(a, w):
        y = dense(a, w, "pallas", interpret=True, tile=(256, 1024, 256))
        gate, up = jnp.split(y, 2, axis=1)
        return (
            jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(jnp.bfloat16)
            * up
        )

    actual = gemma_jit(lambda x, w: gated(x, w, interpret=True))(x, weights)
    assert actual.dtype == x.dtype
    np.testing.assert_array_equal(
        np.asarray(actual).view("u2"), np.asarray(reference(x, weights)).view("u2")
    )


def test_fused_gate_rejects_nonmatching_half_tile_and_inner_dimension():
    from trillium.kernels import gated

    x = jnp.ones((256, 256), jnp.bfloat16)
    for shape in [(3072, 256), (2048, 512)]:
        with pytest.raises(ValueError, match="gate"):
            gated(x, quantize(np.ones(shape)), interpret=True)
