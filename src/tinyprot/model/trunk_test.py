"""Unit tests for the domain-agnostic DiT1DTrunk."""

from typing import Literal

from flax import typing as flax_typing
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.model import _test_utils, trunk


def _tiny_trunk_config(*, use_bf16: bool = False) -> config_lib.TrunkConfig:
    base = config_lib.tiny_model_config().trunk
    return base.model_copy(update={"use_bf16": use_bf16, "attention_impl": "auto"})


@pytest.mark.parametrize(
    ("backend", "impl", "use_bf16", "expected"),
    (
        ("cpu", "xla", True, "xla"),
        ("cpu", "xla", False, "xla"),
        ("cpu", "cudnn", True, "cudnn"),
        ("cpu", "auto", True, "xla"),
        ("cpu", "auto", False, "xla"),
        ("gpu", "auto", True, "cudnn"),
        ("gpu", "auto", False, "xla"),
    ),
)
def test_resolve_attention_impl(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    impl: Literal["auto", "cudnn", "xla"],
    *,
    use_bf16: bool,
    expected: str,
):
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    assert trunk._resolve_attention_impl(impl, use_bf16=use_bf16) == expected


def test_rope_preserves_norm_and_relative_inner_product():
    seq_len, num_heads, head_dim = 24, 4, 32
    cos, sin = trunk._precompute_rope(seq_len=seq_len, head_dim=head_dim, rope_base=10_000.0)
    q_vec = jax.random.normal(
        jax.random.PRNGKey(20), (1, 1, num_heads, head_dim), dtype=jnp.float32
    )
    k_vec = jax.random.normal(
        jax.random.PRNGKey(21), (1, 1, num_heads, head_dim), dtype=jnp.float32
    )
    q_tiled = jnp.broadcast_to(q_vec, (1, seq_len, num_heads, head_dim))
    k_tiled = jnp.broadcast_to(k_vec, (1, seq_len, num_heads, head_dim))
    q_rot = trunk._apply_rope(q_tiled, cos, sin)
    k_rot = trunk._apply_rope(k_tiled, cos, sin)

    assert np.allclose(
        np.asarray(jnp.linalg.norm(q_rot, axis=-1)),
        np.asarray(jnp.linalg.norm(q_tiled, axis=-1)),
        rtol=1e-5,
        atol=1e-5,
    )
    for m, n, shift in ((2, 7, 5), (0, 3, 11), (10, 4, 8)):
        dot_base = jnp.sum(q_rot[0, m] * k_rot[0, n], axis=-1)
        dot_shifted = jnp.sum(q_rot[0, m + shift] * k_rot[0, n + shift], axis=-1)
        assert np.allclose(np.asarray(dot_base), np.asarray(dot_shifted), rtol=1e-5, atol=1e-5)

    dot_same = jnp.sum(q_rot[0, 0] * k_rot[0, 0], axis=-1)
    dot_diff = jnp.sum(q_rot[0, 0] * k_rot[0, 5], axis=-1)
    assert float(jnp.max(jnp.abs(dot_same - dot_diff))) > 1e-2


@pytest.mark.parametrize("use_bf16", (False, True))
def test_trunk_identity_init_and_dtypes(*, use_bf16: bool):
    cfg = _tiny_trunk_config(use_bf16=use_bf16)
    module = trunk.DiT1DTrunk(config=cfg)
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 16, cfg.hidden_dim), dtype=jnp.float32)
    c = jax.random.normal(jax.random.PRNGKey(2), (2, cfg.hidden_dim), dtype=jnp.float32)
    lengths = jnp.array([6, 11], dtype=jnp.int32)

    variables = module.init(jax.random.PRNGKey(0), x, c, lengths)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree_util.tree_leaves(variables["params"]))

    out = module.apply(variables, x, c, lengths)
    assert isinstance(out, jax.Array)
    assert out.shape == (2, 16, cfg.hidden_dim)
    assert out.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out)))

    for row, valid_len in ((0, 6), (1, 11)):
        assert np.allclose(
            np.asarray(out[row, :valid_len]), np.asarray(x[row, :valid_len]), atol=1e-6
        )
        assert np.all(np.asarray(out[row, valid_len:]) == 0.0)


def test_trunk_pad_invariance_with_active_blocks():
    cfg = _tiny_trunk_config(use_bf16=False)
    module = trunk.DiT1DTrunk(config=cfg)
    x16 = jax.random.normal(jax.random.PRNGKey(10), (2, 16, cfg.hidden_dim), dtype=jnp.float32)
    c = jax.random.normal(jax.random.PRNGKey(11), (2, cfg.hidden_dim), dtype=jnp.float32)
    lengths = jnp.array([5, 9], dtype=jnp.int32)

    variables = module.init(jax.random.PRNGKey(12), x16, c, lengths)
    active_vars = {
        "params": _test_utils.perturb_zero_leaves(variables["params"], jax.random.PRNGKey(13))
    }

    out16 = module.apply(active_vars, x16, c, lengths)
    assert isinstance(out16, jax.Array)
    assert float(jnp.max(jnp.abs(out16[0, :5] - x16[0, :5]))) > 1e-3

    x16_corrupt = x16.at[0, 5:].set(500.0).at[1, 9:].set(-500.0)
    out16_corrupt = module.apply(active_vars, x16_corrupt, c, lengths)
    out_i16 = module.apply(active_vars, x16, c, lengths.astype(jnp.int16))
    x32 = jnp.concatenate([x16, jnp.full((2, 16, cfg.hidden_dim), 99.0, dtype=jnp.float32)], axis=1)
    out32 = module.apply(active_vars, x32, c, lengths)
    assert isinstance(out16_corrupt, jax.Array)
    assert isinstance(out_i16, jax.Array)
    assert isinstance(out32, jax.Array)
    assert np.allclose(np.asarray(out16), np.asarray(out_i16), atol=1e-6)

    for row, valid_len in ((0, 5), (1, 9)):
        ref = np.asarray(out16[row, :valid_len])
        assert np.allclose(ref, np.asarray(out16_corrupt[row, :valid_len]), atol=1e-5)
        assert np.allclose(ref, np.asarray(out32[row, :valid_len]), rtol=1e-4, atol=1e-4)
        assert np.all(np.asarray(out32[row, valid_len:]) == 0.0)


@pytest.mark.parametrize("use_bf16", (False, True))
def test_trunk_remat_matches_non_remat_params_forward_and_grads(*, use_bf16: bool):
    cfg_plain = _tiny_trunk_config(use_bf16=use_bf16).model_copy(update={"remat": False})
    cfg_remat = cfg_plain.model_copy(update={"remat": True})
    mod_plain = trunk.DiT1DTrunk(config=cfg_plain)
    mod_remat = trunk.DiT1DTrunk(config=cfg_remat)

    x = jax.random.normal(jax.random.PRNGKey(30), (2, 16, cfg_plain.hidden_dim), dtype=jnp.float32)
    c = jax.random.normal(jax.random.PRNGKey(31), (2, cfg_plain.hidden_dim), dtype=jnp.float32)
    lengths = jnp.array([6, 12], dtype=jnp.int32)

    vars_plain = mod_plain.init(jax.random.PRNGKey(32), x, c, lengths)
    vars_remat = mod_remat.init(jax.random.PRNGKey(32), x, c, lengths)
    assert jax.tree_util.tree_structure(vars_plain) == jax.tree_util.tree_structure(vars_remat)
    for leaf_p, leaf_r in zip(
        jax.tree_util.tree_leaves(vars_plain), jax.tree_util.tree_leaves(vars_remat), strict=True
    ):
        assert leaf_p.shape == leaf_r.shape
        assert leaf_p.dtype == leaf_r.dtype
        assert np.array_equal(np.asarray(leaf_p), np.asarray(leaf_r))

    active_vars = {
        "params": _test_utils.perturb_zero_leaves(vars_plain["params"], jax.random.PRNGKey(33))
    }

    def loss_and_out(
        module: trunk.DiT1DTrunk, variables: flax_typing.VariableDict
    ) -> tuple[jax.Array, jax.Array]:
        out = module.apply(variables, x, c, lengths)
        assert isinstance(out, jax.Array)
        return jnp.mean(out**2), out

    (loss_p, out_p), grads_p = jax.jit(
        jax.value_and_grad(lambda v: loss_and_out(mod_plain, v), has_aux=True)
    )(active_vars)
    (loss_r, out_r), grads_r = jax.jit(
        jax.value_and_grad(lambda v: loss_and_out(mod_remat, v), has_aux=True)
    )(active_vars)

    atol = 1e-3 if use_bf16 else 1e-5
    rtol = 1e-3 if use_bf16 else 1e-5
    assert np.allclose(np.asarray(loss_p), np.asarray(loss_r), rtol=rtol, atol=atol)
    assert np.allclose(np.asarray(out_p), np.asarray(out_r), rtol=rtol, atol=atol)
    assert jax.tree_util.tree_structure(grads_p) == jax.tree_util.tree_structure(grads_r)
    for g_p, g_r in zip(
        jax.tree_util.tree_leaves(grads_p), jax.tree_util.tree_leaves(grads_r), strict=True
    ):
        assert bool(jnp.all(jnp.isfinite(g_r)))
        assert np.allclose(np.asarray(g_p), np.asarray(g_r), rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("seq_len_delta", "x_dim_delta", "c_dim_delta", "exc_type", "match"),
    (
        (0, 16, 0, jt.TypeCheckError, None),
        (0, 16, 16, ValueError, "hidden_dim"),
        (1, 0, 0, ValueError, "max_seq_len"),
    ),
)
def test_trunk_validation_errors(
    seq_len_delta: int,
    x_dim_delta: int,
    c_dim_delta: int,
    exc_type: type[Exception],
    match: str | None,
):
    cfg = _tiny_trunk_config(use_bf16=False)
    module = trunk.DiT1DTrunk(config=cfg)
    seq_len = cfg.max_seq_len + seq_len_delta if seq_len_delta else 8
    with pytest.raises(exc_type, match=match):
        module.init(
            jax.random.PRNGKey(0),
            jnp.zeros((1, seq_len, cfg.hidden_dim + x_dim_delta), dtype=jnp.float32),
            jnp.zeros((1, cfg.hidden_dim + c_dim_delta), dtype=jnp.float32),
            jnp.array([4], dtype=jnp.int32),
        )


@pytest.mark.parametrize("remat", (False, True))
def test_trunk_dropout_and_drop_path_with_remat_and_grads(*, remat: bool):
    cfg_reg = _tiny_trunk_config(use_bf16=False).model_copy(
        update={"remat": remat, "dropout_rate": 0.1, "drop_path_rate": 0.1}
    )
    cfg_plain = cfg_reg.model_copy(update={"dropout_rate": 0.0, "drop_path_rate": 0.0})
    mod_reg = trunk.DiT1DTrunk(config=cfg_reg)
    mod_plain = trunk.DiT1DTrunk(config=cfg_plain)

    x = jax.random.normal(jax.random.PRNGKey(40), (4, 16, cfg_reg.hidden_dim), dtype=jnp.float32)
    c = jax.random.normal(jax.random.PRNGKey(41), (4, cfg_reg.hidden_dim), dtype=jnp.float32)
    lengths = jnp.array([6, 10, 12, 8], dtype=jnp.int32)

    vars_reg = mod_reg.init(jax.random.PRNGKey(42), x, c, lengths)
    vars_plain = mod_plain.init(jax.random.PRNGKey(42), x, c, lengths)
    assert jax.tree_util.tree_structure(vars_reg) == jax.tree_util.tree_structure(vars_plain)

    active_vars = {
        "params": _test_utils.perturb_zero_leaves(vars_reg["params"], jax.random.PRNGKey(43))
    }

    # Deterministic eval needs no dropout RNG and matches plain trunk identically.
    out_eval = mod_reg.apply(active_vars, x, c, lengths, deterministic=True)
    out_plain = mod_plain.apply(active_vars, x, c, lengths, deterministic=True)
    assert isinstance(out_eval, jax.Array)
    assert isinstance(out_plain, jax.Array)
    assert np.allclose(np.asarray(out_eval), np.asarray(out_plain), atol=1e-6)

    def loss_and_out(
        variables: flax_typing.VariableDict, dropout_key: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        out = mod_reg.apply(
            variables, x, c, lengths, deterministic=False, rngs={"dropout": dropout_key}
        )
        assert isinstance(out, jax.Array)
        return jnp.mean(out**2), out

    vg_fn = jax.jit(jax.value_and_grad(loss_and_out, has_aux=True))
    (loss_a, out_a), grads_a = vg_fn(active_vars, jax.random.key(100))
    (loss_b, out_b), grads_b = vg_fn(active_vars, jax.random.key(101))

    assert bool(jnp.isfinite(loss_a))
    assert bool(jnp.isfinite(loss_b))
    assert not np.allclose(np.asarray(out_a), np.asarray(out_b))
    for leaf in jax.tree_util.tree_leaves(grads_a):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    for leaf in jax.tree_util.tree_leaves(grads_b):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    for row, valid_len in ((0, 6), (1, 10), (2, 12), (3, 8)):
        assert np.all(np.asarray(out_a[row, valid_len:]) == 0.0)
