"""Unit tests for the domain-agnostic DiT1DTrunk."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.model import trunk


def _tiny_trunk_config(*, use_bf16: bool = False) -> config_lib.TrunkConfig:
    base = config_lib.tiny_model_config().trunk
    return base.model_copy(update={"use_bf16": use_bf16, "attention_impl": "auto"})


def _perturb_zero_leaves(
    params: Mapping[str, object],
    key: jax.Array,
    scale: float = 0.05,
) -> dict[str, object]:
    leaves, treedef = jax.tree_util.tree_flatten(params)
    keys = jax.random.split(key, len(leaves))
    perturbed = [
        leaf + scale * jax.random.normal(k, leaf.shape, dtype=leaf.dtype)
        if bool(jnp.all(leaf == 0.0))
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    result = jax.tree_util.tree_unflatten(treedef, perturbed)
    assert isinstance(result, Mapping)
    return {str(k): v for k, v in result.items()}


def test_resolve_attention_impl(monkeypatch: pytest.MonkeyPatch):
    assert trunk._resolve_attention_impl("xla", use_bf16=True) == "xla"
    assert trunk._resolve_attention_impl("xla", use_bf16=False) == "xla"
    assert trunk._resolve_attention_impl("cudnn", use_bf16=True) == "cudnn"
    assert trunk._resolve_attention_impl("auto", use_bf16=True) == "xla"
    assert trunk._resolve_attention_impl("auto", use_bf16=False) == "xla"

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert trunk._resolve_attention_impl("auto", use_bf16=True) == "cudnn"
    assert trunk._resolve_attention_impl("auto", use_bf16=False) == "xla"


def test_rope_preserves_norm_and_relative_inner_product():
    seq_len = 24
    num_heads = 4
    head_dim = 32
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

    # Exact L2 norm preservation at every position and head.
    orig_norms = jnp.linalg.norm(q_tiled, axis=-1)
    rot_norms = jnp.linalg.norm(q_rot, axis=-1)
    assert np.allclose(np.asarray(rot_norms), np.asarray(orig_norms), rtol=1e-5, atol=1e-5)

    # Relative-position inner product invariance: <R(m)q, R(n)k> == <R(m+d)q, R(n+d)k>.
    for m, n, shift in ((2, 7, 5), (0, 3, 11), (10, 4, 8)):
        dot_base = jnp.sum(q_rot[0, m] * k_rot[0, n], axis=-1)
        dot_shifted = jnp.sum(q_rot[0, m + shift] * k_rot[0, n + shift], axis=-1)
        assert np.allclose(np.asarray(dot_base), np.asarray(dot_shifted), rtol=1e-5, atol=1e-5)

    # Different relative offsets must yield distinct inner products.
    dot_same = jnp.sum(q_rot[0, 0] * k_rot[0, 0], axis=-1)
    dot_diff = jnp.sum(q_rot[0, 0] * k_rot[0, 5], axis=-1)
    assert float(jnp.max(jnp.abs(dot_same - dot_diff))) > 1e-2


@pytest.mark.parametrize("use_bf16", (False, True))
def test_trunk_identity_init_and_dtypes(*, use_bf16: bool):
    cfg = _tiny_trunk_config(use_bf16=use_bf16)
    module = trunk.DiT1DTrunk(config=cfg)

    key = jax.random.PRNGKey(0)
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 16, cfg.hidden_dim), dtype=jnp.float32)
    c = jax.random.normal(jax.random.PRNGKey(2), (2, cfg.hidden_dim), dtype=jnp.float32)
    lengths = jnp.array([6, 11], dtype=jnp.int32)

    variables = module.init(key, x, c, lengths)
    # Every parameter must remain float32 even when compute uses bfloat16.
    for leaf in jax.tree_util.tree_leaves(variables["params"]):
        assert leaf.dtype == jnp.float32

    out = module.apply(variables, x, c, lengths)
    assert isinstance(out, jax.Array)
    assert out.shape == (2, 16, cfg.hidden_dim)
    assert out.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out)))

    # Zero-initialized AdaLN gates must make the trunk exact identity on valid positions.
    assert np.allclose(np.asarray(out[0, :6]), np.asarray(x[0, :6]), atol=1e-6)
    assert np.allclose(np.asarray(out[1, :11]), np.asarray(x[1, :11]), atol=1e-6)
    # PAD positions must be strictly zeroed.
    assert np.all(np.asarray(out[0, 6:]) == 0.0)
    assert np.all(np.asarray(out[1, 11:]) == 0.0)


def test_trunk_pad_invariance_with_active_blocks():
    cfg = _tiny_trunk_config(use_bf16=False)
    module = trunk.DiT1DTrunk(config=cfg)

    x16 = jax.random.normal(jax.random.PRNGKey(10), (2, 16, cfg.hidden_dim), dtype=jnp.float32)
    c = jax.random.normal(jax.random.PRNGKey(11), (2, cfg.hidden_dim), dtype=jnp.float32)
    lengths = jnp.array([5, 9], dtype=jnp.int32)

    variables = module.init(jax.random.PRNGKey(12), x16, c, lengths)
    active_vars = {"params": _perturb_zero_leaves(variables["params"], jax.random.PRNGKey(13))}

    out16 = module.apply(active_vars, x16, c, lengths)
    assert isinstance(out16, jax.Array)
    # Confirm blocks actually transformed valid positions (not stuck at identity).
    assert float(jnp.max(jnp.abs(out16[0, :5] - x16[0, :5]))) > 1e-3

    # Corrupting PAD positions in x16 must leave valid outputs unchanged.
    x16_corrupt = x16.at[0, 5:].set(500.0).at[1, 9:].set(-500.0)
    out16_corrupt = module.apply(active_vars, x16_corrupt, c, lengths)
    assert isinstance(out16_corrupt, jax.Array)
    assert np.allclose(np.asarray(out16[0, :5]), np.asarray(out16_corrupt[0, :5]), atol=1e-5)
    assert np.allclose(np.asarray(out16[1, :9]), np.asarray(out16_corrupt[1, :9]), atol=1e-5)

    # Non-int32 integer lengths (e.g. int16) must cast cleanly to int32 for attention.
    out_i16 = module.apply(active_vars, x16, c, lengths.astype(jnp.int16))
    assert isinstance(out_i16, jax.Array)
    assert np.allclose(np.asarray(out16), np.asarray(out_i16), atol=1e-6)

    # Padding the same sequences to a longer bucket (32) must match valid outputs closely.
    x32 = jnp.concatenate([x16, jnp.full((2, 16, cfg.hidden_dim), 99.0, dtype=jnp.float32)], axis=1)
    out32 = module.apply(active_vars, x32, c, lengths)
    assert isinstance(out32, jax.Array)
    assert np.allclose(np.asarray(out16[0, :5]), np.asarray(out32[0, :5]), rtol=1e-4, atol=1e-4)
    assert np.allclose(np.asarray(out16[1, :9]), np.asarray(out32[1, :9]), rtol=1e-4, atol=1e-4)
    assert np.all(np.asarray(out32[0, 5:]) == 0.0)
    assert np.all(np.asarray(out32[1, 9:]) == 0.0)


def test_trunk_validation_errors():
    cfg = _tiny_trunk_config(use_bf16=False)
    module = trunk.DiT1DTrunk(config=cfg)
    c = jnp.zeros((1, cfg.hidden_dim), dtype=jnp.float32)
    lengths = jnp.array([4], dtype=jnp.int32)

    with pytest.raises(jt.TypeCheckError):
        module.init(
            jax.random.PRNGKey(0),
            jnp.zeros((1, 8, cfg.hidden_dim + 16), dtype=jnp.float32),
            c,
            lengths,
        )

    wrong_dim = cfg.hidden_dim + 16
    with pytest.raises(ValueError, match="hidden_dim"):
        module.init(
            jax.random.PRNGKey(0),
            jnp.zeros((1, 8, wrong_dim), dtype=jnp.float32),
            jnp.zeros((1, wrong_dim), dtype=jnp.float32),
            lengths,
        )

    with pytest.raises(ValueError, match="max_seq_len"):
        module.init(
            jax.random.PRNGKey(0),
            jnp.zeros((1, cfg.max_seq_len + 1, cfg.hidden_dim), dtype=jnp.float32),
            c,
            lengths,
        )
