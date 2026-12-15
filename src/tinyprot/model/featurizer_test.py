"""Unit tests for ProteinFeaturizer, TrunkInputs, and CFG dropout."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import vocab
from tinyprot.model import featurizer


def _tiny_featurizer_config() -> config_lib.FeaturizerConfig:
    return config_lib.tiny_model_config().featurizer


def test_trunk_inputs_pytree_and_runtime_typecheck():
    inputs = featurizer.TrunkInputs(
        x=jnp.zeros((2, 8, 16), dtype=jnp.float32),
        c=jnp.zeros((2, 16), dtype=jnp.float32),
        lengths=jnp.array([5, 8], dtype=jnp.int32),
        seq_mask=jnp.ones((2, 8), dtype=bool),
    )
    leaves, treedef = jax.tree_util.tree_flatten(inputs)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(restored, featurizer.TrunkInputs)
    assert np.array_equal(np.asarray(restored.lengths), np.asarray(inputs.lengths))

    @jax.jit
    def double_c(ti: featurizer.TrunkInputs) -> jt.Array:
        return ti.c * 2.0

    assert double_c(inputs).shape == (2, 16)

    with pytest.raises(jt.TypeCheckError):
        featurizer.TrunkInputs(
            x=jnp.zeros((2, 8, 16), dtype=jnp.float32),
            c=jnp.zeros((2, 32), dtype=jnp.float32),
            lengths=jnp.array([5, 8], dtype=jnp.int32),
            seq_mask=jnp.ones((2, 8), dtype=bool),
        )


def test_apply_cfg_dropout_boundary_rates():
    cond_cont = jnp.array([[1.0, -2.0, 3.0, 0.5, -0.5, 2.0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    cond_cont_mask = jnp.array(
        [[True, False, True, True, True, True], [True, True, True, True, True, True]]
    )
    cond_cat = jnp.array([[1, 10], [3, 42]], dtype=jnp.int32)
    rng = jax.random.PRNGKey(0)

    # Zero dropout preserves observed conditions and zeroes already-masked continuous values.
    d_cont, d_mask, d_cat = featurizer.apply_cfg_dropout(
        cond_cont,
        cond_cont_mask,
        cond_cat,
        rng=rng,
        p_uncond=0.0,
        p_prop_drop=0.0,
    )
    assert np.array_equal(np.asarray(d_mask), np.asarray(cond_cont_mask))
    assert np.array_equal(np.asarray(d_cat), np.asarray(cond_cat))
    assert float(d_cont[0, 1]) == 0.0
    assert np.allclose(np.asarray(d_cont[1]), np.asarray(cond_cont[1]))

    # p_uncond=1.0 jointly drops all continuous and categorical conditions.
    d_cont, d_mask, d_cat = featurizer.apply_cfg_dropout(
        cond_cont,
        cond_cont_mask,
        cond_cat,
        rng=rng,
        p_uncond=1.0,
        p_prop_drop=0.0,
    )
    assert not np.any(np.asarray(d_mask))
    assert np.all(np.asarray(d_cont) == 0.0)
    assert np.all(np.asarray(d_cat) == 0)

    # p_prop_drop=1.0 independently drops all continuous and categorical conditions.
    d_cont, d_mask, d_cat = featurizer.apply_cfg_dropout(
        cond_cont,
        cond_cont_mask,
        cond_cat,
        rng=rng,
        p_uncond=0.0,
        p_prop_drop=1.0,
    )
    assert not np.any(np.asarray(d_mask))
    assert np.all(np.asarray(d_cont) == 0.0)
    assert np.all(np.asarray(d_cat) == 0)


def test_apply_cfg_dropout_empirical_rates():
    batch_size = 4_096
    cond_cont = jnp.ones((batch_size, 6), dtype=jnp.float32) * 1.5
    cond_cont_mask = jnp.ones((batch_size, 6), dtype=bool)
    cond_cat = jnp.ones((batch_size, 2), dtype=jnp.int32) * 2

    d_cont, d_mask, d_cat = featurizer.apply_cfg_dropout(
        cond_cont,
        cond_cont_mask,
        cond_cat,
        rng=jax.random.PRNGKey(42),
        p_uncond=0.10,
        p_prop_drop=0.30,
    )
    # Effective keep probability per property is (1 - 0.10) * (1 - 0.30) = 0.63.
    expected_keep = 0.63
    assert abs(float(jnp.mean(d_mask)) - expected_keep) < 0.02
    assert abs(float(jnp.mean(d_cat != 0)) - expected_keep) < 0.02
    assert np.all(np.asarray(jnp.where(d_mask, d_cont == 1.5, d_cont == 0.0)))

    # Joint all-dropped rate should be close to p_uncond + (1 - p_uncond) * 0.3**8 (~0.10006).
    all_dropped = (~jnp.any(d_mask, axis=-1)) & jnp.all(d_cat == 0, axis=-1)
    assert abs(float(jnp.mean(all_dropped)) - 0.10) < 0.02


def test_featurizer_shapes_dtypes_and_pad_zeroing():
    cfg = _tiny_featurizer_config()
    module = featurizer.ProteinFeaturizer(config=cfg)

    tokens = jnp.array(
        [
            [vocab.BOS_ID, 0, 1, 2, vocab.EOS_ID, vocab.PAD_ID, vocab.PAD_ID, vocab.PAD_ID],
            [vocab.BOS_ID, 3, 4, 5, 6, 7, vocab.EOS_ID, vocab.PAD_ID],
        ],
        dtype=jnp.int32,
    )
    seq_mask = tokens != vocab.PAD_ID
    lengths = jnp.array([5, 7], dtype=jnp.int32)
    t = jnp.array([0.2, 0.8], dtype=jnp.float32)
    cond_cont = jnp.zeros((2, cfg.num_cont_props), dtype=jnp.float32)
    cond_cont_mask = jnp.ones((2, cfg.num_cont_props), dtype=bool)
    cond_cat = jnp.array([[1, 5], [2, 0]], dtype=jnp.int32)

    variables = module.init(
        jax.random.PRNGKey(0),
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
    )
    out = module.apply(
        variables,
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
    )
    assert isinstance(out, featurizer.TrunkInputs)
    assert out.x.shape == (2, 8, cfg.hidden_dim)
    assert out.c.shape == (2, cfg.hidden_dim)
    assert out.x.dtype == jnp.float32
    assert out.c.dtype == jnp.float32
    assert np.all(np.asarray(out.x[0, 5:]) == 0.0)
    assert np.all(np.asarray(out.x[1, 7:]) == 0.0)

    # Mutating token IDs at PAD positions must leave x bit-identical.
    mutated_tokens = tokens.at[0, 5:].set(jnp.array([0, 5, 19], dtype=jnp.int32))
    out_mutated = module.apply(
        variables,
        tokens=mutated_tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
    )
    assert isinstance(out_mutated, featurizer.TrunkInputs)
    assert np.array_equal(np.asarray(out.x), np.asarray(out_mutated.x))


def test_featurizer_distinguishes_cfg_null_from_zero_value():
    cfg = _tiny_featurizer_config()
    module = featurizer.ProteinFeaturizer(config=cfg)

    tokens = jnp.array([[vocab.BOS_ID, 0, 1, vocab.EOS_ID]], dtype=jnp.int32)
    seq_mask = jnp.ones((1, 4), dtype=bool)
    lengths = jnp.array([4], dtype=jnp.int32)
    t = jnp.array([0.5], dtype=jnp.float32)
    zero_cont = jnp.zeros((1, cfg.num_cont_props), dtype=jnp.float32)
    mask_observed = jnp.ones((1, cfg.num_cont_props), dtype=bool)
    mask_null = jnp.zeros((1, cfg.num_cont_props), dtype=bool)
    cond_cat = jnp.array([[0, 0]], dtype=jnp.int32)

    variables = module.init(
        jax.random.PRNGKey(1),
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_observed,
        cond_cat=cond_cat,
    )
    out_observed_zero = module.apply(
        variables,
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_observed,
        cond_cat=cond_cat,
    )
    out_null = module.apply(
        variables,
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_null,
        cond_cat=cond_cat,
    )
    assert isinstance(out_observed_zero, featurizer.TrunkInputs)
    assert isinstance(out_null, featurizer.TrunkInputs)
    max_diff = float(jnp.max(jnp.abs(out_observed_zero.c - out_null.c)))
    assert max_diff > 1e-3


def test_featurizer_rejects_mismatched_num_cont_props():
    cfg = _tiny_featurizer_config()
    module = featurizer.ProteinFeaturizer(config=cfg)
    with pytest.raises(ValueError, match="continuous properties"):
        module.init(
            jax.random.PRNGKey(0),
            tokens=jnp.zeros((1, 4), dtype=jnp.int32),
            seq_mask=jnp.ones((1, 4), dtype=bool),
            lengths=jnp.array([4], dtype=jnp.int32),
            t=jnp.array([0.5], dtype=jnp.float32),
            cond_cont=jnp.zeros((1, cfg.num_cont_props + 1), dtype=jnp.float32),
            cond_cont_mask=jnp.ones((1, cfg.num_cont_props + 1), dtype=bool),
            cond_cat=jnp.zeros((1, 2), dtype=jnp.int32),
        )
