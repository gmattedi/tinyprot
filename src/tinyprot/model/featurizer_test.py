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


def test_trunk_inputs_jit_and_runtime_typecheck():
    inputs = featurizer.TrunkInputs(
        x=jnp.zeros((2, 8, 16), dtype=jnp.float32),
        c=jnp.zeros((2, 16), dtype=jnp.float32),
        lengths=jnp.array([5, 8], dtype=jnp.int32),
        seq_mask=jnp.ones((2, 8), dtype=bool),
    )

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


def test_apply_cfg_dropout_zero_rate_preserves_observed():
    cond_cont = jnp.array([[1.0, -2.0, 3.0, 0.5, -0.5, 2.0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    cond_cont_mask = jnp.array(
        [[True, False, True, True, True, True], [True, True, True, True, True, True]]
    )
    cond_cat = jnp.array([[1, 10], [3, 42]], dtype=jnp.int32)

    d_cont, d_mask, d_cat = featurizer.apply_cfg_dropout(
        cond_cont,
        cond_cont_mask,
        cond_cat,
        rng=jax.random.PRNGKey(0),
        p_uncond=0.0,
        p_prop_drop=0.0,
    )
    assert np.array_equal(np.asarray(d_mask), np.asarray(cond_cont_mask))
    assert np.array_equal(np.asarray(d_cat), np.asarray(cond_cat))
    assert float(d_cont[0, 1]) == 0.0
    assert np.allclose(np.asarray(d_cont[1]), np.asarray(cond_cont[1]))


@pytest.mark.parametrize(("p_uncond", "p_prop_drop"), ((1.0, 0.0), (0.0, 1.0)))
def test_apply_cfg_dropout_full_drop(p_uncond: float, p_prop_drop: float):
    d_cont, d_mask, d_cat = featurizer.apply_cfg_dropout(
        jnp.ones((2, 6), dtype=jnp.float32),
        jnp.ones((2, 6), dtype=bool),
        jnp.array([[1, 10], [3, 42]], dtype=jnp.int32),
        rng=jax.random.PRNGKey(0),
        p_uncond=p_uncond,
        p_prop_drop=p_prop_drop,
    )
    assert not np.any(np.asarray(d_mask))
    assert np.all(np.asarray(d_cont) == 0.0)
    assert np.all(np.asarray(d_cat) == 0)


def test_apply_cfg_dropout_empirical_rates():
    batch_size = 4_096
    d_cont, d_mask, d_cat = featurizer.apply_cfg_dropout(
        jnp.full((batch_size, 6), 1.5, dtype=jnp.float32),
        jnp.ones((batch_size, 6), dtype=bool),
        jnp.full((batch_size, 2), 2, dtype=jnp.int32),
        rng=jax.random.PRNGKey(42),
        p_uncond=0.10,
        p_prop_drop=0.30,
    )
    # Effective keep probability per property is (1 - 0.10) * (1 - 0.30) = 0.63.
    assert abs(float(jnp.mean(d_mask)) - 0.63) < 0.02
    assert abs(float(jnp.mean(d_cat != 0)) - 0.63) < 0.02
    assert np.all(np.asarray(jnp.where(d_mask, d_cont == 1.5, d_cont == 0.0)))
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
    args = (
        tokens,
        tokens != vocab.PAD_ID,
        jnp.array([5, 7], dtype=jnp.int32),
        jnp.array([0.2, 0.8], dtype=jnp.float32),
        jnp.zeros((2, cfg.num_cont_props), dtype=jnp.float32),
        jnp.ones((2, cfg.num_cont_props), dtype=bool),
        jnp.array([[1, 5], [2, 0]], dtype=jnp.int32),
    )
    variables = module.init(jax.random.PRNGKey(0), *args)
    out = module.apply(variables, *args)
    assert isinstance(out, featurizer.TrunkInputs)
    assert out.x.shape == (2, 8, cfg.hidden_dim)
    assert out.c.shape == (2, cfg.hidden_dim)
    assert out.x.dtype == jnp.float32
    assert out.c.dtype == jnp.float32
    assert np.all(np.asarray(out.x[0, 5:]) == 0.0)
    assert np.all(np.asarray(out.x[1, 7:]) == 0.0)

    mutated_tokens = tokens.at[0, 5:].set(jnp.array([0, 5, 19], dtype=jnp.int32))
    out_mutated = module.apply(variables, mutated_tokens, *args[1:])
    assert isinstance(out_mutated, featurizer.TrunkInputs)
    assert np.array_equal(np.asarray(out.x), np.asarray(out_mutated.x))


def test_featurizer_cfg_null_vs_zero_and_validation():
    cfg = _tiny_featurizer_config()
    module = featurizer.ProteinFeaturizer(config=cfg)
    base_args = (
        jnp.array([[vocab.BOS_ID, 0, 1, vocab.EOS_ID]], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=bool),
        jnp.array([4], dtype=jnp.int32),
        jnp.array([0.5], dtype=jnp.float32),
        jnp.zeros((1, cfg.num_cont_props), dtype=jnp.float32),
    )
    cond_cat = jnp.array([[0, 0]], dtype=jnp.int32)
    mask_obs = jnp.ones((1, cfg.num_cont_props), dtype=bool)
    mask_null = jnp.zeros((1, cfg.num_cont_props), dtype=bool)

    variables = module.init(jax.random.PRNGKey(1), *base_args, mask_obs, cond_cat)
    out_obs = module.apply(variables, *base_args, mask_obs, cond_cat)
    out_null = module.apply(variables, *base_args, mask_null, cond_cat)
    assert isinstance(out_obs, featurizer.TrunkInputs)
    assert isinstance(out_null, featurizer.TrunkInputs)
    assert float(jnp.max(jnp.abs(out_obs.c - out_null.c))) > 1e-3

    with pytest.raises(ValueError, match="continuous properties"):
        module.init(
            jax.random.PRNGKey(0),
            *base_args[:4],
            jnp.zeros((1, cfg.num_cont_props + 1), dtype=jnp.float32),
            jnp.ones((1, cfg.num_cont_props + 1), dtype=bool),
            cond_cat,
        )


def test_apply_cfg_dropout_jitter_perturbs_observed_and_zeros_masked():
    cond_cont = jnp.array(
        [[1.0, 2.0, -1.5, 0.5, 0.0, -0.5], [0.2, -0.3, 0.4, -0.5, 0.6, -0.7]],
        dtype=jnp.float32,
    )
    cond_cont_mask = jnp.array(
        [[True, False, True, False, True, True], [False, True, True, True, False, True]],
        dtype=bool,
    )
    cond_cat = jnp.array([[1, 5], [2, 8]], dtype=jnp.int32)

    jittered_a, mask_a, _ = featurizer.apply_cfg_dropout(
        cond_cont,
        cond_cont_mask,
        cond_cat,
        rng=jax.random.PRNGKey(7),
        p_uncond=0.0,
        p_prop_drop=0.0,
        cont_jitter_std=0.05,
    )
    jittered_b, _, _ = featurizer.apply_cfg_dropout(
        cond_cont,
        cond_cont_mask,
        cond_cat,
        rng=jax.random.PRNGKey(8),
        p_uncond=0.0,
        p_prop_drop=0.0,
        cont_jitter_std=0.05,
    )
    assert np.array_equal(np.asarray(mask_a), np.asarray(cond_cont_mask))
    assert np.all(np.asarray(jittered_a)[~np.asarray(cond_cont_mask)] == 0.0)
    assert np.all(np.asarray(jittered_b)[~np.asarray(cond_cont_mask)] == 0.0)
    obs = np.asarray(cond_cont_mask)
    assert np.all(np.asarray(jittered_a)[obs] != np.asarray(cond_cont)[obs])
    assert not np.allclose(np.asarray(jittered_a)[obs], np.asarray(jittered_b)[obs])


def test_featurizer_cont_dropout_adds_zero_params_and_is_training_only():
    cfg_plain = _tiny_featurizer_config().model_copy(update={"cont_dropout_rate": 0.0})
    cfg_drop = _tiny_featurizer_config().model_copy(update={"cont_dropout_rate": 0.25})
    mod_plain = featurizer.ProteinFeaturizer(config=cfg_plain)
    mod_drop = featurizer.ProteinFeaturizer(config=cfg_drop)

    args = (
        jnp.array([[vocab.BOS_ID, 0, 1, vocab.EOS_ID]], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=bool),
        jnp.array([4], dtype=jnp.int32),
        jnp.array([0.5], dtype=jnp.float32),
        jnp.ones((1, cfg_plain.num_cont_props), dtype=jnp.float32),
        jnp.ones((1, cfg_plain.num_cont_props), dtype=bool),
        jnp.array([[1, 2]], dtype=jnp.int32),
    )
    vars_plain = mod_plain.init(jax.random.PRNGKey(0), *args)
    vars_drop = mod_drop.init(jax.random.PRNGKey(0), *args)
    assert jax.tree_util.tree_structure(vars_plain) == jax.tree_util.tree_structure(vars_drop)

    eval_out_1 = mod_drop.apply(vars_drop, *args, training=False)
    eval_out_2 = mod_drop.apply(vars_drop, *args, training=False)
    assert isinstance(eval_out_1, featurizer.TrunkInputs)
    assert isinstance(eval_out_2, featurizer.TrunkInputs)
    assert np.array_equal(np.asarray(eval_out_1.c), np.asarray(eval_out_2.c))

    train_a = mod_drop.apply(vars_drop, *args, training=True, rngs={"dropout": jax.random.key(1)})
    train_b = mod_drop.apply(vars_drop, *args, training=True, rngs={"dropout": jax.random.key(2)})
    assert isinstance(train_a, featurizer.TrunkInputs)
    assert isinstance(train_b, featurizer.TrunkInputs)
    assert not np.allclose(np.asarray(train_a.c), np.asarray(train_b.c))


def test_featurizer_disabled_superkingdom_omits_embed_and_ignores_slot():
    cfg_with = _tiny_featurizer_config()
    cfg_none = cfg_with.model_copy(update={"num_superkingdoms": 0})
    mod_with = featurizer.ProteinFeaturizer(config=cfg_with)
    mod_none = featurizer.ProteinFeaturizer(config=cfg_none)

    base_args = (
        jnp.array([[vocab.BOS_ID, 0, 1, vocab.EOS_ID]], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=bool),
        jnp.array([4], dtype=jnp.int32),
        jnp.array([0.5], dtype=jnp.float32),
        jnp.zeros((1, cfg_none.num_cont_props), dtype=jnp.float32),
        jnp.ones((1, cfg_none.num_cont_props), dtype=bool),
    )
    cat_zero = jnp.array([[0, 3]], dtype=jnp.int32)
    cat_other = jnp.array([[4, 3]], dtype=jnp.int32)

    vars_with = mod_with.init(jax.random.PRNGKey(0), *base_args, cat_zero)
    vars_none = mod_none.init(jax.random.PRNGKey(0), *base_args, cat_zero)
    assert "superkingdom_embed" in vars_with["params"]
    assert "superkingdom_embed" not in vars_none["params"]

    n_with = sum(leaf.size for leaf in jax.tree_util.tree_leaves(vars_with["params"]))
    n_none = sum(leaf.size for leaf in jax.tree_util.tree_leaves(vars_none["params"]))
    assert n_with - n_none == cfg_with.num_superkingdoms * cfg_with.hidden_dim

    out_zero = mod_none.apply(vars_none, *base_args, cat_zero)
    out_other = mod_none.apply(vars_none, *base_args, cat_other)
    assert isinstance(out_zero, featurizer.TrunkInputs)
    assert isinstance(out_other, featurizer.TrunkInputs)
    assert np.array_equal(np.asarray(out_zero.c), np.asarray(out_other.c))

    _, _, dropped_cat = featurizer.apply_cfg_dropout(
        base_args[4],
        base_args[5],
        cat_zero,
        rng=jax.random.PRNGKey(5),
        p_uncond=0.1,
        p_prop_drop=0.35,
    )
    assert int(dropped_cat[0, 0]) == 0
