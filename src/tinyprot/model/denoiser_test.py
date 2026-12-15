"""Unit tests for ProteinDenoiser end-to-end forward, PAD invariance, CFG, and gradients."""

from collections.abc import Mapping
import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch, vocab
from tinyprot.model import _test_utils, denoiser


def _tiny_config(
    *,
    use_bf16: bool = False,
    p_uncond: float | None = None,
    p_prop_drop: float | None = None,
) -> config_lib.ModelConfig:
    base = config_lib.tiny_model_config()
    updates: dict[str, Any] = {
        "trunk": base.trunk.model_copy(update={"use_bf16": use_bf16, "attention_impl": "auto"})
    }
    feat_updates = {
        k: v for k, v in (("p_uncond", p_uncond), ("p_prop_drop", p_prop_drop)) if v is not None
    }
    if feat_updates:
        updates["featurizer"] = base.featurizer.model_copy(update=feat_updates)
    return base.model_copy(update=updates)


def _make_batch(pad_len: int) -> batch.ProteinBatch:
    examples = [
        batch.ProteinExample(
            tokens=vocab.encode_sequence("MKTLLV"),
            cond_cont=np.array([0.2, -0.5, 1.1, 0.3, -0.1, 0.4], dtype=np.float32),
            cond_cont_mask=np.array([True, True, True, True, True, True], dtype=bool),
            cond_cat=np.array([1, 12], dtype=np.int32),
        ),
        batch.ProteinExample(
            tokens=vocab.encode_sequence("ACDEFGHIKLM"),
            cond_cont=np.array([-0.4, 0.8, -0.2, 0.0, 0.7, -0.9], dtype=np.float32),
            cond_cont_mask=np.array([True, False, True, True, True, True], dtype=bool),
            cond_cat=np.array([2, 0], dtype=np.int32),
        ),
    ]
    return batch.collate_examples(examples, pad_len=pad_len)


def _init_denoiser(
    model: denoiser.ProteinDenoiser,
    key: jax.Array,
    pb: batch.ProteinBatch,
    t: jax.Array,
) -> Mapping[str, Any]:
    return model.init(
        key, pb.tokens, pb.seq_mask, pb.lengths, t, pb.cond_cont, pb.cond_cont_mask, pb.cond_cat
    )


def _residue_nll_loss(
    model: denoiser.ProteinDenoiser,
    params: Mapping[str, object],
    protein_batch: batch.ProteinBatch,
    t: jax.Array,
) -> jax.Array:
    out_logits = denoiser.forward_batch(model, {"params": params}, protein_batch, t)
    log_probs = jax.nn.log_softmax(out_logits, axis=-1)
    safe_targets = jnp.where(protein_batch.residue_mask, protein_batch.tokens, 0)
    nll = -jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
    denom = jnp.maximum(jnp.sum(protein_batch.residue_mask), 1)
    return jnp.sum(jnp.where(protein_batch.residue_mask, nll, 0.0)) / denom


def _assert_finite_nonzero_f32_grads(grads: Mapping[str, Any]) -> None:
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]:
        assert leaf.dtype == jnp.float32, f"Expected float32 grad at {path}, got {leaf.dtype}"
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite gradient at {path}"
        assert float(jnp.max(jnp.abs(leaf))) > 0.0, f"Zero gradient at {path}"


@pytest.mark.parametrize("use_bf16", (False, True))
def test_denoiser_shapes_dtypes_and_forward_batch(*, use_bf16: bool):
    model = denoiser.ProteinDenoiser(config=_tiny_config(use_bf16=use_bf16))
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.25, 0.75], dtype=jnp.float32)

    variables = _init_denoiser(model, jax.random.PRNGKey(0), protein_batch, t)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree_util.tree_leaves(variables["params"]))

    logits = denoiser.forward_batch(model, variables, protein_batch, t)
    assert logits.shape == (2, 16, vocab.NUM_AA)
    assert logits.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(logits)))

    noised_tokens = protein_batch.tokens.at[:, 2].set(vocab.MASK_ID)
    logits_noised = denoiser.forward_batch(model, variables, protein_batch, t, tokens=noised_tokens)
    assert float(jnp.max(jnp.abs(logits[:, 2] - logits_noised[:, 2]))) > 1e-3


def test_denoiser_pad_invariance_mutated_tokens_and_bucket_length():
    model = denoiser.ProteinDenoiser(config=_tiny_config(use_bf16=False))
    batch16, batch32 = _make_batch(pad_len=16), _make_batch(pad_len=32)
    t = jnp.array([0.3, 0.7], dtype=jnp.float32)

    variables = _init_denoiser(model, jax.random.PRNGKey(1), batch16, t)
    active_vars = {
        "params": _test_utils.perturb_zero_leaves(variables["params"], jax.random.PRNGKey(2))
    }

    logits16 = denoiser.forward_batch(model, active_vars, batch16, t)
    mutated = (
        batch16.tokens.at[0, 8:]
        .set(jnp.arange(8, dtype=jnp.int32))
        .at[1, 13:]
        .set(jnp.array([15, 16, 17], dtype=jnp.int32))
    )
    logits16_mut = denoiser.forward_batch(model, active_vars, batch16, t, tokens=mutated)
    logits32 = denoiser.forward_batch(model, active_vars, batch32, t)

    for row, valid_len in ((0, 8), (1, 13)):
        ref = np.asarray(logits16[row, :valid_len])
        assert np.allclose(ref, np.asarray(logits16_mut[row, :valid_len]), rtol=1e-4, atol=1e-4)
        assert np.allclose(ref, np.asarray(logits32[row, :valid_len]), rtol=1e-4, atol=1e-4)


def test_denoiser_cfg_null_vs_zero_separation_and_training_flag():
    model = denoiser.ProteinDenoiser(config=_tiny_config(p_uncond=1.0, p_prop_drop=0.0))
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.5, 0.5], dtype=jnp.float32)

    zero_obs = dataclasses.replace(
        protein_batch,
        cond_cont=jnp.zeros_like(protein_batch.cond_cont),
        cond_cont_mask=jnp.ones_like(protein_batch.cond_cont_mask),
        cond_cat=jnp.zeros_like(protein_batch.cond_cat),
    )
    null_batch = dataclasses.replace(
        zero_obs, cond_cont_mask=jnp.zeros_like(protein_batch.cond_cont_mask)
    )

    variables = _init_denoiser(model, jax.random.PRNGKey(3), zero_obs, t)
    active_vars = {
        "params": _test_utils.perturb_zero_leaves(variables["params"], jax.random.PRNGKey(4))
    }

    logits_zero = denoiser.forward_batch(model, active_vars, zero_obs, t)
    logits_null = denoiser.forward_batch(model, active_vars, null_batch, t)
    assert float(jnp.max(jnp.abs(logits_zero - logits_null))) > 1e-3

    # training=False ignores cfg_rng; training=True with p_uncond=1.0 drops to null conditioning.
    key = jax.random.PRNGKey(99)
    logits_eval = denoiser.forward_batch(
        model, active_vars, zero_obs, t, training=False, cfg_rng=key
    )
    logits_drop = denoiser.forward_batch(
        model, active_vars, zero_obs, t, training=True, cfg_rng=key
    )
    assert np.allclose(np.asarray(logits_eval), np.asarray(logits_zero), atol=1e-6)
    assert np.allclose(np.asarray(logits_drop), np.asarray(logits_null), atol=1e-6)

    with pytest.raises(ValueError, match="cfg_rng must be provided"):
        denoiser.forward_batch(model, active_vars, zero_obs, t, training=True, cfg_rng=None)

    no_drop_model = denoiser.ProteinDenoiser(config=_tiny_config(p_uncond=0.0, p_prop_drop=0.0))
    logits_no_drop = denoiser.forward_batch(
        no_drop_model, active_vars, zero_obs, t, training=True, cfg_rng=None
    )
    assert np.allclose(np.asarray(logits_no_drop), np.asarray(logits_zero), atol=1e-6)


def test_denoiser_bf16_active_blocks_and_gradients():
    model = denoiser.ProteinDenoiser(config=_tiny_config(use_bf16=True))
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.25, 0.75], dtype=jnp.float32)

    variables = _init_denoiser(model, jax.random.PRNGKey(20), protein_batch, t)
    active_params = _test_utils.perturb_zero_leaves(variables["params"], jax.random.PRNGKey(21))

    loss, grads = jax.jit(
        jax.value_and_grad(lambda p: _residue_nll_loss(model, p, protein_batch, t))
    )(active_params)
    assert bool(jnp.isfinite(loss))
    _assert_finite_nonzero_f32_grads(grads)


def test_denoiser_identity_init_and_jit_value_and_grad():
    model = denoiser.ProteinDenoiser(config=_tiny_config(use_bf16=False))
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.2, 0.6], dtype=jnp.float32)

    params = _init_denoiser(model, jax.random.PRNGKey(5), protein_batch, t)["params"]
    assert isinstance(params, Mapping)
    assert np.all(np.asarray(params["trunk"]["adaln_proj"]["kernel"]) == 0.0)
    assert np.all(np.asarray(params["trunk"]["block_0"]["adaln_table"]) == 0.0)
    assert np.all(np.asarray(params["head"]["adaln_proj"]["kernel"]) == 0.0)

    value_and_grad_fn = jax.jit(
        jax.value_and_grad(lambda p: _residue_nll_loss(model, p, protein_batch, t))
    )
    loss0, grads0 = value_and_grad_fn(params)
    assert 0.5 < float(loss0) < 10.0
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(grads0))

    # One step off the zero-gate saddle point activates gradients across every parameter leaf.
    step1_params = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, params, grads0)
    loss1, grads1 = value_and_grad_fn(step1_params)
    assert bool(jnp.isfinite(loss1))
    assert float(loss1) < float(loss0)
    _assert_finite_nonzero_f32_grads(grads1)
