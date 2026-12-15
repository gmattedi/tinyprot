"""Unit tests for ProteinDenoiser end-to-end forward, PAD invariance, CFG, and gradients."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch, vocab
from tinyprot.model import denoiser


def _tiny_config(*, use_bf16: bool = False) -> config_lib.ModelConfig:
    base = config_lib.tiny_model_config()
    return base.model_copy(
        update={
            "trunk": base.trunk.model_copy(update={"use_bf16": use_bf16, "attention_impl": "auto"})
        }
    )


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


@pytest.mark.parametrize("use_bf16", (False, True))
def test_denoiser_shapes_dtypes_and_forward_batch(*, use_bf16: bool):
    cfg = _tiny_config(use_bf16=use_bf16)
    model = denoiser.ProteinDenoiser(config=cfg)
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.25, 0.75], dtype=jnp.float32)

    variables = model.init(
        jax.random.PRNGKey(0),
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=protein_batch.cond_cont,
        cond_cont_mask=protein_batch.cond_cont_mask,
        cond_cat=protein_batch.cond_cat,
    )
    for leaf in jax.tree_util.tree_leaves(variables["params"]):
        assert leaf.dtype == jnp.float32

    logits = denoiser.forward_batch(model, variables, protein_batch, t)
    assert logits.shape == (2, 16, vocab.NUM_AA)
    assert logits.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(logits)))

    # Passing masked tokens overrides protein_batch.tokens.
    noised_tokens = protein_batch.tokens.at[:, 2].set(vocab.MASK_ID)
    logits_noised = denoiser.forward_batch(
        model,
        variables,
        protein_batch,
        t,
        tokens=noised_tokens,
    )
    assert float(jnp.max(jnp.abs(logits[:, 2] - logits_noised[:, 2]))) > 1e-3


def test_denoiser_pad_invariance_mutated_tokens_and_bucket_length():
    cfg = _tiny_config(use_bf16=False)
    model = denoiser.ProteinDenoiser(config=cfg)
    batch16 = _make_batch(pad_len=16)
    batch32 = _make_batch(pad_len=32)
    t = jnp.array([0.3, 0.7], dtype=jnp.float32)

    variables = model.init(
        jax.random.PRNGKey(1),
        tokens=batch16.tokens,
        seq_mask=batch16.seq_mask,
        lengths=batch16.lengths,
        t=t,
        cond_cont=batch16.cond_cont,
        cond_cont_mask=batch16.cond_cont_mask,
        cond_cat=batch16.cond_cat,
    )
    active_vars = {"params": _perturb_zero_leaves(variables["params"], jax.random.PRNGKey(2))}

    logits16 = denoiser.forward_batch(model, active_vars, batch16, t)

    # 1. Mutating token IDs at PAD positions leaves valid-position logits bit-close.
    mutated_tokens = batch16.tokens.at[0, 8:].set(jnp.arange(8, dtype=jnp.int32))
    mutated_tokens = mutated_tokens.at[1, 13:].set(jnp.array([15, 16, 17], dtype=jnp.int32))
    logits16_mutated = denoiser.forward_batch(
        model,
        active_vars,
        batch16,
        t,
        tokens=mutated_tokens,
    )
    assert np.allclose(
        np.asarray(logits16[0, :8]),
        np.asarray(logits16_mutated[0, :8]),
        rtol=1e-4,
        atol=1e-4,
    )
    assert np.allclose(
        np.asarray(logits16[1, :13]),
        np.asarray(logits16_mutated[1, :13]),
        rtol=1e-4,
        atol=1e-4,
    )

    # 2. Padding the exact same sequences to bucket 32 leaves valid-position logits bit-close.
    logits32 = denoiser.forward_batch(model, active_vars, batch32, t)
    assert np.allclose(
        np.asarray(logits16[0, :8]),
        np.asarray(logits32[0, :8]),
        rtol=1e-4,
        atol=1e-4,
    )
    assert np.allclose(
        np.asarray(logits16[1, :13]),
        np.asarray(logits32[1, :13]),
        rtol=1e-4,
        atol=1e-4,
    )


def test_denoiser_cfg_null_vs_zero_separation_and_training_flag():
    base_cfg = _tiny_config(use_bf16=False)
    cfg = base_cfg.model_copy(
        update={
            "featurizer": base_cfg.featurizer.model_copy(
                update={"p_uncond": 1.0, "p_prop_drop": 0.0}
            )
        }
    )
    model = denoiser.ProteinDenoiser(config=cfg)
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.5, 0.5], dtype=jnp.float32)

    zero_cont = jnp.zeros_like(protein_batch.cond_cont)
    mask_true = jnp.ones_like(protein_batch.cond_cont_mask)
    mask_false = jnp.zeros_like(protein_batch.cond_cont_mask)
    null_cat = jnp.zeros_like(protein_batch.cond_cat)

    variables = model.init(
        jax.random.PRNGKey(3),
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_true,
        cond_cat=null_cat,
    )
    active_vars = {"params": _perturb_zero_leaves(variables["params"], jax.random.PRNGKey(4))}

    logits_zero_obs = model.apply(
        active_vars,
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_true,
        cond_cat=null_cat,
    )
    logits_null = model.apply(
        active_vars,
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_false,
        cond_cat=null_cat,
    )
    assert isinstance(logits_zero_obs, jax.Array)
    assert isinstance(logits_null, jax.Array)
    assert float(jnp.max(jnp.abs(logits_zero_obs - logits_null))) > 1e-3

    # training=False ignores cfg_rng; training=True with p_uncond=1.0 drops to null conditioning.
    logits_eval_with_rng = model.apply(
        active_vars,
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_true,
        cond_cat=null_cat,
        training=False,
        cfg_rng=jax.random.PRNGKey(99),
    )
    logits_train_dropped = model.apply(
        active_vars,
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_true,
        cond_cat=null_cat,
        training=True,
        cfg_rng=jax.random.PRNGKey(99),
    )
    assert isinstance(logits_eval_with_rng, jax.Array)
    assert isinstance(logits_train_dropped, jax.Array)
    assert np.allclose(np.asarray(logits_eval_with_rng), np.asarray(logits_zero_obs), atol=1e-6)
    assert np.allclose(np.asarray(logits_train_dropped), np.asarray(logits_null), atol=1e-6)

    # Guard against silent CFG dropout omission when training=True and cfg_rng=None.
    with pytest.raises(ValueError, match="cfg_rng must be provided"):
        model.apply(
            active_vars,
            tokens=protein_batch.tokens,
            seq_mask=protein_batch.seq_mask,
            lengths=protein_batch.lengths,
            t=t,
            cond_cont=zero_cont,
            cond_cont_mask=mask_true,
            cond_cat=null_cat,
            training=True,
            cfg_rng=None,
        )

    # When both dropout probabilities are 0, training=True with cfg_rng=None is allowed.
    no_drop_cfg = base_cfg.model_copy(
        update={
            "featurizer": base_cfg.featurizer.model_copy(
                update={"p_uncond": 0.0, "p_prop_drop": 0.0}
            )
        }
    )
    no_drop_model = denoiser.ProteinDenoiser(config=no_drop_cfg)
    logits_no_drop = no_drop_model.apply(
        active_vars,
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=zero_cont,
        cond_cont_mask=mask_true,
        cond_cat=null_cat,
        training=True,
        cfg_rng=None,
    )
    assert isinstance(logits_no_drop, jax.Array)
    assert np.allclose(np.asarray(logits_no_drop), np.asarray(logits_zero_obs), atol=1e-6)


def test_denoiser_bf16_active_blocks_and_gradients():
    cfg = _tiny_config(use_bf16=True)
    model = denoiser.ProteinDenoiser(config=cfg)
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.25, 0.75], dtype=jnp.float32)

    variables = model.init(
        jax.random.PRNGKey(20),
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=protein_batch.cond_cont,
        cond_cont_mask=protein_batch.cond_cont_mask,
        cond_cat=protein_batch.cond_cat,
    )
    active_params = _perturb_zero_leaves(variables["params"], jax.random.PRNGKey(21))

    logits = denoiser.forward_batch(model, {"params": active_params}, protein_batch, t)
    assert logits.shape == (2, 16, vocab.NUM_AA)
    assert logits.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(logits)))

    def loss_fn(p: Mapping[str, object]) -> jax.Array:
        out_logits = denoiser.forward_batch(model, {"params": p}, protein_batch, t)
        log_probs = jax.nn.log_softmax(out_logits, axis=-1)
        safe_targets = jnp.where(protein_batch.residue_mask, protein_batch.tokens, 0)
        nll = -jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
        denom = jnp.maximum(jnp.sum(protein_batch.residue_mask), 1)
        return jnp.sum(jnp.where(protein_batch.residue_mask, nll, 0.0)) / denom

    loss, grads = jax.jit(jax.value_and_grad(loss_fn))(active_params)
    assert bool(jnp.isfinite(loss))
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]:
        assert leaf.dtype == jnp.float32, f"Expected float32 grad at {path}, got {leaf.dtype}"
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite gradient at {path}"
        assert float(jnp.max(jnp.abs(leaf))) > 0.0, f"Zero gradient at {path}"


def test_denoiser_identity_init_and_jit_value_and_grad():
    cfg = _tiny_config(use_bf16=False)
    model = denoiser.ProteinDenoiser(config=cfg)
    protein_batch = _make_batch(pad_len=16)
    t = jnp.array([0.2, 0.6], dtype=jnp.float32)

    variables = model.init(
        jax.random.PRNGKey(5),
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=protein_batch.cond_cont,
        cond_cont_mask=protein_batch.cond_cont_mask,
        cond_cat=protein_batch.cond_cat,
    )
    params = variables["params"]

    # Confirm AdaLN-Single tables and projections are zero-initialized.
    assert np.all(np.asarray(params["trunk"]["adaln_proj"]["kernel"]) == 0.0)
    assert np.all(np.asarray(params["trunk"]["block_0"]["adaln_table"]) == 0.0)
    assert np.all(np.asarray(params["head"]["adaln_proj"]["kernel"]) == 0.0)

    def loss_fn(p: Mapping[str, object]) -> jax.Array:
        logits = denoiser.forward_batch(model, {"params": p}, protein_batch, t)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        safe_targets = jnp.where(protein_batch.residue_mask, protein_batch.tokens, 0)
        nll = -jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
        denom = jnp.maximum(jnp.sum(protein_batch.residue_mask), 1)
        return jnp.sum(jnp.where(protein_batch.residue_mask, nll, 0.0)) / denom

    value_and_grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    # Step 0 (identity init): outputs and gradients are finite and well-conditioned.
    loss0, grads0 = value_and_grad_fn(params)
    assert bool(jnp.isfinite(loss0))
    assert 0.5 < float(loss0) < 10.0
    for leaf in jax.tree_util.tree_leaves(grads0):
        assert bool(jnp.all(jnp.isfinite(leaf)))

    # Take one small gradient step off the zero-gate saddle point, then verify every
    # parameter leaf in the entire model receives finite, non-zero gradients.
    step1_params = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, params, grads0)
    loss1, grads1 = value_and_grad_fn(step1_params)
    assert bool(jnp.isfinite(loss1))
    assert float(loss1) < float(loss0)

    for path, leaf in jax.tree_util.tree_flatten_with_path(grads1)[0]:
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite gradient at {path}"
        assert float(jnp.max(jnp.abs(leaf))) > 0.0, f"Zero gradient at {path}"
