"""Top-level protein denoiser composing featurizer, 1D DiT trunk, and head."""

from collections.abc import Mapping
from typing import Any, override

from flax import typing as flax_typing
import flax.linen as nn
import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import batch
from tinyprot.model import featurizer, head, trunk


class ProteinDenoiser(nn.Module):
    """Full discrete diffusion denoiser mapping tokens and conditions to logits.

    Attributes:
        config: Frozen model configuration for featurizer and trunk.
    """

    config: config_lib.ModelConfig = config_lib.DEFAULT_MODEL_CONFIG

    @override
    @nn.compact
    @jt.typed
    def __call__(
        self,
        tokens: jt.Int[jt.Array, "batch seq"],
        seq_mask: jt.Bool[jt.Array, "batch seq"],
        lengths: jt.Int[jt.Array, "batch"],
        t: jt.Float[jt.Array, "batch"],
        cond_cont: jt.Float[jt.Array, "batch num_cont"],
        cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"],
        cond_cat: jt.Int[jt.Array, "batch 2"],
        *,
        training: bool = False,
        cfg_rng: jax.Array | None = None,
    ) -> jt.Float[jt.Array, "batch seq 20"]:
        """Runs optional CFG dropout, featurization, trunk, and diffusion head.

        Args:
            tokens: Input token IDs for each sequence in the batch.
            seq_mask: Mask that is true on valid tokens and false on padding.
            lengths: Unpadded token lengths including BOS and EOS tokens.
            t: Continuous diffusion timesteps in [0, 1] per example.
            cond_cont: Z-scored continuous property conditioning values.
            cond_cont_mask: Mask indicating observed continuous properties.
            cond_cat: Categorical conditioning IDs for superkingdom and fold
                family.
            training: Whether to enable CFG dropout, continuous jitter, and
                trunk dropout.
            cfg_rng: Optional PRNG key for CFG dropout and continuous jitter
                during training.

        Returns:
            Per-position canonical 20-amino-acid logits.

        Raises:
            ValueError: If training is enabled with active CFG dropout or
                continuous jitter and no CFG PRNG key is provided.
        """
        if training:
            needs_cfg_rng = (
                self.config.featurizer.p_uncond > 0.0
                or self.config.featurizer.p_prop_drop > 0.0
                or self.config.featurizer.cont_jitter_std > 0.0
            )
            if cfg_rng is None:
                if needs_cfg_rng:
                    raise ValueError(
                        "cfg_rng must be provided when training=True and CFG dropout "
                        "or continuous jitter is enabled."
                    )
            else:
                cond_cont, cond_cont_mask, cond_cat = featurizer.apply_cfg_dropout(
                    cond_cont,
                    cond_cont_mask,
                    cond_cat,
                    rng=cfg_rng,
                    p_uncond=self.config.featurizer.p_uncond,
                    p_prop_drop=self.config.featurizer.p_prop_drop,
                    cont_jitter_std=self.config.featurizer.cont_jitter_std,
                )

        trunk_inputs = featurizer.ProteinFeaturizer(
            config=self.config.featurizer,
            name="featurizer",
        )(
            tokens=tokens,
            seq_mask=seq_mask,
            lengths=lengths,
            t=t,
            cond_cont=cond_cont,
            cond_cont_mask=cond_cont_mask,
            cond_cat=cond_cat,
            training=training,
        )
        hidden = trunk.DiT1DTrunk(
            config=self.config.trunk,
            name="trunk",
        )(
            x=trunk_inputs.x,
            c=trunk_inputs.c,
            lengths=trunk_inputs.lengths,
            seq_mask=trunk_inputs.seq_mask,
            deterministic=not training,
        )
        return head.ProteinDiffusionHead(
            hidden_dim=self.config.trunk.hidden_dim,
            name="head",
        )(hidden, trunk_inputs.c)


@jt.typed
def init_batch(
    denoiser: ProteinDenoiser,
    rng: jax.Array,
    protein_batch: batch.ProteinBatch,
    t: jt.Float[jt.Array, "batch"] | None = None,
) -> flax_typing.VariableDict:
    """Initializes denoiser variables from a collated protein batch.

    Args:
        denoiser: Configured protein denoiser module.
        rng: JAX PRNG key for parameter initialization.
        protein_batch: Collated protein batch providing input shapes and masks.
        t: Optional continuous diffusion timesteps in [0, 1] per batch example;
            defaults to 0.5 for every example when omitted.

    Returns:
        Initialized Flax variable dictionary (containing the params collection).
    """
    t_vals = jnp.full((protein_batch.tokens.shape[0],), 0.5, dtype=jnp.float32) if t is None else t
    return denoiser.init(
        rng,
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t_vals,
        cond_cont=protein_batch.cond_cont,
        cond_cont_mask=protein_batch.cond_cont_mask,
        cond_cat=protein_batch.cond_cat,
        training=False,
    )


@jt.typed
def forward_batch(
    denoiser: ProteinDenoiser,
    variables: Mapping[str, Any],
    protein_batch: batch.ProteinBatch,
    t: jt.Float[jt.Array, "batch"],
    *,
    tokens: jt.Int[jt.Array, "batch seq"] | None = None,
    training: bool = False,
    cfg_rng: jax.Array | None = None,
    dropout_rng: jax.Array | None = None,
) -> jt.Float[jt.Array, "batch seq 20"]:
    """Applies a denoiser to a protein batch with optional noised token override.

    Args:
        denoiser: Configured protein denoiser module.
        variables: Flax variable dictionary (containing the params collection).
        protein_batch: Collated protein batch providing masks and conditioning.
        t: Continuous diffusion timesteps in [0, 1] per batch example.
        tokens: Optional noised token array overriding the batch tokens.
        training: Whether to enable CFG dropout, continuous jitter, and trunk
            dropout.
        cfg_rng: Optional PRNG key for CFG dropout and continuous jitter during
            training.
        dropout_rng: Optional PRNG key for the Flax dropout RNG stream during
            training.

    Returns:
        Per-position canonical 20-amino-acid logits.

    Raises:
        TypeError: If the denoiser output is not a JAX array.
    """
    input_tokens = protein_batch.tokens if tokens is None else tokens
    rngs = {"dropout": dropout_rng} if (training and dropout_rng is not None) else None
    logits = denoiser.apply(
        variables,
        tokens=input_tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=t,
        cond_cont=protein_batch.cond_cont,
        cond_cont_mask=protein_batch.cond_cont_mask,
        cond_cat=protein_batch.cond_cat,
        training=training,
        cfg_rng=cfg_rng,
        rngs=rngs,
    )
    if not isinstance(logits, jax.Array):
        raise TypeError(f"Expected Array logits from denoiser.apply, got {type(logits).__name__}.")
    return jnp.asarray(logits, dtype=jnp.float32)
