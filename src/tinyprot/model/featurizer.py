"""Protein input featurization, sinusoidal time embeddings, and CFG dropout."""

import dataclasses
import math
from typing import Final, override

import flax.linen as nn
import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import vocab

_TIME_SCALE: Final = 1_000.0
_TIME_MAX_PERIOD: Final = 10_000.0


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TrunkInputs:
    """Domain-agnostic inputs produced by the protein featurizer for the 1D trunk.

    Attributes:
        x: Sequence token representations with padding positions zeroed.
        c: Per-example conditioning vector summing time, continuous, and
            categorical embeddings in float32.
        lengths: Unpadded token length per sequence including [BOS] and [EOS].
        seq_mask: True on valid tokens, False on [PAD].
    """

    x: jt.Float[jt.Array, "batch seq hidden_dim"]
    c: jt.Float[jt.Array, "batch hidden_dim"]
    lengths: jt.Int[jt.Array, "batch"]  # noqa: F821
    seq_mask: jt.Bool[jt.Array, "batch seq"]


@jt.typed
def apply_cfg_dropout(
    cond_cont: jt.Float[jt.Array, "batch num_cont"],
    cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"],
    cond_cat: jt.Int[jt.Array, "batch 2"],
    *,
    rng: jax.Array,
    p_uncond: float,
    p_prop_drop: float,
    cont_jitter_std: float = 0.0,
) -> tuple[
    jt.Float[jt.Array, "batch num_cont"],
    jt.Bool[jt.Array, "batch num_cont"],
    jt.Int[jt.Array, "batch 2"],
]:
    """Applies joint and per-property CFG dropout with optional z-score jitter.

    With the unconditional drop probability, every continuous and categorical
    condition for an example is jointly dropped. Independently, each continuous
    property and each categorical property is dropped with the per-property
    drop probability. When the continuous jitter standard deviation is positive,
    additive Gaussian noise with that standard deviation is applied to
    surviving observed continuous properties. Dropped or originally unobserved
    continuous values are strictly zeroed (with their mask set to False) and
    dropped categorical IDs are set to 0 (the null token).

    Args:
        cond_cont: Z-scored continuous property values.
        cond_cont_mask: Boolean mask indicating observed continuous properties.
        cond_cat: Categorical conditioning IDs for superkingdom and fold family.
        rng: JAX PRNG key.
        p_uncond: Probability of jointly dropping all conditions per example.
        p_prop_drop: Probability of independently dropping each property.
        cont_jitter_std: Standard deviation of Gaussian z-score noise added to
            observed continuous entries.

    Returns:
        Tuple of dropped continuous values, updated observation mask, and
        dropped categorical IDs.
    """
    uncond_rng, cont_rng, cat_rng, jitter_rng = jax.random.split(rng, 4)
    batch_size = cond_cont.shape[0]

    keep_example = jax.random.bernoulli(
        uncond_rng,
        p=1.0 - p_uncond,
        shape=(batch_size, 1),
    )
    keep_cont = jax.random.bernoulli(
        cont_rng,
        p=1.0 - p_prop_drop,
        shape=cond_cont_mask.shape,
    )
    keep_cat = jax.random.bernoulli(
        cat_rng,
        p=1.0 - p_prop_drop,
        shape=cond_cat.shape,
    )

    dropped_cont_mask = cond_cont_mask & keep_example & keep_cont
    cont_f32 = cond_cont.astype(jnp.float32)
    if cont_jitter_std > 0.0:
        noise = jnp.float32(cont_jitter_std) * jax.random.normal(
            jitter_rng, cond_cont.shape, dtype=jnp.float32
        )
        cont_f32 = cont_f32 + noise
    dropped_cont = jnp.where(dropped_cont_mask, cont_f32, jnp.zeros_like(cont_f32))
    dropped_cat = jnp.where(keep_example & keep_cat, cond_cat, jnp.zeros_like(cond_cat))
    return dropped_cont, dropped_cont_mask, dropped_cat


@jt.typed
def _sinusoidal_time_embedding(
    t: jt.Float[jt.Array, "batch"],  # noqa: F821
    embed_dim: int,
) -> jt.Float[jt.Array, "batch embed_dim"]:
    """Computes continuous-time sinusoidal embeddings for timesteps in [0, 1]."""
    half_dim = embed_dim // 2
    freqs = jnp.exp(
        -math.log(_TIME_MAX_PERIOD) * jnp.arange(half_dim, dtype=jnp.float32) / half_dim
    )
    angles = (t.astype(jnp.float32)[:, None] * _TIME_SCALE) * freqs[None, :]
    return jnp.concatenate([jnp.cos(angles), jnp.sin(angles)], axis=-1)


class ProteinFeaturizer(nn.Module):
    """Embeds protein tokens, diffusion time, and continuous/categorical inputs.

    Attributes:
        config: Frozen featurizer configuration.
    """

    config: config_lib.FeaturizerConfig = config_lib.DEFAULT_FEATURIZER_CONFIG

    @override
    @nn.compact
    @jt.typed
    def __call__(
        self,
        tokens: jt.Int[jt.Array, "batch seq"],
        seq_mask: jt.Bool[jt.Array, "batch seq"],
        lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
        t: jt.Float[jt.Array, "batch"],  # noqa: F821
        cond_cont: jt.Float[jt.Array, "batch num_cont"],
        cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"],
        cond_cat: jt.Int[jt.Array, "batch 2"],
        *,
        training: bool = False,
    ) -> TrunkInputs:
        """Converts raw token and conditioning tensors into trunk inputs.

        Args:
            tokens: Input token IDs for each sequence in the batch.
            seq_mask: Mask that is true on valid tokens and false on padding.
            lengths: Unpadded token lengths including BOS and EOS tokens.
            t: Continuous diffusion timesteps in [0, 1] per example.
            cond_cont: Z-scored continuous property conditioning values.
            cond_cont_mask: Mask indicating observed continuous properties.
            cond_cat: Categorical conditioning IDs for superkingdom and fold
                family.
            training: Whether to apply continuous-embedding dropout during
                training.

        Returns:
            Featurized token representations, summed global conditioning vector,
            sequence lengths, and valid-token mask for the 1D trunk.

        Raises:
            ValueError: If the trailing dimension of cond_cont does not match
                the configured number of continuous properties.
        """
        if cond_cont.shape[-1] != self.config.num_cont_props:
            raise ValueError(
                f"Expected {self.config.num_cont_props} continuous properties, "
                f"got {cond_cont.shape[-1]}."
            )

        hidden_dim = self.config.hidden_dim

        x = nn.Embed(
            num_embeddings=vocab.VOCAB_SIZE,
            features=hidden_dim,
            param_dtype=jnp.float32,
            name="token_embed",
        )(tokens)
        x = jnp.where(seq_mask[..., None], x.astype(jnp.float32), jnp.float32(0.0))

        t_fourier = _sinusoidal_time_embedding(t, self.config.time_embed_dim)
        time_emb = nn.Dense(hidden_dim, param_dtype=jnp.float32, name="time_mlp_1")(t_fourier)
        time_emb = nn.silu(time_emb)
        time_emb = nn.Dense(hidden_dim, param_dtype=jnp.float32, name="time_mlp_2")(time_emb)

        masked_cont = jnp.where(cond_cont_mask, cond_cont.astype(jnp.float32), jnp.float32(0.0))
        cont_features = jnp.concatenate(
            [masked_cont, cond_cont_mask.astype(jnp.float32)],
            axis=-1,
        )
        cont_emb = nn.Dense(hidden_dim, param_dtype=jnp.float32, name="cont_mlp_1")(cont_features)
        cont_emb = nn.silu(cont_emb)
        if self.config.cont_dropout_rate > 0.0:
            cont_emb = nn.Dropout(rate=self.config.cont_dropout_rate, name="cont_dropout")(
                cont_emb, deterministic=not training
            )
        cont_emb = nn.Dense(hidden_dim, param_dtype=jnp.float32, name="cont_mlp_2")(cont_emb)

        c = time_emb + cont_emb
        if self.config.num_superkingdoms > 0:
            sk_emb = nn.Embed(
                num_embeddings=self.config.num_superkingdoms,
                features=hidden_dim,
                param_dtype=jnp.float32,
                name="superkingdom_embed",
            )(cond_cat[:, 0])
            c = c + sk_emb
        fam_emb = nn.Embed(
            num_embeddings=self.config.num_fold_families,
            features=hidden_dim,
            param_dtype=jnp.float32,
            name="fold_family_embed",
        )(cond_cat[:, 1])

        c = (c + fam_emb).astype(jnp.float32)
        return TrunkInputs(x=x, c=c, lengths=lengths, seq_mask=seq_mask)
