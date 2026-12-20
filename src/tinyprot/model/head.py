"""Protein diffusion head projecting hidden states to 20 canonical AA logits."""

from typing import override

import flax.linen as nn
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import vocab


class ProteinDiffusionHead(nn.Module):
    """Final AdaLN-Zero and RMSNorm projection to exact 20-AA logits in float32.

    Attributes:
        hidden_dim: Input residual stream dimension from the 1D trunk.
    """

    hidden_dim: int = config_lib.DEFAULT_MODEL_CONFIG.trunk.hidden_dim

    @override
    @nn.compact
    @jt.typed
    def __call__(
        self,
        h: jt.Float[jt.Array, "batch seq hidden_dim"],
        c: jt.Float[jt.Array, "batch hidden_dim"],
    ) -> jt.Float[jt.Array, "batch seq 20"]:
        """Projects conditioned trunk hidden states to canonical 20-AA logits.

        Args:
            h: Final residual sequence representations from the 1D trunk.
            c: Per-example global conditioning vector for AdaLN modulation.

        Returns:
            Per-position canonical 20-amino-acid logits.
        """
        mod = nn.Dense(
            2 * self.hidden_dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            name="adaln_proj",
        )(nn.silu(c.astype(jnp.float32)))
        shift, scale = jnp.split(mod, 2, axis=-1)

        normed = nn.RMSNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="norm")(h)
        modulated = (1.0 + scale[:, None, :]) * normed + shift[:, None, :]
        logits = nn.Dense(
            vocab.NUM_AA,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            name="logits_proj",
        )(modulated)
        return jnp.asarray(logits, dtype=jnp.float32)
