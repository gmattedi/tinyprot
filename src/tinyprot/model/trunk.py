"""Domain-agnostic 1D Diffusion Transformer (DiT) trunk with AdaLN-Single."""

from typing import Literal, override

import flax.linen as nn
import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt


def _resolve_attention_impl(
    attention_impl: Literal["auto", "cudnn", "xla"],
    *,
    use_bf16: bool,
) -> Literal["cudnn", "xla"]:
    """Resolves ``"auto"`` to ``"cudnn"`` on GPU with bf16, and ``"xla"`` otherwise."""
    if attention_impl == "auto":
        return "cudnn" if (jax.default_backend() == "gpu" and use_bf16) else "xla"
    return attention_impl


@jt.typed
def _precompute_rope(
    seq_len: int,
    head_dim: int,
    rope_base: float,
) -> tuple[
    jt.Float[jt.Array, "1 seq 1 half_dim"],
    jt.Float[jt.Array, "1 seq 1 half_dim"],
]:
    """Precomputes RoPE cosine and sine tables in ``float32``."""
    inv_freq = 1.0 / (rope_base ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = positions[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles)[None, :, None, :]
    sin = jnp.sin(angles)[None, :, None, :]
    return cos, sin


@jt.typed
def _apply_rope(
    x: jt.Float[jt.Array, "batch seq heads head_dim"],
    cos: jt.Float[jt.Array, "1 seq 1 half_dim"],
    sin: jt.Float[jt.Array, "1 seq 1 half_dim"],
) -> jt.Float[jt.Array, "batch seq heads head_dim"]:
    """Applies rotary position embeddings in ``float32`` and restores dtype."""
    orig_dtype = x.dtype
    x1, x2 = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    rotated = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rotated.astype(orig_dtype)


class DiTBlock(nn.Module):
    """Single 1D DiT block with AdaLN-Single, QK-RMSNorm RoPE MHA, and SwiGLU FFN.

    Attributes:
        hidden_dim: Model residual stream dimension.
        num_heads: Number of attention heads.
        mlp_dim: Intermediate hidden dimension of the SwiGLU FFN.
        use_bf16: Whether matmuls and attention execute in ``bfloat16``.
        attention_impl: Backend selection for ``jax.nn.dot_product_attention``.
    """

    hidden_dim: int
    num_heads: int
    mlp_dim: int
    use_bf16: bool = True
    attention_impl: Literal["auto", "cudnn", "xla"] = "auto"

    @override
    @nn.compact
    @jt.typed
    def __call__(
        self,
        x: jt.Float[jt.Array, "batch seq hidden_dim"],
        shared_mod: jt.Float[jt.Array, "batch 6 hidden_dim"],
        *,
        lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
        seq_mask: jt.Bool[jt.Array, "batch seq"],
        rope_cos: jt.Float[jt.Array, "1 seq 1 half_dim"],
        rope_sin: jt.Float[jt.Array, "1 seq 1 half_dim"],
    ) -> jt.Float[jt.Array, "batch seq hidden_dim"]:
        """Applies attention and SwiGLU FFN sub-blocks with masked residuals."""
        compute_dtype = jnp.bfloat16 if self.use_bf16 else jnp.float32
        attn_impl = _resolve_attention_impl(self.attention_impl, use_bf16=self.use_bf16)
        head_dim = self.hidden_dim // self.num_heads
        batch_size, seq_len, _ = x.shape
        lengths_i32 = lengths.astype(jnp.int32)

        adaln_table = self.param(
            "adaln_table",
            nn.initializers.zeros,
            (6, self.hidden_dim),
            jnp.float32,
        )
        mod = shared_mod + adaln_table[None, :, :]
        shift_msa = mod[:, 0, :]
        scale_msa = mod[:, 1, :]
        gate_msa = mod[:, 2, :]
        shift_mlp = mod[:, 3, :]
        scale_mlp = mod[:, 4, :]
        gate_mlp = mod[:, 5, :]

        norm1 = nn.RMSNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="norm1")(x)
        h_attn = (1.0 + scale_msa[:, None, :]) * norm1 + shift_msa[:, None, :]
        qkv = nn.Dense(
            3 * self.hidden_dim,
            use_bias=False,
            dtype=compute_dtype,
            param_dtype=jnp.float32,
            name="qkv",
        )(h_attn.astype(compute_dtype))
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        q = nn.RMSNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="q_norm")(q)
        k = nn.RMSNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="k_norm")(k)
        q = _apply_rope(q, rope_cos, rope_sin).astype(compute_dtype)
        k = _apply_rope(k, rope_cos, rope_sin).astype(compute_dtype)

        attn = jax.nn.dot_product_attention(
            q,
            k,
            v,
            query_seq_lengths=lengths_i32,
            key_value_seq_lengths=lengths_i32,
            implementation=attn_impl,
        )
        attn = attn.reshape(batch_size, seq_len, self.hidden_dim)
        attn_out = nn.Dense(
            self.hidden_dim,
            use_bias=True,
            dtype=compute_dtype,
            param_dtype=jnp.float32,
            name="out_proj",
        )(attn)
        x = jnp.where(
            seq_mask[..., None],
            x + gate_msa[:, None, :] * attn_out.astype(jnp.float32),
            jnp.float32(0.0),
        )

        norm2 = nn.RMSNorm(dtype=jnp.float32, param_dtype=jnp.float32, name="norm2")(x)
        h_mlp = (1.0 + scale_mlp[:, None, :]) * norm2 + shift_mlp[:, None, :]
        gate_up = nn.Dense(
            2 * self.mlp_dim,
            use_bias=False,
            dtype=compute_dtype,
            param_dtype=jnp.float32,
            name="ffn_gate_up",
        )(h_mlp.astype(compute_dtype))
        gate, up = jnp.split(gate_up, 2, axis=-1)
        ffn_hidden = nn.silu(gate) * up
        ffn_out = nn.Dense(
            self.hidden_dim,
            use_bias=False,
            dtype=compute_dtype,
            param_dtype=jnp.float32,
            name="ffn_down",
        )(ffn_hidden)
        return jnp.where(
            seq_mask[..., None],
            x + gate_mlp[:, None, :] * ffn_out.astype(jnp.float32),
            jnp.float32(0.0),
        )


class DiT1DTrunk(nn.Module):
    """Domain-agnostic 1D Diffusion Transformer stack with shared AdaLN-Single.

    Attributes:
        config: Frozen trunk architecture configuration.
    """

    config: config_lib.TrunkConfig = config_lib.DEFAULT_TRUNK_CONFIG

    @override
    @nn.compact
    @jt.typed
    def __call__(
        self,
        x: jt.Float[jt.Array, "batch seq hidden_dim"],
        c: jt.Float[jt.Array, "batch hidden_dim"],
        lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
        seq_mask: jt.Bool[jt.Array, "batch seq"] | None = None,
    ) -> jt.Float[jt.Array, "batch seq hidden_dim"]:
        """Transforms sequence representations ``x`` conditioned on ``c``."""
        batch_size, seq_len, hidden_dim = x.shape
        if hidden_dim != self.config.hidden_dim:
            raise ValueError(
                f"Input hidden_dim ({hidden_dim}) does not match "
                f"trunk.hidden_dim ({self.config.hidden_dim})."
            )
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds trunk.max_seq_len "
                f"({self.config.max_seq_len})."
            )

        if seq_mask is None:
            seq_mask = jnp.arange(seq_len, dtype=lengths.dtype)[None, :] < lengths[:, None]

        head_dim = self.config.hidden_dim // self.config.num_heads
        rope_cos, rope_sin = _precompute_rope(seq_len, head_dim, self.config.rope_base)

        shared_mod = nn.Dense(
            6 * self.config.hidden_dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            name="adaln_proj",
        )(nn.silu(c.astype(jnp.float32)))
        shared_mod = shared_mod.reshape(batch_size, 6, self.config.hidden_dim)

        h = jnp.where(seq_mask[..., None], x.astype(jnp.float32), jnp.float32(0.0))
        block_cls = nn.remat(DiTBlock) if self.config.remat else DiTBlock
        for layer_idx in range(self.config.num_layers):
            h = block_cls(
                hidden_dim=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                mlp_dim=self.config.mlp_dim,
                use_bf16=self.config.use_bf16,
                attention_impl=self.config.attention_impl,
                name=f"block_{layer_idx}",
            )(
                x=h,
                shared_mod=shared_mod,
                lengths=lengths,
                seq_mask=seq_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
        return h
