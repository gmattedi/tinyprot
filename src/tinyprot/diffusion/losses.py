"""Continuous-time absorbing-state MDLM NELBO loss."""

import dataclasses

import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import vocab
from tinyprot.diffusion import schedule


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class LossOutput:
    """Scalar and per-example MDLM NELBO loss diagnostics.

    Attributes:
        total_loss: Mean per-example continuous-time NELBO over the batch.
        mdlm_loss: Mean NELBO over pure i.i.d. MDLM examples (``0.0`` if none).
        active_region_loss: Mean NELBO over structured active-region examples
            (``0.0`` if none).
        per_example_nll: Per-example continuous-time NELBO of shape ``(batch,)``.
        num_masked_tokens: Total number of masked positions evaluated in the batch.
        masked_accuracy: Fraction of masked positions whose argmax prediction
            matches ``clean_tokens`` (``0.0`` if no tokens are masked).
        z_loss: Mean squared ``logsumexp(logits)`` over evaluated masked
            positions when ``z_loss_weight > 0.0``, otherwise ``0.0``.
    """

    total_loss: jt.Float[jt.Array, ""]
    mdlm_loss: jt.Float[jt.Array, ""]
    active_region_loss: jt.Float[jt.Array, ""]
    per_example_nll: jt.Float[jt.Array, "batch"]  # noqa: F821
    num_masked_tokens: jt.Int[jt.Array, ""]
    masked_accuracy: jt.Float[jt.Array, ""]
    z_loss: jt.Float[jt.Array, ""]


def _masked_mean(
    values: jt.Float[jt.Array, "batch"],  # noqa: F821
    mask: jt.Bool[jt.Array, "batch"],  # noqa: F821
) -> jt.Float[jt.Array, ""]:
    """Computes the mean of ``values`` over ``mask``, returning ``0.0`` if empty."""
    count = jnp.sum(mask, dtype=jnp.int32)
    safe_sum = jnp.sum(jnp.where(mask, values, jnp.float32(0.0)))
    return jnp.where(
        count > jnp.int32(0),
        safe_sum / jnp.maximum(count, jnp.int32(1)).astype(jnp.float32),
        jnp.float32(0.0),
    )


@jt.typed
def mdlm_nelbo_loss(  # noqa: PLR0917
    logits: jt.Float[jt.Array, "batch seq 20"],
    clean_tokens: jt.Int[jt.Array, "batch seq"],
    masked_positions: jt.Bool[jt.Array, "batch seq"],
    active_mask: jt.Bool[jt.Array, "batch seq"],
    t: jt.Float[jt.Array, "batch"],  # noqa: F821
    noise_config: config_lib.NoiseConfig,
    *,
    is_active_region: jt.Bool[jt.Array, "batch"] | None = None,  # noqa: F821
    clip_weight: bool = True,
    z_loss_weight: float = 0.0,
) -> LossOutput:
    """Computes the exact continuous-time SUBS MDLM NELBO loss.

    For each example ``b``, evaluates:
        ``per_example_nll[b] = w(t_b) * sum_{i in M_b} CE(logits[b, i], x[b, i]) / denom_b``
    where ``w(t) = -alpha'(t) / (1 - alpha(t))`` (optionally capped at
    ``noise_config.max_loss_weight`` when ``clip_weight=True``) and
    ``denom_b = max(|A_b|, min_active_tokens)`` when ``clip_weight=True`` or
    exact ``max(|A_b|, 1)`` when ``clip_weight=False``.

    Non-AA tokens (``[BOS]``, ``[EOS]``, ``[PAD]``) are clamped safely before
    gathering log-probabilities and strictly zeroed out via ``masked_positions``.

    Args:
        logits: Denoiser logits over the 20 canonical amino acids, shape ``(B, L, 20)``.
        clean_tokens: Ground-truth token IDs of shape ``(B, L)``.
        masked_positions: Boolean mask ``True`` at positions masked in the forward pass.
        active_mask: Boolean mask ``True`` at positions eligible for masking.
        t: Per-example noise levels in ``[t_min, 1.0]`` of shape ``(B,)``.
        noise_config: Diffusion noise schedule configuration.
        is_active_region: Optional boolean indicator of shape ``(B,)`` marking
            structured active-region examples. Defaults to all ``False``.
        clip_weight: If ``True``, caps ``w(t)`` at ``noise_config.max_loss_weight``
            and floors ``active_counts`` at ``noise_config.min_active_tokens``.
        z_loss_weight: When positive, computes mean ``logsumexp(logits) ** 2``
            over evaluated masked positions and stores it in ``LossOutput.z_loss``
            without altering the pure NELBO fields.

    Returns:
        ``LossOutput`` containing total, split, and per-example losses, accuracy,
        and optional logit ``z_loss``.
    """
    logits_f32 = jnp.asarray(logits, dtype=jnp.float32)
    log_probs = jax.nn.log_softmax(logits_f32, axis=-1)

    # Clamp special token IDs before gathering so non-AA slots never index out of bounds.
    safe_targets = jnp.clip(clean_tokens, jnp.int32(0), jnp.int32(vocab.NUM_AA - 1))
    target_log_probs = jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
    token_ce = -target_log_probs

    valid_aa = (clean_tokens >= jnp.int32(0)) & (clean_tokens < jnp.int32(vocab.NUM_AA))
    eval_mask = masked_positions & valid_aa
    masked_ce = jnp.where(eval_mask, token_ce, jnp.float32(0.0))

    weights = schedule.loss_weight(t, noise_config, clip=clip_weight)
    active_counts = jnp.maximum(jnp.sum(active_mask, axis=-1), jnp.int32(1)).astype(jnp.float32)
    if clip_weight:
        active_counts = jnp.maximum(active_counts, jnp.float32(noise_config.min_active_tokens))
    per_example_nll = weights * jnp.sum(masked_ce, axis=-1) / active_counts
    total_loss = jnp.mean(per_example_nll)

    active_flags = (
        jnp.zeros((logits_f32.shape[0],), dtype=jnp.bool_)
        if is_active_region is None
        else is_active_region
    )
    mdlm_loss = _masked_mean(per_example_nll, ~active_flags)
    active_region_loss = _masked_mean(per_example_nll, active_flags)

    num_masked_tokens = jnp.sum(eval_mask, dtype=jnp.int32)
    preds = jnp.argmax(logits_f32, axis=-1).astype(jnp.int32)
    num_correct = jnp.sum(eval_mask & (preds == clean_tokens), dtype=jnp.int32)
    masked_accuracy = jnp.where(
        num_masked_tokens > jnp.int32(0),
        num_correct.astype(jnp.float32)
        / jnp.maximum(num_masked_tokens, jnp.int32(1)).astype(jnp.float32),
        jnp.float32(0.0),
    )

    if z_loss_weight > 0.0:
        log_z = jax.nn.logsumexp(logits_f32, axis=-1)
        z_loss_sum = jnp.sum(jnp.where(eval_mask, log_z * log_z, jnp.float32(0.0)))
        z_loss = jnp.where(
            num_masked_tokens > jnp.int32(0),
            z_loss_sum / jnp.maximum(num_masked_tokens, jnp.int32(1)).astype(jnp.float32),
            jnp.float32(0.0),
        )
    else:
        z_loss = jnp.float32(0.0)

    return LossOutput(
        total_loss=total_loss,
        mdlm_loss=mdlm_loss,
        active_region_loss=active_region_loss,
        per_example_nll=per_example_nll,
        num_masked_tokens=num_masked_tokens,
        masked_accuracy=masked_accuracy,
        z_loss=z_loss,
    )
