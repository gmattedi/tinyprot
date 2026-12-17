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
        mdlm_loss: Mean NELBO over pure i.i.d. MDLM examples, or 0.0 if none
            are present.
        active_region_loss: Mean NELBO over structured active-region examples,
            or 0.0 if none are present.
        per_example_nll: Per-example continuous-time NELBO for each batch
            element.
        num_masked_tokens: Total number of masked positions evaluated in the
            batch.
        masked_accuracy: Fraction of masked positions whose top prediction
            matches the ground-truth residue, or 0.0 if no tokens are masked.
        z_loss: Mean squared log-partition value over evaluated masked
            positions when z-loss regularization is enabled, otherwise 0.0.
    """

    total_loss: jt.Float[jt.Array, ""]
    mdlm_loss: jt.Float[jt.Array, ""]
    active_region_loss: jt.Float[jt.Array, ""]
    per_example_nll: jt.Float[jt.Array, "batch"]  # noqa: F821
    num_masked_tokens: jt.Int[jt.Array, ""]
    masked_accuracy: jt.Float[jt.Array, ""]
    z_loss: jt.Float[jt.Array, ""]


def _masked_mean(
    values: jt.Float[jt.Array, "..."],
    mask: jt.Bool[jt.Array, "..."],
) -> jt.Float[jt.Array, ""]:
    """Computes the mean over active mask entries, returning 0.0 if empty."""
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
    compute_z_loss: bool = False,
) -> LossOutput:
    """Computes the exact continuous-time SUBS MDLM NELBO loss.

    For each example, sums cross-entropy over masked canonical amino-acid
    positions, divides by the active-token denominator, and scales by the
    continuous-time noise weight -alpha'(t) / (1 - alpha(t)). When weight
    clipping is enabled, the noise weight is capped at the configured maximum
    and the denominator is floored at the configured minimum active-token count;
    otherwise the exact noise weight and active-token count (at least 1) are
    used.

    Special tokens (BOS, EOS, PAD) are clamped safely before gathering
    log-probabilities and excluded from the loss.

    Args:
        logits: Denoiser logits over the 20 canonical amino acids.
        clean_tokens: Ground-truth token IDs for each sequence.
        masked_positions: Boolean mask indicating positions masked in the
            forward process.
        active_mask: Boolean mask indicating positions eligible for masking.
        t: Per-example noise levels in the configured schedule range.
        noise_config: Diffusion noise schedule configuration.
        is_active_region: Optional per-example boolean indicator marking
            structured active-region examples. Defaults to all false.
        clip_weight: Whether to cap the noise weight and floor the active-token
            denominator using the noise schedule configuration.
        compute_z_loss: Whether to compute the mean squared log-partition value
            over evaluated masked positions without altering the NELBO fields.

    Returns:
        Structured loss diagnostics containing total, split, and per-example
        losses, masked token accuracy, and optional logit z-loss.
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
    masked_accuracy = _masked_mean((preds == clean_tokens).astype(jnp.float32), eval_mask)

    if compute_z_loss:
        log_z = jax.nn.logsumexp(logits_f32, axis=-1)
        z_loss = _masked_mean(log_z * log_z, eval_mask)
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
