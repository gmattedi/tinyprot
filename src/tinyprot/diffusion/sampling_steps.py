"""Reverse discrete diffusion transition step kernels."""

from typing import Final

import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import vocab
from tinyprot.diffusion import schedule

_PROB_DENOM_EPS: Final = 1e-8
_REMASK_TIE_JITTER: Final = 1e-6


def remdm_probs(
    t: jt.Float[jt.Array, ""],
    s: jt.Float[jt.Array, ""],
    noise_config: config_lib.NoiseConfig,
    remask_rate: float,
    *,
    no_remask: bool,
) -> tuple[jt.Float[jt.Array, ""], jt.Float[jt.Array, ""]]:
    """Computes cancellation-free unmask and capped remask probabilities.

    Args:
        t: Current noise level in [0, 1].
        s: Target next noise level in [0, t].
        noise_config: Diffusion noise schedule configuration.
        remask_rate: Base probability of remasking already-unmasked tokens.
        no_remask: Whether remasking is disabled for this transition.

    Returns:
        Unmask probability for masked tokens and capped remask probability for
        unmasked tokens.
    """
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    eps = jnp.float32(_PROB_DENOM_EPS)
    alpha_t = schedule.alpha(t, noise_config)
    mask_p_t_raw = schedule.mask_prob(t, noise_config)
    mask_p_s = schedule.mask_prob(s, noise_config)
    mask_p_t = jnp.maximum(mask_p_t_raw, eps)
    is_final = s <= zero
    # Cap remasking by (1 - alpha_s) / alpha_t so marginal unmasked fraction tracks alpha(s).
    capped = jnp.minimum(jnp.float32(remask_rate), mask_p_s / jnp.maximum(alpha_t, eps))
    sigma_t = zero if no_remask else jnp.where(is_final, zero, capped)
    p_unmask = jnp.where(
        is_final,
        one,
        jnp.clip((mask_p_t_raw - mask_p_s + sigma_t * alpha_t) / mask_p_t, zero, one),
    )
    return p_unmask, sigma_t


def remdm_step(  # noqa: PLR0917
    step_rng: jt.Array,
    tokens: jt.Int[jt.Array, "batch seq"],
    stored_conf: jt.Float[jt.Array, "batch seq"],
    log_probs: jt.Float[jt.Array, "batch seq 20"],
    raw_log_probs: jt.Float[jt.Array, "batch seq 20"],
    free_mask: jt.Bool[jt.Array, "batch seq"],
    t: jt.Float[jt.Array, ""],
    s: jt.Float[jt.Array, ""],
    noise_config: config_lib.NoiseConfig,
    remask_rate: float = 0.0,
    *,
    sampler: config_lib.SamplerType = config_lib.SamplerType.REMDM,
) -> tuple[jt.Int[jt.Array, "batch seq"], jt.Float[jt.Array, "batch seq"]]:
    """Executes one ancestral or ReMDM reverse diffusion step.

    Args:
        step_rng: PRNG key for categorical sampling, unmasking, and remasking.
        tokens: Current sequence token IDs.
        stored_conf: Stored un-tempered confidence from each token's unmasking
            step.
        log_probs: Temperature-scaled amino-acid log-probabilities for sampling
            candidate residues.
        raw_log_probs: Un-tempered guided amino-acid log-probabilities used to
            record candidate confidence.
        free_mask: Mask indicating unclamped canonical residue positions that
            may be unmasked or remasked.
        t: Current noise level in [0, 1].
        s: Target next noise level in [0, t].
        noise_config: Diffusion noise schedule configuration.
        remask_rate: Base probability of remasking unmasked free tokens.
        sampler: Reverse transition kernel variant controlling whether and how
            unmasked tokens are remasked.

    Returns:
        Updated sequence token IDs and updated per-position stored confidences.
    """
    zero = jnp.float32(0.0)
    cat_rng, unmask_rng, remask_rng = jax.random.split(step_rng, 3)
    candidates = jax.random.categorical(cat_rng, log_probs, axis=-1).astype(jnp.int32)
    # Record un-tempered confidence while positions are still masked (supervised under SUBS MDLM).
    cand_conf = jnp.take_along_axis(jnp.exp(raw_log_probs), candidates[..., None], axis=-1)[..., 0]

    is_final = s <= zero
    no_remask = remask_rate == 0.0 or sampler is config_lib.SamplerType.ANCESTRAL
    p_unmask, sigma_t = remdm_probs(t, s, noise_config, remask_rate, no_remask=no_remask)
    is_masked = tokens == jnp.int32(vocab.MASK_ID)
    u = jax.random.uniform(unmask_rng, shape=tokens.shape, dtype=jnp.float32)
    newly_unmasked = is_masked & free_mask & (is_final | (u < p_unmask))
    next_tokens = jnp.where(newly_unmasked, candidates, tokens)
    next_conf = jnp.where(newly_unmasked, cand_conf, stored_conf)

    if no_remask:
        return next_tokens, next_conf

    unmasked_free = (~is_masked) & free_mask
    if sampler is config_lib.SamplerType.REMDM_CAP:
        u_remask = jax.random.uniform(remask_rng, shape=tokens.shape, dtype=jnp.float32)
        should_remask = unmasked_free & (u_remask < sigma_t) & (~is_final)
    else:
        # Rank already-unmasked tokens strictly by stored confidence, never unmasked logits.
        jitter = jnp.float32(_REMASK_TIE_JITTER) * jax.random.uniform(
            remask_rng, shape=tokens.shape, dtype=jnp.float32
        )
        scores = jnp.where(unmasked_free, stored_conf + jitter, jnp.float32(jnp.inf))
        ranks = jnp.argsort(jnp.argsort(scores, axis=-1), axis=-1)
        k_remask = jnp.floor(sigma_t * jnp.sum(unmasked_free, axis=-1, dtype=jnp.float32)).astype(
            jnp.int32
        )
        should_remask = unmasked_free & (ranks < k_remask[:, None]) & (~is_final)

    return (
        jnp.where(should_remask, jnp.int32(vocab.MASK_ID), next_tokens),
        jnp.where(should_remask, zero, next_conf),
    )


def maxprob_conf_step(  # noqa: PLR0917
    step_rng: jt.Array,
    tokens: jt.Int[jt.Array, "batch seq"],
    log_probs: jt.Float[jt.Array, "batch seq 20"],
    raw_log_probs: jt.Float[jt.Array, "batch seq 20"],
    free_mask: jt.Bool[jt.Array, "batch seq"],
    t: jt.Float[jt.Array, ""],
    s: jt.Float[jt.Array, ""],
    noise_config: config_lib.NoiseConfig,
    gumbel_noise_scale: float = 0.5,
) -> jt.Int[jt.Array, "batch seq"]:
    """Executes one forward-only schedule-aligned max-probability unmasking step.

    Args:
        step_rng: PRNG key for candidate sampling and unmask-order tie-breaking.
        tokens: Current sequence token IDs.
        log_probs: Temperature-scaled amino-acid log-probabilities for sampling
            candidate residues.
        raw_log_probs: Un-tempered guided amino-acid log-probabilities used to
            rank masked positions by peak confidence.
        free_mask: Mask indicating unclamped canonical residue positions
            eligible for unmasking.
        t: Current noise level in [0, 1].
        s: Target next noise level in [0, t].
        noise_config: Diffusion noise schedule configuration.
        gumbel_noise_scale: Scale of timestep-proportional Gumbel noise added
            to position confidence scores for unmask ordering.

    Returns:
        Updated sequence token IDs after unmasking the highest-scoring free
        masked positions needed to match the target mask fraction at s.
    """
    cat_rng, order_rng = jax.random.split(step_rng)
    candidates = jax.random.categorical(cat_rng, log_probs, axis=-1).astype(jnp.int32)
    is_masked = tokens == jnp.int32(vocab.MASK_ID)
    masked_free = is_masked & free_mask
    is_final = s <= jnp.float32(0.0)

    mask_p_s = schedule.mask_prob(s, noise_config)
    free_counts = jnp.sum(free_mask, axis=-1, dtype=jnp.float32)
    m_cur = jnp.sum(masked_free, axis=-1, dtype=jnp.int32)
    target_masked = jnp.where(
        is_final, jnp.zeros_like(m_cur), jnp.round(free_counts * mask_p_s).astype(jnp.int32)
    )
    k_unmask = jnp.clip(m_cur - target_masked, 0, m_cur)

    # Score positions by un-tempered guided peak log-probability, independent of candidates.
    max_log_p = jnp.max(raw_log_probs, axis=-1)
    jitter = (
        jnp.float32(gumbel_noise_scale)
        * t
        * jax.random.gumbel(order_rng, shape=tokens.shape, dtype=jnp.float32)
        if gumbel_noise_scale > 0.0
        else jnp.float32(0.0)
    )
    scores = jnp.where(masked_free, max_log_p + jitter, jnp.float32(-jnp.inf))
    ranks = jnp.argsort(jnp.argsort(-scores, axis=-1), axis=-1)
    newly_unmasked = masked_free & (is_final | (ranks < k_unmask[:, None]))
    return jnp.where(newly_unmasked, candidates, tokens)
