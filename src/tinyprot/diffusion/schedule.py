"""Continuous-time absorbing-state diffusion noise schedules and time grids."""

import math
from typing import Final

import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt

_WEIGHT_DENOM_EPS: Final = 1e-12


def _as_float32(t: jt.Float[jt.Array, "..."] | float) -> jt.Float[jt.Array, "..."]:
    """Converts a scalar or array timestep input to float32."""
    return jnp.asarray(t, dtype=jnp.float32)


def alpha(
    t: jt.Float[jt.Array, "..."] | float,
    noise_config: config_lib.NoiseConfig,
) -> jt.Float[jt.Array, "..."]:
    """Evaluates the survival probability of staying unmasked.

    Supported schedules:
      - LOG_LINEAR: alpha(t) = 1 - (1 - eps) t
      - COSINE: alpha(t) = eps + (1 - eps) cos(pi t / 2)^2

    Both schedules satisfy alpha(0) = 1 and alpha(1) = eps.

    Args:
        t: Noise level in [0, 1] as a scalar or array of arbitrary shape.
        noise_config: Noise schedule configuration.

    Returns:
        Survival probabilities matching the input shape.

    Raises:
        ValueError: If the configured noise schedule is unsupported.
    """
    t_arr = _as_float32(t)
    one_minus_eps = jnp.float32(1.0 - noise_config.eps)
    if noise_config.schedule is config_lib.ScheduleType.LOG_LINEAR:
        return jnp.float32(1.0) - one_minus_eps * t_arr
    if noise_config.schedule is config_lib.ScheduleType.COSINE:
        cos_val = jnp.cos(jnp.float32(0.5 * math.pi) * t_arr)
        return jnp.float32(noise_config.eps) + one_minus_eps * (cos_val * cos_val)
    raise ValueError(f"Unsupported noise schedule: {noise_config.schedule!r}.")


def mask_prob(
    t: jt.Float[jt.Array, "..."] | float,
    noise_config: config_lib.NoiseConfig,
) -> jt.Float[jt.Array, "..."]:
    """Evaluates mask probability directly without cancellation near zero.

    Computes 1 - alpha(t) analytically to avoid float32 precision loss as the
    noise level approaches zero.

    Args:
        t: Noise level in [0, 1] as a scalar or array of arbitrary shape.
        noise_config: Noise schedule configuration.

    Returns:
        Mask probabilities matching the input shape.

    Raises:
        ValueError: If the configured noise schedule is unsupported.
    """
    t_arr = _as_float32(t)
    one_minus_eps = jnp.float32(1.0 - noise_config.eps)
    if noise_config.schedule is config_lib.ScheduleType.LOG_LINEAR:
        return one_minus_eps * t_arr
    if noise_config.schedule is config_lib.ScheduleType.COSINE:
        sin_val = jnp.sin(jnp.float32(0.5 * math.pi) * t_arr)
        return one_minus_eps * (sin_val * sin_val)
    raise ValueError(f"Unsupported noise schedule: {noise_config.schedule!r}.")


def dalpha_dt(
    t: jt.Float[jt.Array, "..."] | float,
    noise_config: config_lib.NoiseConfig,
) -> jt.Float[jt.Array, "..."]:
    """Evaluates the analytical schedule derivative alpha'(t).

    Strictly negative on (0, 1):
      - LOG_LINEAR: alpha'(t) = -(1 - eps)
      - COSINE: alpha'(t) = -(pi / 2)(1 - eps) sin(pi t)

    Args:
        t: Noise level in [0, 1] as a scalar or array of arbitrary shape.
        noise_config: Noise schedule configuration.

    Returns:
        Analytical derivative values matching the input shape.

    Raises:
        ValueError: If the configured noise schedule is unsupported.
    """
    t_arr = _as_float32(t)
    one_minus_eps = jnp.float32(1.0 - noise_config.eps)
    if noise_config.schedule is config_lib.ScheduleType.LOG_LINEAR:
        return jnp.full_like(t_arr, -one_minus_eps, dtype=jnp.float32)
    if noise_config.schedule is config_lib.ScheduleType.COSINE:
        coeff = jnp.float32(-0.5 * math.pi) * one_minus_eps
        return jnp.minimum(coeff * jnp.sin(jnp.float32(math.pi) * t_arr), jnp.float32(0.0))
    raise ValueError(f"Unsupported noise schedule: {noise_config.schedule!r}.")


def loss_weight(
    t: jt.Float[jt.Array, "..."] | float,
    noise_config: config_lib.NoiseConfig,
    *,
    clip: bool = False,
) -> jt.Float[jt.Array, "..."]:
    """Computes the continuous-time MDLM NELBO loss weight.

    Evaluates -alpha'(t) / (1 - alpha(t)), optionally capped for training
    gradient stability.

    Args:
        t: Noise level in the configured schedule range.
        noise_config: Noise schedule configuration.
        clip: Whether to cap the weight at the configured maximum for training
            stability. Leave false for exact validation NELBO.

    Returns:
        Non-negative per-example NELBO weights matching the input shape.
    """
    numer = -dalpha_dt(t, noise_config)
    denom = jnp.maximum(mask_prob(t, noise_config), jnp.float32(_WEIGHT_DENOM_EPS))
    weight = jnp.maximum(numer / denom, jnp.float32(0.0))
    if clip:
        weight = jnp.minimum(weight, jnp.float32(noise_config.max_loss_weight))
    return weight


def sample_stratified_t(
    rng: jt.Array,
    batch_size: int,
    noise_config: config_lib.NoiseConfig,
) -> jt.Float[jt.Array, "batch"]:  # noqa: F821
    """Samples stratified noise levels and randomly permutes the batch.

    Draws one uniform offset per stratum across the batch, clips each level to
    the configured minimum noise level and 1.0 to reduce gradient variance, and
    randomly permutes the batch so example order never correlates with noise
    level.

    Args:
        rng: JAX PRNG key.
        batch_size: Positive number of examples in the batch.
        noise_config: Noise schedule configuration supplying the minimum noise
            level.

    Returns:
        Per-example noise levels in the configured range.

    Raises:
        ValueError: If batch_size is not positive.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    k_u, k_perm = jax.random.split(rng)
    u = jax.random.uniform(k_u, shape=(batch_size,), dtype=jnp.float32)
    strata = (jnp.arange(batch_size, dtype=jnp.float32) + u) / jnp.float32(batch_size)
    clipped = jnp.clip(strata, jnp.float32(noise_config.t_min), jnp.float32(1.0))
    return jax.random.permutation(k_perm, clipped)


def sampling_timesteps(
    num_steps: int,
    noise_config: config_lib.NoiseConfig,
) -> jt.Float[jt.Array, "steps_plus_one"]:  # noqa: F821
    """Builds a strictly descending reverse-diffusion time grid.

    Spaces the model evaluation points evenly from 1.0 down toward the
    configured minimum noise level, then appends a final target endpoint of 0.0
    so that survival reaches 1.0 and the final ancestral unmask probability
    equals 1.0.

    Args:
        num_steps: Positive number of reverse diffusion transitions.
        noise_config: Noise schedule configuration supplying the minimum noise
            level.

    Returns:
        Strictly descending reverse-diffusion timesteps of length num_steps + 1.

    Raises:
        ValueError: If num_steps is not positive.
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    eval_times = jnp.linspace(
        jnp.float32(1.0),
        jnp.float32(noise_config.t_min),
        num_steps + 1,
        dtype=jnp.float32,
    )[:-1]
    return jnp.concatenate([eval_times, jnp.zeros((1,), dtype=jnp.float32)])
