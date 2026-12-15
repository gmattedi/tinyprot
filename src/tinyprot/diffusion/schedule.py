"""Continuous-time absorbing-state diffusion noise schedules and time grids."""

import math
from typing import Final

import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt

_WEIGHT_DENOM_EPS: Final[float] = 1e-12


def _as_float32(t: jt.Float[jt.Array, "..."] | float) -> jt.Float[jt.Array, "..."]:
    """Converts scalar or array timestep input to ``float32``."""
    return jnp.asarray(t, dtype=jnp.float32)


def alpha(
    t: jt.Float[jt.Array, "..."] | float,
    noise_config: config_lib.NoiseConfig,
) -> jt.Float[jt.Array, "..."]:
    """Evaluates the survival probability ``alpha(t)`` of staying unmasked.

    Supported schedules:
      - ``LOG_LINEAR``: ``alpha(t) = 1 - (1 - eps) * t``
      - ``COSINE``: ``alpha(t) = eps + (1 - eps) * cos(pi / 2 * t)^2``

    Both schedules satisfy ``alpha(0) = 1`` and ``alpha(1) = eps``.

    Args:
        t: Noise level in ``[0, 1]`` (scalar or array of arbitrary shape).
        noise_config: Noise schedule configuration.

    Returns:
        ``float32`` array of the same shape as ``t`` giving ``alpha(t)``.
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
    """Evaluates ``1 - alpha(t)`` directly without float32 cancellation near ``t = 0``.

    Args:
        t: Noise level in ``[0, 1]`` (scalar or array of arbitrary shape).
        noise_config: Noise schedule configuration.

    Returns:
        ``float32`` array of the same shape as ``t`` giving ``1 - alpha(t)``.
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
    """Evaluates the analytical derivative ``alpha'(t)`` (strictly ``< 0`` on ``(0, 1)``).

    Analytical derivatives:
      - ``LOG_LINEAR``: ``alpha'(t) = -(1 - eps)``
      - ``COSINE``: ``alpha'(t) = -(pi / 2) * (1 - eps) * sin(pi * t)``

    Args:
        t: Noise level in ``[0, 1]`` (scalar or array of arbitrary shape).
        noise_config: Noise schedule configuration.

    Returns:
        ``float32`` array of the same shape as ``t`` giving ``alpha'(t)``.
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
    """Computes the exact continuous-time MDLM NELBO weight ``-alpha'(t) / (1 - alpha(t))``.

    Args:
        t: Noise level in ``[t_min, 1]``.
        noise_config: Noise schedule configuration.
        clip: When ``True``, caps the weight at ``noise_config.max_loss_weight``
            for training gradient stability. Leave ``False`` for exact validation NELBO.

    Returns:
        ``float32`` array of non-negative per-example NELBO weights.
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
    """Samples stratified noise levels across ``[t_min, 1.0]`` and permutes the batch.

    Draws ``u_b ~ U(0, 1)`` independently for ``b = 0, ..., B - 1``, computes
    ``t_b = clip((b + u_b) / B, t_min, 1.0)`` to reduce gradient variance, and
    randomly permutes the resulting vector so ordered batches do not correlate
    example index with noise level.

    Args:
        rng: JAX PRNG key.
        batch_size: Positive number of examples in the batch.
        noise_config: Noise schedule configuration supplying ``t_min``.

    Returns:
        1D ``float32`` array of shape ``(batch_size,)`` in ``[t_min, 1.0]``.

    Raises:
        ValueError: If ``batch_size <= 0``.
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
    """Builds a strictly descending reverse-diffusion time grid of length ``num_steps + 1``.

    The ``num_steps`` model evaluation points ``ts[:-1]`` are spaced evenly across
    ``(t_min, 1.0]`` (starting at ``1.0``), and the final target endpoint is
    ``ts[-1] = 0.0`` so that ``alpha(0.0) = 1.0`` and the final ancestral unmask
    probability ``(alpha(s) - alpha(t)) / (1 - alpha(t))`` equals ``1.0``.

    Args:
        num_steps: Positive number of reverse diffusion transitions.
        noise_config: Noise schedule configuration supplying ``t_min``.

    Returns:
        1D strictly descending ``float32`` array of shape ``(num_steps + 1,)``.

    Raises:
        ValueError: If ``num_steps <= 0``.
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
