"""Unit tests for continuous-time diffusion noise schedules and time grids."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.diffusion import schedule

_SCHEDULES = (config_lib.ScheduleType.LOG_LINEAR, config_lib.ScheduleType.COSINE)


@pytest.mark.parametrize("sched_type", _SCHEDULES)
def test_alpha_boundaries_positivity_and_monotonicity(sched_type: config_lib.ScheduleType):
    cfg = config_lib.NoiseConfig(schedule=sched_type, t_min=1e-3, eps=1e-3)
    ts = jnp.linspace(0.0, 1.0, 201, dtype=jnp.float32)
    alphas = np.asarray(schedule.alpha(ts, cfg))
    mask_probs = np.asarray(schedule.mask_prob(ts, cfg))

    assert alphas.dtype == np.float32
    assert math.isclose(float(alphas[0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(alphas[-1]), cfg.eps, abs_tol=1e-6)
    assert np.all(alphas >= cfg.eps - 1e-7)
    assert np.all(np.diff(alphas) < 0.0)
    assert np.allclose(mask_probs, 1.0 - alphas, atol=1e-6)


@pytest.mark.parametrize("sched_type", _SCHEDULES)
def test_dalpha_dt_matches_finite_difference_and_autodiff(sched_type: config_lib.ScheduleType):
    cfg = config_lib.NoiseConfig(schedule=sched_type, t_min=1e-3, eps=1e-2)
    ts = jnp.linspace(0.05, 0.95, 19, dtype=jnp.float32)
    analytical = np.asarray(schedule.dalpha_dt(ts, cfg))
    assert np.all(analytical < 0.0)

    step = 1e-4
    fd = (
        np.asarray(schedule.alpha(ts + step, cfg)) - np.asarray(schedule.alpha(ts - step, cfg))
    ) / (2.0 * step)
    assert np.allclose(analytical, fd, rtol=1e-3, atol=1e-4)

    autodiff = np.asarray(jax.vmap(jax.grad(lambda x: schedule.alpha(x, cfg)))(ts))
    assert np.allclose(analytical, autodiff, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("sched_type", "max_w"),
    ((config_lib.ScheduleType.LOG_LINEAR, 100.0), (config_lib.ScheduleType.COSINE, 50.0)),
)
def test_loss_weight_exact_formulas_and_clipping(sched_type: config_lib.ScheduleType, max_w: float):
    ts = jnp.array([1e-3, 0.05, 0.5, 0.99], dtype=jnp.float32)
    ts_np = np.asarray(ts)
    cfg = config_lib.NoiseConfig(schedule=sched_type, t_min=1e-3, eps=1e-3, max_loss_weight=max_w)

    unclipped = np.asarray(schedule.loss_weight(ts, cfg, clip=False))
    clipped = np.asarray(schedule.loss_weight(ts, cfg, clip=True))
    expected = (
        1.0 / ts_np
        if sched_type is config_lib.ScheduleType.LOG_LINEAR
        else math.pi / np.tan(0.5 * math.pi * ts_np)
    )
    assert np.allclose(unclipped, expected, rtol=1e-4, atol=1e-4)
    assert np.all(clipped <= max_w + 1e-6)
    assert math.isclose(float(clipped[0]), max_w, rel_tol=1e-6)
    assert np.allclose(clipped[1:], np.minimum(unclipped[1:], max_w), rtol=1e-6)


@pytest.mark.parametrize("sched_type", _SCHEDULES)
def test_endpoint_t1_non_positive_derivative_and_non_negative_weight(
    sched_type: config_lib.ScheduleType,
):
    cfg = config_lib.NoiseConfig(schedule=sched_type, t_min=1e-3, eps=1e-3)
    t_one = jnp.float32(1.0)
    assert float(schedule.dalpha_dt(t_one, cfg)) <= 0.0
    assert float(schedule.loss_weight(t_one, cfg, clip=False)) >= 0.0
    assert float(schedule.loss_weight(t_one, cfg, clip=True)) >= 0.0


def test_sample_stratified_t_strata_bounds_and_jit():
    cfg = config_lib.NoiseConfig(t_min=1e-3, eps=1e-3)
    batch_size = 32
    t_vals = np.asarray(
        jax.jit(lambda key: schedule.sample_stratified_t(key, batch_size, cfg))(
            jax.random.PRNGKey(42)
        )
    )
    assert t_vals.shape == (batch_size,)
    assert t_vals.dtype == np.float32
    assert np.all((t_vals >= cfg.t_min) & (t_vals <= 1.0))
    assert not np.all(np.diff(t_vals) >= 0.0)

    sorted_t = np.sort(t_vals)
    lows = np.maximum(np.arange(batch_size) / batch_size, cfg.t_min)
    highs = (np.arange(batch_size) + 1) / batch_size
    assert np.all(sorted_t >= lows - 1e-7)
    assert np.all(sorted_t <= highs + 1e-7)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        schedule.sample_stratified_t(jax.random.PRNGKey(0), 0, cfg)


@pytest.mark.parametrize("num_steps", (1, 2, 8, 64, 2000))
@pytest.mark.parametrize("sched_type", _SCHEDULES)
def test_sampling_timesteps_grid_and_final_unmask_prob(
    num_steps: int, sched_type: config_lib.ScheduleType
):
    cfg = config_lib.NoiseConfig(schedule=sched_type, t_min=1e-3, eps=1e-3)
    ts = schedule.sampling_timesteps(num_steps, cfg)
    ts_np = np.asarray(ts)

    assert ts_np.shape == (num_steps + 1,)
    assert ts_np.dtype == np.float32
    assert math.isclose(float(ts_np[0]), 1.0, abs_tol=1e-6)
    assert float(ts_np[-1]) == 0.0
    assert np.all(np.diff(ts_np) < 0.0)
    assert np.all(ts_np[:-1] > cfg.t_min)

    alpha_t = float(schedule.alpha(ts[-2], cfg))
    alpha_s = float(schedule.alpha(ts[-1], cfg))
    assert math.isclose((alpha_s - alpha_t) / (1.0 - alpha_t), 1.0, abs_tol=1e-6)


def test_sampling_timesteps_validation():
    with pytest.raises(ValueError, match="num_steps must be positive"):
        schedule.sampling_timesteps(0, config_lib.NoiseConfig())
