"""Unit tests for continuous-time MDLM NELBO loss."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import vocab
from tinyprot.diffusion import losses, masking, schedule


def test_mdlm_nelbo_loss_exact_hand_calculation_and_clipping():
    clean_tokens = jnp.array(
        [
            [vocab.BOS_ID, 0, 1, 2, 3, vocab.EOS_ID, vocab.PAD_ID],
            [vocab.BOS_ID, 4, 5, 6, 7, vocab.EOS_ID, vocab.PAD_ID],
        ],
        dtype=jnp.int32,
    )
    active_mask = jnp.array(
        [
            [False, True, True, True, True, False, False],
            [False, False, True, True, False, False, False],
        ],
        dtype=bool,
    )
    masked_positions = jnp.array(
        [
            [False, True, False, True, False, False, False],
            [False, False, True, False, False, False, False],
        ],
        dtype=bool,
    )
    is_active_region = jnp.array([False, True], dtype=bool)
    logits = jnp.zeros((2, 7, vocab.NUM_AA), dtype=jnp.float32).at[0, 1, 0].set(2.0)
    t = jnp.array([0.5, 1e-3], dtype=jnp.float32)
    cfg = config_lib.NoiseConfig(
        schedule=config_lib.ScheduleType.LOG_LINEAR,
        t_min=1e-3,
        eps=1e-3,
        max_loss_weight=100.0,
        min_active_tokens=1.0,
    )

    out_unclipped = losses.mdlm_nelbo_loss(
        logits,
        clean_tokens,
        masked_positions,
        active_mask,
        t,
        cfg,
        is_active_region=is_active_region,
        clip_weight=False,
    )
    out_clipped = losses.mdlm_nelbo_loss(
        logits,
        clean_tokens,
        masked_positions,
        active_mask,
        t,
        cfg,
        is_active_region=is_active_region,
        clip_weight=True,
    )

    ce_pos_0_1 = math.log(math.exp(2.0) + 19.0) - 2.0
    ce_uniform = math.log(20.0)
    expected_nll_0 = (1.0 / 0.5) * (ce_pos_0_1 + ce_uniform) / 4.0
    expected_nll_1_unclipped = (1.0 / 1e-3) * ce_uniform / 2.0
    expected_nll_1_clipped = 100.0 * ce_uniform / 2.0

    assert math.isclose(float(out_unclipped.per_example_nll[0]), expected_nll_0, rel_tol=1e-5)
    assert math.isclose(
        float(out_unclipped.per_example_nll[1]), expected_nll_1_unclipped, rel_tol=1e-4
    )
    assert math.isclose(float(out_clipped.per_example_nll[1]), expected_nll_1_clipped, rel_tol=1e-5)
    assert math.isclose(float(out_clipped.mdlm_loss), expected_nll_0, rel_tol=1e-5)
    assert math.isclose(float(out_clipped.active_region_loss), expected_nll_1_clipped, rel_tol=1e-5)
    assert math.isclose(
        float(out_clipped.total_loss), 0.5 * (expected_nll_0 + expected_nll_1_clipped), rel_tol=1e-5
    )
    assert int(out_clipped.num_masked_tokens) == 3
    assert math.isclose(float(out_clipped.masked_accuracy), 1.0 / 3.0, abs_tol=1e-6)


@pytest.mark.parametrize(
    "sched_type", (config_lib.ScheduleType.LOG_LINEAR, config_lib.ScheduleType.COSINE)
)
def test_uniform_model_monte_carlo_nelbo_equals_log20(sched_type: config_lib.ScheduleType):
    # Exact continuous-time NELBO integrates to (alpha(t_min) - alpha(1)) * log(20) -> PPL ~= 20.
    cfg = config_lib.NoiseConfig(schedule=sched_type, t_min=1e-3, eps=1e-3)
    mask_cfg = config_lib.MaskingConfig(p_active_region=0.0)
    example = batch_lib.ProteinExample(
        tokens=vocab.encode_sequence("ACDEFGHIKLMNPQRSTVWY" * 2),
        cond_cont=np.zeros(6, dtype=np.float32),
        cond_cont_mask=np.ones(6, dtype=bool),
        cond_cat=np.array([1, 1], dtype=np.int32),
    )
    b = batch_lib.collate_examples([example] * 512, pad_len=44)
    logits = jnp.zeros((512, 44, vocab.NUM_AA), dtype=jnp.float32)

    losses_draws: list[float] = []
    for draw_idx in range(8):
        corrupted = masking.corrupt_batch(
            jax.random.PRNGKey(123 + draw_idx), b, cfg, mask_cfg, use_active_region=False
        )
        out = losses.mdlm_nelbo_loss(
            logits,
            b.tokens,
            corrupted.masked_positions,
            corrupted.active_mask,
            corrupted.t,
            cfg,
            clip_weight=False,
        )
        losses_draws.append(float(out.total_loss))
    mean_loss = float(np.mean(losses_draws))
    expected = (float(schedule.alpha(cfg.t_min, cfg)) - cfg.eps) * math.log(vocab.NUM_AA)
    assert abs(mean_loss - expected) < 0.06
    assert abs(math.exp(mean_loss) - float(vocab.NUM_AA)) < 1.2


def test_special_tokens_zero_masked_and_split_edge_cases_are_nan_free():
    clean_tokens = jnp.array([[vocab.BOS_ID, 0, 1, vocab.EOS_ID, vocab.PAD_ID]], dtype=jnp.int32)
    active_mask = jnp.array([[False, True, True, False, False]], dtype=bool)
    bad_masked = jnp.array([[True, False, False, True, True]], dtype=bool)
    logits = jnp.zeros((1, 5, vocab.NUM_AA), dtype=jnp.float32)
    t = jnp.array([0.5], dtype=jnp.float32)
    cfg = config_lib.NoiseConfig()

    out = losses.mdlm_nelbo_loss(logits, clean_tokens, bad_masked, active_mask, t, cfg)
    assert int(out.num_masked_tokens) == 0
    assert (
        float(out.total_loss),
        float(out.mdlm_loss),
        float(out.active_region_loss),
        float(out.masked_accuracy),
    ) == (0.0, 0.0, 0.0, 0.0)

    valid_masked = jnp.array([[False, True, False, False, False]], dtype=bool)
    out_active = losses.mdlm_nelbo_loss(
        logits,
        clean_tokens,
        valid_masked,
        active_mask,
        t,
        cfg,
        is_active_region=jnp.array([True], dtype=bool),
    )
    assert float(out_active.mdlm_loss) == 0.0
    assert math.isfinite(float(out_active.active_region_loss))
    assert float(out_active.active_region_loss) > 0.0


def test_mdlm_nelbo_loss_jit_and_gradients():
    clean_tokens = jnp.array([[vocab.BOS_ID, 2, 5, 19, vocab.EOS_ID]], dtype=jnp.int32)
    active_mask = jnp.array([[False, True, True, True, False]], dtype=bool)
    masked_positions = jnp.array([[False, True, False, True, False]], dtype=bool)
    t = jnp.array([0.4], dtype=jnp.float32)
    cfg = config_lib.NoiseConfig()
    logits = jnp.zeros((1, 5, vocab.NUM_AA), dtype=jnp.float32)

    @jax.jit
    def loss_scalar(x: jax.Array) -> jax.Array:
        return losses.mdlm_nelbo_loss(
            x, clean_tokens, masked_positions, active_mask, t, cfg
        ).total_loss

    val, grad = jax.value_and_grad(loss_scalar)(logits)
    grad_np = np.asarray(grad)
    assert math.isfinite(float(val))
    assert np.all(np.isfinite(grad_np))
    for unmasked_idx in (0, 2, 4):
        assert np.all(grad_np[0, unmasked_idx] == 0.0)
    assert grad_np[0, 1, 2] < 0.0
    assert grad_np[0, 3, 19] < 0.0


@pytest.mark.parametrize(("clip_weight", "expected_denom"), ((True, 16.0), (False, 2.0)))
def test_min_active_tokens_floors_only_when_clip_weight_enabled(
    *, clip_weight: bool, expected_denom: float
):
    clean_tokens = jnp.array([[vocab.BOS_ID, 0, 1, 2, 3, vocab.EOS_ID]], dtype=jnp.int32)
    active_mask = jnp.array([[False, True, True, False, False, False]], dtype=bool)
    masked_positions = jnp.array([[False, True, False, False, False, False]], dtype=bool)
    logits = jnp.zeros((1, 6, vocab.NUM_AA), dtype=jnp.float32)
    t = jnp.array([0.5], dtype=jnp.float32)
    cfg = config_lib.NoiseConfig(
        schedule=config_lib.ScheduleType.LOG_LINEAR,
        t_min=1e-3,
        eps=1e-3,
        max_loss_weight=20.0,
        min_active_tokens=16.0,
    )

    out = losses.mdlm_nelbo_loss(
        logits, clean_tokens, masked_positions, active_mask, t, cfg, clip_weight=clip_weight
    )
    expected = (1.0 / 0.5) * math.log(20.0) / expected_denom
    assert math.isclose(float(out.total_loss), expected, rel_tol=1e-5)


def test_z_loss_non_negative_pure_nelbo_and_shrinks_logit_offset():
    clean_tokens = jnp.array([[vocab.BOS_ID, 2, 5, 19, vocab.EOS_ID]], dtype=jnp.int32)
    active_mask = jnp.array([[False, True, True, True, False]], dtype=bool)
    masked_positions = jnp.array([[False, True, False, True, False]], dtype=bool)
    t = jnp.array([0.5], dtype=jnp.float32)
    cfg = config_lib.NoiseConfig()
    shifted_logits = jnp.full((1, 5, vocab.NUM_AA), 10.0, dtype=jnp.float32)

    out_disabled = losses.mdlm_nelbo_loss(
        shifted_logits, clean_tokens, masked_positions, active_mask, t, cfg, compute_z_loss=False
    )
    out_enabled = losses.mdlm_nelbo_loss(
        shifted_logits, clean_tokens, masked_positions, active_mask, t, cfg, compute_z_loss=True
    )
    assert float(out_disabled.z_loss) == 0.0
    # total_loss stays pure NELBO in nats regardless of compute_z_loss.
    assert math.isclose(float(out_enabled.total_loss), float(out_disabled.total_loss), rel_tol=1e-6)
    expected_log_z = 10.0 + math.log(vocab.NUM_AA)
    assert math.isclose(float(out_enabled.z_loss), expected_log_z**2, rel_tol=1e-5)

    # Zero masked positions -> safe 0.0 z_loss.
    out_empty = losses.mdlm_nelbo_loss(
        shifted_logits,
        clean_tokens,
        jnp.zeros_like(masked_positions),
        active_mask,
        t,
        cfg,
        compute_z_loss=True,
    )
    assert float(out_empty.z_loss) == 0.0

    # Gradient of z_loss wrt positive logit offset is positive on masked slots and 0 on unmasked.
    z_grad = jax.grad(
        lambda x: (
            losses.mdlm_nelbo_loss(
                x, clean_tokens, masked_positions, active_mask, t, cfg, compute_z_loss=True
            ).z_loss
        )
    )(shifted_logits)
    z_grad_np = np.asarray(z_grad)
    assert np.all(z_grad_np[0, 1] > 0.0)
    assert np.all(z_grad_np[0, 3] > 0.0)
    for unmasked_idx in (0, 2, 4):
        assert np.all(z_grad_np[0, unmasked_idx] == 0.0)
