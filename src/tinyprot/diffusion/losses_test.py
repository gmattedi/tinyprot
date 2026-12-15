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
    # Two sequences of 4 canonical residues padded with BOS, EOS, PAD.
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
    # Zero logits => uniform log_prob = -log(20) on all positions.
    logits = jnp.zeros((2, 7, vocab.NUM_AA), dtype=jnp.float32)
    # Force prediction on example 0 pos 1 to match target 0 (argmax = 0) and pos 3 wrong (0 != 2).
    logits = logits.at[0, 1, 0].set(2.0)
    t = jnp.array([0.5, 1e-3], dtype=jnp.float32)
    cfg = config_lib.NoiseConfig(
        schedule=config_lib.ScheduleType.LOG_LINEAR,
        t_min=1e-3,
        eps=1e-3,
        max_loss_weight=100.0,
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
        float(out_clipped.total_loss),
        0.5 * (expected_nll_0 + expected_nll_1_clipped),
        rel_tol=1e-5,
    )
    assert int(out_clipped.num_masked_tokens) == 3
    # Pos (0, 1) argmax=0==0 (correct); (0, 3) argmax=0!=2; (1, 2) argmax=0!=5 -> 1/3.
    assert math.isclose(float(out_clipped.masked_accuracy), 1.0 / 3.0, abs_tol=1e-6)


@pytest.mark.parametrize(
    "sched_type",
    (config_lib.ScheduleType.LOG_LINEAR, config_lib.ScheduleType.COSINE),
)
def test_uniform_model_monte_carlo_nelbo_equals_log20(sched_type: config_lib.ScheduleType):
    # For a uniform denoiser over 20 AAs, exact continuous-time NELBO integrates to
    # (alpha(t_min) - alpha(1)) * log(20) ~= (1 - eps) * log(20) -> PPL ~= 20.
    cfg = config_lib.NoiseConfig(schedule=sched_type, t_min=1e-3, eps=1e-3)
    mask_cfg = config_lib.MaskingConfig(p_active_region=0.0)
    examples = [
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence("ACDEFGHIKLMNPQRSTVWY" * 2),
            cond_cont=np.zeros(6, dtype=np.float32),
            cond_cont_mask=np.ones(6, dtype=bool),
            cond_cat=np.array([1, 1], dtype=np.int32),
        )
        for _ in range(512)
    ]
    b = batch_lib.collate_examples(examples, pad_len=44)
    logits = jnp.zeros((512, 44, vocab.NUM_AA), dtype=jnp.float32)

    # Average 8 stratified draws (4,096 examples) to keep unclipped 1/t Monte Carlo SE tight.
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
    clean_tokens = jnp.array(
        [[vocab.BOS_ID, 0, 1, vocab.EOS_ID, vocab.PAD_ID]],
        dtype=jnp.int32,
    )
    active_mask = jnp.array([[False, True, True, False, False]], dtype=bool)
    # Deliberately mark special token positions as True to verify strict zeroing & no NaN.
    bad_masked = jnp.array([[True, False, False, True, True]], dtype=bool)
    logits = jnp.zeros((1, 5, vocab.NUM_AA), dtype=jnp.float32)
    t = jnp.array([0.5], dtype=jnp.float32)
    cfg = config_lib.NoiseConfig()

    out = losses.mdlm_nelbo_loss(logits, clean_tokens, bad_masked, active_mask, t, cfg)
    assert int(out.num_masked_tokens) == 0
    assert float(out.total_loss) == 0.0
    assert float(out.mdlm_loss) == 0.0
    assert float(out.active_region_loss) == 0.0
    assert float(out.masked_accuracy) == 0.0

    # All-active-region batch => mdlm_loss == 0.0 without NaN.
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
    # Unmasked positions (0, 2, 4) must have strictly zero gradient.
    assert np.all(grad_np[0, 0] == 0.0)
    assert np.all(grad_np[0, 2] == 0.0)
    assert np.all(grad_np[0, 4] == 0.0)
    # Masked positions (1, 3) have negative gradient on the true class.
    assert grad_np[0, 1, 2] < 0.0
    assert grad_np[0, 3, 19] < 0.0
