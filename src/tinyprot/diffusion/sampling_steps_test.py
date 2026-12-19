"""Unit tests for reverse discrete diffusion transition step kernels."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.data import vocab
from tinyprot.diffusion import sampling_steps

_ST = config_lib.SamplerType
_SC = config_lib.ScheduleType


def test_remdm_step_remasks_lowest_stored_conf_and_updates_from_masked():
    # [BOS, A(clamped), C(high), D(lowest -> remask), E(mid), MASK(free), EOS, PAD]
    tokens = jnp.array(
        [[vocab.BOS_ID, 0, 1, 2, 3, vocab.MASK_ID, vocab.EOS_ID, vocab.PAD_ID]], dtype=jnp.int32
    )
    free_mask = jnp.array([[False, False, True, True, True, True, False, False]], dtype=bool)
    stored_conf = jnp.array([[1.0, 0.01, 0.90, 0.10, 0.60, 0.0, 1.0, 1.0]], dtype=jnp.float32)

    # Adversarial logits on already-unmasked positions (pos 2 lowest, pos 3 highest)
    # and a peaked supervised logit on the masked position (pos 5 -> AA 7).
    raw_logits = np.zeros((1, 8, vocab.NUM_AA), dtype=np.float32)
    raw_logits[0, 2, 1], raw_logits[0, 3, 2], raw_logits[0, 5, 7] = -10.0, 10.0, 4.0
    raw_lp = jax.nn.log_softmax(jnp.asarray(raw_logits), axis=-1)
    # Tempered distribution differs from raw_lp; stored_conf must record un-tempered raw_lp.
    temp_lp = jax.nn.log_softmax(raw_lp / jnp.float32(0.5), axis=-1)
    noise_cfg = config_lib.NoiseConfig(schedule=_SC.LOG_LINEAR, eps=1e-3)
    clamped_boundary = (vocab.BOS_ID, 0, vocab.EOS_ID, vocab.PAD_ID)

    def run_step(
        seed: int,
        tok: jax.Array,
        conf: jax.Array,
        t_s: tuple[float, float],
        *,
        rate: float,
        sampler: config_lib.SamplerType = _ST.REMDM,
    ) -> tuple[jax.Array, jax.Array]:
        t_v, s_v = jnp.float32(t_s[0]), jnp.float32(t_s[1])
        return sampling_steps.remdm_step(
            jax.random.PRNGKey(seed),
            tok,
            conf,
            temp_lp,
            raw_lp,
            free_mask,
            t_v,
            s_v,
            noise_cfg,
            rate,
            sampler=sampler,
        )

    # t=0.5 -> s=0.45: floor(0.4 * 3) = 1 free token remasked (lowest stored_conf pos 3 only).
    next_tokens, next_conf = run_step(0, tokens, stored_conf, (0.5, 0.45), rate=0.4)
    next_np, conf_np = np.asarray(next_tokens)[0], np.asarray(next_conf)[0]
    assert (next_np[0], next_np[1], next_np[6], next_np[7]) == clamped_boundary
    assert (next_np[2], next_np[3], next_np[4]) == (1, vocab.MASK_ID, 3)
    assert np.allclose(conf_np[[2, 3, 4]], [0.90, 0.0, 0.60], atol=1e-6)

    # Final step (s == 0.0): zero remasking, all masked free positions unmask, and newly
    # unmasked pos 5 records its un-tempered raw_lp confidence (distinct from temp_lp).
    final_tokens, final_conf = run_step(1, next_tokens, next_conf, (0.1, 0.0), rate=0.5)
    final_np, final_conf_np = np.asarray(final_tokens)[0], np.asarray(final_conf)[0]
    assert np.all((final_np[1:6] >= 0) & (final_np[1:6] < vocab.NUM_AA))
    assert final_np[1] == 0
    drawn_aa = int(final_np[5])
    raw_conf = float(jnp.exp(raw_lp[0, 5, drawn_aa]))
    assert not math.isclose(raw_conf, float(jnp.exp(temp_lp[0, 5, drawn_aa])), abs_tol=1e-3)
    assert math.isclose(float(final_conf_np[5]), raw_conf, abs_tol=1e-5)

    # REMDM_CAP respects clamp_mask / non-residue positions and remasks free unmasked tokens.
    cap_tokens, cap_conf = run_step(
        0, tokens, stored_conf, (0.5, 0.45), rate=0.95, sampler=_ST.REMDM_CAP
    )
    cap_np, cap_conf_np = np.asarray(cap_tokens)[0], np.asarray(cap_conf)[0]
    assert (cap_np[0], cap_np[1], cap_np[6], cap_np[7]) == clamped_boundary
    remasked_free = cap_np[2:5] == vocab.MASK_ID
    assert np.any(remasked_free)
    assert np.all(cap_conf_np[2:5][remasked_free] == 0.0)


def test_maxprob_conf_step_schedule_top_k_and_forward_only():
    # [BOS, A(clamped), C(unmasked free), MASK x 4 (free), EOS, PAD] -> free_counts=5, m_cur=4
    tokens = jnp.array(
        [[vocab.BOS_ID, 0, 1, *(vocab.MASK_ID,) * 4, vocab.EOS_ID, vocab.PAD_ID]], dtype=jnp.int32
    )
    free_mask = jnp.array([[False, False, True, True, True, True, True, False, False]], dtype=bool)
    noise_cfg = config_lib.NoiseConfig(schedule=_SC.LOG_LINEAR, eps=1e-3)

    # Distinct raw peak confidences on masked positions 3..6: pos 6 > pos 4 > pos 5 > pos 3.
    raw_logits = np.zeros((1, 9, vocab.NUM_AA), dtype=np.float32)
    for pos, peak in ((3, 1.0), (4, 5.0), (5, 2.0), (6, 8.0), (2, 100.0)):
        raw_logits[0, pos, 0] = peak
    raw_lp = jax.nn.log_softmax(jnp.asarray(raw_logits), axis=-1)

    # Sampling log_probs strongly favor AA 10..13 (distinct from raw peak AA 0).
    samp_logits = np.full((1, 9, vocab.NUM_AA), -20.0, dtype=np.float32)
    for pos, aa in ((3, 10), (4, 11), (5, 13), (6, 12)):
        samp_logits[0, pos, aa] = 20.0
    samp_lp = jax.nn.log_softmax(jnp.asarray(samp_logits), axis=-1)

    def run(
        seed: int, tok: jax.Array, raw: jax.Array, t_s: tuple[float, float], scale: float = 0.0
    ) -> np.ndarray:
        out = sampling_steps.maxprob_conf_step(
            jax.random.PRNGKey(seed),
            tok,
            samp_lp,
            raw,
            free_mask,
            jnp.float32(t_s[0]),
            jnp.float32(t_s[1]),
            noise_cfg,
            gumbel_noise_scale=scale,
        )
        return np.asarray(out)[0]

    # t=0.8 -> s=0.4: target_masked = round(5 * 0.999 * 0.4) = 2 -> k_unmask = 4 - 2 = 2 (pos 6, 4).
    next_np = run(0, tokens, raw_lp, (0.8, 0.4))
    assert next_np.tolist() == [
        vocab.BOS_ID,
        0,
        1,
        vocab.MASK_ID,
        11,
        vocab.MASK_ID,
        12,
        vocab.EOS_ID,
        vocab.PAD_ID,
    ]

    # k_unmask == 0 (both exact target_masked == m_cur and clipped target_masked > m_cur) is a
    # strict no-op, even with Gumbel jitter enabled (never unmasks or remasks).
    next_tok = jnp.asarray(next_np[None, :])
    assert np.array_equal(run(0, next_tok, raw_lp, (0.4, 0.35), scale=0.0), next_np)
    assert np.array_equal(run(0, next_tok, raw_lp, (0.7, 0.6), scale=1.0), next_np)

    # Final step (s == 0.0) unmasks remaining masked free positions without modifying prior tokens.
    final_np = run(1, next_tok, raw_lp, (0.1, 0.0))
    assert final_np.tolist() == [vocab.BOS_ID, 0, 1, 10, 11, 13, 12, vocab.EOS_ID, vocab.PAD_ID]

    # Annealed Gumbel jitter (scale > 0) varies unmask selection across seeds on tied raw scores.
    flat_lp = jax.nn.log_softmax(jnp.zeros((1, 9, vocab.NUM_AA), dtype=jnp.float32), axis=-1)
    masks = {
        tuple(run(seed, tokens, flat_lp, (0.8, 0.4), scale=1.0)[3:7] != vocab.MASK_ID)
        for seed in range(12)
    }
    assert all(sum(m) == 2 for m in masks)
    assert len(masks) > 1


@pytest.mark.parametrize(
    ("schedule_type", "t_val", "s_val", "remask_rate", "no_remask"),
    (
        (_SC.LOG_LINEAR, 0.5, 0.4, 0.1, False),
        (_SC.COSINE, 0.5, 0.4, 0.0, True),
        (_SC.COSINE, 0.5, 0.4, 0.1, False),
        (_SC.COSINE, 2e-4, 1e-4, 0.0, True),
        (_SC.COSINE, 1e-3, 5e-4, 0.05, False),
        (_SC.LOG_LINEAR, 1e-5, 5e-6, 0.0, True),
        (_SC.COSINE, 1e-3, 0.0, 0.2, False),
    ),
)
def test_remdm_probs_parity_and_small_t_stability(
    schedule_type: config_lib.ScheduleType,
    t_val: float,
    s_val: float,
    remask_rate: float,
    *,
    no_remask: bool,
):
    noise_cfg = config_lib.NoiseConfig(schedule=schedule_type, eps=1e-3)
    p_unmask, sigma_t = sampling_steps.remdm_probs(
        jnp.float32(t_val), jnp.float32(s_val), noise_cfg, remask_rate, no_remask=no_remask
    )
    one_minus_eps = 1.0 - noise_cfg.eps
    if schedule_type is _SC.LOG_LINEAR:
        mp_t, mp_s = one_minus_eps * t_val, one_minus_eps * s_val
    else:
        mp_t = one_minus_eps * math.sin(0.5 * math.pi * t_val) ** 2
        mp_s = one_minus_eps * math.sin(0.5 * math.pi * s_val) ** 2
    alpha_t = 1.0 - mp_t
    exp_sigma = 0.0 if (no_remask or s_val <= 0.0) else min(remask_rate, mp_s / alpha_t)
    exp_p = 1.0 if s_val <= 0.0 else min(1.0, max(0.0, (mp_t - mp_s + exp_sigma * alpha_t) / mp_t))
    assert math.isclose(float(sigma_t), exp_sigma, rel_tol=1e-5, abs_tol=1e-7)
    assert math.isclose(float(p_unmask), exp_p, rel_tol=1e-5, abs_tol=1e-6)
