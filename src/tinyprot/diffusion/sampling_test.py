"""Unit and integration tests for reverse discrete diffusion samplers and CFG."""

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import prompts as prompts_lib
from tinyprot.data import properties, vocab
from tinyprot.diffusion import _sampling_steps as sampling_steps
from tinyprot.diffusion import losses, masking, sampling
from tinyprot.model import _test_utils as model_test_utils
from tinyprot.model import denoiser as denoiser_lib

type _ModelAndParams = tuple[denoiser_lib.ProteinDenoiser, Mapping[str, Any]]
_ST = config_lib.SamplerType
_SC = config_lib.ScheduleType
_SAMPLERS = (_ST.ANCESTRAL, _ST.REMDM, _ST.REMDM_CAP, _ST.MAXPROB_CONF)


def _tiny_denoiser(
    *, p_uncond: float = 0.1, p_prop_drop: float = 0.3
) -> denoiser_lib.ProteinDenoiser:
    base = config_lib.tiny_model_config()
    feat = base.featurizer.model_copy(update={"p_uncond": p_uncond, "p_prop_drop": p_prop_drop})
    return denoiser_lib.ProteinDenoiser(config=base.model_copy(update={"featurizer": feat}))


def _assert_valid_samples(
    out: sampling.SampleOutput, specs: Sequence[prompts_lib.PromptSpec]
) -> None:
    tokens_np = np.asarray(out.tokens)
    for idx, (spec, seq) in enumerate(zip(specs, out.sequences, strict=True)):
        assert len(seq) == spec.seq_len
        assert vocab.is_canonical_sequence(seq)
        assert "X" not in seq
        row, tok_len = tokens_np[idx], spec.tokens.shape[0]
        assert (row[0], row[tok_len - 1]) == (vocab.BOS_ID, vocab.EOS_ID)
        assert np.all(row[tok_len:] == vocab.PAD_ID)
        assert np.all((row[1 : tok_len - 1] >= 0) & (row[1 : tok_len - 1] < vocab.NUM_AA))
        assert np.array_equal(row[:tok_len][spec.clamp_mask], spec.tokens[spec.clamp_mask])


@pytest.fixture(scope="module")
def tiny_model_and_params() -> _ModelAndParams:
    model = _tiny_denoiser()
    num_cont = model.config.featurizer.num_cont_props
    pb = batch_lib.collate_examples(
        [
            batch_lib.ProteinExample(
                tokens=np.array([vocab.BOS_ID, 0, vocab.EOS_ID], dtype=np.int32),
                cond_cont=np.zeros(num_cont, dtype=np.float32),
                cond_cont_mask=np.ones(num_cont, dtype=bool),
                cond_cat=np.array([1, 2], dtype=np.int32),
            )
        ],
        pad_len=32,
    )
    variables = denoiser_lib.init_batch(model, jax.random.PRNGKey(7), pb)
    params = model_test_utils.perturb_zero_leaves(
        variables["params"], jax.random.PRNGKey(107), scale=0.1
    )
    return model, params


def test_guided_log_probs_exact_cfg_formula_temperature_and_pass_counts(
    monkeypatch: pytest.MonkeyPatch, tiny_model_and_params: _ModelAndParams
):
    model, params = tiny_model_and_params
    base = (
        jnp.array([[vocab.BOS_ID, vocab.MASK_ID, 3, vocab.MASK_ID, vocab.EOS_ID, vocab.PAD_ID]]),
        jnp.array([[True, True, True, True, True, False]]),
        jnp.array([5], dtype=jnp.int32),
        jnp.array([0.6], dtype=jnp.float32),
    )
    cond = (
        jnp.array([[0.8, -0.5, 1.2, 0.3, -0.7, 0.4]], dtype=jnp.float32),
        jnp.array([[True, True, True, False, True, True]], dtype=bool),
        jnp.array([[2, 5]], dtype=jnp.int32),
    )
    raw_cond = sampling._forward_logits(params, model, *base, *cond)
    raw_uncond = sampling._forward_logits(params, model, *base, *(jnp.zeros_like(a) for a in cond))
    assert float(jnp.max(jnp.abs(raw_cond - raw_uncond))) > 1e-3

    log_p_cond = jax.nn.log_softmax(raw_cond, axis=-1)
    log_p_uncond = jax.nn.log_softmax(raw_uncond, axis=-1)

    def call_guided(cfg_scale: float, temperature: float = 1.0) -> jax.Array:
        return sampling.guided_log_probs(
            params, model, *base, *cond, cfg_scale=cfg_scale, temperature=temperature
        )

    assert np.allclose(np.asarray(call_guided(0.0)), np.asarray(log_p_uncond), atol=1e-5)
    out_w1 = call_guided(1.0)
    assert np.allclose(np.asarray(out_w1), np.asarray(log_p_cond), atol=1e-5)

    out_guided = call_guided(cfg_scale=1.5, temperature=0.8)
    expected = jax.nn.log_softmax((log_p_uncond + 1.5 * (log_p_cond - log_p_uncond)) / 0.8, axis=-1)
    assert np.allclose(np.asarray(out_guided), np.asarray(expected), atol=1e-5)
    assert np.allclose(np.asarray(jnp.sum(jnp.exp(out_guided), axis=-1)), 1.0, atol=1e-5)

    out_cold, out_hot = call_guided(1.0, 0.5), call_guided(1.0, 2.0)
    expected_cold = jax.nn.log_softmax(raw_cond / 0.5, axis=-1)
    assert np.allclose(np.asarray(out_cold), np.asarray(expected_cold), atol=1e-5)
    assert float(jnp.max(jnp.exp(out_cold))) > float(jnp.max(jnp.exp(out_w1)))
    assert float(jnp.max(jnp.exp(out_hot))) < float(jnp.max(jnp.exp(out_w1)))

    call_count = 0

    def _counting_forward(*args: object) -> jax.Array:
        nonlocal call_count
        call_count += 1
        ccm, ccat = args[7], args[8]
        assert isinstance(ccm, jax.Array)
        assert isinstance(ccat, jax.Array)
        return raw_uncond if (bool(jnp.all(~ccm)) and bool(jnp.all(ccat == 0))) else raw_cond

    monkeypatch.setattr(sampling, "_forward_logits", _counting_forward)
    for scale, expected_passes in ((0.0, 1), (1.0, 1), (1.5, 2)):
        call_count = 0
        call_guided(cfg_scale=scale)
        assert call_count == expected_passes


@pytest.mark.parametrize(
    ("cfg_scale", "temperature", "match"),
    (
        (-0.1, 1.0, "cfg_scale"),
        (math.nan, 1.0, "cfg_scale"),
        (math.inf, 1.0, "cfg_scale"),
        (1.0, 0.0, "temperature"),
        (1.0, -1.0, "temperature"),
        (1.0, math.nan, "temperature"),
    ),
)
def test_guided_log_probs_invalid_args(
    tiny_model_and_params: _ModelAndParams, cfg_scale: float, temperature: float, match: str
):
    model, params = tiny_model_and_params
    args = (
        jnp.array([[vocab.BOS_ID, vocab.MASK_ID, vocab.EOS_ID]], dtype=jnp.int32),
        jnp.ones((1, 3), dtype=bool),
        jnp.array([3], dtype=jnp.int32),
        jnp.array([0.5], dtype=jnp.float32),
        jnp.zeros((1, 6), dtype=jnp.float32),
        jnp.zeros((1, 6), dtype=bool),
        jnp.zeros((1, 2), dtype=jnp.int32),
    )
    with pytest.raises(ValueError, match=match):
        sampling.guided_log_probs(
            params, model, *args, cfg_scale=cfg_scale, temperature=temperature
        )


@pytest.mark.parametrize(
    ("sampler_type", "schedule_type", "remask_rate"),
    (
        (_ST.ANCESTRAL, _SC.LOG_LINEAR, 0.0),
        (_ST.ANCESTRAL, _SC.COSINE, 0.0),
        (_ST.REMDM, _SC.LOG_LINEAR, 0.15),
        (_ST.REMDM, _SC.COSINE, 0.50),
        (_ST.REMDM_CAP, _SC.LOG_LINEAR, 0.15),
        (_ST.REMDM_CAP, _SC.COSINE, 0.50),
        (_ST.MAXPROB_CONF, _SC.LOG_LINEAR, 0.0),
        (_ST.MAXPROB_CONF, _SC.COSINE, 0.0),
    ),
)
def test_sampling_canonical_output_and_clamping_all_modes(
    tiny_model_and_params: _ModelAndParams,
    sampler_type: config_lib.SamplerType,
    schedule_type: config_lib.ScheduleType,
    remask_rate: float,
):
    model, params = tiny_model_and_params
    specs = [
        prompts_lib.parse_prompt(p)
        for p in ("[20]", "MKTLLV[10]GKLPA", "[8]MKTLLV[8]", "[5]HE__H[6]E[4]", "MKTLLV")
    ]
    cfg = config_lib.SamplingConfig(
        sampler=sampler_type, num_steps=10, temperature=0.9, cfg_scale=1.5, remask_rate=remask_rate
    )
    out = sampling.sample_prompts(
        params,
        model,
        jax.random.PRNGKey(123),
        specs,
        buckets=(32, 64, 128),
        noise_config=config_lib.NoiseConfig(schedule=schedule_type),
        sampling_config=cfg,
    )
    assert out.tokens.shape == (5, 32)
    _assert_valid_samples(out, specs)
    assert out.sequences[1].startswith("MKTLLV")
    assert out.sequences[1].endswith("GKLPA")
    assert out.sequences[2][8:14] == "MKTLLV"
    assert (out.sequences[3][5:7], out.sequences[3][9], out.sequences[3][16]) == ("HE", "H", "E")
    assert out.sequences[4] == "MKTLLV"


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


@pytest.mark.parametrize("sampler_type", (_ST.REMDM, _ST.REMDM_CAP, _ST.MAXPROB_CONF))
def test_remdm_samplers_bit_identical_under_adversarial_unmasked_logits(
    monkeypatch: pytest.MonkeyPatch,
    tiny_model_and_params: _ModelAndParams,
    sampler_type: config_lib.SamplerType,
):
    model, params = tiny_model_and_params
    specs = [prompts_lib.parse_prompt("[18]"), prompts_lib.parse_prompt("MKT[12]GKL")]
    cfg = config_lib.SamplingConfig(
        sampler=sampler_type, num_steps=12, temperature=0.8, cfg_scale=1.5, remask_rate=0.25
    )
    cond_cont = np.array([[0.4, -0.3, 0.2, 0.1, -0.5, 0.6]] * 2, dtype=np.float32)
    cond_cat = np.array([[1, 3], [2, 4]], dtype=np.int32)

    def _run() -> sampling.SampleOutput:
        return sampling.sample_prompts(
            params,
            model,
            jax.random.PRNGKey(42),
            specs,
            cond_cont=cond_cont,
            cond_cat=cond_cat,
            pad_len=24,
            sampling_config=cfg,
        )

    clean = _run()
    real_forward: Callable[..., jax.Array] = sampling._forward_logits

    def _adversarial_forward(
        p: Mapping[str, Any], d: denoiser_lib.ProteinDenoiser, tokens: jax.Array, *rest: jax.Array
    ) -> jax.Array:
        logits = real_forward(p, d, tokens, *rest)
        sign = jnp.where(((tokens[..., None] + jnp.arange(vocab.NUM_AA)) % 2) == 0, -1.0, 1.0)
        return jnp.where(
            (tokens != vocab.MASK_ID)[..., None], (sign * 1e6).astype(jnp.float32), logits
        )

    monkeypatch.setattr(sampling, "_forward_logits", _adversarial_forward)
    adversarial = _run()
    assert np.array_equal(np.asarray(clean.tokens), np.asarray(adversarial.tokens))
    assert clean.sequences == adversarial.sequences


@pytest.mark.parametrize("sampler_type", _SAMPLERS)
def test_jit_determinism_and_stochastic_diversity(
    tiny_model_and_params: _ModelAndParams, sampler_type: config_lib.SamplerType
):
    model, params = tiny_model_and_params
    prompt = prompts_lib.de_novo_prompt(16)
    collated = tuple(jnp.asarray(a) for a in sampling.collate_prompts([prompt, prompt], pad_len=20))
    conds = (
        jnp.zeros((2, 6), dtype=jnp.float32),
        jnp.zeros((2, 6), dtype=bool),
        jnp.zeros((2, 2), dtype=jnp.int32),
    )
    noise_cfg = config_lib.NoiseConfig()
    sampling_cfg = config_lib.SamplingConfig(
        sampler=sampler_type, num_steps=6, temperature=1.0, cfg_scale=0.0, remask_rate=0.2
    )
    jitted = jax.jit(
        sampling.sample_tokens, static_argnames=("denoiser", "noise_config", "sampling_config")
    )

    def run(fn: Callable[..., jax.Array], seed: int) -> np.ndarray:
        return np.asarray(
            fn(params, model, jax.random.PRNGKey(seed), *collated, *conds, noise_cfg, sampling_cfg)
        )

    eager = run(sampling.sample_tokens, 77)
    jit1, jit2, diff = run(jitted, 77), run(jitted, 77), run(jitted, 78)
    assert np.array_equal(eager, jit1)
    assert np.array_equal(jit1, jit2)
    assert not np.array_equal(jit1, diff)


def test_sample_prompts_conditioning_and_exact_fit(tiny_model_and_params: _ModelAndParams):
    model, params = tiny_model_and_params
    stats = properties.PropertyStats(
        mean=(4.0, 0.0, 0.0, 7.0, 0.1, 0.2), std=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    )
    prompts = [prompts_lib.de_novo_prompt(10), prompts_lib.de_novo_prompt(14)]

    for cond_cont, cond_cont_mask, cond_cat, expect_m0 in (
        (None, None, np.array([1, 3], dtype=np.int32), True),
        (
            np.array([9.0, 0.0, 1.5, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([False, False, True, False, False, False], dtype=bool),
            None,
            False,
        ),
    ):
        cont, mask, cat = sampling._prepare_conditioning(
            prompts,
            num_cont=6,
            cond_cont=cond_cont,
            cond_cont_mask=cond_cont_mask,
            cond_cat=cond_cat,
            property_stats=stats,
        )
        assert cont.shape == (2, 6)
        if expect_m0:
            assert np.all(mask[:, 0])
            assert np.all(~mask[:, 1:])
            assert math.isclose(float(cont[0, 0]), math.log(10) - 4.0, rel_tol=1e-5)
            assert math.isclose(float(cont[1, 0]), math.log(14) - 4.0, rel_tol=1e-5)
            assert np.array_equal(cat, np.array([[1, 3], [1, 3]], dtype=np.int32))
        else:
            assert np.all(~mask[:, 0])
            assert np.all(cont[:, 0] == 0.0)
            assert np.all(mask[:, 2])
            assert np.allclose(cont[:, 2], 1.5)

    out = sampling.sample_prompts(
        params,
        model,
        jax.random.PRNGKey(9),
        prompts,
        property_stats=stats,
        sampling_config=config_lib.SamplingConfig(num_steps=1, cfg_scale=1.0),
    )
    assert out.tokens.shape == (2, 16)
    for expected_len, seq in zip((10, 14), out.sequences, strict=True):
        assert len(seq) == expected_len


@pytest.mark.parametrize(
    ("prompts", "kwargs", "match"),
    (
        ([], {}, "non-empty"),
        ([prompts_lib.de_novo_prompt(10)], {"buckets": (32,), "pad_len": 32}, "at most one"),
        ([prompts_lib.de_novo_prompt(10)], {"pad_len": 256}, "max_seq_len"),
        (
            [prompts_lib.de_novo_prompt(10)],
            {"cond_cont_mask": np.ones((1, 6), dtype=bool)},
            "cond_cont must be provided",
        ),
    ),
)
def test_sample_prompts_validation_errors(
    tiny_model_and_params: _ModelAndParams,
    prompts: list[prompts_lib.PromptSpec],
    kwargs: dict[str, Any],
    match: str,
):
    model, params = tiny_model_and_params
    with pytest.raises(ValueError, match=match):
        sampling.sample_prompts(params, model, jax.random.PRNGKey(0), prompts, **kwargs)


def test_single_batch_overfitting_integration_recovers_memorized_sequence():
    target_seq = "MKTLLVAGKDFHPRWY"
    model = _tiny_denoiser(p_uncond=0.0, p_prop_drop=0.0)
    noise_cfg = config_lib.NoiseConfig(schedule=config_lib.ScheduleType.LOG_LINEAR)
    mask_cfg = config_lib.MaskingConfig(p_active_region=0.0)

    example = batch_lib.ProteinExample(
        tokens=vocab.encode_sequence(target_seq),
        cond_cont=np.zeros(6, dtype=np.float32),
        cond_cont_mask=np.zeros(6, dtype=bool),
        cond_cat=np.zeros(2, dtype=np.int32),
    )
    pb = batch_lib.collate_examples([example] * 8, pad_len=20)
    params: Any = denoiser_lib.init_batch(model, jax.random.PRNGKey(0), pb)["params"]
    optimizer = optax.adamw(learning_rate=3e-3, weight_decay=0.0)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(
        p: optax.Params, state: optax.OptState, step_rng: jax.Array
    ) -> tuple[optax.Params, optax.OptState, jax.Array]:
        c = masking.corrupt_batch(step_rng, pb, noise_cfg, mask_cfg, use_active_region=False)

        def loss_fn(cur_p: optax.Params) -> jax.Array:
            assert isinstance(cur_p, Mapping)
            logits = denoiser_lib.forward_batch(
                model, {"params": cur_p}, pb, c.t, tokens=c.noisy_tokens
            )
            return losses.mdlm_nelbo_loss(
                logits, pb.tokens, c.masked_positions, c.active_mask, c.t, noise_cfg
            ).total_loss

        loss_val, grads = jax.value_and_grad(loss_fn)(p)
        updates, next_state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), next_state, jnp.asarray(loss_val, dtype=jnp.float32)

    loss_history: list[float] = []
    for step in range(45):
        params, opt_state, loss_val = train_step(params, opt_state, jax.random.PRNGKey(step + 1))
        loss_history.append(float(loss_val))
    assert isinstance(params, Mapping)
    assert float(np.mean(loss_history[-3:])) < 0.25 * float(np.mean(loss_history[:3]))

    prompt = prompts_lib.de_novo_prompt(len(target_seq))
    for sampler_type in _SAMPLERS:
        cfg = config_lib.SamplingConfig(
            sampler=sampler_type, num_steps=16, temperature=0.5, cfg_scale=1.0, remask_rate=0.15
        )
        sampled = sampling.sample_prompts(
            params,
            model,
            jax.random.PRNGKey(999),
            [prompt],
            pad_len=20,
            noise_config=noise_cfg,
            sampling_config=cfg,
        ).sequences[0]
        assert len(sampled) == len(target_seq)
        assert vocab.is_canonical_sequence(sampled)
        acc = sum(a == b for a, b in zip(sampled, target_seq, strict=True)) / len(target_seq)
        assert acc >= 0.85, f"{sampler_type}: acc={acc:.2f} ({sampled!r} vs {target_seq!r})"
