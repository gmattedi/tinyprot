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
from tinyprot.diffusion import losses, masking, sampling
from tinyprot.model import _test_utils as model_test_utils
from tinyprot.model import denoiser as denoiser_lib

type _ModelAndParams = tuple[denoiser_lib.ProteinDenoiser, Mapping[str, Any]]
_SAMPLERS = (
    config_lib.SamplerType.ANCESTRAL,
    config_lib.SamplerType.REMDM,
    config_lib.SamplerType.REMDM_CAP,
)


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
    pad_len, num_cont = 32, model.config.featurizer.num_cont_props
    tokens = (
        jnp.full((1, pad_len), vocab.PAD_ID, dtype=jnp.int32)
        .at[0, :3]
        .set(jnp.array([vocab.BOS_ID, 0, vocab.EOS_ID], dtype=jnp.int32))
    )
    seq_mask = jnp.zeros((1, pad_len), dtype=bool).at[0, :3].set(True)
    variables = model.init(
        jax.random.PRNGKey(7),
        tokens,
        seq_mask,
        jnp.array([3], dtype=jnp.int32),
        jnp.array([0.5], dtype=jnp.float32),
        jnp.zeros((1, num_cont), dtype=jnp.float32),
        jnp.ones((1, num_cont), dtype=bool),
        jnp.array([[1, 2]], dtype=jnp.int32),
    )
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
    assert np.allclose(
        np.asarray(out_cold), np.asarray(jax.nn.log_softmax(raw_cond / 0.5, axis=-1)), atol=1e-5
    )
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
        (config_lib.SamplerType.ANCESTRAL, config_lib.ScheduleType.LOG_LINEAR, 0.0),
        (config_lib.SamplerType.ANCESTRAL, config_lib.ScheduleType.COSINE, 0.0),
        (config_lib.SamplerType.REMDM, config_lib.ScheduleType.LOG_LINEAR, 0.15),
        (config_lib.SamplerType.REMDM, config_lib.ScheduleType.COSINE, 0.50),
        (config_lib.SamplerType.REMDM_CAP, config_lib.ScheduleType.LOG_LINEAR, 0.15),
        (config_lib.SamplerType.REMDM_CAP, config_lib.ScheduleType.COSINE, 0.50),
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

    # Place adversarial logits on already-unmasked positions (pos 2 lowest, pos 3 highest)
    # and a peaked supervised logit on the masked position (pos 5 -> AA 7).
    raw_logits = np.zeros((1, 8, vocab.NUM_AA), dtype=np.float32)
    raw_logits[0, 2, 1] = -10.0
    raw_logits[0, 3, 2] = 10.0
    raw_logits[0, 5, 7] = 4.0
    raw_log_probs = jax.nn.log_softmax(jnp.asarray(raw_logits), axis=-1)
    # Tempered distribution differs from raw_log_probs; stored_conf must use un-tempered raw.
    tempered_log_probs = jax.nn.log_softmax(raw_log_probs / jnp.float32(0.5), axis=-1)
    expected_pos5_conf = float(jnp.exp(raw_log_probs[0, 5, 7]))
    noise_cfg = config_lib.NoiseConfig(schedule=config_lib.ScheduleType.LOG_LINEAR, eps=1e-3)

    def run_step(
        seed: int,
        tok: jax.Array,
        conf: jax.Array,
        t: float,
        s: float,
        *,
        rate: float,
        sampler: config_lib.SamplerType = config_lib.SamplerType.REMDM,
    ) -> tuple[jax.Array, jax.Array]:
        return sampling._remdm_step(
            jax.random.PRNGKey(seed),
            tok,
            conf,
            tempered_log_probs,
            raw_log_probs,
            free_mask,
            jnp.float32(t),
            jnp.float32(s),
            noise_cfg,
            rate,
            sampler=sampler,
        )

    # t=0.5 -> s=0.45: floor(0.4 * 3) = 1 free token remasked (lowest stored_conf pos 3 only),
    # ignoring adversarial logits on unmasked positions.
    next_tokens, next_conf = run_step(0, tokens, stored_conf, 0.5, 0.45, rate=0.4)
    next_np, conf_np = np.asarray(next_tokens)[0], np.asarray(next_conf)[0]
    assert (next_np[0], next_np[1], next_np[6], next_np[7]) == (
        vocab.BOS_ID,
        0,
        vocab.EOS_ID,
        vocab.PAD_ID,
    )
    assert (next_np[2], next_np[3], next_np[4]) == (1, vocab.MASK_ID, 3)
    assert conf_np[3] == 0.0
    assert math.isclose(float(conf_np[2]), 0.90, abs_tol=1e-6)
    assert math.isclose(float(conf_np[4]), 0.60, abs_tol=1e-6)

    # Final step (s == 0.0): zero remasking, every masked free position unmasks, and newly
    # unmasked pos 5 records its un-tempered raw_log_probs confidence.
    final_tokens, final_conf = run_step(1, next_tokens, next_conf, 0.1, 0.0, rate=0.5)
    final_np, final_conf_np = np.asarray(final_tokens)[0], np.asarray(final_conf)[0]
    assert np.all((final_np[1:6] >= 0) & (final_np[1:6] < vocab.NUM_AA))
    assert final_np[1] == 0
    if final_np[5] == 7:
        assert math.isclose(float(final_conf_np[5]), expected_pos5_conf, abs_tol=1e-5)

    # REMDM_CAP respects clamp_mask / non-residue positions and remasks free unmasked tokens.
    cap_tokens, cap_conf = run_step(
        0, tokens, stored_conf, 0.5, 0.45, rate=0.95, sampler=config_lib.SamplerType.REMDM_CAP
    )
    cap_np, cap_conf_np = np.asarray(cap_tokens)[0], np.asarray(cap_conf)[0]
    assert (cap_np[0], cap_np[1], cap_np[6], cap_np[7]) == (
        vocab.BOS_ID,
        0,
        vocab.EOS_ID,
        vocab.PAD_ID,
    )
    remasked_free = cap_np[2:5] == vocab.MASK_ID
    assert np.any(remasked_free)
    assert np.all(cap_conf_np[2:5][remasked_free] == 0.0)


@pytest.mark.parametrize(
    "sampler_type",
    (config_lib.SamplerType.REMDM, config_lib.SamplerType.REMDM_CAP),
)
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

    clean = sampling.sample_prompts(
        params,
        model,
        jax.random.PRNGKey(42),
        specs,
        cond_cont=cond_cont,
        cond_cat=cond_cat,
        pad_len=24,
        sampling_config=cfg,
    )

    real_forward = sampling._forward_logits

    def _adversarial_forward(  # noqa: PLR0917
        p: Mapping[str, Any],
        d: denoiser_lib.ProteinDenoiser,
        tokens: jax.Array,
        seq_mask: jax.Array,
        lengths: jax.Array,
        t: jax.Array,
        cc: jax.Array,
        ccm: jax.Array,
        ccat: jax.Array,
    ) -> jax.Array:
        logits = real_forward(p, d, tokens, seq_mask, lengths, t, cc, ccm, ccat)
        unmasked = tokens != jnp.int32(vocab.MASK_ID)
        # Overwrite every already-unmasked position with extreme adversarial garbage.
        aa_ids = jnp.arange(vocab.NUM_AA, dtype=jnp.int32)[None, None, :]
        sign = jnp.where(((tokens[..., None] + aa_ids) % 2) == 0, -1.0, 1.0)
        garbage = jnp.asarray(sign * 1e6, dtype=jnp.float32)
        return jnp.where(unmasked[..., None], garbage, logits)

    monkeypatch.setattr(sampling, "_forward_logits", _adversarial_forward)
    adversarial = sampling.sample_prompts(
        params,
        model,
        jax.random.PRNGKey(42),
        specs,
        cond_cont=cond_cont,
        cond_cat=cond_cat,
        pad_len=24,
        sampling_config=cfg,
    )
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

    cont, cont_mask, cat = sampling._prepare_conditioning(
        prompts,
        num_cont=6,
        cond_cont=None,
        cond_cont_mask=None,
        cond_cat=np.array([1, 3], dtype=np.int32),
        property_stats=stats,
    )
    assert cont.shape == (2, 6)
    assert np.all(cont_mask[:, 0])
    assert np.all(~cont_mask[:, 1:])
    assert math.isclose(float(cont[0, 0]), math.log(10) - 4.0, rel_tol=1e-5)
    assert math.isclose(float(cont[1, 0]), math.log(14) - 4.0, rel_tol=1e-5)
    assert np.array_equal(cat, np.array([[1, 3], [1, 3]], dtype=np.int32))

    # Explicit cond_cont_mask[:, 0] == False is preserved even when property_stats is given.
    cont_m, mask_m, _ = sampling._prepare_conditioning(
        prompts,
        num_cont=6,
        cond_cont=np.array([9.0, 0.0, 1.5, 0.0, 0.0, 0.0], dtype=np.float32),
        cond_cont_mask=np.array([False, False, True, False, False, False], dtype=bool),
        cond_cat=None,
        property_stats=stats,
    )
    assert np.all(~mask_m[:, 0])
    assert np.all(cont_m[:, 0] == 0.0)
    assert np.all(mask_m[:, 2])
    assert np.allclose(cont_m[:, 2], 1.5)

    out = sampling.sample_prompts(
        params,
        model,
        jax.random.PRNGKey(9),
        prompts,
        property_stats=stats,
        sampling_config=config_lib.SamplingConfig(num_steps=1, cfg_scale=1.0),
    )
    assert out.tokens.shape == (2, 16)
    assert tuple(len(s) for s in out.sequences) == (10, 14)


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
    params: Any = model.init(
        jax.random.PRNGKey(0),
        pb.tokens,
        pb.seq_mask,
        pb.lengths,
        jnp.full((8,), 0.5, dtype=jnp.float32),
        pb.cond_cont,
        pb.cond_cont_mask,
        pb.cond_cat,
    )["params"]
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
