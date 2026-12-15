"""Unit and integration tests for reverse discrete diffusion samplers and CFG."""

from collections.abc import Mapping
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
from tinyprot.model import denoiser as denoiser_lib


def _tiny_denoiser(
    *,
    p_uncond: float = 0.1,
    p_prop_drop: float = 0.3,
) -> denoiser_lib.ProteinDenoiser:
    base = config_lib.tiny_model_config()
    cfg = base.model_copy(
        update={
            "featurizer": base.featurizer.model_copy(
                update={"p_uncond": p_uncond, "p_prop_drop": p_prop_drop}
            )
        }
    )
    return denoiser_lib.ProteinDenoiser(config=cfg)


def _perturb_zero_leaves(
    params: Mapping[str, Any],
    key: jax.Array,
    scale: float = 0.1,
) -> dict[str, Any]:
    leaves, treedef = jax.tree_util.tree_flatten(params)
    keys = jax.random.split(key, len(leaves))
    perturbed = [
        leaf + scale * jax.random.normal(k, leaf.shape, dtype=leaf.dtype)
        if bool(jnp.all(leaf == 0.0))
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    result = jax.tree_util.tree_unflatten(treedef, perturbed)
    assert isinstance(result, Mapping)
    return {str(k): v for k, v in result.items()}


def _init_tiny_params(
    model: denoiser_lib.ProteinDenoiser,
    *,
    pad_len: int = 24,
    seed: int = 0,
    perturb_zeros: bool = True,
) -> Mapping[str, Any]:
    tokens = jnp.full((1, pad_len), vocab.PAD_ID, dtype=jnp.int32)
    tokens = tokens.at[0, 0].set(vocab.BOS_ID).at[0, 1].set(0).at[0, 2].set(vocab.EOS_ID)
    seq_mask = jnp.zeros((1, pad_len), dtype=bool).at[0, :3].set(True)
    lengths = jnp.array([3], dtype=jnp.int32)
    t = jnp.array([0.5], dtype=jnp.float32)
    cond_cont = jnp.zeros((1, model.config.featurizer.num_cont_props), dtype=jnp.float32)
    cond_cont_mask = jnp.ones((1, model.config.featurizer.num_cont_props), dtype=bool)
    cond_cat = jnp.array([[1, 2]], dtype=jnp.int32)
    variables = model.init(
        jax.random.PRNGKey(seed),
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
    )
    params = variables["params"]
    if perturb_zeros:
        return _perturb_zero_leaves(params, jax.random.PRNGKey(seed + 100))
    return params


def test_guided_log_probs_exact_cfg_formula_temperature_and_pass_counts(
    monkeypatch: pytest.MonkeyPatch,
):
    model = _tiny_denoiser()
    params = _init_tiny_params(model, pad_len=12, seed=7)

    tokens = jnp.array(
        [[vocab.BOS_ID, vocab.MASK_ID, 3, vocab.MASK_ID, vocab.EOS_ID, vocab.PAD_ID]]
    )
    seq_mask = jnp.array([[True, True, True, True, True, False]])
    lengths = jnp.array([5], dtype=jnp.int32)
    t = jnp.array([0.6], dtype=jnp.float32)
    cond_cont = jnp.array([[0.8, -0.5, 1.2, 0.3, -0.7, 0.4]], dtype=jnp.float32)
    cond_cont_mask = jnp.array([[True, True, True, False, True, True]], dtype=bool)
    cond_cat = jnp.array([[2, 5]], dtype=jnp.int32)

    raw_cond = model.apply(
        {"params": params},
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
        training=False,
    )
    raw_uncond = model.apply(
        {"params": params},
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=jnp.zeros_like(cond_cont),
        cond_cont_mask=jnp.zeros_like(cond_cont_mask),
        cond_cat=jnp.zeros_like(cond_cat),
        training=False,
    )
    assert isinstance(raw_cond, jax.Array)
    assert isinstance(raw_uncond, jax.Array)
    # Confirm conditional and unconditional logits genuinely differ.
    assert float(jnp.max(jnp.abs(raw_cond - raw_uncond))) > 1e-3

    log_p_cond = jax.nn.log_softmax(raw_cond, axis=-1)
    log_p_uncond = jax.nn.log_softmax(raw_uncond, axis=-1)

    # cfg_scale == 0.0 -> unconditional.
    out_w0 = sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=0.0,
        temperature=1.0,
    )
    assert np.allclose(np.asarray(out_w0), np.asarray(log_p_uncond), atol=1e-5)

    # cfg_scale == 1.0 -> conditional.
    out_w1 = sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=1.0,
        temperature=1.0,
    )
    assert np.allclose(np.asarray(out_w1), np.asarray(log_p_cond), atol=1e-5)

    # cfg_scale == 1.5 with temperature == 0.8 -> exact log-prob interpolation + temperature.
    temperature = 0.8
    cfg_scale = 1.5
    out_guided = sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=cfg_scale,
        temperature=temperature,
    )
    expected = jax.nn.log_softmax(
        (log_p_uncond + cfg_scale * (log_p_cond - log_p_uncond)) / temperature,
        axis=-1,
    )
    assert np.allclose(np.asarray(out_guided), np.asarray(expected), atol=1e-5)
    # Probabilities sum to 1 along AA axis.
    assert np.allclose(np.asarray(jnp.sum(jnp.exp(out_guided), axis=-1)), 1.0, atol=1e-5)

    # Temperature scaling on 1-pass cases sharpens for tau < 1 and flattens for tau > 1.
    out_cold = sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=1.0,
        temperature=0.5,
    )
    out_hot = sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=1.0,
        temperature=2.0,
    )
    assert np.allclose(
        np.asarray(out_cold),
        np.asarray(jax.nn.log_softmax(raw_cond / 0.5, axis=-1)),
        atol=1e-5,
    )
    assert float(jnp.max(jnp.exp(out_cold))) > float(jnp.max(jnp.exp(out_w1)))
    assert float(jnp.max(jnp.exp(out_hot))) < float(jnp.max(jnp.exp(out_w1)))

    # Verify single forward pass for cfg_scale in {0.0, 1.0} and two passes otherwise.
    call_count = 0

    def _counting_forward(  # noqa: PLR0917
        p: Mapping[str, Any],
        d: denoiser_lib.ProteinDenoiser,
        tok: jax.Array,
        sm: jax.Array,
        lens: jax.Array,
        ts: jax.Array,
        cc: jax.Array,
        ccm: jax.Array,
        ccat: jax.Array,
    ) -> jax.Array:
        del p, d, tok, sm, lens, ts, cc
        nonlocal call_count
        call_count += 1
        is_uncond = bool(jnp.all(~ccm)) and bool(jnp.all(ccat == 0))
        return raw_uncond if is_uncond else raw_cond

    monkeypatch.setattr(sampling, "_forward_logits", _counting_forward)

    sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=0.0,
    )
    assert call_count == 1
    call_count = 0
    sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=1.0,
    )
    assert call_count == 1
    call_count = 0
    sampling.guided_log_probs(
        params,
        model,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=1.5,
    )
    assert call_count == 2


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
def test_guided_log_probs_invalid_args(cfg_scale: float, temperature: float, match: str):
    model = _tiny_denoiser()
    params = _init_tiny_params(model, pad_len=8, seed=1)
    tokens = jnp.array([[vocab.BOS_ID, vocab.MASK_ID, vocab.EOS_ID]], dtype=jnp.int32)
    seq_mask = jnp.ones((1, 3), dtype=bool)
    lengths = jnp.array([3], dtype=jnp.int32)
    t = jnp.array([0.5], dtype=jnp.float32)
    cond_cont = jnp.zeros((1, 6), dtype=jnp.float32)
    cond_cont_mask = jnp.zeros((1, 6), dtype=bool)
    cond_cat = jnp.zeros((1, 2), dtype=jnp.int32)

    with pytest.raises(ValueError, match=match):
        sampling.guided_log_probs(
            params,
            model,
            tokens,
            seq_mask,
            lengths,
            t,
            cond_cont,
            cond_cont_mask,
            cond_cat,
            cfg_scale=cfg_scale,
            temperature=temperature,
        )


@pytest.mark.parametrize(
    "sampler_type",
    (config_lib.SamplerType.ANCESTRAL, config_lib.SamplerType.REMDM),
)
@pytest.mark.parametrize(
    "schedule_type",
    (config_lib.ScheduleType.LOG_LINEAR, config_lib.ScheduleType.COSINE),
)
def test_zero_special_or_mask_tokens_in_decoded_sequences(
    sampler_type: config_lib.SamplerType,
    schedule_type: config_lib.ScheduleType,
):
    model = _tiny_denoiser()
    params = _init_tiny_params(model, pad_len=32, seed=11)
    prompts = [
        prompts_lib.de_novo_prompt(20),
        prompts_lib.de_novo_prompt(12),
    ]
    noise_cfg = config_lib.NoiseConfig(schedule=schedule_type)
    sampling_cfg = config_lib.SamplingConfig(
        sampler=sampler_type,
        num_steps=8,
        temperature=1.0,
        cfg_scale=1.5,
        remask_rate=0.25,
    )

    out = sampling.sample_prompts(
        params,
        model,
        jax.random.PRNGKey(42),
        prompts,
        buckets=(32, 64, 128),
        noise_config=noise_cfg,
        sampling_config=sampling_cfg,
    )
    assert out.tokens.shape == (2, 32)
    assert len(out.sequences) == 2

    tokens_np = np.asarray(out.tokens)
    for idx, (prompt, seq) in enumerate(zip(prompts, out.sequences, strict=True)):
        assert len(seq) == prompt.seq_len
        assert vocab.is_canonical_sequence(seq)
        assert "X" not in seq

        row = tokens_np[idx]
        tok_len = prompt.seq_len + 2
        assert row[0] == vocab.BOS_ID
        assert row[tok_len - 1] == vocab.EOS_ID
        assert np.all(row[tok_len:] == vocab.PAD_ID)
        residues = row[1 : tok_len - 1]
        assert np.all((residues >= 0) & (residues < vocab.NUM_AA))


@pytest.mark.parametrize(
    ("sampler_type", "remask_rate"),
    (
        (config_lib.SamplerType.ANCESTRAL, 0.0),
        (config_lib.SamplerType.REMDM, 0.15),
        (config_lib.SamplerType.REMDM, 0.50),
    ),
)
def test_exact_prompt_clamping_preservation_all_modes(
    sampler_type: config_lib.SamplerType,
    remask_rate: float,
):
    model = _tiny_denoiser()
    params = _init_tiny_params(model, pad_len=32, seed=19)

    prompt_specs = [
        prompts_lib.parse_prompt("[20]"),  # De novo
        prompts_lib.parse_prompt("MKTLLV[10]GKLPA"),  # Inpainting
        prompts_lib.parse_prompt("[8]MKTLLV[8]"),  # Outpainting
        prompts_lib.parse_prompt("[5]HE__H[6]E[4]"),  # Motif scaffolding
        prompts_lib.parse_prompt("MKTLLV"),  # Fully clamped edge case
    ]
    sampling_cfg = config_lib.SamplingConfig(
        sampler=sampler_type,
        num_steps=12,
        temperature=0.9,
        cfg_scale=1.5,
        remask_rate=remask_rate,
    )

    out = sampling.sample_prompts(
        params,
        model,
        jax.random.PRNGKey(123),
        prompt_specs,
        pad_len=32,
        noise_config=config_lib.NoiseConfig(),
        sampling_config=sampling_cfg,
    )
    tokens_np = np.asarray(out.tokens)
    for idx, (spec, seq) in enumerate(zip(prompt_specs, out.sequences, strict=True)):
        assert len(seq) == spec.seq_len
        assert vocab.is_canonical_sequence(seq)

        # Every clamped token (motifs, BOS, EOS) must remain 100% verbatim.
        tok_len = spec.tokens.shape[0]
        row = tokens_np[idx, :tok_len]
        assert np.array_equal(row[spec.clamp_mask], spec.tokens[spec.clamp_mask])
        assert np.all(tokens_np[idx, tok_len:] == vocab.PAD_ID)

    # Check exact motif substrings in decoded sequences.
    assert out.sequences[1].startswith("MKTLLV")
    assert out.sequences[1].endswith("GKLPA")
    assert out.sequences[2][8:14] == "MKTLLV"
    assert out.sequences[3][5:7] == "HE"
    assert out.sequences[3][9] == "H"
    assert out.sequences[3][16] == "E"
    assert out.sequences[4] == "MKTLLV"


def test_remdm_step_remasks_lowest_confidence_free_tokens_only():
    # Sequence: [BOS, A(clamped), C(free, high conf), D(free, lowest conf), E(free, mid conf),
    #            MASK(free), EOS, PAD]
    tokens = jnp.array(
        [[vocab.BOS_ID, 0, 1, 2, 3, vocab.MASK_ID, vocab.EOS_ID, vocab.PAD_ID]],
        dtype=jnp.int32,
    )
    free_mask = jnp.array([[False, False, True, True, True, True, False, False]], dtype=bool)

    # Construct log_probs with clear distinct confidences for currently assigned tokens:
    # pos 2 (token 1): very high confidence (~0.90)
    # pos 3 (token 2): very low confidence (~0.01) -> MUST be selected for remasking
    # pos 4 (token 3): medium confidence (~0.50)
    logits = jnp.zeros((1, 8, vocab.NUM_AA), dtype=jnp.float32)
    logits = logits.at[0, 1, 0].set(-10.0)  # Clamped pos with terrible confidence: must NOT remask!
    logits = logits.at[0, 2, 1].set(5.0)
    logits = logits.at[0, 3, 2].set(-5.0)
    logits = logits.at[0, 4, 3].set(3.0)
    log_probs = jax.nn.log_softmax(logits, axis=-1)

    noise_cfg = config_lib.NoiseConfig(schedule=config_lib.ScheduleType.LOG_LINEAR, eps=1e-3)
    # At t=0.5 -> s=0.45, sigma_t=0.4 (3 unmasked free -> floor(0.4 * 3) = 1 token remasked).
    next_tokens = sampling._remdm_step(
        jax.random.PRNGKey(0),
        tokens,
        log_probs,
        free_mask,
        jnp.float32(0.5),
        jnp.float32(0.45),
        noise_cfg,
        remask_rate=0.4,
    )
    next_np = np.asarray(next_tokens)[0]
    # Clamped position 1 and special tokens untouched.
    assert next_np[0] == vocab.BOS_ID
    assert next_np[1] == 0
    assert next_np[6] == vocab.EOS_ID
    assert next_np[7] == vocab.PAD_ID
    # Lowest-confidence free position 3 is remasked; higher-confidence 2 & 4 stay intact.
    assert next_np[2] == 1
    assert next_np[3] == vocab.MASK_ID
    assert next_np[4] == 3

    # On the final step (s == 0.0), zero remasking occurs and all masked free positions unmask.
    final_tokens = sampling._remdm_step(
        jax.random.PRNGKey(1),
        next_tokens,
        log_probs,
        free_mask,
        jnp.float32(0.1),
        jnp.float32(0.0),
        noise_cfg,
        remask_rate=0.5,
    )
    final_np = np.asarray(final_tokens)[0]
    assert np.all(final_np[1:6] != vocab.MASK_ID)
    assert np.all((final_np[1:6] >= 0) & (final_np[1:6] < vocab.NUM_AA))
    assert final_np[1] == 0


@pytest.mark.parametrize(
    "sampler_type",
    (config_lib.SamplerType.ANCESTRAL, config_lib.SamplerType.REMDM),
)
def test_jit_determinism_and_stochastic_diversity(sampler_type: config_lib.SamplerType):
    model = _tiny_denoiser()
    params = _init_tiny_params(model, pad_len=20, seed=31)
    prompt = prompts_lib.de_novo_prompt(16)
    pad_len = 20

    initial_tokens = np.full((2, pad_len), vocab.PAD_ID, dtype=np.int32)
    initial_tokens[:, : prompt.tokens.shape[0]] = prompt.tokens
    clamp_mask = np.ones((2, pad_len), dtype=bool)
    clamp_mask[:, : prompt.clamp_mask.shape[0]] = prompt.clamp_mask
    seq_mask = np.zeros((2, pad_len), dtype=bool)
    seq_mask[:, : prompt.tokens.shape[0]] = True
    residue_mask = (
        seq_mask
        & (initial_tokens != vocab.BOS_ID)
        & (initial_tokens != vocab.EOS_ID)
        & (initial_tokens != vocab.PAD_ID)
    )
    lengths = jnp.array([18, 18], dtype=jnp.int32)
    cond_cont = jnp.zeros((2, 6), dtype=jnp.float32)
    cond_cont_mask = jnp.zeros((2, 6), dtype=bool)
    cond_cat = jnp.zeros((2, 2), dtype=jnp.int32)

    noise_cfg = config_lib.NoiseConfig()
    sampling_cfg = config_lib.SamplingConfig(
        sampler=sampler_type,
        num_steps=6,
        temperature=1.0,
        cfg_scale=0.0,
        remask_rate=0.2,
    )

    jitted = jax.jit(
        sampling.sample_tokens,
        static_argnames=("denoiser", "noise_config", "sampling_config"),
    )

    eager_out = sampling.sample_tokens(
        params,
        model,
        jax.random.PRNGKey(77),
        jnp.asarray(initial_tokens),
        jnp.asarray(clamp_mask),
        jnp.asarray(seq_mask),
        jnp.asarray(residue_mask),
        lengths,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        noise_cfg,
        sampling_cfg,
    )
    jit_out_1 = jitted(
        params,
        model,
        jax.random.PRNGKey(77),
        jnp.asarray(initial_tokens),
        jnp.asarray(clamp_mask),
        jnp.asarray(seq_mask),
        jnp.asarray(residue_mask),
        lengths,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        noise_cfg,
        sampling_cfg,
    )
    jit_out_2 = jitted(
        params,
        model,
        jax.random.PRNGKey(77),
        jnp.asarray(initial_tokens),
        jnp.asarray(clamp_mask),
        jnp.asarray(seq_mask),
        jnp.asarray(residue_mask),
        lengths,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        noise_cfg,
        sampling_cfg,
    )
    diff_key_out = jitted(
        params,
        model,
        jax.random.PRNGKey(78),
        jnp.asarray(initial_tokens),
        jnp.asarray(clamp_mask),
        jnp.asarray(seq_mask),
        jnp.asarray(residue_mask),
        lengths,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        noise_cfg,
        sampling_cfg,
    )

    assert np.array_equal(np.asarray(eager_out), np.asarray(jit_out_1))
    assert np.array_equal(np.asarray(jit_out_1), np.asarray(jit_out_2))
    assert not np.array_equal(np.asarray(jit_out_1), np.asarray(diff_key_out))


def test_sample_prompts_conditioning_and_validation():
    model = _tiny_denoiser()
    params = _init_tiny_params(model, pad_len=24, seed=55)
    stats = properties.PropertyStats(
        mean=(4.0, 0.0, 0.0, 7.0, 0.1, 0.2),
        std=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    prompts = [prompts_lib.de_novo_prompt(10), prompts_lib.de_novo_prompt(14)]

    # Auto-fill log_length when property_stats is passed and cond_cont is None.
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
    cont_masked, mask_explicit, _ = sampling._prepare_conditioning(
        prompts,
        num_cont=6,
        cond_cont=np.array([9.0, 0.0, 1.5, 0.0, 0.0, 0.0], dtype=np.float32),
        cond_cont_mask=np.array([False, False, True, False, False, False], dtype=bool),
        cond_cat=None,
        property_stats=stats,
    )
    assert np.all(~mask_explicit[:, 0])
    assert np.all(cont_masked[:, 0] == 0.0)
    assert np.all(mask_explicit[:, 2])
    assert np.allclose(cont_masked[:, 2], 1.5)

    # 1-step sampling with default exact-fit padding (neither buckets nor pad_len).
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

    with pytest.raises(ValueError, match="non-empty"):
        sampling.sample_prompts(params, model, jax.random.PRNGKey(0), [])
    with pytest.raises(ValueError, match="at most one"):
        sampling.sample_prompts(
            params, model, jax.random.PRNGKey(0), prompts, buckets=(32,), pad_len=32
        )
    with pytest.raises(ValueError, match="max_seq_len"):
        sampling.sample_prompts(params, model, jax.random.PRNGKey(0), prompts, pad_len=256)
    with pytest.raises(ValueError, match="cond_cont must be provided"):
        sampling.sample_prompts(
            params,
            model,
            jax.random.PRNGKey(0),
            prompts,
            cond_cont_mask=np.ones((2, 6), dtype=bool),
        )


def test_single_batch_overfitting_integration_recovers_memorized_sequence():
    target_seq = "MKTLLVAGKDFHPRWY"
    assert len(target_seq) == 16
    target_tokens = vocab.encode_sequence(target_seq)

    model = _tiny_denoiser(p_uncond=0.0, p_prop_drop=0.0)
    noise_cfg = config_lib.NoiseConfig(schedule=config_lib.ScheduleType.LOG_LINEAR)
    mask_cfg = config_lib.MaskingConfig(p_active_region=0.0)

    # Replicate the single sequence into a small batch so stratified t covers [t_min, 1.0].
    examples = [
        batch_lib.ProteinExample(
            tokens=target_tokens,
            cond_cont=np.zeros(6, dtype=np.float32),
            cond_cont_mask=np.zeros(6, dtype=bool),
            cond_cat=np.zeros(2, dtype=np.int32),
        )
        for _ in range(8)
    ]
    protein_batch = batch_lib.collate_examples(examples, pad_len=20)

    init_vars = model.init(
        jax.random.PRNGKey(0),
        tokens=protein_batch.tokens,
        seq_mask=protein_batch.seq_mask,
        lengths=protein_batch.lengths,
        t=jnp.full((8,), 0.5, dtype=jnp.float32),
        cond_cont=protein_batch.cond_cont,
        cond_cont_mask=protein_batch.cond_cont_mask,
        cond_cat=protein_batch.cond_cat,
    )
    params = init_vars["params"]
    optimizer = optax.adamw(learning_rate=3e-3, weight_decay=0.0)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(
        p: optax.Params,
        state: optax.OptState,
        step_rng: jax.Array,
    ) -> tuple[optax.Params, optax.OptState, jax.Array]:
        corrupted = masking.corrupt_batch(
            step_rng,
            protein_batch,
            noise_cfg,
            mask_cfg,
            use_active_region=False,
        )

        def loss_fn(cur_params: optax.Params) -> jax.Array:
            assert isinstance(cur_params, Mapping)
            logits = denoiser_lib.forward_batch(
                model,
                {"params": cur_params},
                protein_batch,
                corrupted.t,
                tokens=corrupted.noisy_tokens,
                training=False,
            )
            return losses.mdlm_nelbo_loss(
                logits,
                protein_batch.tokens,
                corrupted.masked_positions,
                corrupted.active_mask,
                corrupted.t,
                noise_cfg,
                clip_weight=True,
            ).total_loss

        loss_val, grads = jax.value_and_grad(loss_fn)(p)
        updates, next_state = optimizer.update(grads, state, p)
        next_params = optax.apply_updates(p, updates)
        return next_params, next_state, jnp.asarray(loss_val, dtype=jnp.float32)

    loss_history: list[float] = []
    for step in range(45):
        params, opt_state, loss_val = train_step(params, opt_state, jax.random.PRNGKey(step + 1))
        loss_history.append(float(loss_val))
    assert isinstance(params, Mapping)

    initial_loss = float(np.mean(loss_history[:3]))
    final_loss = float(np.mean(loss_history[-3:]))
    assert final_loss < 0.25 * initial_loss

    prompt = prompts_lib.de_novo_prompt(len(target_seq))
    for sampler_type in (config_lib.SamplerType.ANCESTRAL, config_lib.SamplerType.REMDM):
        out = sampling.sample_prompts(
            params,
            model,
            jax.random.PRNGKey(999),
            [prompt],
            pad_len=20,
            noise_config=noise_cfg,
            sampling_config=config_lib.SamplingConfig(
                sampler=sampler_type,
                num_steps=16,
                temperature=0.5,
                cfg_scale=1.0,
                remask_rate=0.15,
            ),
        )
        sampled_seq = out.sequences[0]
        assert len(sampled_seq) == len(target_seq)
        assert vocab.is_canonical_sequence(sampled_seq)
        accuracy = sum(a == b for a, b in zip(sampled_seq, target_seq, strict=True)) / len(
            target_seq
        )
        assert accuracy >= 0.85, (
            f"Expected >= 0.85 recovery for {sampler_type}, got {accuracy:.2f} "
            f"(sampled={sampled_seq!r}, target={target_seq!r}, "
            f"loss {initial_loss:.2f} -> {final_loss:.2f})."
        )
