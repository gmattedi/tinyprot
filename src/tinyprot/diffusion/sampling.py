"""Reverse discrete diffusion samplers and classifier-free guidance."""

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from numpy import typing as npt

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import batch as batch_lib
from tinyprot.data import prompts as prompts_lib
from tinyprot.data import properties, vocab
from tinyprot.diffusion import schedule
from tinyprot.model import denoiser as denoiser_lib

_PROB_DENOM_EPS: Final = 1e-8
_REMASK_TIE_JITTER: Final = 1e-6


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SampleOutput:
    """Decoded protein sequences and final padded tokens produced by sampling.

    Attributes:
        tokens: Padded final token ID array for the batch.
        sequences: Decoded canonical amino acid sequences, one per prompt.
    """

    tokens: jt.Int[jt.Array, "batch seq"]
    sequences: tuple[str, ...]


def _forward_logits(  # noqa: PLR0917
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    tokens: jt.Int[jt.Array, "batch seq"],
    seq_mask: jt.Bool[jt.Array, "batch seq"],
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    t: jt.Float[jt.Array, "batch"],  # noqa: F821
    cond_cont: jt.Float[jt.Array, "batch num_cont"],
    cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"],
    cond_cat: jt.Int[jt.Array, "batch 2"],
) -> jt.Float[jt.Array, "batch seq 20"]:
    """Runs one deterministic evaluation forward pass in float32."""
    args = (tokens, seq_mask, lengths, t, cond_cont, cond_cont_mask, cond_cat)
    logits = denoiser.apply({"params": params}, *args, training=False)
    if not isinstance(logits, jax.Array):
        raise TypeError(f"Expected Array logits from denoiser.apply, got {type(logits).__name__}.")
    return jnp.asarray(logits, dtype=jnp.float32)


def _validate_temperature(temperature: float) -> None:
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}.")


def _scale_log_probs(
    raw_log_probs: jt.Float[jt.Array, "batch seq 20"],
    temperature: float,
) -> jt.Float[jt.Array, "batch seq 20"]:
    """Applies softmax temperature scaling to normalized log-probabilities."""
    if temperature == 1.0:
        return raw_log_probs
    return jax.nn.log_softmax(raw_log_probs * jnp.float32(1.0 / temperature), axis=-1)


@jt.typed
def guided_log_probs(  # noqa: PLR0917
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    tokens: jt.Int[jt.Array, "batch seq"],
    seq_mask: jt.Bool[jt.Array, "batch seq"],
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    t: jt.Float[jt.Array, "batch"],  # noqa: F821
    cond_cont: jt.Float[jt.Array, "batch num_cont"],
    cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"],
    cond_cat: jt.Int[jt.Array, "batch 2"],
    *,
    cfg_scale: float = 1.0,
    temperature: float = 1.0,
) -> jt.Float[jt.Array, "batch seq 20"]:
    """Computes temperature-scaled amino-acid log-probabilities with CFG.

    Uses one forward pass when guidance scale is 0.0 or 1.0 and two passes
    otherwise, interpolating unconditional and conditional log-probabilities
    in log space over the 20 canonical amino acids.

    Raises:
        ValueError: If temperature is non-positive or cfg_scale is negative or
            non-finite.
    """
    _validate_temperature(temperature)
    if not math.isfinite(cfg_scale) or cfg_scale < 0.0:
        raise ValueError(f"cfg_scale must be finite and >= 0.0, got {cfg_scale}.")

    base = (params, denoiser, tokens, seq_mask, lengths, t)
    uncond = (jnp.zeros_like(cond_cont), jnp.zeros_like(cond_cont_mask), jnp.zeros_like(cond_cat))
    if cfg_scale == 0.0:
        raw_log_probs = jax.nn.log_softmax(_forward_logits(*base, *uncond), axis=-1)
    else:
        log_p_cond = jax.nn.log_softmax(
            _forward_logits(*base, cond_cont, cond_cont_mask, cond_cat), axis=-1
        )
        if cfg_scale == 1.0:
            raw_log_probs = log_p_cond
        else:
            log_p_uncond = jax.nn.log_softmax(_forward_logits(*base, *uncond), axis=-1)
            guided = log_p_uncond + jnp.float32(cfg_scale) * (log_p_cond - log_p_uncond)
            raw_log_probs = jax.nn.log_softmax(guided, axis=-1)
    return _scale_log_probs(raw_log_probs, temperature)


def _remdm_probs(
    t: jt.Float[jt.Array, ""],
    s: jt.Float[jt.Array, ""],
    noise_config: config_lib.NoiseConfig,
    remask_rate: float,
    *,
    no_remask: bool,
) -> tuple[jt.Float[jt.Array, ""], jt.Float[jt.Array, ""]]:
    """Computes cancellation-free unmask and capped remask probabilities."""
    zero, one, eps = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(_PROB_DENOM_EPS)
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


def _remdm_step(  # noqa: PLR0917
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
    """Executes one ancestral or ReMDM reverse diffusion step."""
    zero = jnp.float32(0.0)
    cat_rng, unmask_rng, remask_rng = jax.random.split(step_rng, 3)
    candidates = jax.random.categorical(cat_rng, log_probs, axis=-1).astype(jnp.int32)
    # Record un-tempered confidence while positions are still masked (supervised under SUBS MDLM).
    cand_conf = jnp.take_along_axis(jnp.exp(raw_log_probs), candidates[..., None], axis=-1)[..., 0]

    is_final = s <= zero
    no_remask = remask_rate == 0.0 or sampler is config_lib.SamplerType.ANCESTRAL
    p_unmask, sigma_t = _remdm_probs(t, s, noise_config, remask_rate, no_remask=no_remask)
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


def _maxprob_conf_step(  # noqa: PLR0917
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
    """Executes one forward-only schedule-aligned max-probability unmasking step."""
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

    # Score positions by un-tempered peak log-probability, independent of sampled candidates.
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


@jt.typed
def sample_tokens(  # noqa: PLR0917
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    rng: jt.Array,
    initial_tokens: jt.Int[jt.Array, "batch seq"],
    clamp_mask: jt.Bool[jt.Array, "batch seq"],
    seq_mask: jt.Bool[jt.Array, "batch seq"],
    residue_mask: jt.Bool[jt.Array, "batch seq"],
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    cond_cont: jt.Float[jt.Array, "batch num_cont"],
    cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"],
    cond_cat: jt.Int[jt.Array, "batch 2"],
    noise_config: config_lib.NoiseConfig = config_lib.DEFAULT_NOISE_CONFIG,
    sampling_config: config_lib.SamplingConfig = config_lib.DEFAULT_SAMPLING_CONFIG,
) -> jt.Int[jt.Array, "batch seq"]:
    """Runs JIT-compatible reverse discrete diffusion sampling.

    Clamped and non-residue positions (motifs, BOS, EOS, PAD) are never
    modified or remasked, and every masked free residue finishes as a canonical
    amino acid. Uses the same conditioning and mask conventions as guided
    log-probability evaluation.

    Raises:
        ValueError: If temperature, guidance scale, or step count is invalid.
    """
    _validate_temperature(sampling_config.temperature)

    batch_size = initial_tokens.shape[0]
    free_mask = (~clamp_mask) & residue_mask
    ts = schedule.sampling_timesteps(sampling_config.num_steps, noise_config)
    effective_remask = (
        0.0
        if sampling_config.sampler is config_lib.SamplerType.ANCESTRAL
        else sampling_config.remask_rate
    )
    init_tokens = jnp.asarray(initial_tokens, dtype=jnp.int32)
    init_conf = jnp.where(init_tokens == vocab.MASK_ID, jnp.float32(0.0), jnp.float32(1.0))

    cond = (cond_cont, cond_cont_mask, cond_cat)

    def body_fn(
        step_idx: jt.Int[jt.Array, ""],
        carry: tuple[jt.Int[jt.Array, "batch seq"], jt.Float[jt.Array, "batch seq"]],
    ) -> tuple[jt.Int[jt.Array, "batch seq"], jt.Float[jt.Array, "batch seq"]]:
        tokens, stored_conf = carry
        t, s = ts[step_idx], ts[step_idx + 1]
        t_batch = jnp.full((batch_size,), t, dtype=jnp.float32)
        inputs = (params, denoiser, tokens, seq_mask, lengths, t_batch, *cond)
        raw_lp = guided_log_probs(*inputs, cfg_scale=sampling_config.cfg_scale, temperature=1.0)
        sampling_lp = _scale_log_probs(raw_lp, sampling_config.temperature)
        step_rng = jax.random.fold_in(rng, step_idx)
        shared = (sampling_lp, raw_lp, free_mask, t, s, noise_config)
        if sampling_config.sampler is config_lib.SamplerType.MAXPROB_CONF:
            next_tokens = _maxprob_conf_step(
                step_rng, tokens, *shared, sampling_config.gumbel_noise_scale
            )
            return next_tokens, stored_conf
        return _remdm_step(
            step_rng,
            tokens,
            stored_conf,
            *shared,
            effective_remask,
            sampler=sampling_config.sampler,
        )

    final_tokens, _ = jax.lax.fori_loop(
        0, sampling_config.num_steps, body_fn, (init_tokens, init_conf)
    )
    return jnp.asarray(final_tokens, dtype=jnp.int32)


def _broadcast_cond_array(
    arr: np.ndarray | jt.Array,
    batch_size: int,
    trailing_dim: int,
    dtype: npt.DTypeLike,
    name: str,
) -> np.ndarray:
    """Validates and broadcasts a conditioning array to batch shape."""
    np_arr = np.asarray(arr, dtype=dtype)
    if np_arr.shape == (trailing_dim,):
        return np.broadcast_to(np_arr[None, :], (batch_size, trailing_dim)).copy()
    if np_arr.shape == (batch_size, trailing_dim):
        return np_arr.copy()
    raise ValueError(
        f"{name} must have shape ({batch_size}, {trailing_dim}) or ({trailing_dim},), "
        f"got {np_arr.shape}."
    )


def _prepare_conditioning(
    prompts: Sequence[prompts_lib.PromptSpec],
    *,
    num_cont: int,
    cond_cont: np.ndarray | jt.Array | None,
    cond_cont_mask: np.ndarray | jt.Array | None,
    cond_cat: np.ndarray | jt.Array | None,
    property_stats: properties.PropertyStats | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds validated conditioning arrays on the host."""
    batch_size = len(prompts)
    if cond_cont is None and cond_cont_mask is not None:
        raise ValueError("cond_cont must be provided when cond_cont_mask is set.")

    if cond_cont is None:
        cont = np.zeros((batch_size, num_cont), dtype=np.float32)
        cont_mask = np.zeros((batch_size, num_cont), dtype=bool)
        if property_stats is not None:
            cont[:, 0] = [math.log(p.seq_len) for p in prompts]
            cont_mask[:, 0] = True
            cont = property_stats.normalize(cont, mask=cont_mask)
    else:
        cont = _broadcast_cond_array(cond_cont, batch_size, num_cont, np.float32, "cond_cont")
        cont_mask = (
            np.ones((batch_size, num_cont), dtype=bool)
            if cond_cont_mask is None
            else _broadcast_cond_array(cond_cont_mask, batch_size, num_cont, bool, "cond_cont_mask")
        )
        cont = np.where(cont_mask, cont, np.float32(0.0))

    cat = (
        np.zeros((batch_size, 2), dtype=np.int32)
        if cond_cat is None
        else _broadcast_cond_array(cond_cat, batch_size, 2, np.int32, "cond_cat")
    )
    return cont, cont_mask, cat


def collate_prompts(
    prompts: Sequence[prompts_lib.PromptSpec],
    pad_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pads prompts into batched token, mask, and length arrays.

    Non-residue positions (BOS, EOS, PAD) are always clamped.

    Raises:
        ValueError: If any prompt has malformed shapes or exceeds the target
            padded length.
    """
    batch_size = len(prompts)
    initial_tokens = np.full((batch_size, pad_len), vocab.PAD_ID, dtype=np.int32)
    clamp_mask = np.ones((batch_size, pad_len), dtype=bool)
    seq_mask = np.zeros((batch_size, pad_len), dtype=bool)
    lengths = np.empty(batch_size, dtype=np.int32)

    for idx, prompt in enumerate(prompts):
        tok = np.asarray(prompt.tokens, dtype=np.int32)
        cmask = np.asarray(prompt.clamp_mask, dtype=bool)
        if tok.ndim != 1 or cmask.shape != tok.shape:
            raise ValueError(
                f"Prompt {idx} must have matching 1D tokens and clamp_mask, "
                f"got {tok.shape} and {cmask.shape}."
            )
        length = int(tok.shape[0])
        if length > pad_len:
            raise ValueError(f"Prompt {idx} token length ({length}) exceeds pad_len ({pad_len}).")
        initial_tokens[idx, :length], clamp_mask[idx, :length] = tok, cmask
        seq_mask[idx, :length], lengths[idx] = True, length

    residue_mask = (
        seq_mask
        & (initial_tokens != vocab.BOS_ID)
        & (initial_tokens != vocab.EOS_ID)
        & (initial_tokens != vocab.PAD_ID)
    )
    return initial_tokens, clamp_mask | (~residue_mask), seq_mask, residue_mask, lengths


def _resolve_pad_len(
    prompts: Sequence[prompts_lib.PromptSpec],
    *,
    buckets: Sequence[int] | None,
    pad_len: int | None,
    max_model_len: int,
) -> int:
    """Validates prompt lengths and resolves the static padding length."""
    prompt_tokens = [np.asarray(p.tokens) for p in prompts]
    if any(tok.ndim != 1 for tok in prompt_tokens):
        raise ValueError("All prompt tokens must be 1D arrays.")
    max_token_len = max(int(tok.shape[0]) for tok in prompt_tokens)
    if pad_len is not None:
        if pad_len < max_token_len:
            raise ValueError(
                f"pad_len ({pad_len}) must be >= longest prompt token length ({max_token_len})."
            )
        resolved = pad_len
    elif buckets is not None:
        resolved = batch_lib.select_bucket(max_token_len, buckets)
    else:
        resolved = max_token_len

    if resolved > max_model_len:
        raise ValueError(
            f"Resolved pad_len ({resolved}) exceeds denoiser max_seq_len ({max_model_len})."
        )
    return resolved


def sample_prompts(
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    rng: jt.Array,
    prompts: Sequence[prompts_lib.PromptSpec],
    *,
    cond_cont: np.ndarray | jt.Array | None = None,
    cond_cont_mask: np.ndarray | jt.Array | None = None,
    cond_cat: np.ndarray | jt.Array | None = None,
    property_stats: properties.PropertyStats | None = None,
    buckets: Sequence[int] | None = None,
    pad_len: int | None = None,
    noise_config: config_lib.NoiseConfig = config_lib.DEFAULT_NOISE_CONFIG,
    sampling_config: config_lib.SamplingConfig = config_lib.DEFAULT_SAMPLING_CONFIG,
) -> SampleOutput:
    """Pads prompts, runs reverse diffusion sampling, and decodes sequences.

    Supports optional per-batch or broadcast conditioning arrays, automatic
    log-length conditioning when continuous targets are omitted and property
    statistics are provided, and mutually exclusive static padding via buckets
    or an explicit padded length.

    Raises:
        ValueError: If prompts are empty, both buckets and padded length are
            specified, or lengths are invalid or exceed the model limit.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty.")
    if buckets is not None and pad_len is not None:
        raise ValueError("Specify at most one of buckets or pad_len.")

    resolved_pad_len = _resolve_pad_len(
        prompts, buckets=buckets, pad_len=pad_len, max_model_len=denoiser.config.trunk.max_seq_len
    )

    init_tok, cmask, smask, rmask, lengths = collate_prompts(prompts, resolved_pad_len)
    cont, cont_mask, cat = _prepare_conditioning(
        prompts,
        num_cont=denoiser.config.featurizer.num_cont_props,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
        property_stats=property_stats,
    )
    arrays = (
        jnp.asarray(init_tok),
        jnp.asarray(cmask),
        jnp.asarray(smask),
        jnp.asarray(rmask),
        jnp.asarray(lengths),
        jnp.asarray(cont),
        jnp.asarray(cont_mask),
        jnp.asarray(cat),
    )
    final_tokens = sample_tokens(
        params, denoiser, rng, *arrays, noise_config=noise_config, sampling_config=sampling_config
    )
    sequences = tuple(vocab.decode_tokens(row) for row in np.asarray(final_tokens))
    return SampleOutput(tokens=final_tokens, sequences=sequences)
