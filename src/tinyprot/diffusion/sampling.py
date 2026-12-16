"""Reverse discrete diffusion samplers (Ancestral MDLM, ReMDM-conf, ReMDM-cap) and CFG."""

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

_PROB_DENOM_EPS: Final[float] = 1e-8
_REMASK_TIE_JITTER: Final[float] = 1e-6


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SampleOutput:
    """Decoded protein sequences and final padded tokens produced by sampling.

    Attributes:
        tokens: Padded final token ID array of shape ``(batch, pad_len)``.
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
    """Runs one deterministic eval forward pass through ``denoiser`` in float32."""
    logits = denoiser.apply(
        {"params": params},
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        training=False,
    )
    if not isinstance(logits, jax.Array):
        raise TypeError(f"Expected Array logits from denoiser.apply, got {type(logits).__name__}.")
    return jnp.asarray(logits, dtype=jnp.float32)


def _scale_log_probs(
    raw_log_probs: jt.Float[jt.Array, "batch seq 20"],
    temperature: float,
) -> jt.Float[jt.Array, "batch seq 20"]:
    """Applies validated softmax temperature ``temperature > 0`` to normalized log-probs."""
    if temperature == 1.0:
        return raw_log_probs
    return jax.nn.log_softmax(raw_log_probs * jnp.float32(1.0 / temperature), axis=-1)


def _guided_raw_log_probs(  # noqa: PLR0917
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
) -> jt.Float[jt.Array, "batch seq 20"]:
    """Computes un-tempered (T=1.0) 20-AA log-probabilities with log-space CFG."""
    if not math.isfinite(cfg_scale) or cfg_scale < 0.0:
        raise ValueError(f"cfg_scale must be finite and >= 0.0, got {cfg_scale}.")

    def _run_uncond() -> jt.Float[jt.Array, "batch seq 20"]:
        zc, zm, zcat = (
            jnp.zeros_like(cond_cont),
            jnp.zeros_like(cond_cont_mask),
            jnp.zeros_like(cond_cat),
        )
        return _forward_logits(params, denoiser, tokens, seq_mask, lengths, t, zc, zm, zcat)

    if cfg_scale == 0.0:
        return jax.nn.log_softmax(_run_uncond(), axis=-1)

    logits_cond = _forward_logits(
        params, denoiser, tokens, seq_mask, lengths, t, cond_cont, cond_cont_mask, cond_cat
    )
    if cfg_scale == 1.0:
        return jax.nn.log_softmax(logits_cond, axis=-1)

    log_p_cond = jax.nn.log_softmax(logits_cond, axis=-1)
    log_p_uncond = jax.nn.log_softmax(_run_uncond(), axis=-1)
    guided = log_p_uncond + jnp.float32(cfg_scale) * (log_p_cond - log_p_uncond)
    return jax.nn.log_softmax(guided, axis=-1)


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
    """Computes temperature-scaled 20-AA log-probabilities with log-space CFG.

    Uses 1 pass for ``cfg_scale`` in ``{0.0, 1.0}`` and 2 passes otherwise:
    ``log_p_uncond + cfg_scale * (log_p_cond - log_p_uncond)``.

    Args:
        params: Flax ``"params"`` PyTree for ``denoiser``.
        denoiser: Configured ``ProteinDenoiser`` module.
        tokens: Token IDs ``(batch, seq)``.
        seq_mask: Valid-token mask ``(batch, seq)`` (``False`` on ``[PAD]``).
        lengths: Unpadded token lengths including ``[BOS]``/``[EOS]``.
        t: Per-example diffusion noise level in ``[0, 1]``.
        cond_cont: Z-scored continuous property targets.
        cond_cont_mask: Observation mask for ``cond_cont``.
        cond_cat: Categorical targets ``[superkingdom_id, fold_family_id]``.
        cfg_scale: Non-negative CFG guidance weight.
        temperature: Strictly positive softmax sampling temperature.

    Raises:
        ValueError: If ``temperature <= 0`` or ``cfg_scale < 0`` (or non-finite).
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}.")
    raw_log_probs = _guided_raw_log_probs(
        params,
        denoiser,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
        cfg_scale=cfg_scale,
    )
    return _scale_log_probs(raw_log_probs, temperature)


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
    """Executes one ancestral, ReMDM-conf, or ReMDM-cap reverse step ``t -> s``."""
    zero, one, eps = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(_PROB_DENOM_EPS)
    cat_rng, unmask_rng, remask_rng = jax.random.split(step_rng, 3)
    candidates = jax.random.categorical(cat_rng, log_probs, axis=-1).astype(jnp.int32)
    # Record un-tempered confidence while positions are still masked (supervised under SUBS MDLM).
    cand_conf = jnp.take_along_axis(jnp.exp(raw_log_probs), candidates[..., None], axis=-1)[..., 0]

    alpha_t, alpha_s = schedule.alpha(t, noise_config), schedule.alpha(s, noise_config)
    mask_p_t = jnp.maximum(schedule.mask_prob(t, noise_config), eps)
    is_final = s <= zero
    no_remask = remask_rate == 0.0 or sampler is config_lib.SamplerType.ANCESTRAL
    # Cap remasking by (1 - alpha_s) / alpha_t so marginal unmasked fraction tracks alpha(s).
    capped = jnp.minimum(
        jnp.float32(remask_rate), schedule.mask_prob(s, noise_config) / jnp.maximum(alpha_t, eps)
    )
    sigma_t = zero if no_remask else jnp.where(is_final, zero, capped)

    p_unmask = jnp.where(
        is_final, one, jnp.clip((alpha_s - alpha_t + sigma_t * alpha_t) / mask_p_t, zero, one)
    )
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
        # Rank already-unmasked tokens strictly by stored_conf (never reading unmasked logits).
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
    """Runs JIT-compatible reverse discrete diffusion sampling from ``initial_tokens``.

    Clamped and non-residue positions (motifs, ``[BOS]``, ``[EOS]``, ``[PAD]``) are
    never modified or remasked; every masked free residue finishes in ``0..19``.
    See ``guided_log_probs`` for conditioning and mask tensor conventions.

    Raises:
        ValueError: If ``sampler``, ``temperature``, or ``cfg_scale`` is invalid.
    """
    if sampling_config.sampler not in tuple(config_lib.SamplerType):
        raise ValueError(f"Unsupported sampler type: {sampling_config.sampler!r}.")
    if not math.isfinite(sampling_config.temperature) or sampling_config.temperature <= 0.0:
        raise ValueError(
            f"temperature must be finite and > 0.0, got {sampling_config.temperature}."
        )

    batch_size = initial_tokens.shape[0]
    free_mask = (~clamp_mask) & residue_mask
    ts = schedule.sampling_timesteps(sampling_config.num_steps, noise_config)
    is_ancestral = sampling_config.sampler is config_lib.SamplerType.ANCESTRAL
    effective_remask = 0.0 if is_ancestral else sampling_config.remask_rate
    init_tokens = jnp.asarray(initial_tokens, dtype=jnp.int32)
    init_conf = jnp.where(init_tokens == vocab.MASK_ID, jnp.float32(0.0), jnp.float32(1.0))

    def body_fn(
        step_idx: jt.Int[jt.Array, ""],
        carry: tuple[jt.Int[jt.Array, "batch seq"], jt.Float[jt.Array, "batch seq"]],
    ) -> tuple[jt.Int[jt.Array, "batch seq"], jt.Float[jt.Array, "batch seq"]]:
        tokens, stored_conf = carry
        t, s = ts[step_idx], ts[step_idx + 1]
        t_batch = jnp.full((batch_size,), t, dtype=jnp.float32)
        raw_log_probs = _guided_raw_log_probs(
            params,
            denoiser,
            tokens,
            seq_mask,
            lengths,
            t_batch,
            cond_cont,
            cond_cont_mask,
            cond_cat,
            cfg_scale=sampling_config.cfg_scale,
        )
        sampling_log_probs = _scale_log_probs(raw_log_probs, sampling_config.temperature)
        return _remdm_step(
            jax.random.fold_in(rng, step_idx),
            tokens,
            stored_conf,
            sampling_log_probs,
            raw_log_probs,
            free_mask,
            t,
            s,
            noise_config,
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
    """Validates and optionally broadcasts a 1D or 2D conditioning array to ``(B, D)``."""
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
    """Builds validated ``(cond_cont, cond_cont_mask, cond_cat)`` host arrays."""
    batch_size = len(prompts)
    if cond_cont is None and cond_cont_mask is not None:
        raise ValueError("cond_cont must be provided when cond_cont_mask is set.")

    if cond_cont is None:
        cont = np.zeros((batch_size, num_cont), dtype=np.float32)
        cont_mask = np.zeros((batch_size, num_cont), dtype=bool)
        if property_stats is not None:
            if num_cont != properties.NUM_CONT_PROPERTIES:
                raise ValueError(
                    f"property_stats expects {properties.NUM_CONT_PROPERTIES} continuous "
                    f"properties, got model num_cont_props={num_cont}."
                )
            log_lengths = np.array([math.log(p.seq_len) for p in prompts], dtype=np.float32)
            cont[:, 0] = (log_lengths - np.float32(property_stats.mean[0])) / np.float32(
                property_stats.std[0]
            )
            cont_mask[:, 0] = True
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
    """Pads ``prompts`` into ``(tokens, clamp_mask, seq_mask, residue_mask, lengths)``.

    Non-residue positions (``[BOS]``, ``[EOS]``, ``[PAD]``) are always clamped.

    Raises:
        ValueError: If any prompt has malformed shapes or exceeds ``pad_len``.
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
        initial_tokens[idx, :length] = tok
        clamp_mask[idx, :length] = cmask
        seq_mask[idx, :length] = True
        lengths[idx] = length

    residue_mask = (
        seq_mask
        & (initial_tokens != vocab.BOS_ID)
        & (initial_tokens != vocab.EOS_ID)
        & (initial_tokens != vocab.PAD_ID)
    )
    return initial_tokens, clamp_mask | (~residue_mask), seq_mask, residue_mask, lengths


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
    """Pads ``prompts``, runs reverse diffusion sampling, and decodes AA sequences.

    Supports optional ``(B, D)`` or ``(D,)`` conditioning arrays, ``property_stats``
    for automatic ``log_length`` fill when ``cond_cont`` is ``None``, and mutually
    exclusive static padding via ``buckets`` or ``pad_len``.

    Raises:
        ValueError: If ``prompts`` is empty, both ``buckets`` and ``pad_len`` are set,
            or prompt/padding lengths are invalid or exceed ``trunk.max_seq_len``.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty.")
    if buckets is not None and pad_len is not None:
        raise ValueError("Specify at most one of buckets or pad_len.")

    if any(np.asarray(p.tokens).ndim != 1 for p in prompts):
        raise ValueError("All prompt tokens must be 1D arrays.")
    max_token_len = max(int(np.asarray(p.tokens).shape[0]) for p in prompts)
    if pad_len is not None and pad_len < max_token_len:
        raise ValueError(
            f"pad_len ({pad_len}) must be >= longest prompt token length ({max_token_len})."
        )
    if pad_len is not None:
        resolved_pad_len = pad_len
    elif buckets is not None:
        resolved_pad_len = batch_lib.select_bucket(max_token_len, buckets)
    else:
        resolved_pad_len = max_token_len

    max_model_len = denoiser.config.trunk.max_seq_len
    if resolved_pad_len > max_model_len:
        raise ValueError(
            f"Resolved pad_len ({resolved_pad_len}) exceeds denoiser max_seq_len ({max_model_len})."
        )

    initial_tokens, clamp_mask, seq_mask, residue_mask, lengths = collate_prompts(
        prompts, resolved_pad_len
    )
    cont, cont_mask, cat = _prepare_conditioning(
        prompts,
        num_cont=denoiser.config.featurizer.num_cont_props,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
        property_stats=property_stats,
    )

    final_tokens = sample_tokens(
        params,
        denoiser,
        rng,
        jnp.asarray(initial_tokens),
        jnp.asarray(clamp_mask),
        jnp.asarray(seq_mask),
        jnp.asarray(residue_mask),
        jnp.asarray(lengths),
        jnp.asarray(cont),
        jnp.asarray(cont_mask),
        jnp.asarray(cat),
        noise_config=noise_config,
        sampling_config=sampling_config,
    )
    sequences = tuple(vocab.decode_tokens(row) for row in np.asarray(final_tokens))
    return SampleOutput(tokens=final_tokens, sequences=sequences)
