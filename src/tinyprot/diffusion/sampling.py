"""Reverse discrete diffusion samplers (Ancestral MDLM, Confidence-Guided ReMDM) and CFG."""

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
        tokens=tokens,
        seq_mask=seq_mask,
        lengths=lengths,
        t=t,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
        training=False,
    )
    if not isinstance(logits, jax.Array):
        raise TypeError(f"Expected Array logits from denoiser.apply, got {type(logits).__name__}.")
    return jnp.asarray(logits, dtype=jnp.float32)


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
    """Computes temperature-scaled log-probabilities with log-space CFG.

    Uses the standard classifier-free guidance scale convention:
      - ``cfg_scale == 0.0``: single unconditional forward pass.
      - ``cfg_scale == 1.0``: single conditional forward pass.
      - Otherwise: two forward passes combined in normalized log-probability space:
        ``log_p_uncond + cfg_scale * (log_p_cond - log_p_uncond)``.

    Args:
        params: Flax parameter PyTree for ``denoiser`` (the ``"params"`` collection).
        denoiser: Configured ``ProteinDenoiser`` module.
        tokens: Current token IDs of shape ``(batch, seq)``.
        seq_mask: ``True`` on valid tokens, ``False`` on ``[PAD]``.
        lengths: Unpadded token length per example including ``[BOS]``/``[EOS]``.
        t: Per-example continuous diffusion noise level in ``[0, 1]``.
        cond_cont: Z-scored continuous property targets.
        cond_cont_mask: ``True`` for observed continuous properties.
        cond_cat: Categorical targets ``[superkingdom_id, fold_family_id]``.
        cfg_scale: Non-negative classifier-free guidance weight.
        temperature: Strictly positive softmax sampling temperature.

    Returns:
        Normalized ``float32`` log-probabilities over the 20 canonical amino acids.

    Raises:
        ValueError: If ``temperature <= 0`` or ``cfg_scale < 0`` (or non-finite).
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}.")
    if not math.isfinite(cfg_scale) or cfg_scale < 0.0:
        raise ValueError(f"cfg_scale must be finite and >= 0.0, got {cfg_scale}.")

    inv_temp = jnp.float32(1.0 / temperature)

    def forward_uncond() -> jt.Float[jt.Array, "batch seq 20"]:
        return _forward_logits(
            params,
            denoiser,
            tokens,
            seq_mask,
            lengths,
            t,
            jnp.zeros_like(cond_cont),
            jnp.zeros_like(cond_cont_mask),
            jnp.zeros_like(cond_cat),
        )

    if cfg_scale == 0.0:
        return jax.nn.log_softmax(forward_uncond() * inv_temp, axis=-1)

    logits_cond = _forward_logits(
        params,
        denoiser,
        tokens,
        seq_mask,
        lengths,
        t,
        cond_cont,
        cond_cont_mask,
        cond_cat,
    )
    if cfg_scale == 1.0:
        return jax.nn.log_softmax(logits_cond * inv_temp, axis=-1)

    log_p_cond = jax.nn.log_softmax(logits_cond, axis=-1)
    log_p_uncond = jax.nn.log_softmax(forward_uncond(), axis=-1)
    guided = log_p_uncond + jnp.float32(cfg_scale) * (log_p_cond - log_p_uncond)
    return jax.nn.log_softmax(guided * inv_temp, axis=-1)


def _ancestral_step(  # noqa: PLR0917
    step_rng: jt.Array,
    tokens: jt.Int[jt.Array, "batch seq"],
    log_probs: jt.Float[jt.Array, "batch seq 20"],
    free_mask: jt.Bool[jt.Array, "batch seq"],
    t: jt.Float[jt.Array, ""],
    s: jt.Float[jt.Array, ""],
    noise_config: config_lib.NoiseConfig,
) -> jt.Int[jt.Array, "batch seq"]:
    """Executes one ancestral absorbing-state MDLM reverse step ``t -> s``."""
    cat_rng, unmask_rng = jax.random.split(step_rng)
    candidates = jax.random.categorical(cat_rng, log_probs, axis=-1).astype(jnp.int32)

    alpha_t = schedule.alpha(t, noise_config)
    alpha_s = schedule.alpha(s, noise_config)
    mask_p_t = schedule.mask_prob(t, noise_config)

    is_final = s <= jnp.float32(0.0)
    p_unmask = jnp.where(
        is_final,
        jnp.float32(1.0),
        jnp.clip(
            (alpha_s - alpha_t) / jnp.maximum(mask_p_t, jnp.float32(_PROB_DENOM_EPS)),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
    )

    u = jax.random.uniform(unmask_rng, shape=tokens.shape, dtype=jnp.float32)
    should_unmask = (tokens == jnp.int32(vocab.MASK_ID)) & free_mask & (is_final | (u < p_unmask))
    return jnp.where(should_unmask, candidates, tokens)


def _remdm_step(  # noqa: PLR0917
    step_rng: jt.Array,
    tokens: jt.Int[jt.Array, "batch seq"],
    log_probs: jt.Float[jt.Array, "batch seq 20"],
    free_mask: jt.Bool[jt.Array, "batch seq"],
    t: jt.Float[jt.Array, ""],
    s: jt.Float[jt.Array, ""],
    noise_config: config_lib.NoiseConfig,
    remask_rate: float,
) -> jt.Int[jt.Array, "batch seq"]:
    """Executes one confidence-guided ReMDM reverse step ``t -> s``."""
    cat_rng, unmask_rng, jitter_rng = jax.random.split(step_rng, 3)
    candidates = jax.random.categorical(cat_rng, log_probs, axis=-1).astype(jnp.int32)

    alpha_t = schedule.alpha(t, noise_config)
    alpha_s = schedule.alpha(s, noise_config)
    mask_p_t = schedule.mask_prob(t, noise_config)
    mask_p_s = schedule.mask_prob(s, noise_config)

    # Cap remasking rate by (1 - alpha_s) / alpha_t so the marginal unmasked
    # fraction tracks alpha(s) and remasking smoothly anneals to 0 at s == 0.
    is_final = s <= jnp.float32(0.0)
    sigma_t = jnp.where(
        is_final,
        jnp.float32(0.0),
        jnp.minimum(
            jnp.float32(remask_rate),
            mask_p_s / jnp.maximum(alpha_t, jnp.float32(_PROB_DENOM_EPS)),
        ),
    )
    p_unmask = jnp.where(
        is_final,
        jnp.float32(1.0),
        jnp.clip(
            (alpha_s - alpha_t + sigma_t * alpha_t)
            / jnp.maximum(mask_p_t, jnp.float32(_PROB_DENOM_EPS)),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
    )

    u = jax.random.uniform(unmask_rng, shape=tokens.shape, dtype=jnp.float32)
    is_masked = tokens == jnp.int32(vocab.MASK_ID)
    should_unmask = is_masked & free_mask & (is_final | (u < p_unmask))
    next_tokens = jnp.where(should_unmask, candidates, tokens)

    if remask_rate == 0.0:
        return next_tokens

    unmasked_free = (~is_masked) & free_mask
    safe_tokens = jnp.clip(tokens, jnp.int32(0), jnp.int32(vocab.NUM_AA - 1))
    probs = jnp.exp(log_probs)
    token_conf = jnp.take_along_axis(probs, safe_tokens[..., None], axis=-1)[..., 0]
    jitter = jnp.float32(_REMASK_TIE_JITTER) * jax.random.uniform(
        jitter_rng, shape=tokens.shape, dtype=jnp.float32
    )
    scores = jnp.where(unmasked_free, token_conf + jitter, jnp.float32(jnp.inf))

    order = jnp.argsort(scores, axis=-1)
    ranks = jnp.argsort(order, axis=-1)
    num_unmasked = jnp.sum(unmasked_free, axis=-1)
    k_remask = jnp.floor(sigma_t * num_unmasked.astype(jnp.float32)).astype(jnp.int32)
    should_remask = unmasked_free & (ranks < k_remask[:, None]) & (~is_final)

    return jnp.where(should_remask, jnp.int32(vocab.MASK_ID), next_tokens)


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

    Positions where ``clamp_mask`` is ``True`` or ``residue_mask`` is ``False``
    (fixed motif residues, ``[BOS]``, ``[EOS]``, ``[PAD]``) are never modified or
    remasked. Every masked free residue position is guaranteed to hold a canonical
    amino acid token ID in ``0..19`` upon completion.

    Args:
        params: Flax parameter PyTree for ``denoiser`` (the ``"params"`` collection).
        denoiser: Configured ``ProteinDenoiser`` module.
        rng: JAX PRNG key.
        initial_tokens: Initial padded token array ``[BOS] + residues/MASK + [EOS] + [PAD]...``.
        clamp_mask: ``True`` on clamped motif residues and special tokens; ``False``
            on positions to generate.
        seq_mask: ``True`` on ``[BOS]..[EOS]``, ``False`` on ``[PAD]``.
        residue_mask: ``True`` on canonical residue positions, ``False`` on
            ``[BOS]``, ``[EOS]``, and ``[PAD]``.
        lengths: Unpadded token lengths including ``[BOS]`` and ``[EOS]``.
        cond_cont: Z-scored continuous property targets.
        cond_cont_mask: ``True`` for observed continuous properties.
        cond_cat: Categorical targets ``[superkingdom_id, fold_family_id]``.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Sampler type, step count, temperature, CFG, and remask rate.

    Returns:
        Final sampled ``int32`` token array of shape ``(batch, seq)``.

    Raises:
        ValueError: If ``sampling_config.sampler`` is unsupported.
    """
    if sampling_config.sampler not in (
        config_lib.SamplerType.ANCESTRAL,
        config_lib.SamplerType.REMDM,
    ):
        raise ValueError(f"Unsupported sampler type: {sampling_config.sampler!r}.")

    batch_size = initial_tokens.shape[0]
    free_mask = (~clamp_mask) & residue_mask
    ts = schedule.sampling_timesteps(sampling_config.num_steps, noise_config)

    def body_fn(
        step_idx: jt.Int[jt.Array, ""],
        tokens: jt.Int[jt.Array, "batch seq"],
    ) -> jt.Int[jt.Array, "batch seq"]:
        t = ts[step_idx]
        s = ts[step_idx + 1]
        t_batch = jnp.full((batch_size,), t, dtype=jnp.float32)
        log_probs = guided_log_probs(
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
            temperature=sampling_config.temperature,
        )
        step_rng = jax.random.fold_in(rng, step_idx)
        if sampling_config.sampler is config_lib.SamplerType.ANCESTRAL:
            return _ancestral_step(step_rng, tokens, log_probs, free_mask, t, s, noise_config)
        return _remdm_step(
            step_rng,
            tokens,
            log_probs,
            free_mask,
            t,
            s,
            noise_config,
            sampling_config.remask_rate,
        )

    final_tokens = jax.lax.fori_loop(
        0,
        sampling_config.num_steps,
        body_fn,
        jnp.asarray(initial_tokens, dtype=jnp.int32),
    )
    return jnp.asarray(final_tokens, dtype=jnp.int32)


def _broadcast_cond_array(
    arr: np.ndarray | jt.Array,
    *,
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
        cont = _broadcast_cond_array(
            cond_cont,
            batch_size=batch_size,
            trailing_dim=num_cont,
            dtype=np.float32,
            name="cond_cont",
        )
        if cond_cont_mask is None:
            cont_mask = np.ones((batch_size, num_cont), dtype=bool)
        else:
            cont_mask = _broadcast_cond_array(
                cond_cont_mask,
                batch_size=batch_size,
                trailing_dim=num_cont,
                dtype=bool,
                name="cond_cont_mask",
            )
        cont = np.where(cont_mask, cont, np.float32(0.0))

    if cond_cat is None:
        cat = np.zeros((batch_size, 2), dtype=np.int32)
    else:
        cat = _broadcast_cond_array(
            cond_cat,
            batch_size=batch_size,
            trailing_dim=2,
            dtype=np.int32,
            name="cond_cat",
        )
    return cont, cont_mask, cat


def _normalize_prompts(
    prompts: Sequence[prompts_lib.PromptSpec],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validates prompt shapes and converts ``tokens``/``clamp_mask`` once to host arrays."""
    normalized: list[tuple[np.ndarray, np.ndarray]] = []
    for idx, prompt in enumerate(prompts):
        tok = np.asarray(prompt.tokens, dtype=np.int32)
        cmask = np.asarray(prompt.clamp_mask, dtype=bool)
        if tok.ndim != 1 or cmask.shape != tok.shape:
            raise ValueError(
                f"Prompt {idx} must have matching 1D tokens and clamp_mask, "
                f"got {tok.shape} and {cmask.shape}."
            )
        normalized.append((tok, cmask))
    return normalized


def _collate_normalized_prompts(
    normalized: Sequence[tuple[np.ndarray, np.ndarray]],
    pad_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pads pre-validated ``(tokens, clamp_mask)`` pairs to ``pad_len``."""
    batch_size = len(normalized)
    initial_tokens = np.full((batch_size, pad_len), vocab.PAD_ID, dtype=np.int32)
    clamp_mask = np.ones((batch_size, pad_len), dtype=bool)
    seq_mask = np.zeros((batch_size, pad_len), dtype=bool)
    lengths = np.empty(batch_size, dtype=np.int32)

    for idx, (tok, cmask) in enumerate(normalized):
        length = int(tok.shape[0])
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
    clamp_mask = clamp_mask | (~residue_mask)
    return initial_tokens, clamp_mask, seq_mask, residue_mask, lengths


def collate_prompts(
    prompts: Sequence[prompts_lib.PromptSpec],
    pad_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pads ``prompts`` into ``(tokens, clamp_mask, seq_mask, residue_mask, lengths)``.

    Non-residue positions (``[BOS]``, ``[EOS]``, and ``[PAD]``) are always forced
    to ``clamp_mask = True`` so reverse diffusion never alters boundary or padding tokens.

    Args:
        prompts: Sequence of ``PromptSpec`` objects.
        pad_len: Target static padded sequence length.

    Returns:
        Tuple of host NumPy arrays ``(initial_tokens, clamp_mask, seq_mask,
        residue_mask, lengths)``.
    """
    return _collate_normalized_prompts(_normalize_prompts(prompts), pad_len)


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

    Args:
        params: Flax parameter PyTree for ``denoiser`` (the ``"params"`` collection).
        denoiser: Configured ``ProteinDenoiser`` module.
        rng: JAX PRNG key.
        prompts: Non-empty sequence of parsed ``PromptSpec`` objects.
        cond_cont: Optional z-scored continuous targets of shape ``(B, C)`` or ``(C,)``.
            Defaults to zeros.
        cond_cont_mask: Optional boolean observation mask of shape ``(B, C)`` or ``(C,)``.
            Defaults to all ``False`` when ``cond_cont`` is ``None`` (except index ``0``,
            ``log_length``, which is auto-filled when ``property_stats`` is passed),
            or all ``True`` when ``cond_cont`` is provided.
        cond_cat: Optional categorical targets ``[superkingdom_id, fold_family_id]`` of
            shape ``(B, 2)`` or ``(2,)``. Defaults to zeros (``[NULL]``).
        property_stats: Optional training normalization statistics. When provided and
            ``cond_cont``/``cond_cont_mask`` are not explicitly given, auto-fills
            normalized ``log_length`` (index ``0``) from each prompt's ``seq_len``.
        buckets: Optional strictly ascending static bucket lengths; selects the minimal
            bucket fitting the longest prompt. Mutually exclusive with ``pad_len``.
        pad_len: Optional explicit padded sequence length. Mutually exclusive with
            ``buckets``. When both are ``None``, pads to the longest prompt length.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Sampler type, step count, temperature, CFG, and remask rate.

    Returns:
        ``SampleOutput`` containing final padded tokens and decoded AA strings.

    Raises:
        ValueError: If ``prompts`` is empty, both ``buckets`` and ``pad_len`` are set,
            or prompt/padding lengths are invalid or exceed ``trunk.max_seq_len``.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty.")
    if buckets is not None and pad_len is not None:
        raise ValueError("Specify at most one of buckets or pad_len.")

    normalized = _normalize_prompts(prompts)
    max_token_len = max(int(tok.shape[0]) for tok, _ in normalized)
    if pad_len is not None:
        if pad_len < max_token_len:
            raise ValueError(
                f"pad_len ({pad_len}) must be >= longest prompt token length ({max_token_len})."
            )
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

    batch_size = len(prompts)
    initial_tokens, clamp_mask, seq_mask, residue_mask, lengths = _collate_normalized_prompts(
        normalized,
        resolved_pad_len,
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
        params=params,
        denoiser=denoiser,
        rng=rng,
        initial_tokens=jnp.asarray(initial_tokens, dtype=jnp.int32),
        clamp_mask=jnp.asarray(clamp_mask, dtype=bool),
        seq_mask=jnp.asarray(seq_mask, dtype=bool),
        residue_mask=jnp.asarray(residue_mask, dtype=bool),
        lengths=jnp.asarray(lengths, dtype=jnp.int32),
        cond_cont=jnp.asarray(cont, dtype=jnp.float32),
        cond_cont_mask=jnp.asarray(cont_mask, dtype=bool),
        cond_cat=jnp.asarray(cat, dtype=jnp.int32),
        noise_config=noise_config,
        sampling_config=sampling_config,
    )
    tokens_np = np.asarray(final_tokens)
    sequences = tuple(vocab.decode_tokens(tokens_np[idx]) for idx in range(batch_size))
    return SampleOutput(tokens=final_tokens, sequences=sequences)
