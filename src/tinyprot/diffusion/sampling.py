"""Reverse discrete diffusion samplers and classifier-free guidance."""

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy import typing as npt

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import batch as batch_lib
from tinyprot.data import prompts as prompts_lib
from tinyprot.data import properties, vocab
from tinyprot.diffusion import sampling_steps, schedule
from tinyprot.model import denoiser as denoiser_lib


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
    """Runs one deterministic evaluation forward pass in float32.

    Args:
        params: Denoiser parameter pytree passed under the params collection.
        denoiser: Configured protein denoiser module.
        tokens: Input sequence token IDs.
        seq_mask: Mask that is true on valid tokens and false on padding.
        lengths: Unpadded token lengths including BOS and EOS tokens.
        t: Per-example continuous diffusion timesteps in [0, 1].
        cond_cont: Z-scored continuous property conditioning values.
        cond_cont_mask: Mask indicating observed continuous properties.
        cond_cat: Categorical conditioning IDs for superkingdom and fold family.

    Returns:
        Per-position canonical 20-amino-acid logits.

    Raises:
        TypeError: If the denoiser output is not a JAX array.
    """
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

    Args:
        params: Denoiser parameter pytree.
        denoiser: Configured protein denoiser module.
        tokens: Input sequence token IDs.
        seq_mask: Mask that is true on valid tokens and false on padding.
        lengths: Unpadded token lengths including BOS and EOS tokens.
        t: Per-example continuous diffusion timesteps in [0, 1].
        cond_cont: Z-scored continuous property conditioning values.
        cond_cont_mask: Mask indicating observed continuous properties.
        cond_cat: Categorical conditioning IDs for superkingdom and fold family.
        cfg_scale: Classifier-free guidance scale; 0.0 is unconditional and 1.0
            is standard conditional.
        temperature: Positive softmax sampling temperature.

    Returns:
        Normalized per-position log-probabilities over the 20 canonical amino
        acids.

    Raises:
        ValueError: If temperature is non-positive or cfg_scale is negative or
            non-finite.
    """
    _validate_temperature(temperature)
    if not math.isfinite(cfg_scale) or cfg_scale < 0.0:
        raise ValueError(f"cfg_scale must be finite and >= 0.0, got {cfg_scale}.")

    def _eval_log_probs(
        c_cont: jt.Float[jt.Array, "batch num_cont"],
        c_mask: jt.Bool[jt.Array, "batch num_cont"],
        c_cat: jt.Int[jt.Array, "batch 2"],
    ) -> jt.Float[jt.Array, "batch seq 20"]:
        logits = _forward_logits(
            params, denoiser, tokens, seq_mask, lengths, t, c_cont, c_mask, c_cat
        )
        return jax.nn.log_softmax(logits, axis=-1)

    if cfg_scale == 1.0:
        raw_log_probs = _eval_log_probs(cond_cont, cond_cont_mask, cond_cat)
    else:
        log_p_uncond = _eval_log_probs(
            jnp.zeros_like(cond_cont),
            jnp.zeros_like(cond_cont_mask),
            jnp.zeros_like(cond_cat),
        )
        if cfg_scale == 0.0:
            raw_log_probs = log_p_uncond
        else:
            log_p_cond = _eval_log_probs(cond_cont, cond_cont_mask, cond_cat)
            guided = log_p_uncond + jnp.float32(cfg_scale) * (log_p_cond - log_p_uncond)
            raw_log_probs = jax.nn.log_softmax(guided, axis=-1)
    return _scale_log_probs(raw_log_probs, temperature)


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

    Args:
        params: Denoiser parameter pytree.
        denoiser: Configured protein denoiser module.
        rng: Base PRNG key folded with the step index at each transition.
        initial_tokens: Starting padded token IDs containing masked positions
            to sample and any clamped motif residues.
        clamp_mask: Mask indicating fixed positions that must not be modified.
        seq_mask: Mask that is true on valid tokens and false on padding.
        residue_mask: Mask that is true on canonical residue positions only.
        lengths: Unpadded token lengths including BOS and EOS tokens.
        cond_cont: Z-scored continuous property conditioning values.
        cond_cont_mask: Mask indicating observed continuous properties.
        cond_cat: Categorical conditioning IDs for superkingdom and fold family.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Reverse sampling hyperparameters and kernel choice.

    Returns:
        Final sampled padded token IDs with all free positions resolved to
        canonical amino acids.

    Raises:
        ValueError: If temperature, guidance scale, or step count is invalid.
    """
    _validate_temperature(sampling_config.temperature)

    batch_size = initial_tokens.shape[0]
    free_mask = (~clamp_mask) & residue_mask
    ts = schedule.sampling_timesteps(sampling_config.num_steps, noise_config)
    init_tokens = jnp.asarray(initial_tokens, dtype=jnp.int32)
    init_conf = jnp.where(init_tokens == vocab.MASK_ID, jnp.float32(0.0), jnp.float32(1.0))

    def body_fn(
        step_idx: jt.Int[jt.Array, ""],
        carry: tuple[jt.Int[jt.Array, "batch seq"], jt.Float[jt.Array, "batch seq"]],
    ) -> tuple[jt.Int[jt.Array, "batch seq"], jt.Float[jt.Array, "batch seq"]]:
        tokens, stored_conf = carry
        t, s = ts[step_idx], ts[step_idx + 1]
        t_batch = jnp.full((batch_size,), t, dtype=jnp.float32)
        raw_log_probs = guided_log_probs(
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
            temperature=1.0,
        )
        sampling_log_probs = _scale_log_probs(raw_log_probs, sampling_config.temperature)
        step_rng = jax.random.fold_in(rng, step_idx)
        if sampling_config.sampler is config_lib.SamplerType.MAXPROB_CONF:
            next_tokens = sampling_steps.maxprob_conf_step(
                step_rng,
                tokens,
                sampling_log_probs,
                raw_log_probs,
                free_mask,
                t,
                s,
                noise_config,
                gumbel_noise_scale=sampling_config.gumbel_noise_scale,
            )
            return next_tokens, stored_conf
        return sampling_steps.remdm_step(
            step_rng,
            tokens,
            stored_conf,
            sampling_log_probs,
            raw_log_probs,
            free_mask,
            t,
            s,
            noise_config,
            remask_rate=sampling_config.remask_rate,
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
    """Builds validated conditioning arrays on the host.

    Args:
        prompts: Prompt specifications defining the batch size and target
            sequence lengths.
        num_cont: Expected number of continuous conditioning properties.
        cond_cont: Optional z-scored continuous property values, per-batch or
            broadcast across examples.
        cond_cont_mask: Optional observation mask for continuous properties.
        cond_cat: Optional categorical conditioning IDs for superkingdom and
            fold family, per-batch or broadcast across examples.
        property_stats: Optional normalization statistics used to populate
            log-length conditioning automatically when cond_cont is omitted.

    Returns:
        Continuous property values, continuous observation mask, and categorical
        conditioning IDs aligned to the prompt batch.

    Raises:
        ValueError: If cond_cont_mask is provided without cond_cont or any
            conditioning array has an incompatible shape.
    """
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

    Args:
        prompts: Prompt specifications to collate.
        pad_len: Target static padded sequence length.

    Returns:
        Batched initial tokens, effective clamp mask, valid-token mask,
        canonical residue mask, and unpadded token lengths.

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


def _resolve_pad_len(
    prompts: Sequence[prompts_lib.PromptSpec],
    *,
    buckets: Sequence[int] | None,
    pad_len: int | None,
    max_model_len: int,
) -> int:
    """Validates prompt lengths and resolves the static padding length.

    Args:
        prompts: Prompt specifications whose token arrays are inspected.
        buckets: Optional sorted bucket lengths for choosing the smallest
            fitting padded length.
        pad_len: Optional explicit static padded length.
        max_model_len: Maximum sequence length supported by the denoiser trunk.

    Returns:
        Resolved static padded length fitting all prompts within the model
        limit.

    Raises:
        ValueError: If any prompt tokens are not 1D, pad_len is shorter than the
            longest prompt, or the resolved length exceeds max_model_len.
    """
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

    Args:
        params: Denoiser parameter pytree.
        denoiser: Configured protein denoiser module.
        rng: Base PRNG key for reverse diffusion sampling.
        prompts: Non-empty sequence of prompt specifications to sample.
        cond_cont: Optional z-scored continuous property values, per-batch or
            broadcast across prompts.
        cond_cont_mask: Optional observation mask for continuous properties.
        cond_cat: Optional categorical conditioning IDs for superkingdom and
            fold family, per-batch or broadcast across prompts.
        property_stats: Optional normalization statistics used to populate
            log-length conditioning automatically when cond_cont is omitted.
        buckets: Optional candidate static bucket lengths for padding.
        pad_len: Optional explicit static padded sequence length.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Reverse sampling hyperparameters and kernel choice.

    Returns:
        Sampled padded tokens and decoded canonical amino-acid sequences.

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
