"""JIT likelihood/accuracy kernels and Tier 2/3 NLL & span evaluators."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import math
from typing import Any, Final, cast

import immutabledict
import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, vocab
from tinyprot.diffusion import losses as losses_lib
from tinyprot.diffusion import masking, sampling
from tinyprot.model import denoiser as denoiser_lib


class CondMode(enum.StrEnum):
    """Conditioning ablation modes for likelihood evaluation."""

    FULL = enum.auto()
    UNCOND = enum.auto()
    PHYSCHEM_ONLY = enum.auto()
    FAMILY_ONLY = enum.auto()


class SpanMode(enum.StrEnum):
    """Deterministic span masking modes for inpaint/outpaint evaluation."""

    INPAINT = enum.auto()
    OUTPAINT_N = enum.auto()
    OUTPAINT_C = enum.auto()


_FIXED_T_LEVELS: Final = (
    ("acc_t15", 0.15),
    ("acc_t50", 0.50),
    ("acc_t85", 0.85),
)
_MAX_EXP_NLL: Final = 700.0


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class EvalKernels:
    """JIT-compiled per-batch evaluation and sampling kernels."""

    nelbo_batch: Callable[
        [Mapping[str, Any], batch_lib.ProteinBatch, jt.Array],
        tuple[jax.Array, jax.Array],
    ]
    fixed_t_acc_batch: Callable[
        [Mapping[str, Any], batch_lib.ProteinBatch, jt.Array, jt.Float[jt.Array, ""]],
        tuple[jax.Array, jax.Array],
    ]
    span_eval_batch: Callable[
        [Mapping[str, Any], batch_lib.ProteinBatch, jt.Bool[jt.Array, "batch seq"]],
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ]
    cond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]]
    uncond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class EvalContext:
    """Shared parameters, compiled kernels, and batching config for one eval run."""

    denoiser: denoiser_lib.ProteinDenoiser
    variables: Mapping[str, Any]
    raw_params: Mapping[str, Any]
    kernels: EvalKernels
    buckets: tuple[int, ...]
    batch_size: int

    @property
    def max_aa_len(self) -> int:
        """Maximum canonical amino acid length fitting both model and length buckets."""
        return min(self.denoiser.config.trunk.max_seq_len, self.buckets[-1]) - 2


def make_eval_context(
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    kernels: EvalKernels,
    buckets: Sequence[int],
    batch_size: int,
) -> EvalContext:
    """Normalizes parameters and length buckets into a reusable evaluation context.

    Args:
        params: Model parameters, either wrapped in a variables mapping or as a
            raw parameter dictionary.
        denoiser: Configured protein denoiser module.
        kernels: Pre-compiled batch evaluation and sampling kernels.
        buckets: Candidate static length buckets for batched evaluation.
        batch_size: Batch size used for evaluation and sampling.

    Returns:
        Frozen evaluation context bundling normalized parameter views, compiled
        kernels, and validated length buckets.
    """
    if "params" in params and isinstance(params["params"], Mapping):
        variables, raw_params = params, params["params"]
    else:
        variables, raw_params = {"params": params}, params
    return EvalContext(
        denoiser=denoiser,
        variables=variables,
        raw_params=raw_params,
        kernels=kernels,
        buckets=config_lib.validate_buckets(buckets),
        batch_size=batch_size,
    )


def safe_exp(value: float) -> float:
    """Computes the exponential without overflowing into an exception.

    Args:
        value: Exponent value, typically a negative log-likelihood in nats.

    Returns:
        Exponential of the input, infinity when above the overflow threshold, or
        NaN when the input is NaN.
    """
    if math.isnan(value):
        return float("nan")
    if value > _MAX_EXP_NLL:
        return float("inf")
    return math.exp(value)


def apply_cond_mode(
    batch: batch_lib.ProteinBatch,
    mode: CondMode,
) -> batch_lib.ProteinBatch:
    """Returns a batch copy with conditioning zeroed for the given ablation mode.

    Args:
        batch: Collated protein batch with continuous and categorical
            conditioning arrays.
        mode: Conditioning ablation mode specifying which conditioning signals
            to retain or zero out.

    Returns:
        Batch with the requested conditioning fields zeroed or preserved.

    Raises:
        ValueError: If the conditioning mode is not supported.
    """
    if mode is CondMode.FULL:
        return batch
    if mode is CondMode.UNCOND:
        return dataclasses.replace(
            batch,
            cond_cont=jnp.zeros_like(batch.cond_cont),
            cond_cont_mask=jnp.zeros_like(batch.cond_cont_mask),
            cond_cat=jnp.zeros_like(batch.cond_cat),
        )
    if mode is CondMode.PHYSCHEM_ONLY:
        return dataclasses.replace(batch, cond_cat=jnp.zeros_like(batch.cond_cat))
    if mode is CondMode.FAMILY_ONLY:
        return dataclasses.replace(
            batch,
            cond_cont=jnp.zeros_like(batch.cond_cont),
            cond_cont_mask=jnp.zeros_like(batch.cond_cont_mask),
            cond_cat=batch.cond_cat.at[:, 0].set(jnp.int32(0)),
        )
    raise ValueError(f"Unsupported conditioning mode: {mode!r}.")


def make_span_mask(
    batch: batch_lib.ProteinBatch,
    mode: SpanMode,
    frac: float,
) -> jt.Bool[jt.Array, "batch seq"]:
    """Creates a deterministic inpaint or N-/C-terminal outpaint mask for a batch.

    Args:
        batch: Collated protein batch providing residue masks and sequence
            lengths.
        mode: Deterministic span masking mode selecting internal inpainting or
            N- or C-terminal outpainting.
        frac: Fraction of each sequence length to mask.

    Returns:
        Boolean array marking active span positions to mask and score.

    Raises:
        ValueError: If the span mode is not supported.
    """
    if mode is SpanMode.INPAINT:
        return masking.make_inpaint_span_mask(batch.residue_mask, batch.lengths, frac=frac)
    if mode is SpanMode.OUTPAINT_N:
        return masking.make_outpaint_prefix_mask(batch.residue_mask, batch.lengths, frac=frac)
    if mode is SpanMode.OUTPAINT_C:
        return masking.make_outpaint_suffix_mask(batch.residue_mask, batch.lengths, frac=frac)
    raise ValueError(f"Unsupported span mode: {mode!r}.")


def _make_jit_token_sampler(
    denoiser: denoiser_lib.ProteinDenoiser,
    noise_config: config_lib.NoiseConfig,
    sampling_config: config_lib.SamplingConfig,
) -> Callable[..., jt.Int[jt.Array, "batch seq"]]:
    """Builds a JIT-compiled reverse-diffusion token sampler for static buckets.

    Args:
        denoiser: Configured protein denoiser module.
        noise_config: Forward diffusion noise schedule configuration.
        sampling_config: Reverse diffusion sampler and guidance settings.

    Returns:
        JIT-compiled callable accepting raw model parameters, RNG key, initial
        tokens, masks, lengths, and conditioning arrays and returning sampled
        token IDs.
    """

    @jax.jit
    def sample_fn(
        raw_params: Mapping[str, Any],
        rng: jt.Array,
        initial_tokens: jt.Int[jt.Array, "batch seq"],
        *,
        clamp_mask: jt.Bool[jt.Array, "batch seq"],
        seq_mask: jt.Bool[jt.Array, "batch seq"],
        residue_mask: jt.Bool[jt.Array, "batch seq"],
        lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
        cond_cont: jt.Float[jt.Array, "batch num_cont"],
        cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"],
        cond_cat: jt.Int[jt.Array, "batch 2"],
    ) -> jt.Int[jt.Array, "batch seq"]:
        return sampling.sample_tokens(
            params=raw_params,
            denoiser=denoiser,
            rng=rng,
            initial_tokens=initial_tokens,
            clamp_mask=clamp_mask,
            seq_mask=seq_mask,
            residue_mask=residue_mask,
            lengths=lengths,
            cond_cont=cond_cont,
            cond_cont_mask=cond_cont_mask,
            cond_cat=cond_cat,
            noise_config=noise_config,
            sampling_config=sampling_config,
        )

    return cast("Callable[..., jt.Int[jt.Array, 'batch seq']]", sample_fn)


def build_eval_kernels(
    denoiser: denoiser_lib.ProteinDenoiser,
    noise_config: config_lib.NoiseConfig,
    sampling_config: config_lib.SamplingConfig,
) -> EvalKernels:
    """Constructs all JIT-compiled batch evaluation and sampling kernels.

    Compiles per-batch unweighted NELBO, fixed-timestep masked accuracy,
    deterministic span likelihood, conditioned sampler, and zero-guidance
    unconditional sampler kernels.

    Args:
        denoiser: Configured protein denoiser module.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Reverse diffusion sampler and classifier-free guidance
            settings.

    Returns:
        Bundle of JIT-compiled evaluation and sampling kernels.
    """
    default_masking = config_lib.DEFAULT_MASKING_CONFIG
    met_id = jnp.int32(vocab.AA_TO_ID["M"])

    @jax.jit
    def nelbo_batch(
        variables: Mapping[str, Any],
        batch: batch_lib.ProteinBatch,
        rng: jt.Array,
    ) -> tuple[jax.Array, jax.Array]:
        masked = masking.corrupt_batch(
            rng, batch, noise_config, default_masking, use_active_region=False
        )
        logits = denoiser_lib.forward_batch(
            denoiser, variables, batch, masked.t, tokens=masked.noisy_tokens, training=False
        )
        loss_out = losses_lib.mdlm_nelbo_loss(
            logits,
            batch.tokens,
            masked.masked_positions,
            masked.active_mask,
            masked.t,
            noise_config,
            clip_weight=False,
        )
        return jnp.sum(loss_out.per_example_nll), jnp.int32(batch.tokens.shape[0])

    @jax.jit
    def fixed_t_acc_batch(
        variables: Mapping[str, Any],
        batch: batch_lib.ProteinBatch,
        rng: jt.Array,
        t_scalar: jt.Float[jt.Array, ""],
    ) -> tuple[jax.Array, jax.Array]:
        t_vec = jnp.full((batch.tokens.shape[0],), t_scalar, dtype=jnp.float32)
        masked = masking.corrupt_batch(
            rng, batch, noise_config, default_masking, use_active_region=False, t=t_vec
        )
        logits = denoiser_lib.forward_batch(
            denoiser, variables, batch, masked.t, tokens=masked.noisy_tokens, training=False
        )
        valid_aa = (batch.tokens >= jnp.int32(0)) & (batch.tokens < jnp.int32(vocab.NUM_AA))
        eval_mask = masked.masked_positions & valid_aa
        preds = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        num_correct = jnp.sum(eval_mask & (preds == batch.tokens), dtype=jnp.int32)
        return num_correct, jnp.sum(eval_mask, dtype=jnp.int32)

    @jax.jit
    def span_eval_batch(
        variables: Mapping[str, Any],
        batch: batch_lib.ProteinBatch,
        active_mask: jt.Bool[jt.Array, "batch seq"],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        noisy_tokens = jnp.where(active_mask, jnp.int32(vocab.MASK_ID), batch.tokens)
        t_ones = jnp.ones((batch.tokens.shape[0],), dtype=jnp.float32)
        logits = denoiser_lib.forward_batch(
            denoiser, variables, batch, t_ones, tokens=noisy_tokens, training=False
        )
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        safe_targets = jnp.clip(batch.tokens, jnp.int32(0), jnp.int32(vocab.NUM_AA - 1))
        target_lp = jnp.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
        valid_aa = (batch.tokens >= jnp.int32(0)) & (batch.tokens < jnp.int32(vocab.NUM_AA))
        eval_mask = active_mask & valid_aa
        ce_sum = jnp.sum(jnp.where(eval_mask, -target_lp, jnp.float32(0.0)))
        num_tokens = jnp.sum(eval_mask, dtype=jnp.int32)
        preds = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        num_correct = jnp.sum(eval_mask & (preds == batch.tokens), dtype=jnp.int32)
        # Token index 1 is the first residue after [BOS]; filter to true initiator-Met.
        pos1_mask = eval_mask[:, 1] & (batch.tokens[:, 1] == met_id)
        pos1_correct = jnp.sum(pos1_mask & (preds[:, 1] == met_id), dtype=jnp.int32)
        return ce_sum, num_tokens, num_correct, pos1_correct, jnp.sum(pos1_mask, dtype=jnp.int32)

    uncond_cfg = sampling_config.model_copy(update={"cfg_scale": 0.0})
    return EvalKernels(
        nelbo_batch=nelbo_batch,
        fixed_t_acc_batch=fixed_t_acc_batch,
        span_eval_batch=span_eval_batch,
        cond_sampler=_make_jit_token_sampler(denoiser, noise_config, sampling_config),
        uncond_sampler=_make_jit_token_sampler(denoiser, noise_config, uncond_cfg),
    )


def iter_eval_batches(
    ctx: EvalContext,
    dataset: data_source.ProteinDataset,
) -> tuple[batch_lib.ProteinBatch, ...]:
    """Materializes deterministic non-shuffled bucketed evaluation batches.

    Args:
        ctx: Evaluation context providing batch size and static length buckets.
        dataset: Protein dataset to bucket and collate.

    Returns:
        Tuple of collated evaluation batches in deterministic order.
    """
    return tuple(
        data_source.BucketBatchIterator(
            dataset, batch_size=ctx.batch_size, buckets=ctx.buckets, shuffle=False
        )
    )


def evaluate_nelbo_modes(
    ctx: EvalContext,
    batches: Sequence[batch_lib.ProteinBatch],
    rng: jt.Array,
    *,
    modes: Sequence[CondMode],
    num_t_draws: int,
) -> immutabledict.immutabledict[CondMode, float]:
    """Computes paired exact unweighted NELBO across conditioning modes.

    Evaluates every requested conditioning mode on the same timestep and mask
    draws per batch so conditioning attribution deltas have minimal variance.

    Args:
        ctx: Evaluation context with model variables and compiled NELBO kernel.
        batches: Pre-collated evaluation batches.
        rng: Base JAX PRNG key folded across draws and batches.
        modes: Conditioning ablation modes to evaluate in lockstep.
        num_t_draws: Number of independent timestep draws per batch.

    Returns:
        Immutable mapping from each conditioning mode to its mean per-example
        negative log-likelihood bound, or NaN when no examples are evaluated.
    """
    nll_sums: dict[CondMode, float] = dict.fromkeys(modes, 0.0)
    counts: dict[CondMode, int] = dict.fromkeys(modes, 0)
    for draw_idx in range(num_t_draws):
        draw_rng = jax.random.fold_in(rng, draw_idx)
        for batch_idx, batch in enumerate(batches):
            batch_rng = jax.random.fold_in(draw_rng, batch_idx)
            for mode in modes:
                ablated = apply_cond_mode(batch, mode)
                nll_sum, count = ctx.kernels.nelbo_batch(ctx.variables, ablated, batch_rng)
                nll_sums[mode] += float(nll_sum)
                counts[mode] += int(count)
    return immutabledict.immutabledict(
        {
            mode: nll_sums[mode] / float(counts[mode]) if counts[mode] > 0 else float("nan")
            for mode in modes
        }
    )


def evaluate_fixed_t_accuracy(
    ctx: EvalContext,
    batches: Sequence[batch_lib.ProteinBatch],
    rng: jt.Array,
) -> immutabledict.immutabledict[str, float]:
    """Computes masked recovery accuracy at fixed noise levels 0.15, 0.50, and 0.85.

    Args:
        ctx: Evaluation context with model variables and fixed-timestep kernel.
        batches: Pre-collated evaluation batches.
        rng: Base JAX PRNG key folded across noise levels and batches.

    Returns:
        Immutable mapping from fixed-timestep metric names to token recovery
        accuracies.
    """
    results: dict[str, float] = {}
    for level_idx, (metric_name, t_val) in enumerate(_FIXED_T_LEVELS):
        level_rng = jax.random.fold_in(rng, level_idx)
        t_scalar = jnp.float32(t_val)
        total_correct = 0
        total_masked = 0
        for batch_idx, batch in enumerate(batches):
            batch_rng = jax.random.fold_in(level_rng, batch_idx)
            correct, masked = ctx.kernels.fixed_t_acc_batch(
                ctx.variables, batch, batch_rng, t_scalar
            )
            total_correct += int(correct)
            total_masked += int(masked)
        results[metric_name] = total_correct / float(total_masked) if total_masked > 0 else 0.0
    return immutabledict.immutabledict(results)


def evaluate_span_likelihoods(
    ctx: EvalContext,
    batches: Sequence[batch_lib.ProteinBatch],
    frac: float,
    *,
    include_pct_suffix: bool = False,
) -> immutabledict.immutabledict[str, float]:
    """Computes deterministic inpaint and N-/C-outpaint NLL and accuracy.

    Args:
        ctx: Evaluation context with model variables and span evaluation kernel.
        batches: Pre-collated evaluation batches.
        frac: Fraction of each sequence masked for span evaluation.
        include_pct_suffix: Whether to append the rounded percentage suffix to
            output metric keys.

    Returns:
        Immutable mapping of span negative log-likelihood, token accuracy, and
        N-terminal initiator methionine recovery metrics across all span modes.
    """
    pct_tag = f"_{round(frac * 100)}" if include_pct_suffix else ""
    results: dict[str, float] = {}
    for mode in SpanMode:
        ce_total = 0.0
        tok_total = 0
        correct_total = 0
        pos1_correct_total = 0
        pos1_count_total = 0
        for batch in batches:
            active_mask = make_span_mask(batch, mode, frac)
            ce_sum, num_tok, num_correct, pos1_correct, pos1_count = ctx.kernels.span_eval_batch(
                ctx.variables, batch, active_mask
            )
            ce_total += float(ce_sum)
            tok_total += int(num_tok)
            correct_total += int(num_correct)
            pos1_correct_total += int(pos1_correct)
            pos1_count_total += int(pos1_count)
        prefix = f"{mode}{pct_tag}"
        results[f"{prefix}_nll"] = ce_total / float(tok_total) if tok_total > 0 else float("nan")
        results[f"{prefix}_acc"] = correct_total / float(tok_total) if tok_total > 0 else 0.0
        if mode is SpanMode.OUTPAINT_N:
            results[f"{prefix}_init_M_acc"] = (
                pos1_correct_total / float(pos1_count_total) if pos1_count_total > 0 else 0.0
            )
    return immutabledict.immutabledict(results)
