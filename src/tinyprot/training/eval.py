"""Tier 2 fast validation and Tier 3 full test evaluation runners."""

from collections.abc import Mapping, Sequence
import logging
import time
from typing import Any, Final

import immutabledict
import jax

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import data_source
from tinyprot.diffusion import retrieval
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import eval_likelihood as likelihood
from tinyprot.training import eval_sampling
from tinyprot.training import train as train_lib

_LOGGER: Final = logging.getLogger(__name__)
_VAL_SPAN_FRAC: Final = 0.25
_DEFAULT_TEST_SPAN_FRACS: Final = (0.15, 0.30, 0.50)


def _log_stage(name: str, start_time: float) -> float:
    """Logs elapsed wall-clock time for a Tier 3 stage and returns now."""
    now = time.monotonic()
    _LOGGER.info("Tier 3 eval [%s] done in %.1fs", name, now - start_time)
    return now


def _evaluate_validation_with_kernels(
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    val_dataset: data_source.ProteinDataset,
    rng: jt.Array,
    *,
    kernels: likelihood.EvalKernels,
    buckets: Sequence[int],
    batch_size: int,
    num_t_draws: int,
    num_cond_samples: int,
    num_uncond_samples: int,
) -> immutabledict.immutabledict[str, float]:
    """Runs Tier 2 validation reusing pre-built JIT evaluation kernels.

    Args:
        params: Model parameters, either wrapped in a variables mapping or as a
            raw parameter dictionary.
        denoiser: Configured protein denoiser module.
        val_dataset: Validation protein dataset.
        rng: JAX PRNG key.
        kernels: Pre-compiled likelihood, accuracy, span, and sampling kernels.
        buckets: Static length buckets for batched evaluation.
        batch_size: Evaluation and sampling batch size.
        num_t_draws: Number of stratified timestep draws per batch for exact
            NELBO.
        num_cond_samples: Number of conditioned de novo samples to evaluate.
        num_uncond_samples: Number of unconditional de novo samples to evaluate.

    Returns:
        Flat immutable mapping of validation metrics suitable for logging.

    Raises:
        ValueError: If the timestep draw count is non-positive or either sample
            count is negative.
    """
    if num_t_draws <= 0:
        raise ValueError(f"num_t_draws must be positive, got {num_t_draws}.")
    if num_cond_samples < 0 or num_uncond_samples < 0:
        raise ValueError("num_cond_samples and num_uncond_samples must be non-negative.")

    ctx = likelihood.make_eval_context(params, denoiser, kernels, buckets, batch_size)
    batches = likelihood.iter_eval_batches(ctx, val_dataset)
    rng_nelbo, rng_acc, rng_sample = jax.random.split(rng, 3)

    cond_mode = likelihood.CondMode
    nelbo = likelihood.evaluate_nelbo_modes(
        ctx,
        batches,
        rng_nelbo,
        modes=(cond_mode.FULL, cond_mode.UNCOND),
        num_t_draws=num_t_draws,
    )
    nll_cond = nelbo[cond_mode.FULL]
    nll_uncond = nelbo[cond_mode.UNCOND]
    results: dict[str, float] = {
        "nll_cond": nll_cond,
        "ppl_cond": likelihood.safe_exp(nll_cond),
        "nll_uncond": nll_uncond,
        "ppl_uncond": likelihood.safe_exp(nll_uncond),
        "delta_nll_cond": nll_uncond - nll_cond,
    }
    results.update(likelihood.evaluate_fixed_t_accuracy(ctx, batches, rng_acc))
    results.update(
        likelihood.evaluate_span_likelihoods(
            ctx, batches, frac=_VAL_SPAN_FRAC, include_pct_suffix=False
        )
    )

    if num_cond_samples > 0 or num_uncond_samples > 0:
        _, _, gen_metrics = eval_sampling.sample_cond_and_uncond(
            ctx,
            val_dataset,
            rng_sample,
            num_cond_samples=num_cond_samples,
            num_uncond_samples=num_uncond_samples,
        )
        results.update(gen_metrics)

    return immutabledict.immutabledict(results)


def evaluate_validation(  # noqa: PLR0917
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    val_dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    noise_config: config_lib.NoiseConfig,
    sampling_config: config_lib.SamplingConfig,
    rng: jt.Array,
    buckets: Sequence[int],
    batch_size: int,
    num_t_draws: int = 4,
    num_cond_samples: int = 128,
    num_uncond_samples: int = 128,
) -> immutabledict.immutabledict[str, float]:
    """Runs Tier 2 fast validation for NELBO, fixed-t accuracy, spans, and samples.

    Args:
        params: Model parameters, either wrapped in a variables mapping or as a
            raw parameter dictionary.
        denoiser: Configured protein denoiser module.
        val_dataset: Validation protein dataset.
        metadata: Dataset normalization metadata, kept for signature symmetry.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Reverse diffusion sampler and CFG settings.
        rng: JAX PRNG key.
        buckets: Static length buckets for batched evaluation.
        batch_size: Evaluation and sampling batch size.
        num_t_draws: Number of stratified timestep draws per batch for exact NELBO.
        num_cond_samples: Number of conditioned de novo samples to evaluate.
        num_uncond_samples: Number of unconditional de novo samples to evaluate.

    Returns:
        Flat immutable mapping of validation metrics suitable for logging.
    """
    del metadata  # Unused.
    kernels = likelihood.build_eval_kernels(denoiser, noise_config, sampling_config)
    return _evaluate_validation_with_kernels(
        params,
        denoiser,
        val_dataset,
        rng,
        kernels=kernels,
        buckets=buckets,
        batch_size=batch_size,
        num_t_draws=num_t_draws,
        num_cond_samples=num_cond_samples,
        num_uncond_samples=num_uncond_samples,
    )


def make_val_eval_fn(
    denoiser: denoiser_lib.ProteinDenoiser,
    run_config: config_lib.RunConfig,
    metadata: data_source.DatasetMetadata,
) -> train_lib.EvalFn:
    """Creates a reusable training-loop validation callback using EMA weights.

    JIT-compiles the validation kernels once and reuses them across every
    validation interval during training.

    Args:
        denoiser: Configured protein denoiser module.
        run_config: End-to-end training configuration.
        metadata: Dataset normalization metadata, kept for signature symmetry.

    Returns:
        Validation callback taking training state, validation dataset, and RNG
        key and returning a mapping of metric names to scalar values.
    """
    del metadata  # Unused.
    kernels = likelihood.build_eval_kernels(denoiser, run_config.train.noise, run_config.sampling)
    num_cond = run_config.val_num_samples // 2
    num_uncond = run_config.val_num_samples - num_cond

    def eval_fn(
        state: train_lib.TrainState,
        val_dataset: data_source.ProteinDataset,
        rng: jt.Array,
    ) -> immutabledict.immutabledict[str, float]:
        return _evaluate_validation_with_kernels(
            state.ema_params,
            denoiser,
            val_dataset,
            rng,
            kernels=kernels,
            buckets=run_config.data.buckets,
            batch_size=run_config.eval_batch_size,
            num_t_draws=run_config.val_num_t_draws,
            num_cond_samples=num_cond,
            num_uncond_samples=num_uncond,
        )

    return eval_fn


def evaluate_test(  # noqa: PLR0917
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    test_dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    noise_config: config_lib.NoiseConfig,
    sampling_config: config_lib.SamplingConfig,
    rng: jt.Array,
    buckets: Sequence[int],
    batch_size: int,
    *,
    train_dataset: data_source.ProteinDataset | None = None,
    num_t_draws: int = 8,
    num_cond_samples: int = 512,
    num_uncond_samples: int = 512,
    inpaint_fracs: Sequence[float] = _DEFAULT_TEST_SPAN_FRACS,
    run_retrieval: bool = True,
    run_diversity: bool = True,
    family_samples_per_family: int = 2,
    num_inpaint_samples: int = 128,
    num_within_cond_targets: int = 32,
    within_cond_k: int = 16,
    retrieval_cpus: int = 1,
) -> immutabledict.immutabledict[str, float]:
    """Runs Tier 3 test evaluation for attribution, spans, retrieval, and diversity.

    Args:
        params: Model parameters, either wrapped in a variables mapping or as a
            raw parameter dictionary.
        denoiser: Configured protein denoiser module.
        test_dataset: Held-out test protein dataset.
        metadata: Dataset normalization metadata and Pfam vocabulary.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Reverse diffusion sampler and CFG settings.
        rng: JAX PRNG key.
        buckets: Static length buckets for batched evaluation.
        batch_size: Evaluation and sampling batch size.
        train_dataset: Training split used as the phmmer reference database
            when retrieval evaluation is enabled.
        num_t_draws: Number of stratified timestep draws per batch for attribution NELBO.
        num_cond_samples: Number of conditioned de novo samples.
        num_uncond_samples: Number of unconditional de novo samples.
        inpaint_fracs: Span mask fractions for deterministic inpaint and outpaint metrics.
        run_retrieval: Whether to run pyhmmer novelty, family retrieval, and
            family-retention evaluation; requires a training dataset.
        run_diversity: Whether to run pyopal global and within-condition
            pairwise identity diversity and positional entropy evaluation.
        family_samples_per_family: Conditioned samples per Pfam fold family for retrieval.
        num_inpaint_samples: Number of test sequences for inpaint/outpaint sampling eval.
        num_within_cond_targets: Number of targets for within-condition diversity eval.
        within_cond_k: Number of repeated completions per target for within-condition eval.
        retrieval_cpus: Number of worker threads for phmmer homology search.

    Returns:
        Flat immutable mapping containing all Tier 3 test metrics.

    Raises:
        ValueError: If the timestep draw count is non-positive, or if retrieval
            evaluation is enabled without a training dataset.
    """
    if num_t_draws <= 0:
        raise ValueError(f"num_t_draws must be positive, got {num_t_draws}.")
    if run_retrieval and train_dataset is None:
        raise ValueError("train_dataset must be provided when run_retrieval=True.")

    kernels = likelihood.build_eval_kernels(denoiser, noise_config, sampling_config)
    ctx = likelihood.make_eval_context(params, denoiser, kernels, buckets, batch_size)
    batches = likelihood.iter_eval_batches(ctx, test_dataset)
    rng_nelbo, rng_acc, rng_sample, rng_fam, rng_inpaint, rng_div = jax.random.split(rng, 6)

    total_start = stage_start = time.monotonic()
    cond_mode = likelihood.CondMode
    nelbo = likelihood.evaluate_nelbo_modes(
        ctx,
        batches,
        rng_nelbo,
        modes=(
            cond_mode.UNCOND,
            cond_mode.PHYSCHEM_ONLY,
            cond_mode.FAMILY_ONLY,
            cond_mode.FULL,
        ),
        num_t_draws=num_t_draws,
    )
    nll_uncond = nelbo[cond_mode.UNCOND]
    nll_physchem = nelbo[cond_mode.PHYSCHEM_ONLY]
    nll_family = nelbo[cond_mode.FAMILY_ONLY]
    nll_full = nelbo[cond_mode.FULL]

    results: dict[str, float] = {
        "nll_uncond": nll_uncond,
        "ppl_uncond": likelihood.safe_exp(nll_uncond),
        "nll_physchem_only": nll_physchem,
        "ppl_physchem_only": likelihood.safe_exp(nll_physchem),
        "delta_nll_physchem": nll_uncond - nll_physchem,
        "nll_family_only": nll_family,
        "ppl_family_only": likelihood.safe_exp(nll_family),
        "delta_nll_family": nll_uncond - nll_family,
        "nll_full_cond": nll_full,
        "ppl_full_cond": likelihood.safe_exp(nll_full),
        "delta_nll_full_cond": nll_uncond - nll_full,
    }
    stage_start = _log_stage("nelbo_attribution", stage_start)

    results.update(likelihood.evaluate_fixed_t_accuracy(ctx, batches, rng_acc))
    stage_start = _log_stage("fixed_t_accuracy", stage_start)

    for frac in inpaint_fracs:
        results.update(
            likelihood.evaluate_span_likelihoods(ctx, batches, frac=frac, include_pct_suffix=True)
        )
    stage_start = _log_stage("span_likelihoods", stage_start)

    cond_seqs, uncond_seqs, gen_metrics = eval_sampling.sample_cond_and_uncond(
        ctx,
        test_dataset,
        rng_sample,
        num_cond_samples=num_cond_samples,
        num_uncond_samples=num_uncond_samples,
    )
    results.update(gen_metrics)
    stage_start = _log_stage("de_novo_sampling", stage_start)

    ref_db: retrieval.ReferenceDatabase | None = None
    if run_retrieval and train_dataset is not None:
        ref_db = retrieval.digitize_reference_database(
            eval_sampling.build_reference_database(train_dataset)
        )
        stage_start = _log_stage("phmmer_db_digitize", stage_start)
        novelty_groups = retrieval.phmmer_novelty_by_group(
            {"novelty_uncond": uncond_seqs, "novelty_cond": cond_seqs},
            ref_db,
            cpus=retrieval_cpus,
            combined_key="novelty",
        )
        for prefix, metrics_map in novelty_groups.items():
            results.update({f"{prefix}/{key}": value for key, value in metrics_map.items()})
        stage_start = _log_stage("phmmer_novelty", stage_start)
        results.update(
            eval_sampling.evaluate_family_retrieval(
                ctx,
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                metadata=metadata,
                ref_db=ref_db,
                rng=rng_fam,
                samples_per_family=family_samples_per_family,
                retrieval_cpus=retrieval_cpus,
            )
        )
        stage_start = _log_stage("family_retrieval", stage_start)

    results.update(
        eval_sampling.evaluate_inpaint_outpaint_sampling(
            ctx,
            test_dataset,
            metadata,
            ref_db=ref_db,
            rng=rng_inpaint,
            num_inpaint_samples=num_inpaint_samples,
            retrieval_cpus=retrieval_cpus,
        )
    )
    stage_start = _log_stage("inpaint_outpaint_sampling", stage_start)

    if run_diversity:
        results.update(
            eval_sampling.evaluate_diversity(
                ctx,
                test_dataset,
                uncond_seqs,
                rng=rng_div,
                num_within_cond_targets=num_within_cond_targets,
                within_cond_k=within_cond_k,
            )
        )
        _log_stage("pyopal_diversity", stage_start)

    _log_stage("total", total_start)
    return immutabledict.immutabledict(results)
