"""Tier 2 fast validation and Tier 3 full test evaluation runners."""

from collections.abc import Mapping, Sequence
from typing import Any, Final

import jax

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import data_source
from tinyprot.diffusion import retrieval
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import _eval_likelihood as likelihood
from tinyprot.training import _eval_sampling as eval_sampling
from tinyprot.training import train as train_lib

_VAL_SPAN_FRAC: Final[float] = 0.25
_DEFAULT_TEST_SPAN_FRACS: Final[tuple[float, ...]] = (0.15, 0.30, 0.50)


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
) -> dict[str, float]:
    """Internal Tier 2 validation reusing pre-built JIT kernels."""
    if num_t_draws <= 0:
        raise ValueError(f"num_t_draws must be positive, got {num_t_draws}.")
    if num_cond_samples < 0 or num_uncond_samples < 0:
        raise ValueError("num_cond_samples and num_uncond_samples must be non-negative.")

    ctx = likelihood.make_eval_context(params, denoiser, kernels, buckets, batch_size)
    batches = likelihood.iter_eval_batches(ctx, val_dataset)
    rng_nelbo, rng_acc, rng_sample = jax.random.split(rng, 3)

    nelbo = likelihood.evaluate_nelbo_modes(
        ctx, batches, rng_nelbo, modes=("full", "uncond"), num_t_draws=num_t_draws
    )
    nll_cond = nelbo["full"]
    nll_uncond = nelbo["uncond"]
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

    return results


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
) -> dict[str, float]:
    """Runs Tier 2 fast validation: exact NELBO, fixed-t accuracy, spans, and samples.

    Args:
        params: Model parameters (either ``{"params": ...}`` or raw params dict).
        denoiser: Configured ``ProteinDenoiser`` module.
        val_dataset: Validation ``ProteinDataset``.
        metadata: Dataset normalization metadata (kept for signature symmetry).
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Reverse diffusion sampler and CFG settings.
        rng: JAX PRNG key.
        buckets: Static length buckets for batched evaluation.
        batch_size: Evaluation and sampling batch size.
        num_t_draws: Number of stratified timestep draws per batch for exact NELBO.
        num_cond_samples: Number of conditioned de novo samples to evaluate.
        num_uncond_samples: Number of unconditional de novo samples to evaluate.

    Returns:
        Flat ``dict[str, float]`` of validation metrics suitable for logging.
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
    """Creates a reusable ``train.train_loop`` validation callback using ``ema_params``.

    JIT-compiles the validation kernels once and reuses them across every
    validation interval during training.

    Args:
        denoiser: Configured ``ProteinDenoiser`` module.
        run_config: End-to-end training configuration.
        metadata: Dataset normalization metadata (kept for signature symmetry).

    Returns:
        Callback ``eval_fn(state, val_dataset, rng) -> dict[str, float]``.
    """
    del metadata  # Unused.
    kernels = likelihood.build_eval_kernels(denoiser, run_config.train.noise, run_config.sampling)
    num_cond = run_config.val_num_samples // 2
    num_uncond = run_config.val_num_samples - num_cond

    def eval_fn(
        state: train_lib.TrainState,
        val_dataset: data_source.ProteinDataset,
        rng: jt.Array,
    ) -> dict[str, float]:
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
    num_t_draws: int = 16,
    num_cond_samples: int = 1_024,
    num_uncond_samples: int = 1_024,
    inpaint_fracs: Sequence[float] = _DEFAULT_TEST_SPAN_FRACS,
    run_retrieval: bool = True,
    run_diversity: bool = True,
    family_samples_per_family: int = 4,
    num_inpaint_samples: int = 256,
    num_within_cond_targets: int = 32,
    within_cond_k: int = 16,
    retrieval_cpus: int = 1,
) -> dict[str, float]:
    """Runs Tier 3 full test evaluation: attribution, multi-frac spans, retrieval, and diversity.

    Args:
        params: Model parameters (either ``{"params": ...}`` or raw params dict).
        denoiser: Configured ``ProteinDenoiser`` module.
        test_dataset: Held-out test ``ProteinDataset``.
        metadata: Dataset normalization metadata and Pfam vocabulary.
        noise_config: Diffusion noise schedule configuration.
        sampling_config: Reverse diffusion sampler and CFG settings.
        rng: JAX PRNG key.
        buckets: Static length buckets for batched evaluation.
        batch_size: Evaluation and sampling batch size.
        train_dataset: Training split used as the ``phmmer`` reference database
            when ``run_retrieval=True``.
        num_t_draws: Number of stratified timestep draws per batch for attribution NELBO.
        num_cond_samples: Number of conditioned de novo samples.
        num_uncond_samples: Number of unconditional de novo samples.
        inpaint_fracs: Span mask fractions for deterministic inpaint/outpaint NLL & accuracy.
        run_retrieval: Whether to run ``pyhmmer`` novelty, family retrieval, and
            family-retention evaluation (requires ``train_dataset``).
        run_diversity: Whether to run ``pyopal`` global/within-condition pairwise
            identity diversity and positional entropy evaluation.
        family_samples_per_family: Conditioned samples per Pfam fold family for retrieval.
        num_inpaint_samples: Number of test sequences for inpaint/outpaint sampling eval.
        num_within_cond_targets: Number of targets for within-condition diversity eval.
        within_cond_k: Number of repeated completions per target for within-condition eval.
        retrieval_cpus: Worker threads passed to ``pyhmmer.hmmer.phmmer``.

    Returns:
        Flat ``dict[str, float]`` containing all Tier 3 test metrics.

    Raises:
        ValueError: If ``num_t_draws <= 0`` or ``run_retrieval=True`` with
            ``train_dataset=None``.
    """
    if num_t_draws <= 0:
        raise ValueError(f"num_t_draws must be positive, got {num_t_draws}.")
    if run_retrieval and train_dataset is None:
        raise ValueError("train_dataset must be provided when run_retrieval=True.")

    kernels = likelihood.build_eval_kernels(denoiser, noise_config, sampling_config)
    ctx = likelihood.make_eval_context(params, denoiser, kernels, buckets, batch_size)
    batches = likelihood.iter_eval_batches(ctx, test_dataset)
    rng_nelbo, rng_acc, rng_sample, rng_fam, rng_inpaint, rng_div = jax.random.split(rng, 6)

    nelbo = likelihood.evaluate_nelbo_modes(
        ctx,
        batches,
        rng_nelbo,
        modes=("uncond", "physchem_only", "family_only", "full"),
        num_t_draws=num_t_draws,
    )
    nll_uncond = nelbo["uncond"]
    nll_physchem = nelbo["physchem_only"]
    nll_family = nelbo["family_only"]
    nll_full = nelbo["full"]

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
    results.update(likelihood.evaluate_fixed_t_accuracy(ctx, batches, rng_acc))
    for frac in inpaint_fracs:
        results.update(
            likelihood.evaluate_span_likelihoods(ctx, batches, frac=frac, include_pct_suffix=True)
        )

    cond_seqs, uncond_seqs, gen_metrics = eval_sampling.sample_cond_and_uncond(
        ctx,
        test_dataset,
        rng_sample,
        num_cond_samples=num_cond_samples,
        num_uncond_samples=num_uncond_samples,
    )
    results.update(gen_metrics)

    ref_db: retrieval.ReferenceDatabase | None = None
    if run_retrieval and train_dataset is not None:
        ref_db = eval_sampling.build_reference_database(train_dataset)
        nov_uncond = (
            retrieval.phmmer_novelty_and_retrieval(uncond_seqs, ref_db, cpus=retrieval_cpus)
            if uncond_seqs
            else None
        )
        nov_cond = (
            retrieval.phmmer_novelty_and_retrieval(cond_seqs, ref_db, cpus=retrieval_cpus)
            if cond_seqs
            else None
        )
        if nov_uncond is not None:
            results.update({f"novelty_uncond/{key}": value for key, value in nov_uncond.items()})
        if nov_cond is not None:
            results.update({f"novelty_cond/{key}": value for key, value in nov_cond.items()})
        if nov_uncond is not None and nov_cond is not None:
            nov_all = retrieval.phmmer_novelty_and_retrieval(
                [*uncond_seqs, *cond_seqs], ref_db, cpus=retrieval_cpus
            )
            results.update({f"novelty/{key}": value for key, value in nov_all.items()})
        elif (nov_only := nov_uncond or nov_cond) is not None:
            results.update({f"novelty/{key}": value for key, value in nov_only.items()})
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

    return results
