"""Batched sampling, fidelity, retrieval, inpaint, and diversity evaluators."""

from collections.abc import Callable, Sequence
import math
from typing import Final

import immutabledict
import jax
import jax.numpy as jnp
import numpy as np

from tinyprot import jaxtypes as jt
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, vocab
from tinyprot.data import prompts as prompts_lib
from tinyprot.diffusion import metrics, retrieval, sampling
from tinyprot.training import eval_likelihood as likelihood

_TEST_INPAINT_SAMPLE_FRAC: Final = 0.30
_FIDELITY_KEY_PREFIXES: Final = ("r2_", "pearson_", "mae_")
_MAX_GLOBAL_DIVERSITY_SEQS: Final = 256
_MIN_WITHIN_COND_K: Final = 2


def _draw_dataset_indices(rng: jt.Array, dataset_len: int, count: int) -> np.ndarray:
    """Deterministically selects example indices from the dataset range."""
    seed = int(jax.random.bits(rng, dtype=jnp.uint32))
    return np.random.default_rng(seed).choice(dataset_len, size=count, replace=count > dataset_len)


def _de_novo_prompts_for_indices(
    dataset: data_source.ProteinDataset,
    indices: Sequence[int] | np.ndarray,
    max_aa_len: int,
) -> tuple[prompts_lib.PromptSpec, ...]:
    """Builds length-capped de novo prompts matching selected dataset lengths."""
    return tuple(
        prompts_lib.de_novo_prompt(
            min(len(dataset.sequences[int(idx)]), max_aa_len),
            max_seq_len=max_aa_len,
        )
        for idx in indices
    )


def _sample_prompts_batched(
    ctx: likelihood.EvalContext,
    jit_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    rng: jt.Array,
    prompts: Sequence[prompts_lib.PromptSpec],
    *,
    cond_cont: np.ndarray,
    cond_cont_mask: np.ndarray,
    cond_cat: np.ndarray,
) -> tuple[str, ...]:
    """Samples prompts in bucketed batches and returns sequences in input order.

    Groups prompts by static bucket length and pads trailing multi-batch
    remainders to avoid redundant JIT recompilations.

    Args:
        ctx: Evaluation context providing raw parameters, length buckets, and
            batch size.
        jit_sampler: JIT-compiled reverse-diffusion token sampler callable.
        rng: Base JAX PRNG key folded per sampled chunk.
        prompts: Prompt specifications to sample.
        cond_cont: Normalized continuous conditioning array aligned with
            prompts.
        cond_cont_mask: Boolean presence mask for continuous conditioning
            features aligned with prompts.
        cond_cat: Integer categorical conditioning array aligned with prompts.

    Returns:
        Decoded amino acid sequences in the original prompt order.
    """
    if not prompts:
        return ()

    grouped: dict[int, list[int]] = {bucket: [] for bucket in ctx.buckets}
    for idx, prompt in enumerate(prompts):
        grouped[batch_lib.select_bucket(int(prompt.tokens.shape[0]), ctx.buckets)].append(idx)

    decoded = [""] * len(prompts)
    chunk_counter = 0
    for bucket_len, indices in grouped.items():
        pad_remainder = len(indices) > ctx.batch_size
        for start in range(0, len(indices), ctx.batch_size):
            chunk_indices = indices[start : start + ctx.batch_size]
            real_count = len(chunk_indices)
            padded_indices = (
                chunk_indices + [chunk_indices[-1]] * (ctx.batch_size - real_count)
                if pad_remainder and real_count < ctx.batch_size
                else chunk_indices
            )
            initial_tokens, clamp_mask, seq_mask, residue_mask, lengths = sampling.collate_prompts(
                [prompts[idx] for idx in padded_indices],
                bucket_len,
            )
            idx_arr = np.asarray(padded_indices, dtype=np.int64)
            final_tokens = jit_sampler(
                ctx.raw_params,
                jax.random.fold_in(rng, chunk_counter),
                jnp.asarray(initial_tokens, dtype=jnp.int32),
                clamp_mask=jnp.asarray(clamp_mask, dtype=bool),
                seq_mask=jnp.asarray(seq_mask, dtype=bool),
                residue_mask=jnp.asarray(residue_mask, dtype=bool),
                lengths=jnp.asarray(lengths, dtype=jnp.int32),
                cond_cont=jnp.asarray(cond_cont[idx_arr], dtype=jnp.float32),
                cond_cont_mask=jnp.asarray(cond_cont_mask[idx_arr], dtype=bool),
                cond_cat=jnp.asarray(cond_cat[idx_arr], dtype=jnp.int32),
            )
            chunk_counter += 1
            tokens_np = np.asarray(final_tokens)[:real_count]
            for row_idx, prompt_idx in enumerate(chunk_indices):
                decoded[prompt_idx] = vocab.decode_tokens(tokens_np[row_idx])

    return tuple(decoded)


def _sample_from_dataset(
    ctx: likelihood.EvalContext,
    dataset: data_source.ProteinDataset,
    indices: Sequence[int] | np.ndarray,
    prompts: Sequence[prompts_lib.PromptSpec],
    rng: jt.Array,
) -> tuple[str, ...]:
    """Samples prompts conditioned on selected dataset target attributes."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    return _sample_prompts_batched(
        ctx,
        ctx.kernels.cond_sampler,
        rng,
        prompts,
        cond_cont=dataset.cond_cont[idx_arr],
        cond_cont_mask=dataset.cond_cont_mask[idx_arr],
        cond_cat=dataset.cond_cat[idx_arr],
    )


def sample_cond_and_uncond(
    ctx: likelihood.EvalContext,
    dataset: data_source.ProteinDataset,
    rng: jt.Array,
    *,
    num_cond_samples: int,
    num_uncond_samples: int,
) -> tuple[tuple[str, ...], tuple[str, ...], immutabledict.immutabledict[str, float]]:
    """Generates conditioned and unconditional de novo samples and computes metrics.

    Args:
        ctx: Evaluation context containing model parameters, samplers, and
            batching settings.
        dataset: Reference dataset supplying target lengths, conditioning
            attributes, and natural sequence distributions.
        rng: Base JAX PRNG key split across index selection and sampling.
        num_cond_samples: Number of conditioned de novo sequences to generate.
        num_uncond_samples: Number of unconditional de novo sequences to
            generate.

    Returns:
        Tuple containing conditioned sequences, unconditional sequences, and a
        flat immutable mapping of generation quality and conditioning fidelity
        metrics.
    """
    num_cont = ctx.denoiser.config.featurizer.num_cont_props
    rng_cond_idx, rng_cond_samp, rng_uncond_idx, rng_uncond_samp = jax.random.split(rng, 4)

    cond_seqs: tuple[str, ...] = ()
    cond_target_props: np.ndarray | None = None
    cond_target_mask: np.ndarray | None = None
    if num_cond_samples > 0:
        cond_indices = _draw_dataset_indices(rng_cond_idx, len(dataset), num_cond_samples)
        cond_prompts = _de_novo_prompts_for_indices(dataset, cond_indices, ctx.max_aa_len)
        cond_seqs = _sample_from_dataset(ctx, dataset, cond_indices, cond_prompts, rng_cond_samp)
        cond_target_props = dataset.raw_properties[cond_indices]
        cond_target_mask = dataset.cond_cont_mask[cond_indices]

    uncond_seqs: tuple[str, ...] = ()
    if num_uncond_samples > 0:
        uncond_indices = _draw_dataset_indices(rng_uncond_idx, len(dataset), num_uncond_samples)
        uncond_prompts = _de_novo_prompts_for_indices(dataset, uncond_indices, ctx.max_aa_len)
        # Intentionally pass all-null conditioning with cfg_scale=0.0 (uncond_sampler) so
        # unconditional evaluation matches nll_uncond, unlike sample_prompts which optionally
        # auto-fills log_length from property_stats.
        uncond_seqs = _sample_prompts_batched(
            ctx,
            ctx.kernels.uncond_sampler,
            rng_uncond_samp,
            uncond_prompts,
            cond_cont=np.zeros((num_uncond_samples, num_cont), dtype=np.float32),
            cond_cont_mask=np.zeros((num_uncond_samples, num_cont), dtype=bool),
            cond_cat=np.zeros((num_uncond_samples, 2), dtype=np.int32),
        )

    gen_metrics: dict[str, float] = {}
    if uncond_seqs:
        uncond_summary = metrics.summarize_generation_metrics(uncond_seqs, dataset.sequences)
        gen_metrics.update({f"gen/{key}": value for key, value in uncond_summary.items()})

    if cond_seqs:
        cond_summary = metrics.summarize_generation_metrics(
            cond_seqs,
            dataset.sequences,
            target_props=cond_target_props,
            target_mask=cond_target_mask,
        )
        for key, value in cond_summary.items():
            is_fidelity = key == "r2_mean" or key.startswith(_FIDELITY_KEY_PREFIXES)
            prefix = "gen" if not uncond_seqs or is_fidelity else "gen_cond"
            gen_metrics[f"{prefix}/{key}"] = value

    return cond_seqs, uncond_seqs, immutabledict.immutabledict(gen_metrics)


def build_reference_database(dataset: data_source.ProteinDataset) -> retrieval.ReferenceDatabase:
    """Converts a protein dataset into a homology retrieval reference database.

    Args:
        dataset: Protein dataset supplying accessions, sequences, fold family
            IDs, Pfam annotations, and superkingdom IDs.

    Returns:
        Reference database structured for homology novelty and retrieval
        searches.
    """
    return retrieval.ReferenceDatabase(
        accessions=dataset.accessions,
        sequences=dataset.sequences,
        fold_family_ids=tuple(int(x) for x in dataset.cond_cat[:, 1].tolist()),
        all_pfam_ids=tuple(frozenset(pfams) for pfams in dataset.all_pfam_ids),
        superkingdom_ids=tuple(int(x) for x in dataset.cond_cat[:, 0].tolist()),
    )


def _primary_pfam_for_example(
    dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    idx: int,
) -> str | None:
    """Returns the primary Pfam accession for a dataset example, if available."""
    fam_offset = int(dataset.cond_cat[idx, 1]) - data_source.FOLD_FAMILY_OFFSET
    if 0 <= fam_offset < len(metadata.fold_families):
        return metadata.fold_families[fam_offset]
    if dataset.all_pfam_ids[idx]:
        return dataset.all_pfam_ids[idx][0]
    return None


def evaluate_family_retrieval(
    ctx: likelihood.EvalContext,
    *,
    train_dataset: data_source.ProteinDataset,
    test_dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    ref_db: retrieval.ReferenceDatabase,
    rng: jt.Array,
    samples_per_family: int,
    retrieval_cpus: int,
) -> immutabledict.immutabledict[str, float]:
    """Generates fold-family-conditioned sequences and runs phmmer retrieval.

    Args:
        ctx: Evaluation context containing model parameters and conditioned
            sampler.
        train_dataset: Training split used first to sample representative
            lengths and superkingdoms for each fold family.
        test_dataset: Held-out split used as fallback when a family has no
            training examples.
        metadata: Dataset metadata providing fold family vocabulary and length
            normalization statistics.
        ref_db: Digitized homology reference database built from training
            sequences.
        rng: JAX PRNG key for selecting reference lengths and sampling.
        samples_per_family: Number of sequences to generate per fold family.
        retrieval_cpus: Number of worker threads for phmmer homology search.

    Returns:
        Immutable mapping of prefixed fold-family retrieval and novelty metrics,
        or an empty mapping when sampling is disabled or no families exist.
    """
    if samples_per_family <= 0 or not metadata.fold_families:
        return immutabledict.immutabledict()

    num_cont = ctx.denoiser.config.featurizer.num_cont_props
    has_superkingdom = ctx.denoiser.config.featurizer.num_superkingdoms > 0
    seed = int(jax.random.bits(jax.random.fold_in(rng, 0), dtype=jnp.uint32))
    np_rng = np.random.default_rng(seed)
    train_fam_ids = train_dataset.cond_cat[:, 1]
    test_fam_ids = test_dataset.cond_cat[:, 1]
    mean_log_len = np.float32(metadata.property_stats.mean[0])
    std_log_len = np.float32(metadata.property_stats.std[0])

    total = len(metadata.fold_families) * samples_per_family
    cond_cont = np.zeros((total, num_cont), dtype=np.float32)
    cond_mask = np.zeros((total, num_cont), dtype=bool)
    cond_cat = np.zeros((total, 2), dtype=np.int32)
    family_prompts: list[prompts_lib.PromptSpec] = []
    target_pfams: list[str | None] = []
    target_superkingdoms: list[int | None] | None = [] if has_superkingdom else None

    row = 0
    for fam_idx, pfam_id in enumerate(metadata.fold_families):
        fam_id = data_source.FOLD_FAMILY_OFFSET + fam_idx
        train_matches = np.flatnonzero(train_fam_ids == fam_id)
        test_matches = np.flatnonzero(test_fam_ids == fam_id)
        if train_matches.size > 0:
            source_ds, pool = train_dataset, train_matches
        elif test_matches.size > 0:
            source_ds, pool = test_dataset, test_matches
        else:
            source_ds, pool = test_dataset, np.arange(len(test_dataset))

        chosen = np_rng.choice(
            pool, size=samples_per_family, replace=samples_per_family > pool.size
        )
        for ref_i in chosen.tolist():
            seq_len = min(len(source_ds.sequences[ref_i]), ctx.max_aa_len)
            sk_id = int(source_ds.cond_cat[ref_i, 0]) if has_superkingdom else 0
            family_prompts.append(prompts_lib.de_novo_prompt(seq_len, max_seq_len=ctx.max_aa_len))
            cond_cont[row, 0] = (np.float32(math.log(seq_len)) - mean_log_len) / std_log_len
            cond_mask[row, 0] = True
            cond_cat[row] = (sk_id, fam_id)
            target_pfams.append(pfam_id)
            if target_superkingdoms is not None:
                target_superkingdoms.append(sk_id if sk_id > 0 else None)
            row += 1

    generated = _sample_prompts_batched(
        ctx,
        ctx.kernels.cond_sampler,
        jax.random.fold_in(rng, 1),
        family_prompts,
        cond_cont=cond_cont,
        cond_cont_mask=cond_mask,
        cond_cat=cond_cat,
    )
    ret_metrics = retrieval.phmmer_novelty_and_retrieval(
        generated,
        ref_db,
        target_pfams=target_pfams,
        target_superkingdoms=target_superkingdoms,
        cpus=retrieval_cpus,
    )
    return immutabledict.immutabledict(
        {f"retrieval/{key}": value for key, value in ret_metrics.items()}
    )


def _build_span_prompts(
    dataset: data_source.ProteinDataset,
    indices: Sequence[int],
    mode: likelihood.SpanMode,
    frac: float,
) -> tuple[tuple[prompts_lib.PromptSpec, ...], tuple[np.ndarray, ...], tuple[tuple[int, ...], ...]]:
    """Builds clamped span prompts and seam positions for completion evaluation.

    Args:
        dataset: Protein dataset supplying ground-truth sequences.
        indices: Dataset example indices to convert into span completion
            prompts.
        mode: Deterministic span masking mode selecting internal inpainting or
            terminal outpainting.
        frac: Fraction of each sequence to mask as the active completion region.

    Returns:
        Tuple of prompt specifications, per-sequence boolean active residue
        masks, and per-sequence boundary splice indices where masked and clamped
        regions meet.
    """
    examples = [dataset[idx] for idx in indices]
    pad_len = max(int(ex.tokens.shape[0]) for ex in examples)
    collated = batch_lib.collate_examples(examples, pad_len=pad_len)
    active_batch = np.asarray(likelihood.make_span_mask(collated, mode, frac), dtype=bool)

    prompt_specs: list[prompts_lib.PromptSpec] = []
    active_res_masks: list[np.ndarray] = []
    splice_positions: list[tuple[int, ...]] = []

    for row_idx, ds_idx in enumerate(indices):
        seq = dataset.sequences[ds_idx]
        seq_len = len(seq)
        active_res = active_batch[row_idx, 1 : seq_len + 1].copy()
        tokens = vocab.encode_sequence(seq)
        tokens[1:-1] = np.where(active_res, np.int32(vocab.MASK_ID), tokens[1:-1])
        clamp_mask = np.ones(seq_len + 2, dtype=bool)
        clamp_mask[1:-1] = ~active_res
        prompt_specs.append(
            prompts_lib.PromptSpec(tokens=tokens, clamp_mask=clamp_mask, seq_len=seq_len)
        )
        active_res_masks.append(active_res)
        splice_positions.append(
            tuple(pos for pos in range(1, seq_len) if bool(active_res[pos - 1] != active_res[pos]))
        )

    return tuple(prompt_specs), tuple(active_res_masks), tuple(splice_positions)


def _score_span_completions(
    orig_seqs: Sequence[str],
    completed: Sequence[str],
    active_masks: Sequence[np.ndarray],
) -> tuple[float, float]:
    """Computes clamp integrity and span recovery identity over completions.

    Args:
        orig_seqs: Ground-truth amino acid sequences before span masking.
        completed: Model-completed amino acid sequences aligned with originals.
        active_masks: Per-sequence boolean masks marking residues that were
            unclamped and regenerated.

    Returns:
        Pair of scalar fractions giving exact preservation rate on clamped
        residues and amino acid recovery identity on active span residues.
    """
    clamped_total = clamped_matches = active_total = active_matches = 0
    for orig, comp, active_res in zip(orig_seqs, completed, active_masks, strict=True):
        same_len = len(comp) == len(orig)
        for pos, is_active in enumerate(active_res.tolist()):
            same = int(same_len and comp[pos] == orig[pos])
            if is_active:
                active_total += 1
                active_matches += same
            else:
                clamped_total += 1
                clamped_matches += same
    clamp_integrity = clamped_matches / float(clamped_total) if clamped_total > 0 else 1.0
    span_recovery_id = active_matches / float(active_total) if active_total > 0 else 0.0
    return clamp_integrity, span_recovery_id


def evaluate_inpaint_outpaint_sampling(
    ctx: likelihood.EvalContext,
    test_dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    *,
    ref_db: retrieval.ReferenceDatabase | None,
    rng: jt.Array,
    num_inpaint_samples: int,
    retrieval_cpus: int,
) -> immutabledict.immutabledict[str, float]:
    """Evaluates span completions for integrity, recovery, seams, and retention.

    Runs sampling across internal inpainting, N-terminal outpainting, and
    C-terminal outpainting modes and aggregates per-mode and mean metrics.

    Args:
        ctx: Evaluation context containing model parameters and conditioned
            sampler.
        test_dataset: Held-out dataset supplying ground-truth sequences and
            conditioning targets.
        metadata: Dataset metadata used to look up primary Pfam labels.
        ref_db: Optional digitized reference database for homology-based fold
            family retention scoring.
        rng: JAX PRNG key for selecting examples and sampling across span modes.
        num_inpaint_samples: Maximum number of test sequences to evaluate.
        retrieval_cpus: Number of worker threads for phmmer retention search.

    Returns:
        Immutable mapping of per-mode and aggregated span completion metrics,
        or an empty mapping when no sequences are evaluated.
    """
    n_eval = min(num_inpaint_samples, len(test_dataset))
    if n_eval <= 0:
        return immutabledict.immutabledict()

    rng_idx, rng_modes = jax.random.split(rng)
    indices = _draw_dataset_indices(rng_idx, len(test_dataset), n_eval).tolist()
    orig_seqs = [test_dataset.sequences[idx] for idx in indices]
    orig_pfams = [_primary_pfam_for_example(test_dataset, metadata, idx) for idx in indices]

    results: dict[str, float] = {}
    agg: dict[str, list[float]] = {
        "clamp_integrity": [],
        "span_recovery_id": [],
        "junction_2mer_jsd": [],
        "family_retention_acc": [],
    }

    for mode_idx, mode in enumerate(likelihood.SpanMode):
        span_prompts, active_masks, splice_positions = _build_span_prompts(
            test_dataset, indices, mode, _TEST_INPAINT_SAMPLE_FRAC
        )
        completed = _sample_from_dataset(
            ctx, test_dataset, indices, span_prompts, jax.random.fold_in(rng_modes, mode_idx)
        )
        clamp_integrity, span_recovery_id = _score_span_completions(
            orig_seqs, completed, active_masks
        )
        mode_scores = {
            "clamp_integrity": clamp_integrity,
            "span_recovery_id": span_recovery_id,
            "junction_2mer_jsd": metrics.junction_2mer_jsd(
                completed, test_dataset.sequences, splice_positions
            ),
        }
        if ref_db is not None:
            mode_scores["family_retention_acc"] = retrieval.phmmer_novelty_and_retrieval(
                completed, ref_db, target_pfams=orig_pfams, cpus=retrieval_cpus
            )["family_top1_acc"]
        for metric_key, value in mode_scores.items():
            results[f"inpaint_sample/{mode}_{metric_key}"] = value
            agg[metric_key].append(value)

    results.update({f"inpaint_sample/{k}": float(np.mean(v)) for k, v in agg.items() if v})
    return immutabledict.immutabledict(results)


def evaluate_diversity(
    ctx: likelihood.EvalContext,
    test_dataset: data_source.ProteinDataset,
    uncond_seqs: Sequence[str],
    *,
    rng: jt.Array,
    num_within_cond_targets: int,
    within_cond_k: int,
) -> immutabledict.immutabledict[str, float]:
    """Computes global and within-condition pairwise identity and entropy.

    Args:
        ctx: Evaluation context containing model parameters and conditioned
            sampler.
        test_dataset: Held-out dataset supplying target conditioning profiles
            and sequences for repeated sampling.
        uncond_seqs: Unconditional generated sequences scored for global
            pairwise sequence identity and clustering diversity.
        rng: JAX PRNG key for selecting target examples and repeated sampling.
        num_within_cond_targets: Number of distinct conditioning targets to
            sample repeatedly.
        within_cond_k: Number of repeated generations per target for
            within-condition pairwise identity and inpaint positional entropy.

    Returns:
        Immutable mapping of global and within-condition diversity metrics.
    """
    results: dict[str, float] = {}
    if uncond_seqs:
        gdiv = retrieval.pairwise_identity_diversity(
            uncond_seqs, max_seqs=min(len(uncond_seqs), _MAX_GLOBAL_DIVERSITY_SEQS)
        )
        results["diversity/global_pw_id_mean"] = gdiv["pw_id_mean"]
        results["diversity/global_pw_id_p95"] = gdiv["pw_id_p95"]
        results["diversity/effective_50id_cluster_ratio"] = gdiv["effective_50id_cluster_ratio"]

    n_targets = min(num_within_cond_targets, len(test_dataset))
    if n_targets <= 0 or within_cond_k < _MIN_WITHIN_COND_K:
        return immutabledict.immutabledict(results)

    rng_idx, rng_cond, rng_inpaint = jax.random.split(rng, 3)
    target_indices = _draw_dataset_indices(rng_idx, len(test_dataset), n_targets).tolist()
    repeated_indices = np.repeat(np.asarray(target_indices, dtype=np.int64), within_cond_k)

    cond_prompts = _de_novo_prompts_for_indices(test_dataset, repeated_indices, ctx.max_aa_len)
    cond_seqs = _sample_from_dataset(ctx, test_dataset, repeated_indices, cond_prompts, rng_cond)
    k = within_cond_k
    within_pw_ids = [
        retrieval.pairwise_identity_diversity(cond_seqs[i * k : (i + 1) * k], max_seqs=k)[
            "pw_id_mean"
        ]
        for i in range(n_targets)
    ]
    results["diversity/within_cond_pw_id_mean"] = float(np.mean(within_pw_ids))

    # Within-inpaint positional entropy across K completions of 30% internal spans.
    base_prompts, active_masks, _ = _build_span_prompts(
        test_dataset, target_indices, likelihood.SpanMode.INPAINT, _TEST_INPAINT_SAMPLE_FRAC
    )
    inpaint_seqs = _sample_from_dataset(
        ctx,
        test_dataset,
        repeated_indices,
        [p for p in base_prompts for _ in range(k)],
        rng_inpaint,
    )
    entropies = [
        metrics.positional_entropy(
            inpaint_seqs[i * k : (i + 1) * k], np.flatnonzero(active_masks[i]).tolist()
        )
        for i in range(n_targets)
    ]
    results["diversity/within_inpaint_pos_entropy"] = float(np.mean(entropies))
    return immutabledict.immutabledict(results)
