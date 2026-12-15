"""Tier 2 fast validation and Tier 3 full test evaluation runners."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Any, Final, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, vocab
from tinyprot.data import prompts as prompts_lib
from tinyprot.diffusion import losses as losses_lib
from tinyprot.diffusion import masking, metrics, retrieval, sampling
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import train as train_lib

_CondMode = Literal["full", "uncond", "physchem_only", "family_only"]
_SpanMode = Literal["inpaint", "outpaint_n", "outpaint_c"]

_FIXED_T_LEVELS: Final[tuple[tuple[str, float], ...]] = (
    ("acc_t15", 0.15),
    ("acc_t50", 0.50),
    ("acc_t85", 0.85),
)
_VAL_SPAN_FRAC: Final[float] = 0.25
_TEST_INPAINT_SAMPLE_FRAC: Final[float] = 0.30
_DEFAULT_TEST_SPAN_FRACS: Final[tuple[float, ...]] = (0.15, 0.30, 0.50)
_SPAN_MODES: Final[tuple[_SpanMode, ...]] = ("inpaint", "outpaint_n", "outpaint_c")
_FIDELITY_KEY_PREFIXES: Final[tuple[str, ...]] = ("r2_", "pearson_", "mae_")
_MAX_EXP_NLL: Final[float] = 700.0
_MAX_GLOBAL_DIVERSITY_SEQS: Final[int] = 256
_MIN_WITHIN_COND_K: Final[int] = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _BatchEvalFns:
    """JIT-compiled per-batch evaluation and sampling primitives."""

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


def _split_variables_and_params(
    params: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Normalizes either a Flax VariableDict ``{"params": ...}`` or raw params dict."""
    if "params" in params and isinstance(params["params"], Mapping):
        return params, params["params"]
    return {"params": params}, params


def _safe_exp(value: float) -> float:
    """Computes ``exp(value)`` cleanly without raising ``OverflowError``."""
    if math.isnan(value):
        return float("nan")
    if value > _MAX_EXP_NLL:
        return float("inf")
    return math.exp(value)


def _apply_cond_mode(
    batch: batch_lib.ProteinBatch,
    mode: _CondMode,
) -> batch_lib.ProteinBatch:
    """Returns a copy of ``batch`` with conditioning zeroed according to ``mode``."""
    if mode == "full":
        return batch
    if mode == "uncond":
        return dataclasses.replace(
            batch,
            cond_cont=jnp.zeros_like(batch.cond_cont),
            cond_cont_mask=jnp.zeros_like(batch.cond_cont_mask),
            cond_cat=jnp.zeros_like(batch.cond_cat),
        )
    if mode == "physchem_only":
        return dataclasses.replace(
            batch,
            cond_cat=jnp.zeros_like(batch.cond_cat),
        )
    if mode == "family_only":
        return dataclasses.replace(
            batch,
            cond_cont=jnp.zeros_like(batch.cond_cont),
            cond_cont_mask=jnp.zeros_like(batch.cond_cont_mask),
            cond_cat=batch.cond_cat.at[:, 0].set(jnp.int32(0)),
        )
    raise ValueError(f"Unsupported conditioning mode: {mode!r}.")


def _build_batch_eval_fns(
    denoiser: denoiser_lib.ProteinDenoiser,
    noise_config: config_lib.NoiseConfig,
) -> _BatchEvalFns:
    """Constructs JIT-compiled batch helpers reused across evaluation batches."""
    default_masking = config_lib.DEFAULT_MASKING_CONFIG

    @jax.jit
    def nelbo_batch(
        variables: Mapping[str, Any],
        batch: batch_lib.ProteinBatch,
        rng: jt.Array,
    ) -> tuple[jax.Array, jax.Array]:
        masked = masking.corrupt_batch(
            rng,
            batch,
            noise_config,
            default_masking,
            use_active_region=False,
        )
        logits = denoiser_lib.forward_batch(
            denoiser,
            variables,
            batch,
            masked.t,
            tokens=masked.noisy_tokens,
            training=False,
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
            rng,
            batch,
            noise_config,
            default_masking,
            use_active_region=False,
            t=t_vec,
        )
        logits = denoiser_lib.forward_batch(
            denoiser,
            variables,
            batch,
            masked.t,
            tokens=masked.noisy_tokens,
            training=False,
        )
        valid_aa = (batch.tokens >= jnp.int32(0)) & (batch.tokens < jnp.int32(vocab.NUM_AA))
        eval_mask = masked.masked_positions & valid_aa
        preds = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        num_correct = jnp.sum(eval_mask & (preds == batch.tokens), dtype=jnp.int32)
        num_masked = jnp.sum(eval_mask, dtype=jnp.int32)
        return num_correct, num_masked

    @jax.jit
    def span_eval_batch(
        variables: Mapping[str, Any],
        batch: batch_lib.ProteinBatch,
        active_mask: jt.Bool[jt.Array, "batch seq"],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        noisy_tokens = jnp.where(active_mask, jnp.int32(vocab.MASK_ID), batch.tokens)
        t_ones = jnp.ones((batch.tokens.shape[0],), dtype=jnp.float32)
        logits = denoiser_lib.forward_batch(
            denoiser,
            variables,
            batch,
            t_ones,
            tokens=noisy_tokens,
            training=False,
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
        pos1_mask = eval_mask[:, 1]
        pos1_correct = jnp.sum(pos1_mask & (preds[:, 1] == batch.tokens[:, 1]), dtype=jnp.int32)
        pos1_count = jnp.sum(pos1_mask, dtype=jnp.int32)
        return ce_sum, num_tokens, num_correct, pos1_correct, pos1_count

    return _BatchEvalFns(
        nelbo_batch=nelbo_batch,
        fixed_t_acc_batch=fixed_t_acc_batch,
        span_eval_batch=span_eval_batch,
    )


def _make_jit_token_sampler(
    denoiser: denoiser_lib.ProteinDenoiser,
    noise_config: config_lib.NoiseConfig,
    sampling_config: config_lib.SamplingConfig,
) -> Callable[..., jt.Int[jt.Array, "batch seq"]]:
    """Builds a JIT-compiled reverse-diffusion token sampler for static buckets."""

    @jax.jit
    def sample_fn(  # noqa: PLR0917
        raw_params: Mapping[str, Any],
        rng: jt.Array,
        initial_tokens: jt.Int[jt.Array, "batch seq"],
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


def _draw_dataset_indices(rng: jt.Array, dataset_len: int, count: int) -> np.ndarray:
    """Deterministically selects ``count`` example indices from ``range(dataset_len)``."""
    seed = int(jax.random.bits(rng, dtype=jnp.uint32))
    np_rng = np.random.default_rng(seed)
    return np_rng.choice(dataset_len, size=count, replace=count > dataset_len)


def _sample_prompts_batched(
    raw_params: Mapping[str, Any],
    jit_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    rng: jt.Array,
    prompts: Sequence[prompts_lib.PromptSpec],
    *,
    cond_cont: np.ndarray,
    cond_cont_mask: np.ndarray,
    cond_cat: np.ndarray,
    buckets: Sequence[int],
    batch_size: int,
) -> list[str]:
    """Samples prompts in bucketed batches and returns decoded sequences in input order."""
    if not prompts:
        return []

    validated_buckets = config_lib.validate_buckets(buckets)
    grouped: dict[int, list[int]] = {bucket: [] for bucket in validated_buckets}
    for idx, prompt in enumerate(prompts):
        bucket_len = batch_lib.select_bucket(int(prompt.tokens.shape[0]), validated_buckets)
        grouped[bucket_len].append(idx)

    decoded: list[str] = [""] * len(prompts)
    chunk_counter = 0
    for bucket_len, indices in grouped.items():
        for start in range(0, len(indices), batch_size):
            chunk_indices = indices[start : start + batch_size]
            chunk_len = len(chunk_indices)
            initial_tokens = np.full((chunk_len, bucket_len), vocab.PAD_ID, dtype=np.int32)
            clamp_mask = np.ones((chunk_len, bucket_len), dtype=bool)
            seq_mask = np.zeros((chunk_len, bucket_len), dtype=bool)
            lengths = np.empty(chunk_len, dtype=np.int32)

            for row_idx, prompt_idx in enumerate(chunk_indices):
                prompt = prompts[prompt_idx]
                tok_len = int(prompt.tokens.shape[0])
                initial_tokens[row_idx, :tok_len] = prompt.tokens
                clamp_mask[row_idx, :tok_len] = prompt.clamp_mask
                seq_mask[row_idx, :tok_len] = True
                lengths[row_idx] = tok_len

            residue_mask = (
                seq_mask
                & (initial_tokens != vocab.BOS_ID)
                & (initial_tokens != vocab.EOS_ID)
                & (initial_tokens != vocab.PAD_ID)
            )
            clamp_mask = clamp_mask | (~residue_mask)

            idx_arr = np.asarray(chunk_indices, dtype=np.int64)
            chunk_rng = jax.random.fold_in(rng, chunk_counter)
            chunk_counter += 1
            final_tokens = jit_sampler(
                raw_params,
                chunk_rng,
                jnp.asarray(initial_tokens, dtype=jnp.int32),
                jnp.asarray(clamp_mask, dtype=bool),
                jnp.asarray(seq_mask, dtype=bool),
                jnp.asarray(residue_mask, dtype=bool),
                jnp.asarray(lengths, dtype=jnp.int32),
                jnp.asarray(cond_cont[idx_arr], dtype=jnp.float32),
                jnp.asarray(cond_cont_mask[idx_arr], dtype=bool),
                jnp.asarray(cond_cat[idx_arr], dtype=jnp.int32),
            )
            tokens_np = np.asarray(final_tokens)
            for row_idx, prompt_idx in enumerate(chunk_indices):
                decoded[prompt_idx] = vocab.decode_tokens(tokens_np[row_idx])

    return decoded


def _evaluate_nelbo_modes(
    variables: Mapping[str, Any],
    batches: Sequence[batch_lib.ProteinBatch],
    eval_fns: _BatchEvalFns,
    rng: jt.Array,
    *,
    modes: Sequence[_CondMode],
    num_t_draws: int,
) -> dict[_CondMode, float]:
    """Computes paired exact unweighted NELBO across conditioning modes."""
    nll_sums: dict[_CondMode, float] = dict.fromkeys(modes, 0.0)
    counts: dict[_CondMode, int] = dict.fromkeys(modes, 0)
    for draw_idx in range(num_t_draws):
        draw_rng = jax.random.fold_in(rng, draw_idx)
        for batch_idx, batch in enumerate(batches):
            batch_rng = jax.random.fold_in(draw_rng, batch_idx)
            for mode in modes:
                ablated = _apply_cond_mode(batch, mode)
                nll_sum, count = eval_fns.nelbo_batch(variables, ablated, batch_rng)
                nll_sums[mode] += float(nll_sum)
                counts[mode] += int(count)
    return {
        mode: nll_sums[mode] / float(counts[mode]) if counts[mode] > 0 else float("nan")
        for mode in modes
    }


def _evaluate_fixed_t_accuracy(
    variables: Mapping[str, Any],
    batches: Sequence[batch_lib.ProteinBatch],
    eval_fns: _BatchEvalFns,
    rng: jt.Array,
) -> dict[str, float]:
    """Computes masked recovery accuracy at fixed noise levels ``t in {0.15, 0.50, 0.85}``."""
    results: dict[str, float] = {}
    for level_idx, (metric_name, t_val) in enumerate(_FIXED_T_LEVELS):
        level_rng = jax.random.fold_in(rng, level_idx)
        t_scalar = jnp.float32(t_val)
        total_correct = 0
        total_masked = 0
        for batch_idx, batch in enumerate(batches):
            batch_rng = jax.random.fold_in(level_rng, batch_idx)
            correct, masked = eval_fns.fixed_t_acc_batch(variables, batch, batch_rng, t_scalar)
            total_correct += int(correct)
            total_masked += int(masked)
        results[metric_name] = total_correct / float(total_masked) if total_masked > 0 else 0.0
    return results


def _make_span_mask(
    batch: batch_lib.ProteinBatch,
    mode: _SpanMode,
    frac: float,
) -> jt.Bool[jt.Array, "batch seq"]:
    """Creates a deterministic inpaint or N-/C-terminal outpaint mask for ``batch``."""
    if mode == "inpaint":
        return masking.make_inpaint_span_mask(batch.residue_mask, batch.lengths, frac=frac)
    if mode == "outpaint_n":
        return masking.make_outpaint_prefix_mask(batch.residue_mask, batch.lengths, frac=frac)
    if mode == "outpaint_c":
        return masking.make_outpaint_suffix_mask(batch.residue_mask, batch.lengths, frac=frac)
    raise ValueError(f"Unsupported span mode: {mode!r}.")


def _evaluate_span_likelihoods(
    variables: Mapping[str, Any],
    batches: Sequence[batch_lib.ProteinBatch],
    eval_fns: _BatchEvalFns,
    frac: float,
    *,
    include_pct_suffix: bool = False,
) -> dict[str, float]:
    """Computes deterministic inpaint and N-/C-outpaint NLL and accuracy."""
    pct_tag = f"_{round(frac * 100)}" if include_pct_suffix else ""
    results: dict[str, float] = {}
    for mode in _SPAN_MODES:
        ce_total = 0.0
        tok_total = 0
        correct_total = 0
        pos1_correct_total = 0
        pos1_count_total = 0
        for batch in batches:
            active_mask = _make_span_mask(batch, mode, frac)
            ce_sum, num_tok, num_correct, pos1_correct, pos1_count = eval_fns.span_eval_batch(
                variables,
                batch,
                active_mask,
            )
            ce_total += float(ce_sum)
            tok_total += int(num_tok)
            correct_total += int(num_correct)
            pos1_correct_total += int(pos1_correct)
            pos1_count_total += int(pos1_count)
        prefix = f"{mode}{pct_tag}"
        results[f"{prefix}_nll"] = ce_total / float(tok_total) if tok_total > 0 else float("nan")
        results[f"{prefix}_acc"] = correct_total / float(tok_total) if tok_total > 0 else 0.0
        if mode == "outpaint_n":
            results[f"{prefix}_init_M_acc"] = (
                pos1_correct_total / float(pos1_count_total) if pos1_count_total > 0 else 0.0
            )
    return results


def _sample_cond_and_uncond(
    raw_params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    *,
    cond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    uncond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    rng: jt.Array,
    buckets: Sequence[int],
    batch_size: int,
    num_cond_samples: int,
    num_uncond_samples: int,
) -> tuple[list[str], list[str], dict[str, float]]:
    """Generates conditioned and unconditional de novo samples and computes metrics."""
    max_aa_len = denoiser.config.trunk.max_seq_len - 2
    num_cont = denoiser.config.featurizer.num_cont_props
    rng_cond_idx, rng_cond_samp, rng_uncond_idx, rng_uncond_samp = jax.random.split(rng, 4)

    cond_seqs: list[str] = []
    cond_target_props: np.ndarray | None = None
    cond_target_mask: np.ndarray | None = None
    if num_cond_samples > 0:
        cond_indices = _draw_dataset_indices(rng_cond_idx, len(dataset), num_cond_samples)
        cond_prompts = [
            prompts_lib.de_novo_prompt(len(dataset.sequences[int(idx)]), max_seq_len=max_aa_len)
            for idx in cond_indices
        ]
        cond_seqs = _sample_prompts_batched(
            raw_params,
            cond_sampler,
            rng_cond_samp,
            cond_prompts,
            cond_cont=dataset.cond_cont[cond_indices],
            cond_cont_mask=dataset.cond_cont_mask[cond_indices],
            cond_cat=dataset.cond_cat[cond_indices],
            buckets=buckets,
            batch_size=batch_size,
        )
        cond_target_props = dataset.raw_properties[cond_indices]
        cond_target_mask = dataset.cond_cont_mask[cond_indices]

    uncond_seqs: list[str] = []
    if num_uncond_samples > 0:
        uncond_indices = _draw_dataset_indices(rng_uncond_idx, len(dataset), num_uncond_samples)
        uncond_prompts = [
            prompts_lib.de_novo_prompt(len(dataset.sequences[int(idx)]), max_seq_len=max_aa_len)
            for idx in uncond_indices
        ]
        # Pass zeroed conditioning (uncond_sampler runs at cfg_scale=0.0).
        del metadata  # Unused when cfg_scale=0.0.
        uncond_seqs = _sample_prompts_batched(
            raw_params,
            uncond_sampler,
            rng_uncond_samp,
            uncond_prompts,
            cond_cont=np.zeros((num_uncond_samples, num_cont), dtype=np.float32),
            cond_cont_mask=np.zeros((num_uncond_samples, num_cont), dtype=bool),
            cond_cat=np.zeros((num_uncond_samples, 2), dtype=np.int32),
            buckets=buckets,
            batch_size=batch_size,
        )

    gen_metrics: dict[str, float] = {}
    if uncond_seqs:
        uncond_summary = metrics.summarize_generation_metrics(uncond_seqs, dataset.sequences)
        for key, value in uncond_summary.items():
            gen_metrics[f"gen/{key}"] = value

    if cond_seqs:
        cond_summary = metrics.summarize_generation_metrics(
            cond_seqs,
            dataset.sequences,
            target_props=cond_target_props,
            target_mask=cond_target_mask,
        )
        for key, value in cond_summary.items():
            is_fidelity = key == "r2_mean" or key.startswith(_FIDELITY_KEY_PREFIXES)
            if not uncond_seqs or is_fidelity:
                gen_metrics[f"gen/{key}"] = value
            else:
                gen_metrics[f"gen_cond/{key}"] = value

    return cond_seqs, uncond_seqs, gen_metrics


def _build_reference_database(dataset: data_source.ProteinDataset) -> retrieval.ReferenceDatabase:
    """Converts a ``ProteinDataset`` into a ``retrieval.ReferenceDatabase``."""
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
    """Returns the primary Pfam accession for ``dataset[idx]``, or ``None``."""
    fam_id = int(dataset.cond_cat[idx, 1])
    fam_offset = fam_id - data_source.FOLD_FAMILY_OFFSET
    if 0 <= fam_offset < len(metadata.fold_families):
        return metadata.fold_families[fam_offset]
    if dataset.all_pfam_ids[idx]:
        return dataset.all_pfam_ids[idx][0]
    return None


def _evaluate_family_retrieval(
    raw_params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    cond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    *,
    train_dataset: data_source.ProteinDataset,
    test_dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    ref_db: retrieval.ReferenceDatabase,
    rng: jt.Array,
    buckets: Sequence[int],
    batch_size: int,
    samples_per_family: int,
    retrieval_cpus: int,
) -> dict[str, float]:
    """Generates fold-family-conditioned sequences and runs ``phmmer`` retrieval."""
    if samples_per_family <= 0 or not metadata.fold_families:
        return {}

    max_aa_len = denoiser.config.trunk.max_seq_len - 2
    num_cont = denoiser.config.featurizer.num_cont_props
    seed = int(jax.random.bits(jax.random.fold_in(rng, 0), dtype=jnp.uint32))
    np_rng = np.random.default_rng(seed)

    train_fam_ids = train_dataset.cond_cat[:, 1]
    test_fam_ids = test_dataset.cond_cat[:, 1]

    family_prompts: list[prompts_lib.PromptSpec] = []
    cond_cont_rows: list[np.ndarray] = []
    cond_mask_rows: list[np.ndarray] = []
    cond_cat_rows: list[np.ndarray] = []
    target_pfams: list[str | None] = []
    target_superkingdoms: list[int | None] = []

    mean_log_len = np.float32(metadata.property_stats.mean[0])
    std_log_len = np.float32(metadata.property_stats.std[0])

    for fam_idx, pfam_id in enumerate(metadata.fold_families):
        fam_id = data_source.FOLD_FAMILY_OFFSET + fam_idx
        train_matches = np.flatnonzero(train_fam_ids == fam_id)
        test_matches = np.flatnonzero(test_fam_ids == fam_id)
        if train_matches.size > 0:
            source_ds = train_dataset
            pool = train_matches
        elif test_matches.size > 0:
            source_ds = test_dataset
            pool = test_matches
        else:
            source_ds = test_dataset
            pool = np.arange(len(test_dataset))

        chosen = np_rng.choice(
            pool, size=samples_per_family, replace=samples_per_family > pool.size
        )
        for ref_i in chosen.tolist():
            seq_len = min(len(source_ds.sequences[ref_i]), max_aa_len)
            sk_id = int(source_ds.cond_cat[ref_i, 0])
            family_prompts.append(prompts_lib.de_novo_prompt(seq_len, max_seq_len=max_aa_len))

            cont_row = np.zeros(num_cont, dtype=np.float32)
            mask_row = np.zeros(num_cont, dtype=bool)
            cont_row[0] = (np.float32(math.log(seq_len)) - mean_log_len) / std_log_len
            mask_row[0] = True
            cond_cont_rows.append(cont_row)
            cond_mask_rows.append(mask_row)
            cond_cat_rows.append(np.array([sk_id, fam_id], dtype=np.int32))
            target_pfams.append(pfam_id)
            target_superkingdoms.append(sk_id if sk_id > 0 else None)

    generated = _sample_prompts_batched(
        raw_params,
        cond_sampler,
        jax.random.fold_in(rng, 1),
        family_prompts,
        cond_cont=np.stack(cond_cont_rows, axis=0),
        cond_cont_mask=np.stack(cond_mask_rows, axis=0),
        cond_cat=np.stack(cond_cat_rows, axis=0),
        buckets=buckets,
        batch_size=batch_size,
    )
    ret_metrics = retrieval.phmmer_novelty_and_retrieval(
        generated,
        ref_db,
        target_pfams=target_pfams,
        target_superkingdoms=target_superkingdoms,
        cpus=retrieval_cpus,
    )
    return {f"retrieval/{key}": value for key, value in ret_metrics.items()}


def _build_span_prompts(
    dataset: data_source.ProteinDataset,
    indices: Sequence[int],
    mode: _SpanMode,
    frac: float,
) -> tuple[list[prompts_lib.PromptSpec], list[np.ndarray], list[list[int]]]:
    """Builds clamped ``PromptSpec`` objects and seam positions for span evaluation."""
    examples = [dataset[idx] for idx in indices]
    pad_len = max(int(ex.tokens.shape[0]) for ex in examples)
    collated = batch_lib.collate_examples(examples, pad_len=pad_len)
    active_batch = np.asarray(_make_span_mask(collated, mode, frac), dtype=bool)

    prompt_specs: list[prompts_lib.PromptSpec] = []
    active_res_masks: list[np.ndarray] = []
    splice_positions: list[list[int]] = []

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
        seams = [pos for pos in range(1, seq_len) if bool(active_res[pos - 1] != active_res[pos])]
        splice_positions.append(seams)

    return prompt_specs, active_res_masks, splice_positions


def _evaluate_inpaint_outpaint_sampling(
    raw_params: Mapping[str, Any],
    cond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    test_dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    ref_db: retrieval.ReferenceDatabase,
    *,
    rng: jt.Array,
    buckets: Sequence[int],
    batch_size: int,
    num_inpaint_samples: int,
    retrieval_cpus: int,
) -> dict[str, float]:
    """Runs inpaint/outpaint sampling checking clamp integrity, recovery, seams, and retention."""
    n_eval = min(num_inpaint_samples, len(test_dataset))
    if n_eval <= 0:
        return {}

    rng_idx, rng_modes = jax.random.split(rng)
    indices = _draw_dataset_indices(rng_idx, len(test_dataset), n_eval).tolist()
    orig_seqs = [test_dataset.sequences[idx] for idx in indices]
    orig_pfams = [_primary_pfam_for_example(test_dataset, metadata, idx) for idx in indices]
    idx_arr = np.asarray(indices, dtype=np.int64)

    results: dict[str, float] = {}
    agg_clamp: list[float] = []
    agg_recovery: list[float] = []
    agg_jsd: list[float] = []
    agg_retention: list[float] = []

    for mode_idx, mode in enumerate(_SPAN_MODES):
        span_prompts, active_masks, splice_positions = _build_span_prompts(
            test_dataset,
            indices,
            mode,
            _TEST_INPAINT_SAMPLE_FRAC,
        )
        completed = _sample_prompts_batched(
            raw_params,
            cond_sampler,
            jax.random.fold_in(rng_modes, mode_idx),
            span_prompts,
            cond_cont=test_dataset.cond_cont[idx_arr],
            cond_cont_mask=test_dataset.cond_cont_mask[idx_arr],
            cond_cat=test_dataset.cond_cat[idx_arr],
            buckets=buckets,
            batch_size=batch_size,
        )

        clamped_total = 0
        clamped_matches = 0
        active_total = 0
        active_matches = 0
        for orig, comp, active_res in zip(orig_seqs, completed, active_masks, strict=True):
            for pos, is_active in enumerate(active_res.tolist()):
                same = pos < len(comp) and comp[pos] == orig[pos]
                if is_active:
                    active_total += 1
                    active_matches += int(same)
                else:
                    clamped_total += 1
                    clamped_matches += int(same)

        clamp_integrity = clamped_matches / float(clamped_total) if clamped_total > 0 else 1.0
        span_recovery_id = active_matches / float(active_total) if active_total > 0 else 0.0
        seam_jsd = metrics.junction_2mer_jsd(completed, test_dataset.sequences, splice_positions)
        ret = retrieval.phmmer_novelty_and_retrieval(
            completed,
            ref_db,
            target_pfams=orig_pfams,
            cpus=retrieval_cpus,
        )
        family_retention_acc = ret["family_top1_acc"]

        results[f"inpaint_sample/{mode}_clamp_integrity"] = clamp_integrity
        results[f"inpaint_sample/{mode}_span_recovery_id"] = span_recovery_id
        results[f"inpaint_sample/{mode}_junction_2mer_jsd"] = seam_jsd
        results[f"inpaint_sample/{mode}_family_retention_acc"] = family_retention_acc

        agg_clamp.append(clamp_integrity)
        agg_recovery.append(span_recovery_id)
        agg_jsd.append(seam_jsd)
        agg_retention.append(family_retention_acc)

    results["inpaint_sample/clamp_integrity"] = float(np.mean(agg_clamp))
    results["inpaint_sample/span_recovery_id"] = float(np.mean(agg_recovery))
    results["inpaint_sample/junction_2mer_jsd"] = float(np.mean(agg_jsd))
    results["inpaint_sample/family_retention_acc"] = float(np.mean(agg_retention))
    return results


def _evaluate_diversity(
    raw_params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    cond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    test_dataset: data_source.ProteinDataset,
    uncond_seqs: Sequence[str],
    *,
    rng: jt.Array,
    buckets: Sequence[int],
    batch_size: int,
    num_within_cond_targets: int,
    within_cond_k: int,
) -> dict[str, float]:
    """Computes global and within-condition SIMD pairwise identity and positional entropy."""
    results: dict[str, float] = {}
    if uncond_seqs:
        global_div = retrieval.pairwise_identity_diversity(
            uncond_seqs,
            max_seqs=min(len(uncond_seqs), _MAX_GLOBAL_DIVERSITY_SEQS),
        )
        results["diversity/global_pw_id_mean"] = global_div["pw_id_mean"]
        results["diversity/global_pw_id_p95"] = global_div["pw_id_p95"]
        results["diversity/effective_50id_cluster_ratio"] = global_div[
            "effective_50id_cluster_ratio"
        ]

    n_targets = min(num_within_cond_targets, len(test_dataset))
    if n_targets <= 0 or within_cond_k < _MIN_WITHIN_COND_K:
        return results

    max_aa_len = denoiser.config.trunk.max_seq_len - 2
    rng_idx, rng_cond, rng_inpaint = jax.random.split(rng, 3)
    target_indices = _draw_dataset_indices(rng_idx, len(test_dataset), n_targets).tolist()

    # Within-condition de novo diversity (n_targets * K).
    repeated_indices = np.repeat(np.asarray(target_indices, dtype=np.int64), within_cond_k)
    cond_prompts = [
        prompts_lib.de_novo_prompt(len(test_dataset.sequences[int(idx)]), max_seq_len=max_aa_len)
        for idx in repeated_indices
    ]
    cond_group_seqs = _sample_prompts_batched(
        raw_params,
        cond_sampler,
        rng_cond,
        cond_prompts,
        cond_cont=test_dataset.cond_cont[repeated_indices],
        cond_cont_mask=test_dataset.cond_cont_mask[repeated_indices],
        cond_cat=test_dataset.cond_cat[repeated_indices],
        buckets=buckets,
        batch_size=batch_size,
    )
    within_pw_ids = [
        retrieval.pairwise_identity_diversity(
            cond_group_seqs[t_idx * within_cond_k : (t_idx + 1) * within_cond_k],
            max_seqs=within_cond_k,
        )["pw_id_mean"]
        for t_idx in range(n_targets)
    ]
    results["diversity/within_cond_pw_id_mean"] = float(np.mean(within_pw_ids))

    # Within-inpaint positional entropy across K completions of 30% internal spans.
    base_prompts, active_masks, _ = _build_span_prompts(
        test_dataset,
        target_indices,
        "inpaint",
        _TEST_INPAINT_SAMPLE_FRAC,
    )
    repeated_span_prompts = [p for p in base_prompts for _ in range(within_cond_k)]
    inpaint_group_seqs = _sample_prompts_batched(
        raw_params,
        cond_sampler,
        rng_inpaint,
        repeated_span_prompts,
        cond_cont=test_dataset.cond_cont[repeated_indices],
        cond_cont_mask=test_dataset.cond_cont_mask[repeated_indices],
        cond_cat=test_dataset.cond_cat[repeated_indices],
        buckets=buckets,
        batch_size=batch_size,
    )
    entropies = [
        metrics.positional_entropy(
            inpaint_group_seqs[t_idx * within_cond_k : (t_idx + 1) * within_cond_k],
            np.flatnonzero(active_masks[t_idx]).tolist(),
        )
        for t_idx in range(n_targets)
    ]
    results["diversity/within_inpaint_pos_entropy"] = float(np.mean(entropies))
    return results


def _evaluate_validation_with_fns(  # noqa: PLR0917
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    val_dataset: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    sampling_config: config_lib.SamplingConfig,
    rng: jt.Array,
    buckets: Sequence[int],
    batch_size: int,
    num_t_draws: int,
    num_cond_samples: int,
    num_uncond_samples: int,
    *,
    eval_fns: _BatchEvalFns,
    cond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
    uncond_sampler: Callable[..., jt.Int[jt.Array, "batch seq"]],
) -> dict[str, float]:
    """Internal implementation of Tier 2 validation reusing compiled JIT helpers."""
    del sampling_config  # Encoded inside cond_sampler / uncond_sampler.
    if num_t_draws <= 0:
        raise ValueError(f"num_t_draws must be positive, got {num_t_draws}.")
    if num_cond_samples < 0 or num_uncond_samples < 0:
        raise ValueError("num_cond_samples and num_uncond_samples must be non-negative.")

    variables, raw_params = _split_variables_and_params(params)
    batches = list(
        data_source.BucketBatchIterator(
            val_dataset,
            batch_size=batch_size,
            buckets=buckets,
            shuffle=False,
        )
    )
    rng_nelbo, rng_acc, rng_sample = jax.random.split(rng, 3)

    nelbo = _evaluate_nelbo_modes(
        variables,
        batches,
        eval_fns,
        rng_nelbo,
        modes=("full", "uncond"),
        num_t_draws=num_t_draws,
    )
    nll_cond = nelbo["full"]
    nll_uncond = nelbo["uncond"]
    results: dict[str, float] = {
        "nll_cond": nll_cond,
        "ppl_cond": _safe_exp(nll_cond),
        "nll_uncond": nll_uncond,
        "ppl_uncond": _safe_exp(nll_uncond),
        "delta_nll_cond": nll_uncond - nll_cond,
    }
    results.update(_evaluate_fixed_t_accuracy(variables, batches, eval_fns, rng_acc))
    results.update(
        _evaluate_span_likelihoods(
            variables,
            batches,
            eval_fns,
            frac=_VAL_SPAN_FRAC,
            include_pct_suffix=False,
        )
    )

    if num_cond_samples > 0 or num_uncond_samples > 0:
        _, _, gen_metrics = _sample_cond_and_uncond(
            raw_params,
            denoiser,
            val_dataset,
            metadata,
            cond_sampler=cond_sampler,
            uncond_sampler=uncond_sampler,
            rng=rng_sample,
            buckets=buckets,
            batch_size=batch_size,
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
        metadata: Dataset normalization metadata and Pfam vocabulary.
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
    eval_fns = _build_batch_eval_fns(denoiser, noise_config)
    cond_sampler = _make_jit_token_sampler(denoiser, noise_config, sampling_config)
    uncond_cfg = sampling_config.model_copy(update={"cfg_scale": 0.0})
    uncond_sampler = _make_jit_token_sampler(denoiser, noise_config, uncond_cfg)
    return _evaluate_validation_with_fns(
        params,
        denoiser,
        val_dataset,
        metadata,
        sampling_config,
        rng,
        buckets,
        batch_size,
        num_t_draws,
        num_cond_samples,
        num_uncond_samples,
        eval_fns=eval_fns,
        cond_sampler=cond_sampler,
        uncond_sampler=uncond_sampler,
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
        metadata: Dataset normalization metadata.

    Returns:
        Callback ``eval_fn(state, val_dataset, rng) -> dict[str, float]``.
    """
    eval_fns = _build_batch_eval_fns(denoiser, run_config.train.noise)
    cond_sampler = _make_jit_token_sampler(denoiser, run_config.train.noise, run_config.sampling)
    uncond_cfg = run_config.sampling.model_copy(update={"cfg_scale": 0.0})
    uncond_sampler = _make_jit_token_sampler(denoiser, run_config.train.noise, uncond_cfg)

    num_cond = run_config.val_num_samples // 2
    num_uncond = run_config.val_num_samples - num_cond

    def eval_fn(
        state: train_lib.TrainState,
        val_dataset: data_source.ProteinDataset,
        rng: jt.Array,
    ) -> dict[str, float]:
        return _evaluate_validation_with_fns(
            state.ema_params,
            denoiser,
            val_dataset,
            metadata,
            run_config.sampling,
            rng,
            run_config.data.buckets,
            run_config.eval_batch_size,
            run_config.val_num_t_draws,
            num_cond,
            num_uncond,
            eval_fns=eval_fns,
            cond_sampler=cond_sampler,
            uncond_sampler=uncond_sampler,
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
        train_dataset: Optional training split used as the ``phmmer`` reference
            database when ``run_retrieval=True``.
        num_t_draws: Number of stratified timestep draws per batch for attribution NELBO.
        num_cond_samples: Number of conditioned de novo samples.
        num_uncond_samples: Number of unconditional de novo samples.
        inpaint_fracs: Span mask fractions for deterministic inpaint/outpaint NLL & accuracy.
        run_retrieval: Whether to run ``pyhmmer`` novelty, family retrieval, and
            inpaint/outpaint continuity evaluation (requires ``train_dataset``).
        run_diversity: Whether to run ``pyopal`` global/within-condition pairwise
            identity diversity and positional entropy evaluation.
        family_samples_per_family: Conditioned samples per Pfam fold family for retrieval.
        num_inpaint_samples: Number of test sequences for inpaint/outpaint sampling eval.
        num_within_cond_targets: Number of targets for within-condition diversity eval.
        within_cond_k: Number of repeated completions per target for within-condition eval.
        retrieval_cpus: Worker threads passed to ``pyhmmer.hmmer.phmmer``.

    Returns:
        Flat ``dict[str, float]`` containing all Tier 3 test metrics.
    """
    if num_t_draws <= 0:
        raise ValueError(f"num_t_draws must be positive, got {num_t_draws}.")

    variables, raw_params = _split_variables_and_params(params)
    eval_fns = _build_batch_eval_fns(denoiser, noise_config)
    cond_sampler = _make_jit_token_sampler(denoiser, noise_config, sampling_config)
    uncond_cfg = sampling_config.model_copy(update={"cfg_scale": 0.0})
    uncond_sampler = _make_jit_token_sampler(denoiser, noise_config, uncond_cfg)

    batches = list(
        data_source.BucketBatchIterator(
            test_dataset,
            batch_size=batch_size,
            buckets=buckets,
            shuffle=False,
        )
    )
    rng_nelbo, rng_acc, rng_sample, rng_fam, rng_inpaint, rng_div = jax.random.split(rng, 6)

    nelbo = _evaluate_nelbo_modes(
        variables,
        batches,
        eval_fns,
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
        "ppl_uncond": _safe_exp(nll_uncond),
        "nll_physchem_only": nll_physchem,
        "ppl_physchem_only": _safe_exp(nll_physchem),
        "delta_nll_physchem": nll_uncond - nll_physchem,
        "nll_family_only": nll_family,
        "ppl_family_only": _safe_exp(nll_family),
        "delta_nll_family": nll_uncond - nll_family,
        "nll_full_cond": nll_full,
        "ppl_full_cond": _safe_exp(nll_full),
        "delta_nll_full_cond": nll_uncond - nll_full,
    }
    results.update(_evaluate_fixed_t_accuracy(variables, batches, eval_fns, rng_acc))

    for frac in inpaint_fracs:
        results.update(
            _evaluate_span_likelihoods(
                variables,
                batches,
                eval_fns,
                frac=frac,
                include_pct_suffix=True,
            )
        )

    cond_seqs, uncond_seqs, gen_metrics = _sample_cond_and_uncond(
        raw_params,
        denoiser,
        test_dataset,
        metadata,
        cond_sampler=cond_sampler,
        uncond_sampler=uncond_sampler,
        rng=rng_sample,
        buckets=buckets,
        batch_size=batch_size,
        num_cond_samples=num_cond_samples,
        num_uncond_samples=num_uncond_samples,
    )
    results.update(gen_metrics)

    if train_dataset is not None and run_retrieval:
        ref_db = _build_reference_database(train_dataset)
        novelty_seqs = [*uncond_seqs, *cond_seqs]
        if novelty_seqs:
            nov = retrieval.phmmer_novelty_and_retrieval(
                novelty_seqs,
                ref_db,
                cpus=retrieval_cpus,
            )
            results.update({f"novelty/{key}": value for key, value in nov.items()})

        results.update(
            _evaluate_family_retrieval(
                raw_params,
                denoiser,
                cond_sampler,
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                metadata=metadata,
                ref_db=ref_db,
                rng=rng_fam,
                buckets=buckets,
                batch_size=batch_size,
                samples_per_family=family_samples_per_family,
                retrieval_cpus=retrieval_cpus,
            )
        )
        results.update(
            _evaluate_inpaint_outpaint_sampling(
                raw_params,
                cond_sampler,
                test_dataset,
                metadata,
                ref_db,
                rng=rng_inpaint,
                buckets=buckets,
                batch_size=batch_size,
                num_inpaint_samples=num_inpaint_samples,
                retrieval_cpus=retrieval_cpus,
            )
        )

    if run_diversity:
        results.update(
            _evaluate_diversity(
                raw_params,
                denoiser,
                cond_sampler,
                test_dataset,
                uncond_seqs,
                rng=rng_div,
                buckets=buckets,
                batch_size=batch_size,
                num_within_cond_targets=num_within_cond_targets,
                within_cond_k=within_cond_k,
            )
        )

    return results
