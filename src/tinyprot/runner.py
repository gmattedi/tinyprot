"""CLI entrypoints and runners for training, evaluation, and sampling."""

from collections.abc import Mapping, Sequence
import json
import logging
import math
import pathlib
from typing import Final

from flax import typing as flax_typing
import immutabledict
import jax
import numpy as np
from rich import console as rich_console
from rich import table as rich_table
import tyro

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, properties, vocab
from tinyprot.data import prompts as prompts_lib
from tinyprot.diffusion import sampling
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import checkpoint
from tinyprot.training import eval as eval_lib
from tinyprot.training import train as train_lib

_LOGGER: Final = logging.getLogger(__name__)
_SEQ_PREVIEW_LEN: Final = 48
_DUMMY_BATCH_MIN_PAD: Final = 8
_SAMPLE_COLUMNS: Final = (
    ("#", "right"),
    ("Prompt", "left"),
    ("Len", "right"),
    ("GRAVY", "right"),
    ("Charge/res", "right"),
    ("pI", "right"),
    ("Sequence", "left"),
)


def _configure_logging() -> None:
    """Initializes standard console logging for CLI entrypoints."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )


def _build_variables_template(
    denoiser: denoiser_lib.ProteinDenoiser,
) -> flax_typing.VariableDict:
    """Constructs a zero-allocation abstract variable template for the denoiser.

    Args:
        denoiser: Configured protein denoiser module.

    Returns:
        Abstract Flax variable dictionary with shape and dtype metadata for all
        model parameters.
    """
    model_cfg = denoiser.config
    num_cont = model_cfg.featurizer.num_cont_props
    dummy_batch = batch_lib.collate_examples(
        [
            batch_lib.ProteinExample(
                tokens=np.array([vocab.BOS_ID, 0, vocab.EOS_ID], dtype=np.int32),
                cond_cont=np.zeros(num_cont, dtype=np.float32),
                cond_cont_mask=np.zeros(num_cont, dtype=bool),
                cond_cat=np.zeros(2, dtype=np.int32),
            )
        ],
        pad_len=min(_DUMMY_BATCH_MIN_PAD, model_cfg.trunk.max_seq_len),
    )
    return jax.eval_shape(
        lambda rng, b: denoiser_lib.init_batch(denoiser, rng, b),
        jax.random.key(0),
        dummy_batch,
    )


def _load_run_and_variables(
    checkpoint_dir: pathlib.Path,
    checkpoint_name: config_lib.CheckpointName,
    *,
    use_ema: bool,
) -> tuple[
    pathlib.Path, config_lib.RunConfig, denoiser_lib.ProteinDenoiser, flax_typing.VariableDict
]:
    """Resolves a run directory and restores saved config, denoiser, and variables.

    Args:
        checkpoint_dir: Direct run directory or parent experiment directory.
        checkpoint_name: Checkpoint filename to load from the checkpoints
            subdirectory.
        use_ema: Whether to extract EMA weights instead of raw weights when
            loading a full training checkpoint.

    Returns:
        Tuple containing the resolved run directory, saved run configuration,
        constructed denoiser module, and restored Flax variables.

    Raises:
        FileNotFoundError: If the saved run configuration or requested
            checkpoint file does not exist.
    """
    run_dir = checkpoint.resolve_run_dir(checkpoint_dir)
    config_path = run_dir / config_lib.ArtifactName.CONFIG
    if not config_path.is_file():
        raise FileNotFoundError(f"Saved run config not found: {config_path}")

    saved_cfg = config_lib.RunConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    checkpoints_dir = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    ckpt_path = checkpoints_dir / checkpoint_name
    if not ckpt_path.is_file():
        available = sorted(p.name for p in checkpoints_dir.glob("*.msgpack"))
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Available checkpoints: {available}"
        )

    denoiser = denoiser_lib.ProteinDenoiser(config=saved_cfg.train.model)
    variables_template = _build_variables_template(denoiser)
    variables = checkpoint.load_variables_checkpoint(ckpt_path, variables_template, use_ema=use_ema)
    return run_dir, saved_cfg, denoiser, variables


def _resolve_sample_metadata_path(
    sample_config: config_lib.SampleConfig,
    run_dir: pathlib.Path,
    saved_cfg: config_lib.RunConfig,
) -> pathlib.Path:
    """Resolves the metadata JSON path, preferring self-contained run bundles.

    Args:
        sample_config: Sampling configuration with optional explicit metadata
            path override.
        run_dir: Resolved run directory being sampled from.
        saved_cfg: Persisted training run configuration.

    Returns:
        Path to the dataset metadata JSON file.

    Raises:
        FileNotFoundError: If no metadata file is found in the run directory,
            saved configuration path, or default data path.
    """
    if sample_config.metadata_path is not None:
        return sample_config.metadata_path

    candidates = tuple(
        dict.fromkeys(
            (
                run_dir / config_lib.ArtifactName.METADATA,
                saved_cfg.data.metadata_path,
                config_lib.DEFAULT_DATA_CONFIG.metadata_path,
            )
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Dataset metadata not found. Checked: {checked}. "
        f"Pass --metadata-path or place {config_lib.ArtifactName.METADATA} inside {run_dir}."
    )


def _resolve_split_path(
    data_config: config_lib.DataConfig, split: config_lib.Split
) -> pathlib.Path:
    """Maps a dataset split to its corresponding Parquet file path."""
    paths = {
        config_lib.Split.TRAIN: data_config.train_path,
        config_lib.Split.VAL: data_config.val_path,
        config_lib.Split.TEST: data_config.test_path,
    }
    if split not in paths:
        raise ValueError(f"Unsupported dataset split: {split!r}.")
    return paths[split]


def _default_eval_output_path(
    run_dir: pathlib.Path, eval_config: config_lib.EvalConfig
) -> pathlib.Path:
    """Returns a split- and mode-aware default metrics output filename."""
    if eval_config.split is config_lib.Split.TEST and not eval_config.fast:
        return run_dir / config_lib.ArtifactName.TEST_METRICS
    suffix = "_fast" if eval_config.fast else ""
    return run_dir / f"{eval_config.split}_metrics{suffix}.json"


def _print_eval_table(metrics_dict: Mapping[str, float], *, title: str) -> None:
    """Prints evaluation metrics as a compact Rich table."""
    table = rich_table.Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for key in sorted(metrics_dict):
        value = metrics_dict[key]
        table.add_row(key, f"{value:.4f}" if math.isfinite(value) else str(value))
    rich_console.Console().print(table)


def _format_fasta(
    rows: Sequence[tuple[str, str, Mapping[str, float]]],
    sample_config: config_lib.SampleConfig,
) -> str:
    """Formats generated protein sequences and realized properties as FASTA text.

    Args:
        rows: Sequence of tuples containing each generated amino acid sequence,
            prompt label, and realized physicochemical property mapping.
        sample_config: Sampling configuration providing seed and target
            conditioning metadata for FASTA headers.

    Returns:
        Newline-terminated FASTA string with header annotations and sequences.
    """
    tags = (
        ("target_sk", sample_config.superkingdom),
        ("target_pfam", sample_config.fold_family),
    )
    extra = "".join(f" {tag}={val}" for tag, val in tags if val is not None)
    lines: list[str] = []
    for idx, (seq, label, props) in enumerate(rows):
        lines.append(
            f">sample_{idx:04d} prompt={label} len={len(seq)} seed={sample_config.seed} "
            f"gravy={props['gravy']:.3f} charge={props['net_charge_per_res']:.3f} "
            f"pI={props['isoelectric_point']:.2f} arom={props['aromaticity']:.3f} "
            f"charged={props['frac_charged']:.3f}{extra}"
        )
        lines.append(seq)
    return "\n".join(lines) + "\n"


def _print_sample_table(rows: Sequence[tuple[str, str, Mapping[str, float]]]) -> None:
    """Prints sampled sequences and realized physicochemical properties via Rich."""
    table = rich_table.Table(
        title=f"Generated Sequences ({len(rows)})", show_header=True, header_style="bold green"
    )
    for col, justify in _SAMPLE_COLUMNS:
        table.add_column(col, justify=justify)
    for idx, (seq, label, props) in enumerate(rows):
        preview = seq if len(seq) <= _SEQ_PREVIEW_LEN else f"{seq[:_SEQ_PREVIEW_LEN]}..."
        gravy, charge, pi = props["gravy"], props["net_charge_per_res"], props["isoelectric_point"]
        table.add_row(
            str(idx), label, str(len(seq)), f"{gravy:.3f}", f"{charge:.3f}", f"{pi:.2f}", preview
        )
    rich_console.Console().print(table)


def _build_sample_prompts(
    sample_config: config_lib.SampleConfig, max_aa_len: int
) -> tuple[tuple[prompts_lib.PromptSpec, ...], tuple[str, ...]]:
    """Constructs prompt specifications and human-readable labels for sampling.

    Args:
        sample_config: Sampling configuration specifying explicit prompts or de
            novo length and sample multiplicity.
        max_aa_len: Maximum canonical amino acid length supported by the model.

    Returns:
        Pair of parallel tuples holding repeated prompt specifications and
        their corresponding display labels.
    """
    raw = sample_config.prompts or (
        (sample_config.prompt,) if sample_config.prompt is not None else ()
    )
    base = (
        tuple((prompts_lib.parse_prompt(text, max_seq_len=max_aa_len), text) for text in raw)
        if raw
        else (
            (
                prompts_lib.de_novo_prompt(sample_config.length, max_seq_len=max_aa_len),
                f"de_novo[{sample_config.length}]",
            ),
        )
    )
    specs: list[prompts_lib.PromptSpec] = []
    labels: list[str] = []
    for spec, label in base:
        specs.extend((spec,) * sample_config.num_samples)
        labels.extend((label,) * sample_config.num_samples)
    return tuple(specs), tuple(labels)


def _build_sample_conditioning(
    sample_config: config_lib.SampleConfig,
    prompt_specs: Sequence[prompts_lib.PromptSpec],
    metadata: data_source.DatasetMetadata,
    featurizer_cfg: config_lib.FeaturizerConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds normalized continuous and categorical conditioning arrays for sampling.

    Args:
        sample_config: Sampling configuration specifying optional physicochemical
            targets, superkingdom, and fold family.
        prompt_specs: Prompt specifications providing target sequence lengths.
        metadata: Dataset metadata providing normalization statistics and fold
            family vocabulary lookup.
        featurizer_cfg: Model featurizer configuration defining expected
            conditioning dimensions.

    Returns:
        Tuple of normalized continuous conditioning values, boolean presence
        mask for continuous properties, and integer categorical conditioning
        indices.

    Raises:
        ValueError: If the model continuous property count mismatches expected
            properties, superkingdom conditioning is requested on a checkpoint
            trained without it, or the requested superkingdom name is unknown.
    """
    num_cont = featurizer_cfg.num_cont_props
    if num_cont != properties.NUM_CONT_PROPERTIES:
        raise ValueError(
            f"Expected model with {properties.NUM_CONT_PROPERTIES} continuous properties, "
            f"got {num_cont}."
        )

    batch_size = len(prompt_specs)
    raw_cont = np.zeros((batch_size, num_cont), dtype=np.float32)
    cont_mask = np.zeros((batch_size, num_cont), dtype=bool)
    raw_cont[:, 0], cont_mask[:, 0] = [math.log(spec.seq_len) for spec in prompt_specs], True

    targets = (
        sample_config.net_charge_per_res,
        sample_config.gravy,
        sample_config.isoelectric_point,
        sample_config.aromaticity,
        sample_config.frac_charged,
    )
    for col_idx, target_val in enumerate(targets, start=1):
        if target_val is not None:
            raw_cont[:, col_idx], cont_mask[:, col_idx] = np.float32(target_val), True

    cond_cont = metadata.property_stats.normalize(raw_cont, mask=cont_mask)

    if sample_config.superkingdom is not None and featurizer_cfg.num_superkingdoms == 0:
        raise ValueError(
            "This checkpoint was trained without superkingdom conditioning; omit --superkingdom."
        )
    sk_id = properties.parse_superkingdom(sample_config.superkingdom)
    if sample_config.superkingdom is not None and sk_id == int(properties.Superkingdom.NULL):
        raise ValueError(
            f"Unknown superkingdom {sample_config.superkingdom!r}; "
            "expected one of 'Bacteria', 'Archaea', 'Eukaryota', or 'Viruses'."
        )

    fam_id = metadata.family_id_for_pfam(sample_config.fold_family)
    if sample_config.fold_family is not None and fam_id == data_source.FOLD_FAMILY_OTHER_ID:
        _LOGGER.warning(
            "Pfam %r is not in metadata.fold_families; mapping to OTHER (%d).",
            sample_config.fold_family,
            data_source.FOLD_FAMILY_OTHER_ID,
        )

    cond_cat = np.broadcast_to(np.array([[sk_id, fam_id]], dtype=np.int32), (batch_size, 2)).copy()
    return cond_cont, cont_mask, cond_cat


def run_train(
    run_config: config_lib.RunConfig,
    *,
    resume_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Loads datasets, constructs the model and val evaluator, and runs training.

    Args:
        run_config: End-to-end training run configuration.
        resume_dir: Optional run or experiment directory to resume from its
            latest checkpoint.

    Returns:
        Active run directory containing saved artifacts and checkpoints.
    """
    metadata = data_source.DatasetMetadata.load_json(run_config.data.metadata_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=run_config.train.model)
    return train_lib.train_loop(
        run_config,
        data_source.ProteinDataset(run_config.data.train_path, metadata),
        data_source.ProteinDataset(run_config.data.val_path, metadata),
        eval_fn=eval_lib.make_val_eval_fn(denoiser, run_config, metadata),
        resume_dir=resume_dir,
    )


def run_eval(eval_config: config_lib.EvalConfig) -> immutabledict.immutabledict[str, float]:
    """Loads a trained checkpoint, runs Tier 2 or Tier 3 evaluation, and saves JSON.

    Args:
        eval_config: Post-training evaluation configuration specifying
            checkpoint location, target split, sampling settings, and enabled
            evaluation suites.

    Returns:
        Flat immutable mapping of computed evaluation metrics.
    """
    run_dir, saved_cfg, denoiser, variables = _load_run_and_variables(
        eval_config.checkpoint_dir, eval_config.checkpoint_name, use_ema=eval_config.use_ema
    )
    data_cfg = eval_config.data
    if data_cfg == config_lib.DEFAULT_DATA_CONFIG and saved_cfg.data.metadata_path.is_file():
        data_cfg = saved_cfg.data

    metadata = data_source.DatasetMetadata.load_json(data_cfg.metadata_path)
    target_ds = data_source.ProteinDataset(
        _resolve_split_path(data_cfg, eval_config.split), metadata
    )
    rng = jax.random.key(eval_config.seed)
    shared = (
        variables,
        denoiser,
        target_ds,
        metadata,
        saved_cfg.train.noise,
        eval_config.sampling,
        rng,
        data_cfg.buckets,
        eval_config.batch_size,
    )
    if eval_config.fast:
        metrics_dict = eval_lib.evaluate_validation(
            *shared,
            num_t_draws=eval_config.num_t_draws,
            num_cond_samples=eval_config.num_cond_samples,
            num_uncond_samples=eval_config.num_uncond_samples,
        )
    else:
        train_ds = (
            data_source.ProteinDataset(data_cfg.train_path, metadata)
            if eval_config.run_retrieval
            else None
        )
        metrics_dict = eval_lib.evaluate_test(
            *shared,
            train_dataset=train_ds,
            num_t_draws=eval_config.num_t_draws,
            num_cond_samples=eval_config.num_cond_samples,
            num_uncond_samples=eval_config.num_uncond_samples,
            run_retrieval=eval_config.run_retrieval,
            run_diversity=eval_config.run_diversity,
            family_samples_per_family=eval_config.family_samples_per_family,
            num_inpaint_samples=eval_config.num_inpaint_samples,
            num_within_cond_targets=eval_config.num_within_cond_targets,
            within_cond_k=eval_config.within_cond_k,
            retrieval_cpus=eval_config.retrieval_cpus,
        )

    out_path = eval_config.output_path or _default_eval_output_path(run_dir, eval_config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(dict(metrics_dict), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _print_eval_table(
        metrics_dict, title=f"tinyprot Eval ({eval_config.split}, {eval_config.checkpoint_name})"
    )
    return metrics_dict


def run_sample(sample_config: config_lib.SampleConfig) -> tuple[str, ...]:
    """Loads a checkpoint, samples sequences, writes FASTA, and prints a table.

    Args:
        sample_config: Inference configuration specifying checkpoint location,
            prompts or length, conditioning targets, sampler settings, and
            optional FASTA output path.

    Returns:
        Generated amino acid sequences in prompt order.
    """
    run_dir, saved_cfg, denoiser, variables = _load_run_and_variables(
        sample_config.checkpoint_dir, sample_config.checkpoint_name, use_ema=sample_config.use_ema
    )
    metadata_path = _resolve_sample_metadata_path(sample_config, run_dir, saved_cfg)
    metadata = data_source.DatasetMetadata.load_json(metadata_path)
    prompt_specs, prompt_labels = _build_sample_prompts(
        sample_config, denoiser.config.trunk.max_seq_len - 2
    )
    cond_cont, cond_cont_mask, cond_cat = _build_sample_conditioning(
        sample_config, prompt_specs, metadata, denoiser.config.featurizer
    )

    max_tok_len = max(int(spec.tokens.shape[0]) for spec in prompt_specs)
    saved_buckets = saved_cfg.data.buckets
    sample_out = sampling.sample_prompts(
        variables["params"],
        denoiser,
        jax.random.key(sample_config.seed),
        prompt_specs,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
        buckets=saved_buckets if max_tok_len <= saved_buckets[-1] else None,
        noise_config=saved_cfg.train.noise,
        sampling_config=sample_config.sampling,
    )

    rows = [
        (seq, label, properties.compute_properties_dict(seq))
        for seq, label in zip(sample_out.sequences, prompt_labels, strict=True)
    ]
    if sample_config.output_fasta is not None:
        sample_config.output_fasta.parent.mkdir(parents=True, exist_ok=True)
        sample_config.output_fasta.write_text(_format_fasta(rows, sample_config), encoding="utf-8")
    _print_sample_table(rows)
    return sample_out.sequences


def train_main(args: Sequence[str] | None = None) -> None:
    """CLI entrypoint for training runs.

    Args:
        args: Optional command-line argument sequence; uses process arguments
            when omitted.
    """
    _configure_logging()
    run_train(tyro.cli(config_lib.RunConfig, args=args))


def eval_main(args: Sequence[str] | None = None) -> None:
    """CLI entrypoint for post-training evaluation.

    Args:
        args: Optional command-line argument sequence; uses process arguments
            when omitted.
    """
    _configure_logging()
    run_eval(tyro.cli(config_lib.EvalConfig, args=args))


def sample_main(args: Sequence[str] | None = None) -> None:
    """CLI entrypoint for sequence sampling.

    Args:
        args: Optional command-line argument sequence; uses process arguments
            when omitted.
    """
    _configure_logging()
    run_sample(tyro.cli(config_lib.SampleConfig, args=args))


if __name__ == "__main__":
    train_main()
