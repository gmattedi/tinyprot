"""CLI entrypoints and programmatic runners for training, evaluation, and sampling."""

from collections.abc import Sequence
import json
import logging
import math
import pathlib
from typing import Final

from flax import typing as flax_typing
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
_SEQ_PREVIEW_LEN: Final[int] = 48
_DUMMY_BATCH_MIN_PAD: Final[int] = 8


def _configure_logging() -> None:
    """Initializes standard console logging for CLI entrypoints."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _dummy_init_batch(model_config: config_lib.ModelConfig) -> batch_lib.ProteinBatch:
    """Builds a minimal valid single-example batch for checkpoint template init."""
    pad_len = min(_DUMMY_BATCH_MIN_PAD, model_config.trunk.max_seq_len)
    num_cont = model_config.featurizer.num_cont_props
    example = batch_lib.ProteinExample(
        tokens=np.array([vocab.BOS_ID, 0, vocab.EOS_ID], dtype=np.int32),
        cond_cont=np.zeros(num_cont, dtype=np.float32),
        cond_cont_mask=np.zeros(num_cont, dtype=bool),
        cond_cat=np.zeros(2, dtype=np.int32),
    )
    return batch_lib.collate_examples([example], pad_len=pad_len)


def _load_run_and_variables(
    checkpoint_dir: pathlib.Path,
    checkpoint_name: config_lib.CheckpointName,
    *,
    use_ema: bool,
) -> tuple[
    pathlib.Path,
    config_lib.RunConfig,
    denoiser_lib.ProteinDenoiser,
    flax_typing.VariableDict,
]:
    """Resolves a run directory and restores saved config, denoiser, and variables."""
    run_dir = checkpoint.resolve_run_dir(checkpoint_dir)
    config_path = run_dir / config_lib.ArtifactName.CONFIG
    if not config_path.is_file():
        raise FileNotFoundError(f"Saved run config not found: {config_path}")

    saved_run_config = config_lib.RunConfig.model_validate_json(
        config_path.read_text(encoding="utf-8")
    )
    checkpoints_dir = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    ckpt_path = checkpoints_dir / checkpoint_name
    if not ckpt_path.is_file():
        available = sorted(p.name for p in checkpoints_dir.glob("*.msgpack"))
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Available checkpoints: {available}"
        )

    denoiser = denoiser_lib.ProteinDenoiser(config=saved_run_config.train.model)
    template_state = train_lib.init_train_state(
        jax.random.key(0),
        denoiser,
        saved_run_config.train,
        _dummy_init_batch(saved_run_config.train.model),
    )
    restored = checkpoint.load_checkpoint(ckpt_path, template_state)
    variables = restored.ema_params if use_ema else restored.params
    return run_dir, saved_run_config, denoiser, variables


def _resolve_split_path(
    data_config: config_lib.DataConfig,
    split: config_lib.Split,
) -> pathlib.Path:
    """Maps a ``Split`` enum to its corresponding Parquet path in ``data_config``."""
    if split is config_lib.Split.TRAIN:
        return data_config.train_path
    if split is config_lib.Split.VAL:
        return data_config.val_path
    if split is config_lib.Split.TEST:
        return data_config.test_path
    raise ValueError(f"Unsupported dataset split: {split!r}.")


def _default_eval_output_path(
    run_dir: pathlib.Path,
    eval_config: config_lib.EvalConfig,
) -> pathlib.Path:
    """Returns a split- and mode-aware default metrics output filename."""
    if eval_config.split is config_lib.Split.TEST and not eval_config.fast:
        return run_dir / config_lib.ArtifactName.TEST_METRICS
    suffix = "_fast" if eval_config.fast else ""
    return run_dir / f"{eval_config.split}_metrics{suffix}.json"


def _print_eval_table(
    metrics_dict: dict[str, float],
    *,
    title: str,
) -> None:
    """Prints evaluation metrics as a compact Rich table."""
    table = rich_table.Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for key in sorted(metrics_dict):
        value = metrics_dict[key]
        formatted = f"{value:.4f}" if math.isfinite(value) else str(value)
        table.add_row(key, formatted)
    rich_console.Console().print(table)


def _format_fasta(
    sequences: Sequence[str],
    prompt_labels: Sequence[str],
    sample_config: config_lib.SampleConfig,
) -> str:
    """Formats generated protein sequences and realized properties as FASTA text."""
    lines: list[str] = []
    extra_tags: list[str] = []
    if sample_config.superkingdom is not None:
        extra_tags.append(f"target_sk={sample_config.superkingdom}")
    if sample_config.fold_family is not None:
        extra_tags.append(f"target_pfam={sample_config.fold_family}")
    extra_suffix = (" " + " ".join(extra_tags)) if extra_tags else ""

    for idx, (seq, label) in enumerate(zip(sequences, prompt_labels, strict=True)):
        props = properties.compute_properties_dict(seq)
        header = (
            f">sample_{idx:04d} prompt={label} len={len(seq)} seed={sample_config.seed} "
            f"gravy={props['gravy']:.3f} charge={props['net_charge_per_res']:.3f} "
            f"pI={props['isoelectric_point']:.2f} arom={props['aromaticity']:.3f} "
            f"charged={props['frac_charged']:.3f}{extra_suffix}"
        )
        lines.append(header)
        lines.append(seq)
    return "\n".join(lines) + "\n"


def _print_sample_table(
    sequences: Sequence[str],
    prompt_labels: Sequence[str],
) -> None:
    """Prints sampled sequences and realized physicochemical properties via Rich."""
    table = rich_table.Table(
        title=f"Generated Sequences ({len(sequences)})",
        show_header=True,
        header_style="bold green",
    )
    table.add_column("#", justify="right")
    table.add_column("Prompt")
    table.add_column("Len", justify="right")
    table.add_column("GRAVY", justify="right")
    table.add_column("Charge/res", justify="right")
    table.add_column("pI", justify="right")
    table.add_column("Sequence")

    for idx, (seq, label) in enumerate(zip(sequences, prompt_labels, strict=True)):
        props = properties.compute_properties_dict(seq)
        preview = seq if len(seq) <= _SEQ_PREVIEW_LEN else f"{seq[:_SEQ_PREVIEW_LEN]}..."
        table.add_row(
            str(idx),
            label,
            str(len(seq)),
            f"{props['gravy']:.3f}",
            f"{props['net_charge_per_res']:.3f}",
            f"{props['isoelectric_point']:.2f}",
            preview,
        )
    rich_console.Console().print(table)


def _build_sample_prompts(
    sample_config: config_lib.SampleConfig,
    max_aa_len: int,
) -> tuple[list[prompts_lib.PromptSpec], list[str]]:
    """Constructs prompt specifications and human-readable labels from ``SampleConfig``."""
    prompt_specs: list[prompts_lib.PromptSpec] = []
    prompt_labels: list[str] = []

    raw_prompts: tuple[str, ...]
    if sample_config.prompts:
        raw_prompts = sample_config.prompts
    elif sample_config.prompt is not None:
        raw_prompts = (sample_config.prompt,)
    else:
        raw_prompts = ()

    if raw_prompts:
        for prompt_str in raw_prompts:
            parsed = prompts_lib.parse_prompt(prompt_str, max_seq_len=max_aa_len)
            for _ in range(sample_config.num_samples):
                prompt_specs.append(parsed)
                prompt_labels.append(prompt_str)
    else:
        spec = prompts_lib.de_novo_prompt(sample_config.length, max_seq_len=max_aa_len)
        label = f"de_novo[{sample_config.length}]"
        for _ in range(sample_config.num_samples):
            prompt_specs.append(spec)
            prompt_labels.append(label)

    return prompt_specs, prompt_labels


def _build_sample_conditioning(
    sample_config: config_lib.SampleConfig,
    prompt_specs: Sequence[prompts_lib.PromptSpec],
    metadata: data_source.DatasetMetadata,
    num_cont: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds normalized continuous and categorical conditioning arrays for sampling."""
    if num_cont != properties.NUM_CONT_PROPERTIES:
        raise ValueError(
            f"Expected model with {properties.NUM_CONT_PROPERTIES} continuous properties, "
            f"got {num_cont}."
        )

    batch_size = len(prompt_specs)
    raw_cont = np.zeros((batch_size, num_cont), dtype=np.float32)
    cont_mask = np.zeros((batch_size, num_cont), dtype=bool)

    for idx, spec in enumerate(prompt_specs):
        raw_cont[idx, 0] = np.float32(math.log(spec.seq_len))
        cont_mask[idx, 0] = True

    optional_targets: tuple[tuple[int, float | None], ...] = (
        (1, sample_config.net_charge_per_res),
        (2, sample_config.gravy),
        (3, sample_config.isoelectric_point),
        (4, sample_config.aromaticity),
        (5, sample_config.frac_charged),
    )
    for col_idx, target_val in optional_targets:
        if target_val is not None:
            raw_cont[:, col_idx] = np.float32(target_val)
            cont_mask[:, col_idx] = True

    cond_cont = metadata.property_stats.normalize(raw_cont, mask=cont_mask)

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

    cond_cat = np.broadcast_to(
        np.array([[sk_id, fam_id]], dtype=np.int32),
        (batch_size, 2),
    ).copy()
    return cond_cont, cont_mask, cond_cat


def run_train(
    run_config: config_lib.RunConfig,
    *,
    resume_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Loads datasets, constructs the model and val evaluator, and runs training.

    Args:
        run_config: End-to-end training configuration.
        resume_dir: Optional run directory (or experiment parent) to resume from.

    Returns:
        Active run directory containing checkpoints, config, and logs.
    """
    metadata = data_source.DatasetMetadata.load_json(run_config.data.metadata_path)
    train_dataset = data_source.ProteinDataset(run_config.data.train_path, metadata)
    val_dataset = data_source.ProteinDataset(run_config.data.val_path, metadata)
    denoiser = denoiser_lib.ProteinDenoiser(config=run_config.train.model)
    val_eval_fn = eval_lib.make_val_eval_fn(denoiser, run_config, metadata)
    return train_lib.train_loop(
        run_config,
        train_dataset,
        val_dataset,
        eval_fn=val_eval_fn,
        resume_dir=resume_dir,
    )


def run_eval(eval_config: config_lib.EvalConfig) -> dict[str, float]:
    """Loads a trained checkpoint, runs Tier 2 or Tier 3 evaluation, and saves JSON.

    Args:
        eval_config: Evaluation configuration specifying checkpoint, split, and options.

    Returns:
        Flat ``dict[str, float]`` of computed evaluation metrics.
    """
    run_dir, saved_run_config, denoiser, variables = _load_run_and_variables(
        eval_config.checkpoint_dir,
        eval_config.checkpoint_name,
        use_ema=eval_config.use_ema,
    )

    data_cfg = eval_config.data
    if data_cfg == config_lib.DEFAULT_DATA_CONFIG and saved_run_config.data.metadata_path.is_file():
        data_cfg = saved_run_config.data

    metadata = data_source.DatasetMetadata.load_json(data_cfg.metadata_path)
    split_path = _resolve_split_path(data_cfg, eval_config.split)
    target_dataset = data_source.ProteinDataset(split_path, metadata)
    rng = jax.random.key(eval_config.seed)

    if eval_config.fast:
        metrics_dict = eval_lib.evaluate_validation(
            variables,
            denoiser,
            target_dataset,
            metadata,
            saved_run_config.train.noise,
            eval_config.sampling,
            rng,
            buckets=data_cfg.buckets,
            batch_size=eval_config.batch_size,
            num_t_draws=eval_config.num_t_draws,
            num_cond_samples=eval_config.num_cond_samples,
            num_uncond_samples=eval_config.num_uncond_samples,
        )
    else:
        train_dataset = (
            data_source.ProteinDataset(data_cfg.train_path, metadata)
            if eval_config.run_retrieval
            else None
        )
        metrics_dict = eval_lib.evaluate_test(
            variables,
            denoiser,
            target_dataset,
            metadata,
            saved_run_config.train.noise,
            eval_config.sampling,
            rng,
            buckets=data_cfg.buckets,
            batch_size=eval_config.batch_size,
            train_dataset=train_dataset,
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

    output_path = eval_config.output_path or _default_eval_output_path(run_dir, eval_config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metrics_dict, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _print_eval_table(
        metrics_dict,
        title=f"tinyprot Eval ({eval_config.split}, {eval_config.checkpoint_name})",
    )
    return metrics_dict


def run_sample(sample_config: config_lib.SampleConfig) -> tuple[str, ...]:
    """Loads a trained checkpoint, samples sequences, writes FASTA, and prints a table.

    Args:
        sample_config: Sampling configuration specifying checkpoint, prompts, and targets.

    Returns:
        Tuple of generated canonical amino acid sequences.
    """
    _, saved_run_config, denoiser, variables = _load_run_and_variables(
        sample_config.checkpoint_dir,
        sample_config.checkpoint_name,
        use_ema=sample_config.use_ema,
    )
    metadata_path = sample_config.metadata_path
    if metadata_path is None:
        metadata_path = (
            saved_run_config.data.metadata_path
            if saved_run_config.data.metadata_path.is_file()
            else config_lib.DEFAULT_DATA_CONFIG.metadata_path
        )

    metadata = data_source.DatasetMetadata.load_json(metadata_path)
    max_aa_len = denoiser.config.trunk.max_seq_len - 2
    prompt_specs, prompt_labels = _build_sample_prompts(sample_config, max_aa_len)
    cond_cont, cond_cont_mask, cond_cat = _build_sample_conditioning(
        sample_config,
        prompt_specs,
        metadata,
        num_cont=denoiser.config.featurizer.num_cont_props,
    )

    max_tok_len = max(int(spec.tokens.shape[0]) for spec in prompt_specs)
    saved_buckets = saved_run_config.data.buckets
    buckets_arg = saved_buckets if max_tok_len <= saved_buckets[-1] else None

    raw_params = variables["params"]
    sample_out = sampling.sample_prompts(
        raw_params,
        denoiser,
        jax.random.key(sample_config.seed),
        prompt_specs,
        cond_cont=cond_cont,
        cond_cont_mask=cond_cont_mask,
        cond_cat=cond_cat,
        buckets=buckets_arg,
        noise_config=saved_run_config.train.noise,
        sampling_config=sample_config.sampling,
    )

    if sample_config.output_fasta is not None:
        sample_config.output_fasta.parent.mkdir(parents=True, exist_ok=True)
        fasta_text = _format_fasta(sample_out.sequences, prompt_labels, sample_config)
        sample_config.output_fasta.write_text(fasta_text, encoding="utf-8")

    _print_sample_table(sample_out.sequences, prompt_labels)
    return sample_out.sequences


def train_main(args: Sequence[str] | None = None) -> pathlib.Path:
    """CLI entrypoint for ``tinyprot-train``."""
    _configure_logging()
    run_config = tyro.cli(config_lib.RunConfig, args=args)
    return run_train(run_config)


def eval_main(args: Sequence[str] | None = None) -> dict[str, float]:
    """CLI entrypoint for ``tinyprot-eval``."""
    _configure_logging()
    eval_config = tyro.cli(config_lib.EvalConfig, args=args)
    return run_eval(eval_config)


def sample_main(args: Sequence[str] | None = None) -> tuple[str, ...]:
    """CLI entrypoint for ``tinyprot-sample``."""
    _configure_logging()
    sample_config = tyro.cli(config_lib.SampleConfig, args=args)
    return run_sample(sample_config)


if __name__ == "__main__":
    train_main()
