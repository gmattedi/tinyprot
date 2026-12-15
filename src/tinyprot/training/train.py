"""Training state, Optax schedule, JIT train step, and resumable training loop."""

from collections.abc import Callable, Generator, Mapping
import contextlib
import dataclasses
import datetime as dt
import json
import logging
import math
import pathlib
import sys
import time
from typing import Final, cast

from flax import typing as flax_typing
import jax
import jax.numpy as jnp
import optax
from rich import progress
import tensorboardX

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source
from tinyprot.diffusion import losses as losses_lib
from tinyprot.diffusion import masking
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import checkpoint

_LOGGER: Final = logging.getLogger(__name__)
_MIN_ELAPSED_SEC: Final = 1e-6


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TrainState:
    """Training state PyTree carried across optimization steps.

    Attributes:
        step: Scalar ``int32`` optimization step count.
        params: Active model parameters (Flax variable dictionary).
        ema_params: Exponential moving average of model parameters.
        opt_state: Optax optimizer state PyTree.
        rng: JAX PRNG key carried across steps.
    """

    step: jt.Int[jt.Array, ""]
    params: flax_typing.VariableDict
    ema_params: flax_typing.VariableDict
    opt_state: optax.OptState
    rng: jt.Array


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TrainStepOutput:
    """Updated training state and scalar diagnostics from a single step.

    Attributes:
        state: Updated ``TrainState`` after applying the optimization step.
        loss_output: Continuous-time MDLM NELBO loss breakdown for the batch.
        grad_norm: Unclipped global L2 gradient norm before optimizer clipping.
        learning_rate: Learning rate applied at this optimization step.
    """

    state: TrainState
    loss_output: losses_lib.LossOutput
    grad_norm: jt.Float[jt.Array, ""]
    learning_rate: jt.Float[jt.Array, ""]


type EvalFn = Callable[
    [TrainState, data_source.ProteinDataset, jt.Array],
    Mapping[str, float],
]


def learning_rate_schedule(config: config_lib.TrainConfig) -> optax.Schedule:
    """Builds the linear warmup and cosine decay learning rate schedule.

    Args:
        config: Training hyperparameter configuration.

    Returns:
        Optax schedule mapping step count to learning rate.
    """
    if config.warmup_steps == config.decay_steps:
        return optax.linear_schedule(
            init_value=0.0,
            end_value=config.learning_rate,
            transition_steps=config.warmup_steps,
        )
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.learning_rate,
        warmup_steps=config.warmup_steps,
        decay_steps=config.decay_steps,
        end_value=config.min_learning_rate,
    )


def build_optimizer(config: config_lib.TrainConfig) -> optax.GradientTransformation:
    """Constructs the global-norm-clipped AdamW optimizer.

    Args:
        config: Training hyperparameter configuration.

    Returns:
        Chained Optax gradient transformation.
    """
    return optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adamw(
            learning_rate=learning_rate_schedule(config),
            weight_decay=config.weight_decay,
        ),
    )


@jt.typed
def init_train_state(
    rng: jt.Array,
    denoiser: denoiser_lib.ProteinDenoiser,
    train_config: config_lib.TrainConfig,
    sample_batch: batch_lib.ProteinBatch,
) -> TrainState:
    """Initializes model parameters, EMA copy, optimizer state, and step RNG.

    Args:
        rng: Root PRNG key split into initialization and step keys.
        denoiser: Configured ``ProteinDenoiser`` module.
        train_config: Training hyperparameter configuration.
        sample_batch: Sample ``ProteinBatch`` providing input shapes.

    Returns:
        Initial ``TrainState`` at step 0 with ``ema_params`` equal to ``params``.
    """
    init_rng, state_rng = jax.random.split(rng)
    dummy_t = jnp.full((sample_batch.tokens.shape[0],), 0.5, dtype=jnp.float32)
    params = denoiser.init(
        init_rng,
        tokens=sample_batch.tokens,
        seq_mask=sample_batch.seq_mask,
        lengths=sample_batch.lengths,
        t=dummy_t,
        cond_cont=sample_batch.cond_cont,
        cond_cont_mask=sample_batch.cond_cont_mask,
        cond_cat=sample_batch.cond_cat,
        training=False,
    )
    ema_params = cast(
        "flax_typing.VariableDict",
        jax.tree_util.tree_map(jnp.copy, params),
    )
    opt_state = build_optimizer(train_config).init(params)
    return TrainState(
        step=jnp.zeros((), dtype=jnp.int32),
        params=params,
        ema_params=ema_params,
        opt_state=opt_state,
        rng=state_rng,
    )


def make_train_step(
    denoiser: denoiser_lib.ProteinDenoiser,
    train_config: config_lib.TrainConfig,
) -> Callable[[TrainState, batch_lib.ProteinBatch], TrainStepOutput]:
    """Builds a JIT-compiled single optimization step function.

    The returned function compiles once per static bucket shape and performs
    forward masking, CFG-dropped denoiser application, continuous-time MDLM
    NELBO loss, global gradient norm measurement, AdamW update, and EMA update.

    Args:
        denoiser: Configured ``ProteinDenoiser`` module.
        train_config: Training hyperparameter configuration.

    Returns:
        JIT-compiled ``train_step(state, batch) -> TrainStepOutput``.
    """
    lr_schedule = learning_rate_schedule(train_config)
    optimizer = build_optimizer(train_config)
    decay = jnp.float32(train_config.ema_decay)
    one_minus_decay = jnp.float32(1.0) - decay

    @jax.jit
    @jt.typed
    def train_step(
        state: TrainState,
        batch: batch_lib.ProteinBatch,
    ) -> TrainStepOutput:
        next_rng, mask_rng, cfg_rng = jax.random.split(state.rng, 3)
        masked = masking.corrupt_batch(
            mask_rng,
            batch,
            train_config.noise,
            train_config.masking,
            use_active_region=True,
        )

        @jt.typed
        def loss_fn(
            params: flax_typing.VariableDict,
        ) -> tuple[jt.Float[jt.Array, ""], losses_lib.LossOutput]:
            logits = denoiser_lib.forward_batch(
                denoiser,
                params,
                batch,
                masked.t,
                tokens=masked.noisy_tokens,
                training=True,
                cfg_rng=cfg_rng,
            )
            loss_out = losses_lib.mdlm_nelbo_loss(
                logits,
                batch.tokens,
                masked.masked_positions,
                masked.active_mask,
                masked.t,
                train_config.noise,
                is_active_region=masked.is_active_region,
                clip_weight=True,
            )
            return loss_out.total_loss, loss_out

        (_, loss_output), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        grad_norm = jnp.asarray(optax.tree.norm(grads), dtype=jnp.float32)

        updates, next_opt_state = optimizer.update(grads, state.opt_state, state.params)
        next_params = cast(
            "flax_typing.VariableDict",
            optax.apply_updates(state.params, updates),
        )
        next_ema_params = cast(
            "flax_typing.VariableDict",
            jax.tree_util.tree_map(
                lambda ema_leaf, param_leaf: decay * ema_leaf + one_minus_decay * param_leaf,
                state.ema_params,
                next_params,
            ),
        )
        lr = jnp.asarray(lr_schedule(state.step), dtype=jnp.float32)
        next_state = TrainState(
            step=state.step + jnp.int32(1),
            params=next_params,
            ema_params=next_ema_params,
            opt_state=next_opt_state,
            rng=next_rng,
        )
        return TrainStepOutput(
            state=next_state,
            loss_output=loss_output,
            grad_norm=grad_norm,
            learning_rate=lr,
        )

    return cast("Callable[[TrainState, batch_lib.ProteinBatch], TrainStepOutput]", train_step)


def append_metrics_jsonl(
    path: pathlib.Path,
    split: config_lib.Split,
    step: int,
    metrics: Mapping[str, float],
) -> None:
    """Appends one metric record as a JSON line to ``path``.

    Args:
        path: Destination JSONL file path.
        split: Metric split identifier (``train``, ``val``, or ``test``).
        step: Global optimization step number.
        metrics: Mapping of scalar metric names to float values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "step": int(step),
        "split": str(split),
        **{name: float(value) for name, value in metrics.items()},
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _prepare_run_dir(
    run_config: config_lib.RunConfig,
    resume_dir: pathlib.Path | None,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Resolves a run directory to resume or creates a fresh timestamped run."""
    checkpoints_name = config_lib.ArtifactName.CHECKPOINTS_DIR
    latest_name = config_lib.CheckpointName.LATEST

    if resume_dir is not None:
        resolved = checkpoint.resolve_run_dir(resume_dir)
        latest_path = resolved / checkpoints_name / latest_name
        if not latest_path.is_file():
            raise FileNotFoundError(f"Latest checkpoint not found for resume: {latest_path}")
        return resolved, latest_path

    direct_latest = run_config.output_dir / checkpoints_name / latest_name
    if run_config.resume and direct_latest.is_file():
        return run_config.output_dir, direct_latest

    now = dt.datetime.now(tz=dt.UTC)
    active_run_dir = run_config.output_dir / now.strftime("%Y%m%d_%H%M%S")
    if active_run_dir.exists():
        active_run_dir = run_config.output_dir / now.strftime("%Y%m%d_%H%M%S_%f")
    (active_run_dir / checkpoints_name).mkdir(parents=True, exist_ok=True)
    persisted_config = run_config.model_copy(update={"output_dir": active_run_dir})
    (active_run_dir / config_lib.ArtifactName.CONFIG).write_text(
        persisted_config.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return active_run_dir, None


def _extract_primary_val_metric(metrics: Mapping[str, object]) -> float | None:
    """Returns finite ``nll_cond`` (falling back to ``nll_uncond``)."""
    raw = metrics.get("nll_cond")
    if raw is None:
        raw = metrics.get("nll_uncond")
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _load_best_val_metric(
    metrics_path: pathlib.Path,
    best_ckpt_path: pathlib.Path,
) -> float:
    """Recovers the best logged validation metric when ``best.msgpack`` exists."""
    if not best_ckpt_path.is_file() or not metrics_path.is_file():
        return math.inf
    best = math.inf
    with metrics_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed: object = json.loads(stripped)
            except json.JSONDecodeError:
                _LOGGER.warning(
                    "Skipping malformed JSONL line %d in %s.",
                    line_num,
                    metrics_path,
                )
                continue
            if not isinstance(parsed, Mapping):
                continue
            if parsed.get("split") != str(config_lib.Split.VAL):
                continue
            val = _extract_primary_val_metric(parsed)
            if val is not None:
                best = min(best, val)
    return best


def _log_scalars(
    writer: tensorboardX.SummaryWriter,
    metrics_path: pathlib.Path,
    *,
    split: config_lib.Split,
    step: int,
    metrics: Mapping[str, float],
) -> None:
    """Writes scalar metrics to TensorBoardX and appends to ``metrics.jsonl``."""
    for name, value in metrics.items():
        writer.add_scalar(f"{split}/{name}", float(value), global_step=step)
    writer.flush()
    append_metrics_jsonl(metrics_path, split, step, metrics)


def _make_progress() -> progress.Progress:
    """Constructs a Rich progress bar disabled cleanly in non-TTY environments."""
    return progress.Progress(
        progress.SpinnerColumn(),
        progress.TextColumn("[bold blue]{task.description}"),
        progress.BarColumn(),
        progress.MofNCompleteColumn(),
        progress.TimeElapsedColumn(),
        progress.TimeRemainingColumn(),
        progress.TextColumn("{task.fields[metrics]}"),
        disable=not sys.stderr.isatty(),
    )


def _init_or_restore_state(
    run_config: config_lib.RunConfig,
    denoiser: denoiser_lib.ProteinDenoiser,
    train_dataset: data_source.ProteinDataset,
    init_rng: jt.Array,
    resume_ckpt: pathlib.Path | None,
) -> TrainState:
    """Builds the initial ``TrainState`` or restores it from ``resume_ckpt``."""
    sample_bucket = batch_lib.select_bucket(
        int(train_dataset.token_lengths[0]),
        run_config.data.buckets,
    )
    sample_batch = batch_lib.collate_examples([train_dataset[0]], pad_len=sample_bucket)
    template_state = init_train_state(init_rng, denoiser, run_config.train, sample_batch)
    if resume_ckpt is None:
        return template_state
    restored = checkpoint.load_checkpoint(resume_ckpt, template_state)
    _LOGGER.info("Resumed training from %s at step %d.", resume_ckpt, int(restored.step))
    return restored


def _run_eval_and_checkpoint(
    state: TrainState,
    *,
    step_idx: int,
    checkpoints_dir: pathlib.Path,
    writer: tensorboardX.SummaryWriter,
    metrics_path: pathlib.Path,
    val_dataset: data_source.ProteinDataset | None,
    eval_fn: EvalFn | None,
    eval_rng: jt.Array,
    best_val_metric: float,
) -> float:
    """Saves checkpoints, runs optional validation, and logs validation metrics."""
    checkpoint.save_checkpoint(checkpoints_dir / config_lib.CheckpointName.LATEST, state)
    if eval_fn is None or val_dataset is None:
        return best_val_metric

    val_metrics = eval_fn(state, val_dataset, eval_rng)
    val_metric = _extract_primary_val_metric(val_metrics)
    updated_best = best_val_metric
    if val_metric is not None and val_metric < best_val_metric:
        # Persist best.msgpack before logging metrics so crash recovery stays consistent.
        checkpoint.save_checkpoint(checkpoints_dir / config_lib.CheckpointName.BEST, state)
        _LOGGER.info(
            "step=%d new best val metric=%.4f (prev=%.4f); saved %s.",
            step_idx,
            val_metric,
            best_val_metric,
            config_lib.CheckpointName.BEST,
        )
        updated_best = val_metric

    _log_scalars(
        writer,
        metrics_path,
        split=config_lib.Split.VAL,
        step=step_idx,
        metrics=val_metrics,
    )
    return updated_best


@dataclasses.dataclass(slots=True)
class _StepWindow:
    """Running throughput and padding counters between training log intervals."""

    real_aa: jax.Array = dataclasses.field(default_factory=lambda: jnp.int32(0))
    pad_tokens: jax.Array = dataclasses.field(default_factory=lambda: jnp.int32(0))
    total_tokens: int = 0
    start_time: float = dataclasses.field(default_factory=time.perf_counter)

    def record(self, batch: batch_lib.ProteinBatch) -> None:
        self.real_aa = self.real_aa + jnp.sum(batch.residue_mask, dtype=jnp.int32)
        self.pad_tokens = self.pad_tokens + jnp.sum(~batch.seq_mask, dtype=jnp.int32)
        self.total_tokens += int(batch.tokens.size)

    @contextlib.contextmanager
    def pause(self) -> Generator[None]:
        """Excludes non-training overhead (eval, checkpointing) from throughput."""
        paused_at = time.perf_counter()
        try:
            yield
        finally:
            self.start_time += time.perf_counter() - paused_at

    def flush_metrics(self, step_out: TrainStepOutput) -> dict[str, float]:
        loss_out = step_out.loss_output
        loss_total = float(loss_out.total_loss)
        elapsed_s = max(time.perf_counter() - self.start_time, _MIN_ELAPSED_SEC)
        real_aa = int(self.real_aa)
        pad_tokens = int(self.pad_tokens)
        metrics = {
            "loss_total": loss_total,
            "loss_mdlm": float(loss_out.mdlm_loss),
            "loss_active_region": float(loss_out.active_region_loss),
            "grad_norm": float(step_out.grad_norm),
            "lr": float(step_out.learning_rate),
            "real_aa_per_sec": real_aa / elapsed_s,
            "pad_frac": pad_tokens / max(self.total_tokens, 1),
        }
        self.real_aa = jnp.int32(0)
        self.pad_tokens = jnp.int32(0)
        self.total_tokens = 0
        self.start_time = time.perf_counter()
        return metrics


def train_loop(
    run_config: config_lib.RunConfig,
    train_dataset: data_source.ProteinDataset,
    val_dataset: data_source.ProteinDataset | None = None,
    *,
    eval_fn: EvalFn | None = None,
    resume_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Runs the resumable training, logging, evaluation, and checkpoint loop.

    Args:
        run_config: End-to-end training configuration.
        train_dataset: Training ``ProteinDataset``.
        val_dataset: Optional validation ``ProteinDataset`` passed to ``eval_fn``.
        eval_fn: Optional callback ``(state, val_dataset, rng) -> Mapping[str, float]``
            invoked every ``run_config.eval_every`` steps and on the final step.
        resume_dir: Optional run directory (or parent experiment directory) to
            resume from ``checkpoints/latest.msgpack``.

    Returns:
        Active run directory containing ``config.json``, ``metrics.jsonl``,
        TensorBoard event logs, and ``checkpoints/``.
    """
    active_run_dir, resume_ckpt = _prepare_run_dir(run_config, resume_dir)
    checkpoints_dir = active_run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    metrics_path = active_run_dir / config_lib.ArtifactName.METRICS

    init_rng, eval_rng = jax.random.split(jax.random.key(run_config.seed))
    denoiser = denoiser_lib.ProteinDenoiser(config=run_config.train.model)
    state = _init_or_restore_state(
        run_config,
        denoiser,
        train_dataset,
        init_rng,
        resume_ckpt,
    )
    start_step = int(state.step)
    if start_step >= run_config.num_steps:
        _LOGGER.info(
            "Checkpoint already at step %d >= num_steps (%d); skipping training.",
            start_step,
            run_config.num_steps,
        )
        return active_run_dir

    train_step = make_train_step(denoiser, run_config.train)
    batch_iter = iter(
        data_source.BucketBatchIterator(
            train_dataset,
            batch_size=run_config.batch_size,
            buckets=run_config.data.buckets,
            shuffle=True,
            cluster_balance_gamma=run_config.data.cluster_balance_gamma,
            seed=run_config.seed + start_step,
        )
    )
    best_val_metric = _load_best_val_metric(
        metrics_path,
        checkpoints_dir / config_lib.CheckpointName.BEST,
    )
    window = _StepWindow()

    writer = tensorboardX.SummaryWriter(logdir=str(active_run_dir))
    try:
        with _make_progress() as progress_bar:
            task_id = progress_bar.add_task(
                "Training",
                total=run_config.num_steps,
                completed=start_step,
                metrics="",
            )
            try:
                for step_idx in range(start_step + 1, run_config.num_steps + 1):
                    batch = next(batch_iter)
                    window.record(batch)

                    step_out = train_step(state, batch)
                    state = step_out.state
                    progress_bar.advance(task_id)

                    is_final_step = step_idx == run_config.num_steps
                    if step_idx % run_config.log_every == 0 or is_final_step:
                        train_metrics = window.flush_metrics(step_out)
                        _log_scalars(
                            writer,
                            metrics_path,
                            split=config_lib.Split.TRAIN,
                            step=step_idx,
                            metrics=train_metrics,
                        )
                        progress_bar.update(
                            task_id,
                            metrics=(
                                f"loss={train_metrics['loss_total']:.4f} "
                                f"lr={train_metrics['lr']:.2e}"
                            ),
                        )

                    if step_idx % run_config.eval_every == 0 or is_final_step:
                        with window.pause():
                            best_val_metric = _run_eval_and_checkpoint(
                                state,
                                step_idx=step_idx,
                                checkpoints_dir=checkpoints_dir,
                                writer=writer,
                                metrics_path=metrics_path,
                                val_dataset=val_dataset,
                                eval_fn=eval_fn,
                                eval_rng=eval_rng,
                                best_val_metric=best_val_metric,
                            )
                    elif step_idx % run_config.checkpoint_every == 0:
                        with window.pause():
                            checkpoint.save_checkpoint(
                                checkpoints_dir / config_lib.CheckpointName.LATEST,
                                state,
                            )
            except KeyboardInterrupt:
                latest_path = checkpoints_dir / config_lib.CheckpointName.LATEST
                checkpoint.save_checkpoint(latest_path, state)
                _LOGGER.warning(
                    "Training interrupted at step %d/%d; saved %s.",
                    int(state.step),
                    run_config.num_steps,
                    latest_path,
                )
                raise
    finally:
        writer.close()

    return active_run_dir
