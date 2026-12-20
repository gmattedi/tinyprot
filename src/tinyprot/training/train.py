"""Training state, Optax schedule, JIT train step, and resumable training loop."""

from collections.abc import Callable, Generator, Mapping
import contextlib
import dataclasses
import datetime as dt
import json
import logging
import pathlib
import sys
import time
from typing import Final, cast

from flax import typing as flax_typing
import immutabledict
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
from tinyprot.training import checkpoint, selection

_LOGGER: Final = logging.getLogger(__name__)
_MIN_ELAPSED_SEC: Final = 1e-6
_MIN_WEIGHT_DECAY_NDIM: Final = 2


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TrainState:
    """Training state PyTree carried across optimization steps."""

    step: jt.Int[jt.Array, ""]
    params: flax_typing.VariableDict
    ema_params: flax_typing.VariableDict
    opt_state: optax.OptState
    rng: jt.Array


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class TrainStepOutput:
    """Updated training state and scalar diagnostics from a single step."""

    state: TrainState
    loss_output: losses_lib.LossOutput
    grad_norm: jt.Float[jt.Array, ""]
    learning_rate: jt.Float[jt.Array, ""]


type EvalFn = Callable[[TrainState, data_source.ProteinDataset, jt.Array], Mapping[str, float]]


def learning_rate_schedule(config: config_lib.TrainConfig) -> optax.Schedule:
    """Builds the linear warmup and cosine decay learning rate schedule.

    Args:
        config: Training configuration specifying peak learning rate, minimum
            learning rate, warmup steps, and total decay steps.

    Returns:
        Optax schedule callable mapping step index to scalar learning rate.
    """
    if config.warmup_steps == config.decay_steps:
        return optax.linear_schedule(0.0, config.learning_rate, config.warmup_steps)
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.learning_rate,
        warmup_steps=config.warmup_steps,
        decay_steps=config.decay_steps,
        end_value=config.min_learning_rate,
    )


def _weight_decay_mask(params: optax.Params) -> optax.Params:
    """Applies weight decay only to 2D+ parameter tensors, skipping norms and biases."""
    return jax.tree_util.tree_map(lambda leaf: leaf.ndim >= _MIN_WEIGHT_DECAY_NDIM, params)


def build_optimizer(config: config_lib.TrainConfig) -> optax.GradientTransformation:
    """Constructs the global-norm-clipped AdamW optimizer.

    Args:
        config: Training configuration specifying gradient clipping norm,
            learning rate schedule parameters, and weight decay strength.

    Returns:
        Chained Optax gradient transformation applying global norm clipping
        followed by masked AdamW updates.
    """
    return optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adamw(
            learning_rate=learning_rate_schedule(config),
            weight_decay=config.weight_decay,
            mask=_weight_decay_mask,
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
        rng: Base JAX PRNG key split into initialization and step keys.
        denoiser: Configured protein denoiser module.
        train_config: Training and optimizer hyperparameters.
        sample_batch: Representative collated batch used to trace parameter
            shapes during initialization.

    Returns:
        Initialized training state at step zero with identical raw and EMA
        parameters.
    """
    init_rng, state_rng = jax.random.split(rng)
    params = denoiser_lib.init_batch(denoiser, init_rng, sample_batch)
    ema_params = cast("flax_typing.VariableDict", jax.tree_util.tree_map(jnp.copy, params))
    return TrainState(
        step=jnp.zeros((), dtype=jnp.int32),
        params=params,
        ema_params=ema_params,
        opt_state=build_optimizer(train_config).init(params),
        rng=state_rng,
    )


def make_train_step(
    denoiser: denoiser_lib.ProteinDenoiser,
    train_config: config_lib.TrainConfig,
) -> Callable[[TrainState, batch_lib.ProteinBatch], TrainStepOutput]:
    """Builds a JIT-compiled single optimization step function with EMA tracking.

    Args:
        denoiser: Configured protein denoiser module.
        train_config: Training configuration defining noise, masking, loss,
            optimizer, and EMA decay hyperparameters.

    Returns:
        JIT-compiled step function taking the current training state and batch
        and returning updated state, losses, gradient norm, and learning rate.
    """
    lr_schedule = learning_rate_schedule(train_config)
    optimizer = build_optimizer(train_config)
    decay = jnp.float32(train_config.ema_decay)

    @jax.jit
    @jt.typed
    def train_step(state: TrainState, batch: batch_lib.ProteinBatch) -> TrainStepOutput:
        next_rng, mask_rng, cfg_rng, dropout_rng = jax.random.split(state.rng, 4)
        masked = masking.corrupt_batch(
            mask_rng, batch, train_config.noise, train_config.masking, use_active_region=True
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
                dropout_rng=dropout_rng,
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
                compute_z_loss=train_config.logit_z_loss_weight > 0.0,
            )
            objective = (
                loss_out.total_loss
                + jnp.float32(train_config.logit_z_loss_weight) * loss_out.z_loss
            )
            return objective, loss_out

        (_, loss_output), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        grad_norm = jnp.asarray(optax.tree.norm(grads), dtype=jnp.float32)
        updates, next_opt_state = optimizer.update(grads, state.opt_state, state.params)
        next_params = cast("flax_typing.VariableDict", optax.apply_updates(state.params, updates))
        step_f = state.step.astype(jnp.float32)
        eff_decay = jnp.minimum(decay, (jnp.float32(1.0) + step_f) / (jnp.float32(10.0) + step_f))
        next_ema = jax.tree_util.tree_map(
            lambda ema_l, p_l: eff_decay * ema_l + (jnp.float32(1.0) - eff_decay) * p_l,
            state.ema_params,
            next_params,
        )
        return TrainStepOutput(
            state=TrainState(
                step=state.step + jnp.int32(1),
                params=next_params,
                ema_params=cast("flax_typing.VariableDict", next_ema),
                opt_state=next_opt_state,
                rng=next_rng,
            ),
            loss_output=loss_output,
            grad_norm=grad_norm,
            learning_rate=jnp.asarray(lr_schedule(state.step), dtype=jnp.float32),
        )

    return cast("Callable[[TrainState, batch_lib.ProteinBatch], TrainStepOutput]", train_step)


def append_metrics_jsonl(
    path: pathlib.Path,
    split: config_lib.Split,
    step: int,
    metrics: Mapping[str, float],
) -> None:
    """Appends one metric record as a JSON line to the metrics file.

    Args:
        path: Destination JSONL metrics log file path.
        split: Dataset split identifier associated with the metrics.
        step: Global training step number.
        metrics: Mapping of scalar metric names to floating-point values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {"step": int(step), "split": str(split)}
    record.update({name: float(value) for name, value in metrics.items()})
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _prepare_run_dir(
    run_config: config_lib.RunConfig,
    resume_dir: pathlib.Path | None,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Resolves a run directory to resume or creates a fresh timestamped run.

    Args:
        run_config: End-to-end training configuration containing output path
            and auto-resume flag.
        resume_dir: Optional explicit run or experiment directory to resume
            from.

    Returns:
        Pair containing the active run directory and the latest checkpoint path
        to restore, or None when starting a fresh run.

    Raises:
        FileNotFoundError: If an explicit resume directory has no latest
            checkpoint file.
    """
    ckpts_name = config_lib.ArtifactName.CHECKPOINTS_DIR
    latest_name = config_lib.CheckpointName.LATEST

    if resume_dir is not None:
        resolved = checkpoint.resolve_run_dir(resume_dir)
        latest_path = resolved / ckpts_name / latest_name
        if not latest_path.is_file():
            raise FileNotFoundError(f"Latest checkpoint not found for resume: {latest_path}")
        return resolved, latest_path

    direct_latest = run_config.output_dir / ckpts_name / latest_name
    if run_config.resume and direct_latest.is_file():
        return run_config.output_dir, direct_latest

    now = dt.datetime.now(tz=dt.UTC)
    active_run_dir = run_config.output_dir / now.strftime("%Y%m%d_%H%M%S")
    if active_run_dir.exists():
        active_run_dir = run_config.output_dir / now.strftime("%Y%m%d_%H%M%S_%f")
    (active_run_dir / ckpts_name).mkdir(parents=True, exist_ok=True)
    persisted_config = run_config.model_copy(update={"output_dir": active_run_dir})
    (active_run_dir / config_lib.ArtifactName.CONFIG).write_text(
        persisted_config.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return active_run_dir, None


@dataclasses.dataclass(slots=True)
class _StepWindow:
    """Running throughput, loss, and gradient counters between log intervals."""

    max_grad_norm: float = 1.0
    real_aa: jax.Array = dataclasses.field(default_factory=lambda: jnp.int32(0))
    pad_tokens: jax.Array = dataclasses.field(default_factory=lambda: jnp.int32(0))
    loss_total_sum: jax.Array = dataclasses.field(default_factory=lambda: jnp.float32(0.0))
    loss_mdlm_sum: jax.Array = dataclasses.field(default_factory=lambda: jnp.float32(0.0))
    loss_active_region_sum: jax.Array = dataclasses.field(default_factory=lambda: jnp.float32(0.0))
    loss_z_sum: jax.Array = dataclasses.field(default_factory=lambda: jnp.float32(0.0))
    grad_norm_sum: jax.Array = dataclasses.field(default_factory=lambda: jnp.float32(0.0))
    grad_norm_max: jax.Array = dataclasses.field(default_factory=lambda: jnp.float32(0.0))
    grad_clip_count: jax.Array = dataclasses.field(default_factory=lambda: jnp.int32(0))
    total_tokens: int = 0
    num_steps: int = 0
    start_time: float = dataclasses.field(default_factory=time.perf_counter)

    def record(self, batch: batch_lib.ProteinBatch, step_out: TrainStepOutput) -> None:
        """Accumulates per-step token counts, losses, and gradient statistics.

        Args:
            batch: Collated training batch processed during the step.
            step_out: Output bundle returned by the training step.
        """
        loss_out = step_out.loss_output
        self.real_aa = self.real_aa + jnp.sum(batch.residue_mask, dtype=jnp.int32)
        self.pad_tokens = self.pad_tokens + jnp.sum(~batch.seq_mask, dtype=jnp.int32)
        self.loss_total_sum = self.loss_total_sum + loss_out.total_loss
        self.loss_mdlm_sum = self.loss_mdlm_sum + loss_out.mdlm_loss
        self.loss_active_region_sum = self.loss_active_region_sum + loss_out.active_region_loss
        self.loss_z_sum = self.loss_z_sum + loss_out.z_loss
        self.grad_norm_sum = self.grad_norm_sum + step_out.grad_norm
        self.grad_norm_max = jnp.maximum(self.grad_norm_max, step_out.grad_norm)
        self.grad_clip_count = self.grad_clip_count + (
            step_out.grad_norm > jnp.float32(self.max_grad_norm)
        ).astype(jnp.int32)
        self.total_tokens += int(batch.tokens.size)
        self.num_steps += 1

    @contextlib.contextmanager
    def pause(self) -> Generator[None]:
        """Excludes non-training overhead (eval, checkpointing) from throughput."""
        paused_at = time.perf_counter()
        try:
            yield
        finally:
            self.start_time += time.perf_counter() - paused_at

    def flush_metrics(self, step_out: TrainStepOutput) -> immutabledict.immutabledict[str, float]:
        """Transfers accumulated counters to host, computes summary metrics, and resets.

        Args:
            step_out: Latest training step output supplying the current
                learning rate.

        Returns:
            Immutable mapping of mean losses, gradient statistics, learning
            rate, amino acid throughput, and padding fraction for the window.
        """
        loss_t, loss_m, loss_a, loss_z, g_sum, g_max, g_clip, lr, real_aa, pad = jax.device_get(
            (
                self.loss_total_sum,
                self.loss_mdlm_sum,
                self.loss_active_region_sum,
                self.loss_z_sum,
                self.grad_norm_sum,
                self.grad_norm_max,
                self.grad_clip_count,
                step_out.learning_rate,
                self.real_aa,
                self.pad_tokens,
            )
        )
        elapsed_s = max(time.perf_counter() - self.start_time, _MIN_ELAPSED_SEC)
        denom = max(self.num_steps, 1)
        metrics = immutabledict.immutabledict(
            {
                "loss_total": float(loss_t) / denom,
                "loss_mdlm": float(loss_m) / denom,
                "loss_active_region": float(loss_a) / denom,
                "loss_z": float(loss_z) / denom,
                "grad_norm": float(g_sum) / denom,
                "grad_norm_max": float(g_max),
                "grad_clip_frac": int(g_clip) / denom,
                "lr": float(lr),
                "real_aa_per_sec": int(real_aa) / elapsed_s,
                "pad_frac": int(pad) / max(self.total_tokens, 1),
            }
        )
        zero_i, zero_f = jnp.int32(0), jnp.float32(0.0)
        self.real_aa = self.pad_tokens = self.grad_clip_count = zero_i
        self.loss_total_sum = self.loss_mdlm_sum = self.loss_active_region_sum = zero_f
        self.loss_z_sum = self.grad_norm_sum = self.grad_norm_max = zero_f
        self.total_tokens, self.num_steps, self.start_time = 0, 0, time.perf_counter()
        return metrics


@dataclasses.dataclass(slots=True)
class _RunRecorder:
    """Manages TensorBoard, JSONL metrics, and atomic checkpoints for a run."""

    checkpoints_dir: pathlib.Path
    metrics_path: pathlib.Path
    writer: tensorboardX.SummaryWriter
    best_val_metric: float

    def log(self, split: config_lib.Split, step: int, metrics: Mapping[str, float]) -> None:
        """Writes scalar metrics to TensorBoard and appends a JSONL log entry.

        Args:
            split: Dataset split identifier prefixing TensorBoard tags.
            step: Global training step number.
            metrics: Mapping of scalar metric names to values.
        """
        for name, value in metrics.items():
            self.writer.add_scalar(f"{split}/{name}", float(value), global_step=step)
        self.writer.flush()
        append_metrics_jsonl(self.metrics_path, split, step, metrics)

    def save_latest(self, state: TrainState) -> pathlib.Path:
        """Atomically writes the latest training checkpoint to disk.

        Args:
            state: Current training state PyTree to serialize.

        Returns:
            Path to the written latest checkpoint file.
        """
        return checkpoint.save_checkpoint(
            self.checkpoints_dir / config_lib.CheckpointName.LATEST, state
        )

    def eval_and_checkpoint(
        self,
        state: TrainState,
        step_idx: int,
        val_dataset: data_source.ProteinDataset | None,
        eval_fn: EvalFn | None,
        eval_rng: jt.Array,
    ) -> None:
        """Saves the latest checkpoint, runs validation, and updates the best checkpoint.

        Args:
            state: Current training state PyTree.
            step_idx: Global training step number for logging.
            val_dataset: Optional validation dataset passed to the evaluation
                callback.
            eval_fn: Optional validation callback producing scalar metrics.
            eval_rng: JAX PRNG key for deterministic validation evaluation.
        """
        self.save_latest(state)
        if eval_fn is None or val_dataset is None:
            return
        val_metrics = eval_fn(state, val_dataset, eval_rng)
        val_metric = selection.compute_selection_score(val_metrics)
        logged_metrics = dict(val_metrics)
        if val_metric is not None:
            logged_metrics[selection.SELECTION_SCORE_KEY] = val_metric
            if val_metric < self.best_val_metric:
                # Persist best.msgpack before logging metrics so crash recovery stays consistent.
                checkpoint.save_checkpoint(
                    self.checkpoints_dir / config_lib.CheckpointName.BEST, state
                )
                _LOGGER.info(
                    "step=%d new best selection_score=%.4f (prev=%.4f).",
                    step_idx,
                    val_metric,
                    self.best_val_metric,
                )
                self.best_val_metric = val_metric
        self.log(config_lib.Split.VAL, step_idx, logged_metrics)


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
        train_dataset: Training protein dataset.
        val_dataset: Optional validation dataset passed to the evaluation
            callback.
        eval_fn: Optional validation callback invoked at each configured
            evaluation interval and on the final step.
        resume_dir: Optional run directory or parent experiment directory to
            resume from its latest saved checkpoint.

    Returns:
        Active run directory containing the saved configuration, metrics log,
        TensorBoard event logs, and checkpoints subdirectory.
    """
    active_run_dir, resume_ckpt = _prepare_run_dir(run_config, resume_dir)
    checkpoints_dir = active_run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    metrics_path = active_run_dir / config_lib.ArtifactName.METRICS

    init_rng, eval_rng = jax.random.split(jax.random.key(run_config.seed))
    denoiser = denoiser_lib.ProteinDenoiser(config=run_config.train.model)
    sample_bucket = batch_lib.select_bucket(
        int(train_dataset.token_lengths[0]), run_config.data.buckets
    )
    sample_batch = batch_lib.collate_examples([train_dataset[0]], pad_len=sample_bucket)
    state = init_train_state(init_rng, denoiser, run_config.train, sample_batch)
    if resume_ckpt is not None:
        state = checkpoint.load_checkpoint(resume_ckpt, state)
        _LOGGER.info("Resumed training from %s at step %d.", resume_ckpt, int(state.step))

    start_step = int(state.step)
    if start_step >= run_config.num_steps:
        _LOGGER.info("Step %d >= num_steps (%d); skipping.", start_step, run_config.num_steps)
        return active_run_dir

    train_step = make_train_step(denoiser, run_config.train)
    batch_iter = iter(
        data_source.BucketBatchIterator(
            train_dataset,
            batch_size=run_config.batch_size,
            buckets=run_config.data.buckets,
            shuffle=True,
            cluster_balance_gamma=run_config.data.cluster_balance_gamma,
            cluster_balance_pseudocount=run_config.data.cluster_balance_pseudocount,
            seed=run_config.seed + start_step,
        )
    )
    window = _StepWindow(max_grad_norm=run_config.train.max_grad_norm)
    best_ckpt = checkpoints_dir / config_lib.CheckpointName.BEST
    with contextlib.closing(tensorboardX.SummaryWriter(logdir=str(active_run_dir))) as writer:
        recorder = _RunRecorder(
            checkpoints_dir,
            metrics_path,
            writer,
            selection.load_best_selection_score(metrics_path, best_ckpt),
        )
        with progress.Progress(
            progress.SpinnerColumn(),
            progress.TextColumn("[bold blue]{task.description}"),
            progress.BarColumn(),
            progress.MofNCompleteColumn(),
            progress.TimeElapsedColumn(),
            progress.TimeRemainingColumn(),
            progress.TextColumn("{task.fields[metrics]}"),
            disable=not sys.stderr.isatty(),
        ) as progress_bar:
            task_id = progress_bar.add_task(
                "Training", total=run_config.num_steps, completed=start_step, metrics=""
            )
            try:
                for step_idx in range(start_step + 1, run_config.num_steps + 1):
                    batch = next(batch_iter)
                    step_out = train_step(state, batch)
                    window.record(batch, step_out)
                    state = step_out.state
                    progress_bar.advance(task_id)

                    is_final = step_idx == run_config.num_steps
                    if step_idx % run_config.log_every == 0 or is_final:
                        train_metrics = window.flush_metrics(step_out)
                        recorder.log(config_lib.Split.TRAIN, step_idx, train_metrics)
                        msg = f"loss={train_metrics['loss_total']:.4f} lr={train_metrics['lr']:.2e}"
                        progress_bar.update(task_id, metrics=msg)

                    if step_idx % run_config.eval_every == 0 or is_final:
                        with window.pause():
                            recorder.eval_and_checkpoint(
                                state, step_idx, val_dataset, eval_fn, eval_rng
                            )
                    elif step_idx % run_config.checkpoint_every == 0:
                        with window.pause():
                            recorder.save_latest(state)
            except KeyboardInterrupt:
                saved = recorder.save_latest(state)
                _LOGGER.warning(
                    "Interrupted at step %d/%d; saved %s.",
                    int(state.step),
                    run_config.num_steps,
                    saved,
                )
                raise

    return active_run_dir
