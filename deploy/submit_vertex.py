"""Cost-guarded Vertex AI Custom Job submitter for tinyprot.

Defaults to a cheap 30-step smoke test on a Spot A100 in us-central1 with a
hard timeout, and always prints a pre-spend cost estimate table before
submitting or previewing the generated job specification in dry-run mode.
"""

from collections.abc import Sequence
import dataclasses
import datetime as dt
import pathlib
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Final, Literal

import gcp_common
import immutabledict
from rich import console as rich_console
from rich import table as rich_table
import tyro

LOCAL_DATA_DIR: Final = "/tmp/tinyprot_data"

type GpuPreset = Literal["t4", "l4", "a100", "h100"]
type Strategy = Literal["SPOT", "ON_DEMAND"]
type JobMode = Literal["smoke", "train", "eval"]
type Preset = Literal["swissprot", "pfam256"]


@dataclasses.dataclass(frozen=True, slots=True)
class GpuSpec:
    """Vertex AI machine spec and approximate us-central1 hourly pricing."""

    machine_type: str
    accelerator_type: str
    label: str
    vcpus: int
    spot_usd_per_hr: float
    ondemand_usd_per_hr: float


@dataclasses.dataclass(frozen=True, slots=True)
class ModeDefaults:
    """Default run name, timeout, batch size, and cost expectation per job mode."""

    run_name: str
    timeout_s: int
    batch_size: int
    num_steps: int | None
    eval_every: int | None
    checkpoint_every: int | None
    expected_cost_note: str | None


@dataclasses.dataclass(frozen=True, slots=True)
class PresetSpec:
    """Dataset and hyperparameter preset bundled for Vertex AI job submission."""

    data_prefix: str
    train_num_steps: int
    train_eval_every: int
    train_checkpoint_every: int
    train_warmup_steps: int | None
    train_expected_cost_note: str
    train_flags: tuple[str, ...]
    eval_flags: tuple[str, ...]


GPU_SPECS: Final = immutabledict.immutabledict[GpuPreset, GpuSpec](
    {
        "t4": GpuSpec("n1-standard-4", "NVIDIA_TESLA_T4", "NVIDIA T4 16GB", 4, 0.18, 0.55),
        "l4": GpuSpec("g2-standard-8", "NVIDIA_L4", "NVIDIA L4 24GB", 8, 0.35, 1.05),
        "a100": GpuSpec("a2-highgpu-1g", "NVIDIA_TESLA_A100", "NVIDIA A100 40GB", 12, 1.20, 3.70),
        "h100": GpuSpec("a3-highgpu-1g", "NVIDIA_H100_80GB", "NVIDIA H100 80GB", 26, 3.50, 11.00),
    }
)

MODE_DEFAULTS: Final = immutabledict.immutabledict[JobMode, ModeDefaults](
    {
        "smoke": ModeDefaults(
            run_name="smoke-test",
            timeout_s=1_800,
            batch_size=256,
            num_steps=30,
            eval_every=30,
            checkpoint_every=15,
            expected_cost_note="Typical 30-step bs=256 smoke run (~5-8 min): < $0.25",
        ),
        "train": ModeDefaults(
            run_name="tinyprot-base",
            timeout_s=21_600,
            batch_size=256,
            num_steps=None,
            eval_every=None,
            checkpoint_every=None,
            expected_cost_note=None,
        ),
        "eval": ModeDefaults(
            run_name="tinyprot-base",
            timeout_s=3_600,
            batch_size=128,
            num_steps=None,
            eval_every=None,
            checkpoint_every=None,
            expected_cost_note="Typical Tier 3 test eval (~15 min): ~$0.30 on Spot A100",
        ),
    }
)

_PFAM256_DATA_FLAGS: Final = tuple(
    shlex.split("--data.buckets 128 256 --data.min-seq-len 50 --data.max-seq-len 254")
)
_PFAM256_TRAIN_FLAGS: Final = (
    *_PFAM256_DATA_FLAGS,
    *shlex.split(
        "--data.cluster-balance-gamma 0.0 "
        "--train.model.trunk.max-seq-len 256 --train.model.trunk.no-remat "
        "--train.model.trunk.dropout-rate 0.05 --train.model.trunk.drop-path-rate 0.05 "
        "--train.model.featurizer.num-superkingdoms 0 "
        "--train.model.featurizer.cont-jitter-std 0.03 "
        "--train.model.featurizer.cont-dropout-rate 0.05 "
        "--train.model.featurizer.p-prop-drop 0.35 "
        "--train.learning-rate 4e-4 --train.min-learning-rate 2e-5 --train.weight-decay 0.03"
    ),
)
_PFAM256_EVAL_FLAGS: Final = (
    *_PFAM256_DATA_FLAGS,
    *shlex.split("--sampling.sampler MAXPROB_CONF --sampling.temperature 0.80"),
)

PRESETS: Final = immutabledict.immutabledict[Preset, PresetSpec](
    {
        "swissprot": PresetSpec(
            data_prefix="tinyprot/data",
            train_num_steps=35_000,
            train_eval_every=2_500,
            train_checkpoint_every=2_500,
            train_warmup_steps=None,
            train_expected_cost_note="Typical 35k-step run (~3-3.5h on Spot A100): ~$3.50-$4.00",
            train_flags=(),
            eval_flags=(),
        ),
        "pfam256": PresetSpec(
            data_prefix="tinyprot/data_v04",
            train_num_steps=80_000,
            train_eval_every=5_000,
            train_checkpoint_every=5_000,
            train_warmup_steps=2_000,
            train_expected_cost_note="Typical 80k-step run (~3.5h on Spot A100): ~$4.10",
            train_flags=_PFAM256_TRAIN_FLAGS,
            eval_flags=_PFAM256_EVAL_FLAGS,
        ),
    }
)


@dataclasses.dataclass(frozen=True, slots=True)
class SubmitConfig:
    """CLI configuration for submitting a Vertex AI Custom Job.

    Attributes:
        project: GCP project ID, falling back to GCP_PROJECT or active gcloud config.
        region: Single GCP region co-located with GCS and Artifact Registry.
        bucket: Bare GCS bucket name without scheme, falling back to GCS_BUCKET or
            the project-scoped default.
        preset: Dataset and hyperparameter preset (swissprot or pfam256).
        data_prefix: Optional bucket-relative prefix override containing train,
            val, test Parquet files and metadata.json.
        ar_repo: Artifact Registry repository name.
        image_name: Container image name inside the Artifact Registry repository.
        image_tag: Container image tag.
        gpu: GPU preset (t4, l4, a100, or h100).
        strategy: Provisioning strategy (SPOT or ON_DEMAND).
        mode: Job profile (smoke, train, or eval).
        run_name: Run directory name under the bucket's runs prefix.
        timeout_s: Hard Vertex AI job timeout in seconds.
        batch_size: Optional batch size override for the chosen mode.
        num_steps: Optional training step count override for smoke or train modes.
        eval_every: Optional evaluation interval override for smoke or train modes.
        checkpoint_every: Optional checkpoint interval override for smoke or train modes.
        extra_args: Extra CLI arguments appended verbatim to the container command.
        dry_run: Print cost estimate, job YAML, and command without submitting.
    """

    project: str | None = None
    region: str = gcp_common.DEFAULT_REGION
    bucket: str | None = None
    preset: Literal["swissprot", "pfam256"] = "swissprot"
    data_prefix: str | None = None
    ar_repo: str = gcp_common.DEFAULT_AR_REPO
    image_name: str = "train"
    image_tag: str = "latest"
    gpu: Literal["t4", "l4", "a100", "h100"] = "a100"
    strategy: Literal["SPOT", "ON_DEMAND"] = "SPOT"
    mode: Literal["smoke", "train", "eval"] = "smoke"
    run_name: str | None = None
    timeout_s: int | None = None
    batch_size: int | None = None
    num_steps: int | None = None
    eval_every: int | None = None
    checkpoint_every: int | None = None
    extra_args: tuple[str, ...] = ()
    dry_run: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class ResolvedJobPlan:
    """Fully resolved Vertex AI job specification, metadata, and pre-spend estimate."""

    project: str
    region: str
    bucket: str
    run_name: str
    display_name: str
    gpu_spec: GpuSpec
    strategy: Strategy
    vertex_strategy: str
    hourly_rate_usd: float
    timeout_s: int
    max_cost_usd: float
    expected_cost_note: str
    custom_job_spec: dict[str, Any]


def _data_path_args() -> tuple[str, ...]:
    """Returns the standard staged local dataset CLI flags."""
    return tuple(
        shlex.split(
            f"--data.train-path {LOCAL_DATA_DIR}/train.parquet "
            f"--data.val-path {LOCAL_DATA_DIR}/val.parquet "
            f"--data.test-path {LOCAL_DATA_DIR}/test.parquet "
            f"--data.metadata-path {LOCAL_DATA_DIR}/metadata.json"
        )
    )


def _resolve_positive(override: int | None, default: int | None, name: str) -> int:
    """Resolves an optional positive integer override against a required default."""
    value = default if override is None else override
    if value is None or value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")
    return value


def _build_train_args(
    config: SubmitConfig,
    defaults: ModeDefaults,
    preset: PresetSpec,
    batch_size: int,
    gcs_run_root: str,
) -> tuple[str, ...]:
    """Builds training container arguments for smoke or train mode.

    Args:
        config: Job submission configuration with optional step and interval
            overrides.
        defaults: Mode-specific default step counts and intervals.
        preset: Dataset and hyperparameter preset specification.
        batch_size: Validated training batch size.
        gcs_run_root: Mounted GCS FUSE path for run outputs and checkpoints.

    Returns:
        Container argument tuple invoking the training entrypoint.
    """
    is_smoke = config.mode == "smoke"
    default_steps = defaults.num_steps if is_smoke else preset.train_num_steps
    default_eval = defaults.eval_every if is_smoke else preset.train_eval_every
    default_ckpt = defaults.checkpoint_every if is_smoke else preset.train_checkpoint_every

    num_steps = _resolve_positive(config.num_steps, default_steps, "num_steps")
    eval_every = _resolve_positive(config.eval_every, default_eval, "eval_every")
    ckpt_every = _resolve_positive(config.checkpoint_every, default_ckpt, "checkpoint_every")

    args: list[str] = [
        "tinyprot-train",
        "--output-dir",
        gcs_run_root,
        *_data_path_args(),
        *preset.train_flags,
        *shlex.split(
            f"--batch-size {batch_size} --eval-batch-size {64 if is_smoke else 128} "
            f"--num-steps {num_steps} --log-every {10 if is_smoke else 50} "
            f"--eval-every {eval_every} --checkpoint-every {ckpt_every} "
            f"--train.decay-steps {num_steps} --resume"
        ),
    ]
    if is_smoke:
        args.extend(
            shlex.split(
                f"--val-num-t-draws 1 --val-num-samples 16 --train.warmup-steps {min(5, num_steps)}"
            )
        )
    elif preset.train_warmup_steps is not None:
        args.extend(("--train.warmup-steps", str(min(preset.train_warmup_steps, num_steps))))
    return tuple(args)


def _build_container_args(
    config: SubmitConfig,
    defaults: ModeDefaults,
    preset: PresetSpec,
    gpu_spec: GpuSpec,
    gcs_run_root: str,
) -> tuple[str, ...]:
    """Builds container arguments for training or evaluation modes.

    Args:
        config: Job submission configuration including mode and extra flags.
        defaults: Mode-specific default settings.
        preset: Dataset and hyperparameter preset specification.
        gpu_spec: Machine and accelerator specification supplying CPU count.
        gcs_run_root: Mounted GCS FUSE path for checkpoints and outputs.

    Returns:
        Complete container argument tuple with any extra passthrough flags
        appended.
    """
    batch_size = _resolve_positive(config.batch_size, defaults.batch_size, "batch_size")
    if config.mode == "eval":
        base_args: tuple[str, ...] = (
            "tinyprot-eval",
            "--checkpoint-dir",
            gcs_run_root,
            *shlex.split("--split TEST --checkpoint-name BEST"),
            *_data_path_args(),
            *preset.eval_flags,
            *shlex.split(f"--batch-size {batch_size} --retrieval-cpus {gpu_spec.vcpus}"),
        )
    else:
        base_args = _build_train_args(config, defaults, preset, batch_size, gcs_run_root)
    return (*base_args, *config.extra_args)


def build_job_plan(
    config: SubmitConfig,
    *,
    now: dt.datetime | None = None,
) -> ResolvedJobPlan:
    """Resolves job settings into a validated Vertex AI spec and cost estimate.

    Args:
        config: Submission configuration specifying GCP target, preset, GPU,
            provisioning strategy, mode, and overrides.
        now: Optional UTC timestamp override used to format the job display
            name deterministically.

    Returns:
        Fully resolved Vertex AI job specification, metadata, and pre-spend
        cost estimate.

    Raises:
        ValueError: If the resolved data prefix is empty or numeric overrides
            are non-positive.
    """
    ctx = gcp_common.resolve_gcp_context(
        config.project, config.region, config.bucket, dry_run=config.dry_run
    )
    defaults = MODE_DEFAULTS[config.mode]
    preset = PRESETS[config.preset]
    run_name = config.run_name or defaults.run_name
    timeout_s = _resolve_positive(config.timeout_s, defaults.timeout_s, "timeout_s")

    gpu_spec = GPU_SPECS[config.gpu]
    is_spot = config.strategy == "SPOT"
    vertex_strategy = "SPOT" if is_spot else "STANDARD"
    hourly_rate = gpu_spec.spot_usd_per_hr if is_spot else gpu_spec.ondemand_usd_per_hr

    raw_prefix = preset.data_prefix if config.data_prefix is None else config.data_prefix
    data_prefix = raw_prefix.strip().strip("/")
    if not data_prefix:
        raise ValueError(f"data_prefix must be non-empty, got {config.data_prefix!r}.")

    gcs_run_root = f"/gcs/{ctx.bucket}/tinyprot/runs/{run_name}"
    image_uri = (
        f"{ctx.region}-docker.pkg.dev/{ctx.project}/{config.ar_repo}/"
        f"{config.image_name}:{config.image_tag}"
    )
    env_list = [
        {"name": "TINYPROT_GCS_DATA_DIR", "value": f"/gcs/{ctx.bucket}/{data_prefix}"},
        {"name": "TINYPROT_REQUIRE_GPU", "value": "1"},
        {"name": "JAX_COMPILATION_CACHE_DIR", "value": f"/gcs/{ctx.bucket}/tmp/jax_cache"},
    ]
    if config.mode != "eval":
        env_list.append({"name": "TINYPROT_AUTO_RESUME_ROOT", "value": gcs_run_root})

    custom_job_spec: dict[str, Any] = {
        "scheduling": {
            "timeout": f"{timeout_s}s",
            "strategy": vertex_strategy,
            "restartJobOnWorkerRestart": is_spot,
        },
        "workerPoolSpecs": [
            {
                "machineSpec": {
                    "machineType": gpu_spec.machine_type,
                    "acceleratorType": gpu_spec.accelerator_type,
                    "acceleratorCount": 1,
                },
                "replicaCount": 1,
                "containerSpec": {
                    "imageUri": image_uri,
                    "args": list(
                        _build_container_args(config, defaults, preset, gpu_spec, gcs_run_root)
                    ),
                    "env": env_list,
                },
            }
        ],
    }

    timestamp = (now or dt.datetime.now(tz=dt.UTC)).strftime("%Y%m%d-%H%M%S")
    return ResolvedJobPlan(
        project=ctx.project,
        region=ctx.region,
        bucket=ctx.bucket,
        run_name=run_name,
        display_name=f"tinyprot-{config.mode}-{run_name}-{timestamp}",
        gpu_spec=gpu_spec,
        strategy=config.strategy,
        vertex_strategy=vertex_strategy,
        hourly_rate_usd=hourly_rate,
        timeout_s=timeout_s,
        max_cost_usd=hourly_rate * (timeout_s / 3600.0),
        expected_cost_note=(
            preset.train_expected_cost_note
            if defaults.expected_cost_note is None
            else defaults.expected_cost_note
        ),
        custom_job_spec=custom_job_spec,
    )


def print_cost_estimate(
    plan: ResolvedJobPlan,
    mode: JobMode,
    console: rich_console.Console,
    *,
    preset: Preset = "swissprot",
) -> None:
    """Displays the mandatory pre-spend cost estimate table.

    Args:
        plan: Resolved job plan containing pricing, timeout, and target details.
        mode: Selected job profile such as smoke, train, or eval.
        console: Console used to render the estimate table.
        preset: Dataset and hyperparameter preset name displayed in the table.
    """
    table = rich_table.Table(
        title="tinyprot Vertex AI Pre-Spend Estimate", show_header=False, box=None
    )
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    rows = (
        ("Mode / Preset", f"{mode} ({preset})"),
        ("Run Name", plan.run_name),
        ("Region", f"{plan.region} (co-located with GCS & AR: $0.00 egress)"),
        (
            "Machine / GPU",
            (
                f"{plan.gpu_spec.machine_type} / 1x {plan.gpu_spec.label} "
                f"({plan.gpu_spec.accelerator_type})"
            ),
        ),
        ("Strategy", f"{plan.strategy} (Vertex AI: {plan.vertex_strategy})"),
        (
            "Approx. Rate",
            (
                f"~${plan.hourly_rate_usd:.2f}/hr "
                f"(Spot: ~${plan.gpu_spec.spot_usd_per_hr:.2f}/hr | "
                f"On-Demand: ~${plan.gpu_spec.ondemand_usd_per_hr:.2f}/hr)"
            ),
        ),
        ("Hard Timeout Cap", f"{plan.timeout_s}s ({plan.timeout_s / 3600.0:.2f} hr)"),
        ("Worst-Case Ceiling", f"~${plan.max_cost_usd:.2f} (if job runs to full timeout)"),
        ("Typical Cost", plan.expected_cost_note),
        ("Output Root", f"gs://{plan.bucket}/tinyprot/runs/{plan.run_name}"),
    )
    for field, value in rows:
        table.add_row(field, value)
    console.print(table)


def run_submit(
    config: SubmitConfig,
    *,
    console: rich_console.Console | None = None,
) -> ResolvedJobPlan:
    """Prints the cost estimate and submits or previews the Vertex AI job.

    Args:
        config: Job submission configuration including dry-run flag.
        console: Optional console for cost estimates and status messages;
            defaults to a new console when omitted.

    Returns:
        Resolved job plan that was previewed or submitted.
    """
    out = console or rich_console.Console()
    plan = build_job_plan(config)
    print_cost_estimate(plan, config.mode, out, preset=config.preset)

    yaml_text = gcp_common.dump_yaml(plan.custom_job_spec) + "\n"
    gcloud = gcp_common.resolve_gcloud(dry_run=config.dry_run)

    with tempfile.TemporaryDirectory() as tmp_str:
        config_path = pathlib.Path(tmp_str) / "vertex_config.yaml"
        config_path.write_text(yaml_text, encoding="utf-8")

        submit_cmd = [
            gcloud,
            "ai",
            "custom-jobs",
            "create",
            f"--project={plan.project}",
            f"--region={plan.region}",
            f"--display-name={plan.display_name}",
            f"--config={config_path}",
        ]

        if config.dry_run:
            out.print("\n--- Generated Vertex AI config.yaml ---", markup=False, soft_wrap=True)
            out.print(yaml_text, end="", markup=False, soft_wrap=True)
            out.print("\n--- Command (DRY RUN - not executed) ---", markup=False, soft_wrap=True)
            out.print(shlex.join(submit_cmd), markup=False, soft_wrap=True)
            return plan

        out.print(f"\nSubmitting Vertex AI Custom Job ({plan.display_name})...", markup=False)
        subprocess.run(submit_cmd, check=True)
    return plan


def parse_submit_config(args: Sequence[str] | None = None) -> SubmitConfig:
    """Parses CLI submission options with double-dash passthrough support.

    Args:
        args: Optional CLI argument sequence; defaults to process arguments
            when omitted.

    Returns:
        Parsed submission configuration with any tokens after a double dash
        appended to extra_args.
    """
    raw = list(sys.argv[1:] if args is None else args)
    if "--" in raw:
        split_idx = raw.index("--")
        tyro_args, passthrough = raw[:split_idx], tuple(raw[split_idx + 1 :])
    else:
        tyro_args, passthrough = raw, ()
    parsed = tyro.cli(SubmitConfig, args=tyro_args)
    if passthrough:
        return dataclasses.replace(parsed, extra_args=(*parsed.extra_args, *passthrough))
    return parsed


def main(args: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Vertex AI job submission.

    Args:
        args: Optional CLI argument sequence; defaults to process arguments
            when omitted.
    """
    run_submit(parse_submit_config(args))


if __name__ == "__main__":
    main()
