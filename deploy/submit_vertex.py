"""Cost-guarded Vertex AI Custom Job submitter for tinyprot.

Defaults to a cheap 30-step smoke test on a Spot A100 in us-central1 with a
hard timeout, and always prints a pre-spend cost estimate table before
submitting or previewing the generated job specification in dry-run mode.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime as dt
import json
import pathlib
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Final, Literal

import _gcp_common
import immutabledict
from rich import console as rich_console
from rich import table as rich_table
import tyro

LOCAL_DATA_DIR: Final = "/tmp/tinyprot_data"


type GpuPreset = Literal["t4", "l4", "a100", "h100"]
type Strategy = Literal["SPOT", "ON_DEMAND"]
type JobMode = Literal["smoke", "train", "eval"]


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
    expected_cost_note: str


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
            num_steps=35_000,
            eval_every=2_500,
            checkpoint_every=2_500,
            expected_cost_note="Typical 35k-step run (~3-3.5h on Spot A100): ~$3.50-$4.00",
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


@dataclasses.dataclass(frozen=True, slots=True)
class SubmitConfig:
    """CLI configuration for submitting a Vertex AI Custom Job.

    Attributes:
        project: GCP project ID, falling back to GCP_PROJECT or active gcloud config.
        region: Single GCP region co-located with GCS and Artifact Registry.
        bucket: Bare GCS bucket name without scheme, falling back to GCS_BUCKET or
            the project-scoped default.
        data_prefix: Bucket-relative prefix containing train, val, test Parquet
            files and metadata.json.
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
    region: str = _gcp_common.DEFAULT_REGION
    bucket: str | None = None
    data_prefix: str = "tinyprot/data"
    ar_repo: str = _gcp_common.DEFAULT_AR_REPO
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
    return (
        "--data.train-path",
        f"{LOCAL_DATA_DIR}/train.parquet",
        "--data.val-path",
        f"{LOCAL_DATA_DIR}/val.parquet",
        "--data.test-path",
        f"{LOCAL_DATA_DIR}/test.parquet",
        "--data.metadata-path",
        f"{LOCAL_DATA_DIR}/metadata.json",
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
    batch_size: int,
    gcs_run_root: str,
) -> tuple[str, ...]:
    """Builds tinyprot-train container arguments for smoke or train mode."""
    num_steps = _resolve_positive(config.num_steps, defaults.num_steps, "num_steps")
    eval_every = _resolve_positive(config.eval_every, defaults.eval_every, "eval_every")
    ckpt_every = _resolve_positive(
        config.checkpoint_every, defaults.checkpoint_every, "checkpoint_every"
    )
    is_smoke = config.mode == "smoke"
    args: tuple[str, ...] = (
        "tinyprot-train",
        "--output-dir",
        gcs_run_root,
        *_data_path_args(),
        "--batch-size",
        str(batch_size),
        "--eval-batch-size",
        "64" if is_smoke else "128",
        "--num-steps",
        str(num_steps),
        "--log-every",
        "10" if is_smoke else "50",
        "--eval-every",
        str(eval_every),
        "--checkpoint-every",
        str(ckpt_every),
        "--train.decay-steps",
        str(num_steps),
        "--resume",
    )
    if is_smoke:
        return (
            *args,
            "--val-num-t-draws",
            "1",
            "--val-num-samples",
            "16",
            "--train.warmup-steps",
            str(min(5, num_steps)),
        )
    return args


def _build_container_args(
    config: SubmitConfig,
    defaults: ModeDefaults,
    gpu_spec: GpuSpec,
    gcs_run_root: str,
) -> tuple[str, ...]:
    """Builds container arguments for tinyprot-train or tinyprot-eval."""
    batch_size = _resolve_positive(config.batch_size, defaults.batch_size, "batch_size")
    if config.mode == "eval":
        base_args: tuple[str, ...] = (
            "tinyprot-eval",
            "--checkpoint-dir",
            gcs_run_root,
            "--split",
            "TEST",
            "--checkpoint-name",
            "BEST",
            *_data_path_args(),
            "--batch-size",
            str(batch_size),
            "--retrieval-cpus",
            str(gpu_spec.vcpus),
        )
    else:
        base_args = _build_train_args(config, defaults, batch_size, gcs_run_root)
    return (*base_args, *config.extra_args)


def build_job_plan(
    config: SubmitConfig,
    *,
    now: dt.datetime | None = None,
) -> ResolvedJobPlan:
    """Resolves job settings into a validated Vertex AI spec and cost estimate."""
    ctx = _gcp_common.resolve_gcp_context(
        config.project, config.region, config.bucket, dry_run=config.dry_run
    )
    defaults = MODE_DEFAULTS[config.mode]
    run_name = config.run_name or defaults.run_name
    timeout_s = _resolve_positive(config.timeout_s, defaults.timeout_s, "timeout_s")

    gpu_spec = GPU_SPECS[config.gpu]
    is_spot = config.strategy == "SPOT"
    vertex_strategy = "SPOT" if is_spot else "STANDARD"
    hourly_rate = gpu_spec.spot_usd_per_hr if is_spot else gpu_spec.ondemand_usd_per_hr

    data_prefix = config.data_prefix.strip().strip("/")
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
                    "args": list(_build_container_args(config, defaults, gpu_spec, gcs_run_root)),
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
        expected_cost_note=defaults.expected_cost_note,
        custom_job_spec=custom_job_spec,
    )


def _format_yaml_scalar(value: object) -> str:
    """Formats a primitive Python value as a valid YAML 1.2 scalar."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


def dump_yaml(data: object, *, indent: int = 0) -> str:
    """Serializes nested dicts/lists/primitives to clean YAML without external deps."""
    prefix = " " * indent
    if isinstance(data, Mapping):
        lines: list[str] = []
        for key, val in data.items():
            if isinstance(val, (Mapping, list)):
                lines.append(f"{prefix}{key}:")
                lines.append(dump_yaml(val, indent=indent + 2))
            else:
                lines.append(f"{prefix}{key}: {_format_yaml_scalar(val)}")
        return "\n".join(lines)
    if isinstance(data, list):
        lines = []
        for item in data:
            if isinstance(item, Mapping):
                sub_lines = dump_yaml(item, indent=indent + 2).splitlines()
                first = sub_lines[0].lstrip()
                lines.append(f"{prefix}- {first}")
                lines.extend(sub_lines[1:])
            elif isinstance(item, list):
                lines.append(f"{prefix}-")
                lines.append(dump_yaml(item, indent=indent + 2))
            else:
                lines.append(f"{prefix}- {_format_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{prefix}{_format_yaml_scalar(data)}"


def print_cost_estimate(
    plan: ResolvedJobPlan,
    mode: JobMode,
    console: rich_console.Console,
) -> None:
    """Displays the mandatory pre-spend cost estimate table."""
    table = rich_table.Table(
        title="tinyprot Vertex AI Pre-Spend Estimate",
        show_header=False,
        box=None,
    )
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    rows = (
        ("Mode", str(mode)),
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
    """Prints the cost estimate and submits or previews the Vertex AI job."""
    out = console or rich_console.Console()
    plan = build_job_plan(config)
    print_cost_estimate(plan, config.mode, out)

    yaml_text = dump_yaml(plan.custom_job_spec) + "\n"
    gcloud = _gcp_common.resolve_gcloud(dry_run=config.dry_run)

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
    """Parses CLI submission options, forwarding extra tokens after a double dash."""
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
    """CLI entrypoint for Vertex AI job submission."""
    run_submit(parse_submit_config(args))


if __name__ == "__main__":
    main()
