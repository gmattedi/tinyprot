"""Cost-guarded Vertex AI Custom Job submitter for tinyprot.

Defaults to a cheap 50-step smoke test on a Spot A100 in ``us-central1`` with a
hard timeout and always prints a pre-spend cost estimate table before
submitting (or previews the generated ``config.yaml`` in ``--dry-run`` mode).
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
from rich import console as rich_console
from rich import table as rich_table
import tyro

LOCAL_DATA_DIR: Final[str] = "/tmp/tinyprot_data"


type GpuPreset = Literal["t4", "l4", "a100", "h100"]
type Strategy = Literal["SPOT", "ON_DEMAND"]
type JobMode = Literal["smoke", "train", "eval"]


@dataclasses.dataclass(frozen=True, slots=True)
class GpuSpec:
    """Vertex AI machine spec and approximate ``us-central1`` hourly pricing."""

    machine_type: str
    accelerator_type: str
    label: str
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


GPU_SPECS: Final[Mapping[GpuPreset, GpuSpec]] = {
    "t4": GpuSpec("n1-standard-4", "NVIDIA_TESLA_T4", "NVIDIA T4 16GB", 0.18, 0.55),
    "l4": GpuSpec("g2-standard-8", "NVIDIA_L4", "NVIDIA L4 24GB", 0.35, 1.05),
    "a100": GpuSpec("a2-highgpu-1g", "NVIDIA_TESLA_A100", "NVIDIA A100 40GB", 1.20, 3.70),
    "h100": GpuSpec("a3-highgpu-1g", "NVIDIA_H100_80GB", "NVIDIA H100 80GB", 3.50, 11.00),
}

MODE_DEFAULTS: Final[Mapping[JobMode, ModeDefaults]] = {
    "smoke": ModeDefaults(
        run_name="smoke-test",
        timeout_s=1_800,
        batch_size=64,
        num_steps=50,
        eval_every=50,
        checkpoint_every=25,
        expected_cost_note="Typical 50-step smoke run (~2-4 min): < $0.25",
    ),
    "train": ModeDefaults(
        run_name="tinyprot-base",
        timeout_s=18_000,
        batch_size=256,
        num_steps=50_000,
        eval_every=2_500,
        checkpoint_every=1_000,
        expected_cost_note="Typical 50k-step run (~3-4h on Spot A100): ~$4-$6",
    ),
    "eval": ModeDefaults(
        run_name="tinyprot-base",
        timeout_s=3_600,
        batch_size=128,
        num_steps=None,
        eval_every=None,
        checkpoint_every=None,
        expected_cost_note="Typical Tier 3 test eval (~10-20 min): ~$0.20-$0.40 on Spot A100",
    ),
}


@dataclasses.dataclass(frozen=True, slots=True)
class SubmitConfig:
    """CLI configuration for submitting a Vertex AI Custom Job.

    Attributes:
        project: GCP project ID (defaults to ``$GCP_PROJECT`` or active gcloud project).
        region: Single GCP region co-located with GCS & AR (default: ``us-central1``).
        bucket: GCS bucket name without ``gs://`` (default: ``<project>-tinyprot``).
        ar_repo: Artifact Registry repository name (default: ``tinyprot``).
        image_name: Container image name inside ``ar_repo`` (default: ``train``).
        image_tag: Container image tag (default: ``latest``).
        gpu: GPU preset (``t4``, ``l4``, ``a100``, or ``h100``).
        strategy: Provisioning strategy (``SPOT`` or ``ON_DEMAND``).
        mode: Job profile (``smoke``, ``train``, or ``eval``).
        run_name: Run directory name under ``gs://<bucket>/tinyprot/runs/<name>``.
        timeout_s: Hard Vertex AI job timeout in seconds.
        batch_size: Optional batch size override for the chosen mode.
        num_steps: Optional ``--num-steps`` override (``smoke`` / ``train``).
        eval_every: Optional ``--eval-every`` override (``smoke`` / ``train``).
        checkpoint_every: Optional ``--checkpoint-every`` override (``smoke`` / ``train``).
        extra_args: Extra CLI tokens appended verbatim to ``tinyprot-train`` / ``tinyprot-eval``.
        dry_run: Print cost estimate, generated ``config.yaml``, and command without submitting.
    """

    project: str | None = None
    region: str = _gcp_common.DEFAULT_REGION
    bucket: str | None = None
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


def _data_path_args() -> list[str]:
    """Returns the standard staged local dataset CLI flags."""
    return [
        "--data.train-path",
        f"{LOCAL_DATA_DIR}/train.parquet",
        "--data.val-path",
        f"{LOCAL_DATA_DIR}/val.parquet",
        "--data.test-path",
        f"{LOCAL_DATA_DIR}/test.parquet",
        "--data.metadata-path",
        f"{LOCAL_DATA_DIR}/metadata.json",
    ]


def _build_container_args(
    config: SubmitConfig,
    defaults: ModeDefaults,
    gcs_run_root: str,
) -> list[str]:
    """Builds verbatim ``tinyprot-train`` or ``tinyprot-eval`` container args."""
    batch_size = config.batch_size if config.batch_size is not None else defaults.batch_size
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    if config.mode == "eval":
        args = [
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
            "4",
        ]
    else:
        assert defaults.num_steps is not None
        assert defaults.eval_every is not None
        assert defaults.checkpoint_every is not None
        num_steps = config.num_steps if config.num_steps is not None else defaults.num_steps
        eval_every = config.eval_every if config.eval_every is not None else defaults.eval_every
        ckpt_every = (
            config.checkpoint_every
            if config.checkpoint_every is not None
            else defaults.checkpoint_every
        )
        if num_steps <= 0 or eval_every <= 0 or ckpt_every <= 0:
            raise ValueError("num_steps, eval_every, and checkpoint_every must all be positive.")

        if config.mode == "smoke":
            warmup_steps = min(10, num_steps)
            args = [
                "tinyprot-train",
                "--output-dir",
                gcs_run_root,
                *_data_path_args(),
                "--batch-size",
                str(batch_size),
                "--eval-batch-size",
                "64",
                "--num-steps",
                str(num_steps),
                "--log-every",
                "10",
                "--eval-every",
                str(eval_every),
                "--checkpoint-every",
                str(ckpt_every),
                "--val-num-t-draws",
                "1",
                "--val-num-samples",
                "16",
                "--train.warmup-steps",
                str(warmup_steps),
                "--train.decay-steps",
                str(num_steps),
                "--resume",
            ]
        else:
            args = [
                "tinyprot-train",
                "--output-dir",
                gcs_run_root,
                *_data_path_args(),
                "--batch-size",
                str(batch_size),
                "--eval-batch-size",
                "128",
                "--num-steps",
                str(num_steps),
                "--log-every",
                "50",
                "--eval-every",
                str(eval_every),
                "--checkpoint-every",
                str(ckpt_every),
                "--resume",
            ]

    args.extend(config.extra_args)
    return args


def build_job_plan(
    config: SubmitConfig,
    *,
    now: dt.datetime | None = None,
) -> ResolvedJobPlan:
    """Resolves a ``SubmitConfig`` into a validated Vertex AI job spec and cost estimate."""
    project = _gcp_common.resolve_project(
        config.project,
        fallback_placeholder="my-gcp-project" if config.dry_run else None,
    )
    region = _gcp_common.validate_single_region(config.region)
    bucket = _gcp_common.resolve_bucket(config.bucket, project)

    defaults = MODE_DEFAULTS[config.mode]
    run_name = config.run_name or defaults.run_name
    timeout_s = config.timeout_s if config.timeout_s is not None else defaults.timeout_s
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}.")

    gpu_spec = GPU_SPECS[config.gpu]
    if config.strategy == "SPOT":
        vertex_strategy = "SPOT"
        hourly_rate = gpu_spec.spot_usd_per_hr
        restart_on_worker_restart = True
    else:
        vertex_strategy = "STANDARD"
        hourly_rate = gpu_spec.ondemand_usd_per_hr
        restart_on_worker_restart = False

    gcs_data_dir = f"/gcs/{bucket}/tinyprot/data"
    gcs_run_root = f"/gcs/{bucket}/tinyprot/runs/{run_name}"
    image_uri = (
        f"{region}-docker.pkg.dev/{project}/{config.ar_repo}/{config.image_name}:{config.image_tag}"
    )

    env_list: list[dict[str, str]] = [
        {"name": "TINYPROT_GCS_DATA_DIR", "value": gcs_data_dir},
        {"name": "TINYPROT_REQUIRE_GPU", "value": "1"},
    ]
    if config.mode != "eval":
        env_list.append({"name": "TINYPROT_AUTO_RESUME_ROOT", "value": gcs_run_root})

    custom_job_spec: dict[str, Any] = {
        "scheduling": {
            "timeout": f"{timeout_s}s",
            "strategy": vertex_strategy,
            "restartJobOnWorkerRestart": restart_on_worker_restart,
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
                    "args": _build_container_args(config, defaults, gcs_run_root),
                    "env": env_list,
                },
            }
        ],
    }

    timestamp = (now or dt.datetime.now(tz=dt.UTC)).strftime("%Y%m%d-%H%M%S")
    display_name = f"tinyprot-{config.mode}-{run_name}-{timestamp}"
    max_cost_usd = hourly_rate * (timeout_s / 3600.0)

    return ResolvedJobPlan(
        project=project,
        region=region,
        bucket=bucket,
        run_name=run_name,
        display_name=display_name,
        gpu_spec=gpu_spec,
        strategy=config.strategy,
        vertex_strategy=vertex_strategy,
        hourly_rate_usd=hourly_rate,
        timeout_s=timeout_s,
        max_cost_usd=max_cost_usd,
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
    """Prints the pre-spend cost estimate and submits (or previews) the Vertex AI job."""
    out = console or rich_console.Console()
    plan = build_job_plan(config)
    print_cost_estimate(plan, config.mode, out)

    yaml_text = dump_yaml(plan.custom_job_spec) + "\n"
    gcloud = "gcloud" if config.dry_run else _gcp_common.find_gcloud()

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
    """Parses ``SubmitConfig`` via ``tyro``, forwarding any CLI tokens after ``--``."""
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
    """CLI entrypoint for ``deploy/submit_vertex.py``."""
    run_submit(parse_submit_config(args))


if __name__ == "__main__":
    main()
