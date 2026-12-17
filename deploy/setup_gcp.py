"""One-time, idempotent GCP resource bootstrap for tinyprot.

Strictly co-locates GCS, Artifact Registry, and Vertex AI resources in a single
region (default: ``us-central1``) and attaches cost-guard lifecycle and cleanup
policies.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import json
import pathlib
import shlex
import subprocess
import tempfile
from typing import Any, Final

import _gcp_common
from rich import console as rich_console
import tyro

REQUIRED_APIS: Final = (
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "storage.googleapis.com",
)


@dataclasses.dataclass(frozen=True, slots=True)
class SetupConfig:
    """CLI configuration for one-time GCP resource bootstrap.

    Attributes:
        project: GCP project ID (falls back to ``$GCP_PROJECT`` or active gcloud project).
        region: Single GCP region for all resources.
        bucket: GCS bucket name without ``gs://`` (falls back to ``$GCS_BUCKET`` or
            ``<project>-tinyprot``).
        ar_repo: Artifact Registry Docker repository name.
        dry_run: Print planned commands and JSON policies without executing.
    """

    project: str | None = None
    region: str = _gcp_common.DEFAULT_REGION
    bucket: str | None = None
    ar_repo: str = _gcp_common.DEFAULT_AR_REPO
    dry_run: bool = False


def gcs_lifecycle_policy() -> Mapping[str, Any]:
    """Returns the GCS bucket lifecycle policy (1d multipart abort, 7d ``tmp/`` delete)."""
    return {
        "rule": [
            {
                "action": {"type": "AbortIncompleteMultipartUpload"},
                "condition": {"age": 1},
            },
            {
                "action": {"type": "Delete"},
                "condition": {"age": 7, "matchesPrefix": ["tmp/"]},
            },
        ]
    }


def ar_cleanup_policy() -> tuple[Mapping[str, Any], ...]:
    """Returns the Artifact Registry cleanup policy (keep 3 recent, delete old/untagged > 1d)."""
    return (
        {
            "name": "keep-recent-tagged",
            "action": {"type": "Keep"},
            "mostRecentVersions": {"keepCount": 3},
        },
        {
            "name": "delete-untagged-old",
            "action": {"type": "Delete"},
            "condition": {"tagState": "UNTAGGED", "olderThan": "86400s"},
        },
        {
            "name": "delete-old-tagged",
            "action": {"type": "Delete"},
            "condition": {"tagState": "TAGGED", "olderThan": "86400s"},
        },
    )


def cloudbuild_lifecycle_policy() -> Mapping[str, Any]:
    """Returns the 7-day delete lifecycle policy for ``gs://<project>_cloudbuild``."""
    return {
        "rule": [
            {
                "action": {"type": "Delete"},
                "condition": {"age": 7},
            }
        ]
    }


def _resource_exists(cmd: Sequence[str]) -> bool:
    """Returns whether a ``gcloud ... describe`` command succeeds."""
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return result.returncode == 0


def _run_step(cmd: Sequence[str], *, dry_run: bool, console: rich_console.Console) -> None:
    """Prints and optionally executes a ``gcloud`` command."""
    console.print(f"+ {shlex.join(cmd)}", markup=False, soft_wrap=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def _ensure_resource(
    describe_cmd: Sequence[str],
    create_cmd: Sequence[str],
    *,
    exists_msg: str,
    dry_run: bool,
    console: rich_console.Console,
) -> None:
    """Creates a GCP resource unless it already exists (always previews on dry-run)."""
    if dry_run or not _resource_exists(describe_cmd):
        _run_step(create_cmd, dry_run=dry_run, console=console)
    else:
        console.print(exists_msg, markup=False)


def _bucket_cmd(
    gcloud: str,
    subcommand: str,
    bucket_uri: str,
    project: str,
    *extra_args: str,
) -> tuple[str, ...]:
    """Builds a ``gcloud storage buckets <subcommand>`` command."""
    return (
        gcloud,
        "storage",
        "buckets",
        subcommand,
        bucket_uri,
        *extra_args,
        f"--project={project}",
    )


def _write_policies(
    tmp_dir: pathlib.Path,
    *,
    dry_run: bool,
    console: rich_console.Console,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Writes GCS, Artifact Registry, and Cloud Build lifecycle JSON policy files."""
    specs: tuple[tuple[str, pathlib.Path, object], ...] = (
        ("GCS lifecycle policy", tmp_dir / "gcs_lifecycle.json", gcs_lifecycle_policy()),
        (
            "Artifact Registry cleanup policy",
            tmp_dir / "ar_cleanup_policy.json",
            ar_cleanup_policy(),
        ),
        (
            "Cloud Build bucket lifecycle policy",
            tmp_dir / "cloudbuild_lifecycle.json",
            cloudbuild_lifecycle_policy(),
        ),
    )
    for label, path, payload in specs:
        serialized = json.dumps(payload, indent=2) + "\n"
        path.write_text(serialized, encoding="utf-8")
        if dry_run:
            console.print(f"# --- {label} ({path}) ---", markup=False, soft_wrap=True)
            console.print(serialized, markup=False, soft_wrap=True)
    return specs[0][1], specs[1][1], specs[2][1]


def run_setup(config: SetupConfig, *, console: rich_console.Console | None = None) -> None:
    """Idempotently creates and configures GCP resources for ``tinyprot``."""
    out = console or rich_console.Console()
    ctx = _gcp_common.resolve_gcp_context(
        config.project, config.region, config.bucket, dry_run=config.dry_run
    )
    gcloud = _gcp_common.resolve_gcloud(dry_run=config.dry_run)

    out.print("=== tinyprot GCP Bootstrap ===", markup=False)
    out.print(f"Project:       {ctx.project}", markup=False)
    out.print(f"Region:        {ctx.region} (single-region, $0 intra-region egress)", markup=False)
    out.print(f"GCS Bucket:    gs://{ctx.bucket}", markup=False)
    out.print(
        f"Artifact Repo: {ctx.region}-docker.pkg.dev/{ctx.project}/{config.ar_repo}", markup=False
    )
    out.print(f"Mode:          {'DRY RUN' if config.dry_run else 'EXECUTE'}\n", markup=False)

    with tempfile.TemporaryDirectory() as tmp_str:
        gcs_policy, ar_policy, cb_policy = _write_policies(
            pathlib.Path(tmp_str), dry_run=config.dry_run, console=out
        )

        # 1. Enable required GCP APIs.
        _run_step(
            (gcloud, "services", "enable", *REQUIRED_APIS, f"--project={ctx.project}"),
            dry_run=config.dry_run,
            console=out,
        )

        # 2. Create single-region Standard GCS bucket + lifecycle policy.
        bucket_uri = f"gs://{ctx.bucket}"
        _ensure_resource(
            _bucket_cmd(gcloud, "describe", bucket_uri, ctx.project),
            _bucket_cmd(
                gcloud,
                "create",
                bucket_uri,
                ctx.project,
                f"--location={ctx.region}",
                "--default-storage-class=STANDARD",
                "--uniform-bucket-level-access",
            ),
            exists_msg=f"GCS bucket {bucket_uri} already exists; skipping create.",
            dry_run=config.dry_run,
            console=out,
        )
        _run_step(
            _bucket_cmd(
                gcloud, "update", bucket_uri, ctx.project, f"--lifecycle-file={gcs_policy}"
            ),
            dry_run=config.dry_run,
            console=out,
        )

        # 3. Create Artifact Registry Docker repo + cleanup policy.
        def _ar_cmd(subcommand: str, *extra: str) -> tuple[str, ...]:
            return (
                gcloud,
                "artifacts",
                "repositories",
                subcommand,
                config.ar_repo,
                f"--location={ctx.region}",
                f"--project={ctx.project}",
                *extra,
            )

        _ensure_resource(
            _ar_cmd("describe"),
            _ar_cmd(
                "create",
                "--repository-format=docker",
                "--description=tinyprot GPU training container images",
            ),
            exists_msg=(
                f"Artifact Registry repo {config.ar_repo} already exists in {ctx.region}; skipping."
            ),
            dry_run=config.dry_run,
            console=out,
        )
        _run_step(
            _ar_cmd("set-cleanup-policies", f"--policy={ar_policy}", "--no-dry-run"),
            dry_run=config.dry_run,
            console=out,
        )

        # 4. Attach 7-day lifecycle cleanup to gs://<project>_cloudbuild if it exists.
        cb_bucket_uri = f"gs://{ctx.project}_cloudbuild"
        cb_update = _bucket_cmd(
            gcloud, "update", cb_bucket_uri, ctx.project, f"--lifecycle-file={cb_policy}"
        )
        if config.dry_run:
            out.print(f"# If {cb_bucket_uri} exists:", markup=False)
            _run_step(cb_update, dry_run=True, console=out)
        elif _resource_exists(_bucket_cmd(gcloud, "describe", cb_bucket_uri, ctx.project)):
            _run_step(cb_update, dry_run=False, console=out)
        else:
            out.print(
                f"Cloud Build bucket {cb_bucket_uri} does not exist yet; re-run this script "
                "after your first build to attach its 7-day lifecycle rule.",
                markup=False,
            )


def main(args: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``deploy/setup_gcp.py``."""
    run_setup(tyro.cli(SetupConfig, args=args))


if __name__ == "__main__":
    main()
