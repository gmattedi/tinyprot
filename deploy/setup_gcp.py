"""One-time, idempotent GCP resource bootstrap for tinyprot.

Strictly co-locates GCS, Artifact Registry, and Vertex AI resources in a single
region (default: ``us-central1``) and attaches cost-guard lifecycle and cleanup
policies.
"""

from collections.abc import Sequence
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

REQUIRED_APIS: Final[tuple[str, ...]] = (
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "storage.googleapis.com",
)


@dataclasses.dataclass(frozen=True, slots=True)
class SetupConfig:
    """CLI configuration for one-time GCP resource bootstrap.

    Attributes:
        project: GCP project ID (defaults to ``$GCP_PROJECT`` or active gcloud project).
        region: Single GCP region for all resources (default: ``us-central1``).
        bucket: GCS bucket name without ``gs://`` (default: ``<project>-tinyprot``).
        ar_repo: Artifact Registry Docker repository name (default: ``tinyprot``).
        dry_run: Print planned commands and JSON policies without executing.
    """

    project: str | None = None
    region: str = _gcp_common.DEFAULT_REGION
    bucket: str | None = None
    ar_repo: str = _gcp_common.DEFAULT_AR_REPO
    dry_run: bool = False


def gcs_lifecycle_policy() -> dict[str, Any]:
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


def ar_cleanup_policy() -> list[dict[str, Any]]:
    """Returns the Artifact Registry cleanup policy (keep 3 recent, delete old/untagged > 1d)."""
    return [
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
    ]


def cloudbuild_lifecycle_policy() -> dict[str, Any]:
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


def run_setup(config: SetupConfig, *, console: rich_console.Console | None = None) -> None:
    """Idempotently creates and configures GCP resources for ``tinyprot``."""
    out = console or rich_console.Console()
    project = _gcp_common.resolve_project(
        config.project,
        fallback_placeholder="my-gcp-project" if config.dry_run else None,
    )
    region = _gcp_common.validate_single_region(config.region)
    bucket = _gcp_common.resolve_bucket(config.bucket, project)
    gcloud = "gcloud" if config.dry_run else _gcp_common.find_gcloud()

    out.print("=== tinyprot GCP Bootstrap ===", markup=False)
    out.print(f"Project:       {project}", markup=False)
    out.print(f"Region:        {region} (single-region, $0 intra-region egress)", markup=False)
    out.print(f"GCS Bucket:    gs://{bucket}", markup=False)
    out.print(f"Artifact Repo: {region}-docker.pkg.dev/{project}/{config.ar_repo}", markup=False)
    out.print(f"Mode:          {'DRY RUN' if config.dry_run else 'EXECUTE'}\n", markup=False)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = pathlib.Path(tmp_str)
        gcs_policy_path = tmp_dir / "gcs_lifecycle.json"
        ar_policy_path = tmp_dir / "ar_cleanup_policy.json"
        cb_policy_path = tmp_dir / "cloudbuild_lifecycle.json"

        policies: tuple[tuple[str, pathlib.Path, object], ...] = (
            ("GCS lifecycle policy", gcs_policy_path, gcs_lifecycle_policy()),
            ("Artifact Registry cleanup policy", ar_policy_path, ar_cleanup_policy()),
            ("Cloud Build bucket lifecycle policy", cb_policy_path, cloudbuild_lifecycle_policy()),
        )
        for label, path, payload in policies:
            serialized = json.dumps(payload, indent=2) + "\n"
            path.write_text(serialized, encoding="utf-8")
            if config.dry_run:
                out.print(f"# --- {label} ({path}) ---", markup=False, soft_wrap=True)
                out.print(serialized, markup=False, soft_wrap=True)

        # 1. Enable required GCP APIs.
        _run_step(
            [gcloud, "services", "enable", *REQUIRED_APIS, f"--project={project}"],
            dry_run=config.dry_run,
            console=out,
        )

        # 2. Create single-region Standard GCS bucket + lifecycle policy.
        bucket_uri = f"gs://{bucket}"
        bucket_describe = [
            gcloud,
            "storage",
            "buckets",
            "describe",
            bucket_uri,
            f"--project={project}",
        ]
        if config.dry_run or not _resource_exists(bucket_describe):
            _run_step(
                [
                    gcloud,
                    "storage",
                    "buckets",
                    "create",
                    bucket_uri,
                    f"--project={project}",
                    f"--location={region}",
                    "--default-storage-class=STANDARD",
                    "--uniform-bucket-level-access",
                ],
                dry_run=config.dry_run,
                console=out,
            )
        else:
            out.print(f"GCS bucket {bucket_uri} already exists; skipping create.", markup=False)

        _run_step(
            [
                gcloud,
                "storage",
                "buckets",
                "update",
                bucket_uri,
                f"--lifecycle-file={gcs_policy_path}",
                f"--project={project}",
            ],
            dry_run=config.dry_run,
            console=out,
        )

        # 3. Create Artifact Registry Docker repo + cleanup policy.
        ar_describe = [
            gcloud,
            "artifacts",
            "repositories",
            "describe",
            config.ar_repo,
            f"--location={region}",
            f"--project={project}",
        ]
        if config.dry_run or not _resource_exists(ar_describe):
            _run_step(
                [
                    gcloud,
                    "artifacts",
                    "repositories",
                    "create",
                    config.ar_repo,
                    "--repository-format=docker",
                    f"--location={region}",
                    "--description=tinyprot GPU training container images",
                    f"--project={project}",
                ],
                dry_run=config.dry_run,
                console=out,
            )
        else:
            out.print(
                f"Artifact Registry repo {config.ar_repo} already exists in {region}; skipping.",
                markup=False,
            )

        _run_step(
            [
                gcloud,
                "artifacts",
                "repositories",
                "set-cleanup-policies",
                config.ar_repo,
                f"--location={region}",
                f"--project={project}",
                f"--policy={ar_policy_path}",
                "--no-dry-run",
            ],
            dry_run=config.dry_run,
            console=out,
        )

        # 4. Attach 7-day lifecycle cleanup to gs://<project>_cloudbuild if it exists.
        cb_bucket_uri = f"gs://{project}_cloudbuild"
        cb_describe = [
            gcloud,
            "storage",
            "buckets",
            "describe",
            cb_bucket_uri,
            f"--project={project}",
        ]
        cb_update = [
            gcloud,
            "storage",
            "buckets",
            "update",
            cb_bucket_uri,
            f"--lifecycle-file={cb_policy_path}",
            f"--project={project}",
        ]
        if config.dry_run:
            out.print(f"# If {cb_bucket_uri} exists:", markup=False)
            _run_step(cb_update, dry_run=True, console=out)
        elif _resource_exists(cb_describe):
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
