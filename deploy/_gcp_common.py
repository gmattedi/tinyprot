"""Shared GCP project, region, bucket, and gcloud CLI helpers for deploy scripts."""

import dataclasses
import os
import re
import shutil
import subprocess
from typing import Final

DEFAULT_REGION: Final[str] = "us-central1"
DEFAULT_AR_REPO: Final[str] = "tinyprot"
_DRY_RUN_PROJECT_PLACEHOLDER: Final[str] = "my-gcp-project"
_SINGLE_REGION_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z]+-[a-z]+[0-9]+$")


@dataclasses.dataclass(frozen=True, slots=True)
class GcpContext:
    """Validated GCP project, single region, and GCS bucket name."""

    project: str
    region: str
    bucket: str


def find_gcloud() -> str:
    """Returns the resolved ``gcloud`` executable path or raises ``FileNotFoundError``."""
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        raise FileNotFoundError("gcloud CLI not found on PATH. Install Google Cloud SDK first.")
    return gcloud


def resolve_gcloud(*, dry_run: bool) -> str:
    """Returns ``"gcloud"`` in dry-run mode or the resolved executable path otherwise."""
    return "gcloud" if dry_run else find_gcloud()


def resolve_project(project: str | None, *, fallback_placeholder: str | None = None) -> str:
    """Resolves the GCP project ID from flag, ``GCP_PROJECT`` env var, or gcloud config."""
    candidate = (project or os.environ.get("GCP_PROJECT", "")).strip()
    if not candidate:
        gcloud = shutil.which("gcloud")
        if gcloud is not None:
            result = subprocess.run(
                [gcloud, "config", "get-value", "project"],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                candidate = result.stdout.strip()
    if not candidate or candidate == "(unset)":
        if fallback_placeholder is not None:
            return fallback_placeholder
        raise ValueError("GCP project is not set. Pass --project <ID> or export GCP_PROJECT.")
    return candidate


def validate_single_region(region: str) -> str:
    """Validates that ``region`` is a single GCP region (e.g. ``us-central1``)."""
    cleaned = region.strip()
    if not _SINGLE_REGION_RE.match(cleaned):
        raise ValueError(
            f"--region must be a single GCP region (e.g. us-central1), got: {region!r}"
        )
    return cleaned


def resolve_bucket(bucket: str | None, project: str) -> str:
    """Resolves the GCS bucket name (without ``gs://`` prefix)."""
    raw = (bucket or os.environ.get("GCS_BUCKET", "")).strip() or f"{project}-tinyprot"
    return raw.removeprefix("gs://").rstrip("/")


def resolve_gcp_context(
    project: str | None,
    region: str,
    bucket: str | None,
    *,
    dry_run: bool = False,
) -> GcpContext:
    """Resolves and validates project, single-region, and bucket settings together."""
    resolved_project = resolve_project(
        project,
        fallback_placeholder=_DRY_RUN_PROJECT_PLACEHOLDER if dry_run else None,
    )
    resolved_region = validate_single_region(region)
    resolved_bucket = resolve_bucket(bucket, resolved_project)
    return GcpContext(project=resolved_project, region=resolved_region, bucket=resolved_bucket)
