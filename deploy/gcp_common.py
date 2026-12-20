"""Shared GCP project, region, bucket, and gcloud CLI helpers for deploy scripts."""

from collections.abc import Mapping
import dataclasses
import json
import os
import re
import shutil
import subprocess
from typing import Final

DEFAULT_REGION: Final = "us-central1"
DEFAULT_AR_REPO: Final = "tinyprot"
_DRY_RUN_PROJECT_PLACEHOLDER: Final = "my-gcp-project"
_SINGLE_REGION_RE: Final = re.compile(r"^[a-z]+-[a-z]+[0-9]+$")


@dataclasses.dataclass(frozen=True, slots=True)
class GcpContext:
    """Validated GCP project, single region, and GCS bucket name."""

    project: str
    region: str
    bucket: str


def find_gcloud() -> str:
    """Returns the resolved gcloud executable path.

    Returns:
        Absolute path to the gcloud executable found on PATH.

    Raises:
        FileNotFoundError: If gcloud is not installed or not on PATH.
    """
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        raise FileNotFoundError("gcloud CLI not found on PATH. Install Google Cloud SDK first.")
    return gcloud


def resolve_gcloud(*, dry_run: bool) -> str:
    """Returns the gcloud command name or its resolved executable path.

    Args:
        dry_run: When true, returns the literal command name without requiring
            gcloud to be installed locally.

    Returns:
        Literal gcloud name on dry runs, or the resolved binary path otherwise.
    """
    return "gcloud" if dry_run else find_gcloud()


def resolve_project(project: str | None, *, fallback_placeholder: str | None = None) -> str:
    """Resolves the GCP project ID from flag, environment, or gcloud config.

    Args:
        project: Explicit project ID override, if provided.
        fallback_placeholder: Optional placeholder project ID returned when no
            project is configured.

    Returns:
        Resolved GCP project identifier.

    Raises:
        ValueError: If no project can be resolved and fallback_placeholder is
            not provided.
    """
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
    """Validates that the given region is a single GCP region.

    Args:
        region: Candidate GCP region string such as us-central1.

    Returns:
        Stripped single-region name.

    Raises:
        ValueError: If region does not match a single GCP region format.
    """
    cleaned = region.strip()
    if not _SINGLE_REGION_RE.match(cleaned):
        raise ValueError(
            f"--region must be a single GCP region (e.g. us-central1), got: {region!r}"
        )
    return cleaned


def resolve_bucket(bucket: str | None, project: str) -> str:
    """Resolves the bare GCS bucket name from flag, environment, or default.

    Args:
        bucket: Explicit bucket name or URI override, if provided.
        project: Resolved GCP project ID used to construct the default bucket
            name when no override or environment variable is set.

    Returns:
        Normalized bucket name without the gs:// prefix or trailing slashes.
    """
    raw = (bucket or os.environ.get("GCS_BUCKET", "")).strip() or f"{project}-tinyprot"
    return raw.removeprefix("gs://").rstrip("/")


def resolve_gcp_context(
    project: str | None,
    region: str,
    bucket: str | None,
    *,
    dry_run: bool = False,
) -> GcpContext:
    """Resolves and validates project, region, and bucket settings together.

    Args:
        project: Optional GCP project ID override.
        region: Single GCP region name to validate.
        bucket: Optional GCS bucket name or URI override.
        dry_run: When true, falls back to a placeholder project ID if no
            project is configured locally.

    Returns:
        Validated GCP context containing resolved project, region, and bucket.
    """
    resolved_project = resolve_project(
        project,
        fallback_placeholder=_DRY_RUN_PROJECT_PLACEHOLDER if dry_run else None,
    )
    resolved_region = validate_single_region(region)
    resolved_bucket = resolve_bucket(bucket, resolved_project)
    return GcpContext(project=resolved_project, region=resolved_region, bucket=resolved_bucket)


def _format_yaml_scalar(value: object) -> str:
    """Formats a primitive Python value as a valid YAML 1.2 scalar."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


def dump_yaml(data: object, *, indent: int = 0) -> str:
    """Serializes nested mappings, lists, and primitives to YAML text.

    Args:
        data: Nested Python mappings, lists, and scalar values to serialize.
        indent: Leading indentation width in spaces for the current level.

    Returns:
        YAML 1.2 formatted string without a trailing newline.
    """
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
                lines.append(f"{prefix}- {sub_lines[0].lstrip()}")
                lines.extend(sub_lines[1:])
            elif isinstance(item, list):
                lines.append(f"{prefix}-")
                lines.append(dump_yaml(item, indent=indent + 2))
            else:
                lines.append(f"{prefix}- {_format_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{prefix}{_format_yaml_scalar(data)}"
