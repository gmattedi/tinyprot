"""Unit tests for deploy/setup_gcp.py."""

import io

import _gcp_common
import pytest
from rich import console as rich_console
import setup_gcp
import tyro


def test_policies_match_cost_guard_invariants() -> None:
    gcs = setup_gcp.gcs_lifecycle_policy()
    assert len(gcs["rule"]) == 2
    assert gcs["rule"][0]["action"]["type"] == "AbortIncompleteMultipartUpload"
    assert gcs["rule"][0]["condition"]["age"] == 1
    assert gcs["rule"][1]["condition"] == {"age": 7, "matchesPrefix": ["tmp/"]}

    ar = setup_gcp.ar_cleanup_policy()
    keep_rules = [rule for rule in ar if rule["action"]["type"] == "Keep"]
    assert len(keep_rules) == 1
    assert keep_rules[0]["mostRecentVersions"]["keepCount"] == 3
    delete_states = {
        rule["condition"]["tagState"] for rule in ar if rule["action"]["type"] == "Delete"
    }
    assert delete_states == {"UNTAGGED", "TAGGED"}

    cb = setup_gcp.cloudbuild_lifecycle_policy()
    assert cb["rule"] == [{"action": {"type": "Delete"}, "condition": {"age": 7}}]


def test_run_setup_dry_run_emits_expected_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    buf = io.StringIO()
    console = rich_console.Console(file=buf, force_terminal=False, width=200)
    setup_gcp.run_setup(
        setup_gcp.SetupConfig(project="demo-proj", region="us-central1", dry_run=True),
        console=console,
    )
    output = buf.getvalue()
    assert "aiplatform.googleapis.com" in output
    assert "gs://demo-proj-tinyprot" in output
    assert "--default-storage-class=STANDARD" in output
    assert "--uniform-bucket-level-access" in output
    assert "set-cleanup-policies tinyprot" in output
    assert "--no-dry-run" in output
    assert "gs://demo-proj_cloudbuild" in output


def test_tyro_cli_parses_setup_config() -> None:
    parsed = tyro.cli(
        setup_gcp.SetupConfig,
        args=["--project", "demo-proj", "--region", "us-central1", "--dry-run"],
    )
    assert parsed == setup_gcp.SetupConfig(project="demo-proj", region="us-central1", dry_run=True)


@pytest.mark.parametrize("bad_region", ("US", "EU", "nam4", "us-central1-a"))
def test_run_setup_rejects_non_single_region(bad_region: str) -> None:
    with pytest.raises(ValueError, match="single GCP region"):
        setup_gcp.run_setup(
            setup_gcp.SetupConfig(project="demo-proj", region=bad_region, dry_run=True)
        )


def test_resolve_gcp_context_normalizes_bucket_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    ctx = _gcp_common.resolve_gcp_context(
        "demo-proj", "us-central1", "gs://custom-bucket/", dry_run=True
    )
    assert ctx == _gcp_common.GcpContext(
        project="demo-proj", region="us-central1", bucket="custom-bucket"
    )
    default_ctx = _gcp_common.resolve_gcp_context("demo-proj", "us-central1", None, dry_run=True)
    assert default_ctx.bucket == "demo-proj-tinyprot"

    monkeypatch.setenv("GCS_BUCKET", "gs://env-bucket/")
    env_ctx = _gcp_common.resolve_gcp_context("demo-proj", "us-central1", None, dry_run=True)
    assert env_ctx.bucket == "env-bucket"
