"""Unit tests for deploy/entrypoint.py."""

from collections.abc import Mapping, Sequence
import pathlib
import shutil
import sys
import types

import entrypoint
import pytest
import tyro

from tinyprot import config as config_lib


def _write_mock_dataset(directory: pathlib.Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for fname in entrypoint.DATA_FILES:
        (directory / fname).write_text(f"payload:{fname}", encoding="utf-8")


def test_stage_gcs_data_copies_once_and_skips_cached(tmp_path: pathlib.Path) -> None:
    gcs_dir = tmp_path / "gcs_data"
    local_dir = tmp_path / "local_data"
    _write_mock_dataset(gcs_dir)

    assert entrypoint.stage_gcs_data(gcs_dir, local_dir) == (4, 0)
    for fname in entrypoint.DATA_FILES:
        assert (local_dir / fname).read_text(encoding="utf-8") == f"payload:{fname}"

    assert entrypoint.stage_gcs_data(gcs_dir, local_dir) == (0, 4)


def test_stage_gcs_data_raises_when_required_file_missing(tmp_path: pathlib.Path) -> None:
    gcs_dir = tmp_path / "gcs_data"
    gcs_dir.mkdir()
    (gcs_dir / "train.parquet").write_bytes(b"ok")

    with pytest.raises(FileNotFoundError, match="TINYPROT_GCS_DATA_DIR"):
        entrypoint.stage_gcs_data(gcs_dir, tmp_path / "local_data")


def test_find_resume_dir_prefers_direct_or_latest_checkpointed_subdir(
    tmp_path: pathlib.Path,
) -> None:
    run_root = tmp_path / "runs" / "base"
    assert entrypoint.find_resume_dir(run_root) is None

    (run_root / "20261215_120000" / "checkpoints").mkdir(parents=True)
    (run_root / "20261215_120000" / "checkpoints" / "latest.msgpack").write_bytes(b"old")
    (run_root / "20261215_130000" / "checkpoints").mkdir(parents=True)
    (run_root / "20261215_130000" / "checkpoints" / "latest.msgpack").write_bytes(b"new")
    # Newer timestamped dir without latest.msgpack must be ignored.
    (run_root / "20261215_140000" / "checkpoints").mkdir(parents=True)
    assert entrypoint.find_resume_dir(run_root) == run_root / "20261215_130000"

    direct = tmp_path / "runs" / "direct"
    (direct / "checkpoints").mkdir(parents=True)
    (direct / "checkpoints" / "latest.msgpack").write_bytes(b"direct")
    assert entrypoint.find_resume_dir(direct) == direct


@pytest.mark.parametrize(
    ("raw_args", "expected_subdir", "expected_resume"),
    (
        (
            ("tinyprot-train", "--output-dir", "/ignored", "--num-steps", "50", "--resume"),
            "20261215_130000",
            True,
        ),
        (
            ("tinyprot-train", "--output-dir=/ignored", "--num-steps", "50"),
            "20261215_130000",
            True,
        ),
        (
            ("tinyprot-train", "--output-dir", "/keep-me", "--no-resume"),
            None,
            False,
        ),
    ),
)
def test_rewrite_train_args_parses_with_tyro_run_config(
    tmp_path: pathlib.Path,
    raw_args: Sequence[str],
    expected_subdir: str | None,
    *,
    expected_resume: bool,
) -> None:
    run_root = tmp_path / "runs" / "exp"
    (run_root / "20261215_130000" / "checkpoints").mkdir(parents=True)
    (run_root / "20261215_130000" / "checkpoints" / "latest.msgpack").write_bytes(b"ckpt")

    rewritten = entrypoint.rewrite_train_args(raw_args, run_root)
    parsed = tyro.cli(config_lib.RunConfig, args=rewritten[1:])
    assert parsed.resume is expected_resume
    if expected_subdir is not None:
        assert parsed.output_dir == run_root / expected_subdir
    else:
        assert parsed.output_dir == pathlib.Path("/keep-me")


def test_prepare_command_stages_data_and_leaves_non_train_commands_unchanged(
    tmp_path: pathlib.Path,
) -> None:
    gcs_dir = tmp_path / "gcs_data"
    local_dir = tmp_path / "local_data"
    _write_mock_dataset(gcs_dir)

    cmd = entrypoint.prepare_command(
        ["echo", "hello", "--output-dir", "/foo"],
        env={
            "TINYPROT_GCS_DATA_DIR": str(gcs_dir),
            "TINYPROT_LOCAL_DATA_DIR": str(local_dir),
            "TINYPROT_AUTO_RESUME_ROOT": str(tmp_path / "runs"),
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax_cache"),
        },
    )
    assert cmd == ("echo", "hello", "--output-dir", "/foo")
    assert (local_dir / "metadata.json").is_file()
    assert (tmp_path / "jax_cache").is_dir()


def test_stage_gcs_data_cleans_up_tmp_file_on_copy_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gcs_dir = tmp_path / "gcs_data"
    local_dir = tmp_path / "local_data"
    _write_mock_dataset(gcs_dir)

    def _failing_copy2(src: pathlib.Path, dst: pathlib.Path) -> None:
        del src  # Unused.
        dst.write_bytes(b"partial")
        raise OSError("simulated copy failure")

    monkeypatch.setattr(shutil, "copy2", _failing_copy2)
    with pytest.raises(OSError, match="simulated copy failure"):
        entrypoint.stage_gcs_data(gcs_dir, local_dir)
    assert list(local_dir.iterdir()) == []


def test_prepare_command_require_gpu_fails_fast_on_cpu_backend(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_jax = types.SimpleNamespace(
        default_backend=lambda: "cpu",
        devices=lambda: ["CpuDevice(id=0)"],
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    with pytest.raises(RuntimeError, match="cpu"):
        entrypoint.prepare_command(
            ["echo", "hi"],
            env={
                "TINYPROT_REQUIRE_GPU": "1",
                "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax_cache"),
            },
        )
    assert "[tinyprot-entrypoint] JAX backend=cpu" in capsys.readouterr().err


@pytest.mark.parametrize("flag_value", ("1", "true", "YES"))
def test_prepare_command_require_gpu_passes_on_gpu_backend(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag_value: str,
) -> None:
    fake_jax = types.SimpleNamespace(
        default_backend=lambda: "gpu",
        devices=lambda: ["CudaDevice(id=0)"],
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)

    cmd = entrypoint.prepare_command(
        ["echo", "hi"],
        env={
            "TINYPROT_REQUIRE_GPU": flag_value,
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax_cache"),
        },
    )
    assert cmd == ("echo", "hi")
    assert "[tinyprot-entrypoint] JAX backend=gpu" in capsys.readouterr().err


@pytest.mark.parametrize(
    "env_overrides",
    (
        {},
        {"TINYPROT_REQUIRE_GPU": "0"},
        {"TINYPROT_REQUIRE_GPU": "false"},
    ),
)
def test_prepare_command_skips_gpu_check_when_unset_or_disabled(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    env_overrides: Mapping[str, str],
) -> None:
    def _unexpected_call() -> str:
        raise AssertionError("verify_gpu_backend should not be called")

    monkeypatch.setattr(entrypoint, "verify_gpu_backend", _unexpected_call)
    cmd = entrypoint.prepare_command(
        ["echo", "hi"],
        env={
            **env_overrides,
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax_cache"),
        },
    )
    assert cmd == ("echo", "hi")
