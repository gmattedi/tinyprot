#!/usr/bin/env python3
"""Container entrypoint for tinyprot GPU jobs on Vertex AI.

Features:
    1. Logs available GPU hardware via ``nvidia-smi`` (best-effort).
    2. When ``TINYPROT_REQUIRE_GPU`` is truthy (``1``/``true``/``yes``),
       verifies ``jax.default_backend() == "gpu"`` and fails fast with a
       ``RuntimeError`` if CUDA failed to initialize.
    3. If ``TINYPROT_GCS_DATA_DIR`` is set, stages Parquet splits and
       ``metadata.json`` once into local disk (``TINYPROT_LOCAL_DATA_DIR``,
       default ``/tmp/tinyprot_data``) to avoid repeated GCS FUSE Class B reads.
    4. If ``TINYPROT_AUTO_RESUME_ROOT`` is set and the command is
       ``tinyprot-train``, detects an existing ``checkpoints/latest.msgpack``
       (directly under the root or in its latest timestamped subdirectory) and
       rewrites ``--output-dir`` with ``--resume`` so Spot preemptions
       automatically resume from the exact last checkpoint.
"""

from collections.abc import Mapping, Sequence
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Final

DATA_FILES: Final[tuple[str, ...]] = (
    "train.parquet",
    "val.parquet",
    "test.parquet",
    "metadata.json",
)
DEFAULT_LOCAL_DATA_DIR: Final[pathlib.Path] = pathlib.Path("/tmp/tinyprot_data")
DEFAULT_JAX_CACHE_DIR: Final[pathlib.Path] = pathlib.Path("/tmp/jax_cache")
_CHECKPOINTS_RELPATH: Final[pathlib.Path] = pathlib.Path("checkpoints") / "latest.msgpack"
_TRUTHY_ENV_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes"})


def _log(message: str) -> None:
    """Writes an entrypoint log line to stderr."""
    sys.stderr.write(f"[tinyprot-entrypoint] {message}\n")
    sys.stderr.flush()


def log_gpu_info() -> str | None:
    """Logs GPU name and total VRAM via ``nvidia-smi`` if available."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    result = subprocess.run(
        [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    )
    info = result.stdout.strip()
    if result.returncode == 0 and info:
        _log(f"GPU: {info}")
        return info
    return None


def verify_gpu_backend() -> str:
    """Verifies JAX initializes on a GPU backend to fail fast on broken CUDA setups.

    Keeps ``import jax`` lazy so non-GPU invocations remain stdlib-only and instant.

    Returns:
        The active JAX default backend name (guaranteed to be ``"gpu"``).

    Raises:
        RuntimeError: If JAX initializes on a non-GPU backend.
    """
    import jax  # noqa: PLC0415

    backend = jax.default_backend()
    devices = jax.devices()
    _log(f"JAX backend={backend}, devices={devices}")
    if backend != "gpu":
        raise RuntimeError(
            f"TINYPROT_REQUIRE_GPU is enabled, but JAX initialized on {backend!r} "
            f"(devices={devices}). Refusing to fall back to CPU on a billed GPU VM."
        )
    return backend


def stage_gcs_data(gcs_dir: pathlib.Path, local_dir: pathlib.Path) -> tuple[int, int]:
    """Copies dataset splits once from a GCS FUSE mount to local NVMe/SSD.

    Uses atomic temp-file + ``os.replace`` writes so partial copies never linger.

    Args:
        gcs_dir: Source directory containing the prepared Parquet and JSON files.
        local_dir: Destination local directory.

    Returns:
        ``(copied, cached)`` file counts.

    Raises:
        FileNotFoundError: If a required dataset file is missing in ``gcs_dir``.
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    cached = 0
    pid = os.getpid()
    for fname in DATA_FILES:
        src = gcs_dir / fname
        dst = local_dir / fname
        if dst.is_file():
            cached += 1
            continue
        if not src.is_file():
            raise FileNotFoundError(
                f"Required dataset file not found in TINYPROT_GCS_DATA_DIR: {src}"
            )
        tmp_dst = dst.with_name(f"{fname}.tmp.{pid}")
        try:
            shutil.copy2(src, tmp_dst)
            tmp_dst.replace(dst)
        except BaseException:
            tmp_dst.unlink(missing_ok=True)
            raise
        copied += 1
    _log(f"Dataset ready in {local_dir} (copied={copied}, cached={cached}).")
    return copied, cached


def find_resume_dir(root: pathlib.Path) -> pathlib.Path | None:
    """Returns the latest run directory under ``root`` containing ``latest.msgpack``.

    Checks ``root/checkpoints/latest.msgpack`` first, then scans immediate
    subdirectories (e.g. ``YYYYMMDD_HHMMSS``) and picks the lexicographically
    latest one containing ``checkpoints/latest.msgpack``.
    """
    if (root / _CHECKPOINTS_RELPATH).is_file():
        return root
    if not root.is_dir():
        return None
    candidates = [
        child
        for child in root.iterdir()
        if child.is_dir() and (child / _CHECKPOINTS_RELPATH).is_file()
    ]
    return max(candidates, key=lambda path: path.name) if candidates else None


def rewrite_train_args(argv: Sequence[str], resume_root: pathlib.Path) -> list[str]:
    """Rewrites ``tinyprot-train`` args to resume from the latest checkpoint under ``resume_root``.

    Non-``tinyprot-train`` commands and invocations containing ``--no-resume``
    are returned unchanged.
    """
    args = list(argv)
    if not args or args[0] != "tinyprot-train" or "--no-resume" in args[1:]:
        return args

    resume_dir = find_resume_dir(resume_root)
    if resume_dir is None:
        _log(f"No existing checkpoint under {resume_root}; starting fresh run.")
        return args

    _log(f"Auto-resume checkpoint detected; resuming from {resume_dir}")
    filtered: list[str] = [args[0]]
    idx = 1
    while idx < len(args):
        arg = args[idx]
        if arg == "--output-dir":
            idx += 2
            continue
        if arg.startswith("--output-dir=") or arg == "--resume":
            idx += 1
            continue
        filtered.append(arg)
        idx += 1
    filtered.extend(["--output-dir", str(resume_dir), "--resume"])
    return filtered


def prepare_command(
    argv: Sequence[str],
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Runs GPU checks, data staging, and Spot auto-resume preparation."""
    environ = os.environ if env is None else env
    log_gpu_info()

    if environ.get("TINYPROT_REQUIRE_GPU", "").strip().lower() in _TRUTHY_ENV_VALUES:
        verify_gpu_backend()

    jax_cache = pathlib.Path(environ.get("JAX_COMPILATION_CACHE_DIR") or DEFAULT_JAX_CACHE_DIR)
    jax_cache.mkdir(parents=True, exist_ok=True)

    gcs_data_raw = environ.get("TINYPROT_GCS_DATA_DIR", "").strip()
    if gcs_data_raw:
        local_data_dir = pathlib.Path(
            environ.get("TINYPROT_LOCAL_DATA_DIR") or DEFAULT_LOCAL_DATA_DIR
        )
        stage_gcs_data(pathlib.Path(gcs_data_raw), local_data_dir)

    cmd = list(argv)
    resume_root_raw = environ.get("TINYPROT_AUTO_RESUME_ROOT", "").strip()
    if resume_root_raw:
        cmd = rewrite_train_args(cmd, pathlib.Path(resume_root_raw))
    return cmd


def main(argv: Sequence[str] | None = None) -> None:
    """Prepares container runtime state and execs the requested command."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        raise SystemExit("Usage: tinyprot-entrypoint <command> [args...]")
    cmd = prepare_command(raw_argv)
    os.execvp(cmd[0], cmd)  # noqa: S606


if __name__ == "__main__":
    main()
