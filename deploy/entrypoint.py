#!/usr/bin/env python3
"""Container entrypoint for tinyprot GPU jobs on Vertex AI.

Features:
    1. Logs available GPU hardware via nvidia-smi on a best-effort basis.
    2. When TINYPROT_REQUIRE_GPU is enabled (1, true, or yes), verifies that
       JAX initializes on a GPU backend and fails fast if CUDA is unavailable.
    3. When TINYPROT_GCS_DATA_DIR is set, stages the Parquet splits and
       metadata once to local disk (TINYPROT_LOCAL_DATA_DIR, defaulting to
       /tmp/tinyprot_data) to avoid repeated GCS FUSE Class B reads.
    4. When TINYPROT_AUTO_RESUME_ROOT is set for tinyprot-train, locates the
       latest saved checkpoint under that directory and rewrites the output
       and resume flags so Spot preemptions continue from the last checkpoint.
"""

from collections.abc import Mapping, Sequence
import operator
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Final

DATA_FILES: Final = (
    "train.parquet",
    "val.parquet",
    "test.parquet",
    "metadata.json",
)
DEFAULT_LOCAL_DATA_DIR: Final = pathlib.Path("/tmp/tinyprot_data")
DEFAULT_JAX_CACHE_DIR: Final = pathlib.Path("/tmp/jax_cache")
_CHECKPOINTS_RELPATH: Final = pathlib.Path("checkpoints") / "latest.msgpack"
_TRUTHY_ENV_VALUES: Final = frozenset({"1", "true", "yes"})


def _log(message: str) -> None:
    """Writes an entrypoint log line to stderr."""
    sys.stderr.write(f"[tinyprot-entrypoint] {message}\n")
    sys.stderr.flush()


def log_gpu_info() -> str | None:
    """Logs GPU name and total VRAM via nvidia-smi if available.

    Returns:
        CSV summary string of GPU names and total VRAM when nvidia-smi succeeds
        and produces output, or None otherwise.
    """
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
    """Verifies JAX initializes on a GPU backend to fail fast on broken CUDA.

    Imports JAX lazily so non-GPU invocations stay fast and stdlib-only.

    Returns:
        Active JAX default backend name, guaranteed to be gpu.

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

    Writes through temporary files and atomic replacement so partial copies
    never linger on disk.

    Args:
        gcs_dir: Source directory containing the prepared Parquet and JSON files.
        local_dir: Destination local directory.

    Returns:
        Pair of copied and cached file counts.

    Raises:
        FileNotFoundError: If a required dataset file is missing from the source
            directory.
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
    """Returns the latest run directory containing a resumable checkpoint.

    Checks the root directory itself first, then scans immediate timestamped
    subdirectories and picks the lexicographically latest one with a saved
    latest checkpoint.

    Args:
        root: Run root directory to inspect for checkpoints.

    Returns:
        Path to the most recent directory containing a latest checkpoint, or
        None if no resumable checkpoint exists.
    """
    if (root / _CHECKPOINTS_RELPATH).is_file():
        return root
    if not root.is_dir():
        return None
    return max(
        (
            child
            for child in root.iterdir()
            if child.is_dir() and (child / _CHECKPOINTS_RELPATH).is_file()
        ),
        key=operator.attrgetter("name"),
        default=None,
    )


def rewrite_train_args(argv: Sequence[str], resume_root: pathlib.Path) -> tuple[str, ...]:
    """Rewrites training arguments to auto-resume from the latest checkpoint.

    Other commands and invocations passing --no-resume are returned unchanged.

    Args:
        argv: Original container command and CLI arguments.
        resume_root: Root directory searched for an existing checkpoint.

    Returns:
        Updated command arguments pointing output and resume flags to the
        discovered checkpoint directory, or the original arguments unchanged.
    """
    args = tuple(argv)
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
    return tuple(filtered)


def prepare_command(
    argv: Sequence[str],
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Runs GPU checks, data staging, and Spot auto-resume preparation.

    Args:
        argv: Target command and arguments to prepare for execution.
        env: Optional environment mapping; defaults to the current process
            environment when omitted.

    Returns:
        Final command argument tuple ready to execute.
    """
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

    cmd = tuple(argv)
    resume_root_raw = environ.get("TINYPROT_AUTO_RESUME_ROOT", "").strip()
    if resume_root_raw:
        cmd = rewrite_train_args(cmd, pathlib.Path(resume_root_raw))
    return cmd


def main(argv: Sequence[str] | None = None) -> None:
    """Prepares container runtime state and execs the requested command.

    Args:
        argv: Optional command and arguments; defaults to process CLI arguments
            when omitted.

    Raises:
        SystemExit: If no command is provided to execute.
    """
    raw_argv = tuple(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        raise SystemExit("Usage: tinyprot-entrypoint <command> [args...]")
    cmd = prepare_command(raw_argv)
    os.execvp(cmd[0], cmd)  # noqa: S606


if __name__ == "__main__":
    main()
