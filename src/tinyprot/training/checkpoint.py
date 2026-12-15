"""Atomic MessagePack checkpoint serialization and run-directory resolution."""

import os
import pathlib
import tempfile
from typing import cast

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from tinyprot import config as config_lib


def _is_typed_prng_key(value: object) -> bool:
    """Returns whether ``value`` is a JAX typed PRNG key array."""
    return isinstance(value, jax.Array) and bool(
        jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key)
    )


def _encode_leaf(leaf: object) -> object:
    """Converts a PyTree leaf into a MessagePack-serializable host value."""
    if _is_typed_prng_key(leaf):
        return np.asarray(jax.random.key_data(cast("jax.Array", leaf)))
    if isinstance(leaf, jax.Array):
        return np.asarray(leaf)
    return leaf


def _decode_leaf(path_str: str, template_leaf: object, restored_leaf: object) -> object:
    """Restores a deserialized leaf to match ``template_leaf`` type, dtype, and shape."""
    if _is_typed_prng_key(template_leaf):
        template_key = cast("jax.Array", template_leaf)
        expected_data = jax.random.key_data(template_key)
        expected_dtype = np.dtype(expected_data.dtype)
        raw_arr = np.asarray(restored_leaf)
        if raw_arr.dtype != expected_dtype:
            raise ValueError(
                f"PRNG key dtype mismatch at {path_str}: expected {expected_dtype}, "
                f"got {raw_arr.dtype}."
            )
        if raw_arr.shape != expected_data.shape:
            raise ValueError(
                f"PRNG key shape mismatch at {path_str}: expected {expected_data.shape}, "
                f"got {raw_arr.shape}."
            )
        key_data = jnp.asarray(raw_arr, dtype=expected_data.dtype)
        return jax.random.wrap_key_data(key_data, impl=jax.random.key_impl(template_key))

    if isinstance(template_leaf, jax.Array):
        expected_dtype = np.dtype(template_leaf.dtype)
        raw_arr = np.asarray(restored_leaf)
        if raw_arr.dtype != expected_dtype:
            raise ValueError(
                f"Array dtype mismatch at {path_str}: expected {expected_dtype}, "
                f"got {raw_arr.dtype}."
            )
        if raw_arr.shape != template_leaf.shape:
            raise ValueError(
                f"Array shape mismatch at {path_str}: expected {template_leaf.shape}, "
                f"got {raw_arr.shape}."
            )
        return jnp.asarray(raw_arr, dtype=template_leaf.dtype)

    if isinstance(template_leaf, np.ndarray):
        raw_arr = np.asarray(restored_leaf)
        if raw_arr.dtype != template_leaf.dtype:
            raise ValueError(
                f"NumPy array dtype mismatch at {path_str}: expected {template_leaf.dtype}, "
                f"got {raw_arr.dtype}."
            )
        if raw_arr.shape != template_leaf.shape:
            raise ValueError(
                f"NumPy array shape mismatch at {path_str}: expected {template_leaf.shape}, "
                f"got {raw_arr.shape}."
            )
        return raw_arr

    return restored_leaf


def save_checkpoint[T](path: pathlib.Path, state: T) -> pathlib.Path:
    """Atomically serializes a JAX PyTree checkpoint to a MessagePack file.

    Writes the MessagePack payload to a temporary file in ``path.parent``,
    flushes and fsyncs it, and atomically replaces ``path`` via ``os.replace``.
    If serialization or disk I/O fails, the temporary file is removed so any
    previously saved checkpoint at ``path`` remains intact.

    Args:
        path: Destination MessagePack checkpoint path.
        state: Arbitrary JAX PyTree (e.g. ``TrainState`` or parameter dict).
            Both typed ``jax.random.key`` and legacy ``jax.random.PRNGKey``
            leaves are supported.

    Returns:
        The destination ``path``.
    """
    entries, _ = jax.tree_util.tree_flatten_with_path(state)
    payload = {
        "paths": [jax.tree_util.keystr(key_path) for key_path, _ in entries],
        "leaves": [_encode_leaf(leaf) for _, leaf in entries],
    }
    encoded = serialization.to_bytes(payload)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return path


def load_checkpoint[T](path: pathlib.Path, template: T) -> T:
    """Restores a JAX PyTree checkpoint from a MessagePack file into ``template``.

    Args:
        path: Source MessagePack checkpoint path.
        template: PyTree providing the expected structure, dtypes, shapes, and
            PRNG key implementation.

    Returns:
        Restored PyTree matching ``template``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the checkpoint structure or any leaf shape does not
            match ``template``.
    """
    raw_bytes = path.read_bytes()
    entries, treedef = jax.tree_util.tree_flatten_with_path(template)
    template_paths = [jax.tree_util.keystr(key_path) for key_path, _ in entries]
    template_leaves = [leaf for _, leaf in entries]
    template_payload = {
        "paths": template_paths,
        "leaves": [_encode_leaf(leaf) for leaf in template_leaves],
    }

    restored = cast(
        "dict[str, object]",
        serialization.from_bytes(template_payload, raw_bytes),
    )
    restored_paths = cast("list[str]", restored["paths"])
    if restored_paths != template_paths:
        raise ValueError(
            "Checkpoint PyTree paths do not match template: "
            f"expected {template_paths!r}, got {restored_paths!r}."
        )

    restored_leaves = cast("list[object]", restored["leaves"])
    if len(restored_leaves) != len(template_leaves):
        raise ValueError(
            f"Checkpoint leaf count mismatch: expected {len(template_leaves)}, "
            f"got {len(restored_leaves)}."
        )

    decoded_leaves = [
        _decode_leaf(path_str, tmpl_leaf, rest_leaf)
        for path_str, tmpl_leaf, rest_leaf in zip(
            template_paths,
            template_leaves,
            restored_leaves,
            strict=True,
        )
    ]
    return cast("T", jax.tree_util.tree_unflatten(treedef, decoded_leaves))


def resolve_run_dir(run_dir: pathlib.Path) -> pathlib.Path:
    """Resolves a direct run directory or experiment parent to the latest run.

    Args:
        run_dir: Either a run directory containing a ``checkpoints/``
            subdirectory, or a parent directory containing timestamped run
            subdirectories.

    Returns:
        Resolved run directory containing ``checkpoints/``.

    Raises:
        FileNotFoundError: If neither ``run_dir`` nor any immediate child
            directory contains a ``checkpoints/`` subdirectory.
    """
    checkpoints_name = config_lib.ArtifactName.CHECKPOINTS_DIR
    if (run_dir / checkpoints_name).is_dir():
        return run_dir
    if run_dir.is_dir():
        candidates = tuple(
            child
            for child in run_dir.iterdir()
            if child.is_dir() and (child / checkpoints_name).is_dir()
        )
        if candidates:
            return max(candidates, key=lambda candidate: candidate.name)
    raise FileNotFoundError(
        f"No {checkpoints_name} directory found in {run_dir} or its subdirectories."
    )
