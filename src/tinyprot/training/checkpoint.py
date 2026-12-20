"""Atomic MessagePack checkpoint serialization and run-directory resolution."""

import logging
import operator
import os
import pathlib
import tempfile
from typing import Any, Final, cast

from flax import serialization
from flax import typing as flax_typing
import jax
import jax.numpy as jnp
import numpy as np

from tinyprot import config as config_lib

_LOGGER: Final = logging.getLogger(__name__)
_EMA_PARAMS_PREFIX: Final = ".ema_params"
_PARAMS_PREFIX: Final = ".params"


def _is_typed_prng_key(value: object) -> bool:
    """Returns whether a leaf is a JAX typed PRNG key array or abstract spec."""
    return isinstance(value, (jax.Array, jax.ShapeDtypeStruct)) and bool(
        jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key)
    )


def _encode_leaf(leaf: object) -> object:
    """Converts a PyTree leaf into a MessagePack-serializable host value."""
    if isinstance(leaf, jax.ShapeDtypeStruct):
        raise TypeError("Cannot serialize abstract jax.ShapeDtypeStruct leaf.")
    if _is_typed_prng_key(leaf):
        return np.asarray(jax.random.key_data(cast("jax.Array", leaf)))
    if isinstance(leaf, jax.Array):
        return np.asarray(leaf)
    return leaf


def _flatten_tree(
    tree: object,
) -> tuple[tuple[str, ...], tuple[object, ...], jax.tree_util.PyTreeDef]:
    """Flattens a PyTree into key path strings, raw leaves, and its tree definition."""
    entries, treedef = jax.tree_util.tree_flatten_with_path(tree)
    paths = tuple(jax.tree_util.keystr(key_path) for key_path, _ in entries)
    leaves = tuple(leaf for _, leaf in entries)
    return paths, leaves, treedef


def _extract_indexed_items(container: object, field_name: str) -> tuple[object, ...]:
    """Extracts an ordered tuple from a MessagePack list or Flax index-keyed dict."""
    if isinstance(container, list):
        return tuple(container)
    if isinstance(container, dict):
        items: list[object] = []
        for idx in range(len(container)):
            key = str(idx)
            if key not in container:
                raise ValueError(f"Malformed checkpoint {field_name!r}: missing index {key!r}.")
            items.append(container[key])
        return tuple(items)
    raise ValueError(
        f"Malformed checkpoint {field_name!r}: expected list or index-keyed mapping, "
        f"got {type(container).__name__}."
    )


def _restore_raw_entries(raw_bytes: bytes) -> tuple[tuple[str, ...], tuple[object, ...]]:
    """Decodes raw MessagePack checkpoint bytes into parallel path and leaf tuples."""
    restored = serialization.msgpack_restore(raw_bytes)
    if not isinstance(restored, dict) or "paths" not in restored or "leaves" not in restored:
        raise ValueError("Malformed checkpoint payload: expected 'paths' and 'leaves' entries.")

    raw_paths = _extract_indexed_items(restored["paths"], "paths")
    raw_leaves = _extract_indexed_items(restored["leaves"], "leaves")
    if not all(isinstance(entry, str) for entry in raw_paths):
        raise ValueError("Malformed checkpoint 'paths': all entries must be strings.")
    paths = tuple(entry for entry in raw_paths if isinstance(entry, str))
    if len(paths) != len(raw_leaves):
        raise ValueError(
            f"Malformed checkpoint payload: {len(paths)} paths vs {len(raw_leaves)} leaves."
        )
    return paths, raw_leaves


def _validate_array_leaf(
    path_str: str,
    kind: str,
    restored_leaf: object,
    expected_dtype: np.dtype[Any],
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    """Converts a restored leaf to a NumPy array and validates its dtype and shape."""
    raw_arr = np.asarray(restored_leaf)
    if raw_arr.dtype != expected_dtype:
        raise ValueError(
            f"{kind} dtype mismatch at {path_str}: expected {expected_dtype}, got {raw_arr.dtype}."
        )
    if raw_arr.shape != expected_shape:
        raise ValueError(
            f"{kind} shape mismatch at {path_str}: expected {expected_shape}, got {raw_arr.shape}."
        )
    return raw_arr


def _decode_leaf(path_str: str, template_leaf: object, restored_leaf: object) -> object:
    """Restores a deserialized leaf to match its template type, dtype, and shape.

    Args:
        path_str: Flattened PyTree key path used for error reporting.
        template_leaf: Expected leaf value or abstract shape-and-dtype spec.
        restored_leaf: Raw deserialized value read from MessagePack.

    Returns:
        Validated leaf converted back to a typed PRNG key, JAX array, NumPy
        array, or passthrough scalar matching the template.
    """
    if _is_typed_prng_key(template_leaf):
        template_spec = cast("jax.Array | jax.ShapeDtypeStruct", template_leaf)
        expected_data = (
            jax.eval_shape(jax.random.key_data, template_spec)
            if isinstance(template_spec, jax.ShapeDtypeStruct)
            else jax.random.key_data(template_spec)
        )
        raw_arr = _validate_array_leaf(
            path_str,
            "PRNG key",
            restored_leaf,
            np.dtype(expected_data.dtype),
            expected_data.shape,
        )
        key_data = jnp.asarray(raw_arr, dtype=expected_data.dtype)
        return jax.random.wrap_key_data(key_data, dtype=cast("Any", template_spec.dtype))

    if isinstance(template_leaf, (jax.Array, jax.ShapeDtypeStruct)):
        raw_arr = _validate_array_leaf(
            path_str, "Array", restored_leaf, np.dtype(template_leaf.dtype), template_leaf.shape
        )
        return jnp.asarray(raw_arr, dtype=template_leaf.dtype)

    if isinstance(template_leaf, np.ndarray):
        return _validate_array_leaf(
            path_str, "NumPy array", restored_leaf, template_leaf.dtype, template_leaf.shape
        )

    return restored_leaf


def _decode_tree[T](
    template: T,
    restored_paths: tuple[str, ...],
    restored_leaves: tuple[object, ...],
) -> T:
    """Validates restored paths and leaves against a template and rebuilds the tree.

    Args:
        template: Target PyTree containing concrete values or abstract
            shape-and-dtype leaves.
        restored_paths: Flattened key path strings deserialized from disk.
        restored_leaves: Raw deserialized leaf values aligned with the paths.

    Returns:
        Reconstructed PyTree matching the template structure, dtypes, and
        shapes.

    Raises:
        ValueError: If restored key paths, leaf counts, or leaf shapes and
            dtypes do not match the template.
    """
    template_paths, template_leaves, treedef = _flatten_tree(template)
    if restored_paths != template_paths:
        raise ValueError(
            "Checkpoint PyTree paths do not match template: "
            f"expected {template_paths!r}, got {restored_paths!r}."
        )
    if len(restored_leaves) != len(template_leaves):
        raise ValueError(
            f"Checkpoint leaf count mismatch: expected {len(template_leaves)}, "
            f"got {len(restored_leaves)}."
        )
    decoded_leaves = [
        _decode_leaf(path_str, tmpl_leaf, rest_leaf)
        for path_str, tmpl_leaf, rest_leaf in zip(
            template_paths, template_leaves, restored_leaves, strict=True
        )
    ]
    return cast("T", jax.tree_util.tree_unflatten(treedef, decoded_leaves))


def _matches_subtree_prefix(path_str: str, prefix: str) -> bool:
    """Returns whether a flattened key path lies inside an attribute subtree."""
    return path_str == prefix or path_str.startswith((f"{prefix}[", f"{prefix}."))


def save_checkpoint[T](path: pathlib.Path, state: T) -> pathlib.Path:
    """Atomically serializes a JAX PyTree checkpoint to a MessagePack file.

    Writes the MessagePack payload to a temporary file in the destination
    directory, flushes and fsyncs it, and atomically replaces the target file.
    If serialization or disk I/O fails, the temporary file is removed so any
    previously saved checkpoint remains intact.

    Args:
        path: Destination path for the MessagePack checkpoint file.
        state: Concrete JAX PyTree to serialize.

    Returns:
        Destination checkpoint path after the atomic write completes.
    """
    paths, leaves, _ = _flatten_tree(state)
    payload: dict[str, object] = {
        "paths": list(paths),
        "leaves": [_encode_leaf(leaf) for leaf in leaves],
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
    """Restores a JAX PyTree checkpoint from a MessagePack file into a template.

    The template may contain concrete arrays or abstract shape-and-dtype leaves,
    such as those produced by abstract shape evaluation.

    Args:
        path: Path to the MessagePack checkpoint file.
        template: Target PyTree defining expected key paths, types, dtypes, and
            shapes.

    Returns:
        Restored PyTree matching the structure and specifications of the
        template.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        ValueError: If the checkpoint structure or any leaf shape or dtype does
            not match the template.
    """
    restored_paths, restored_leaves = _restore_raw_entries(path.read_bytes())
    return _decode_tree(template, restored_paths, restored_leaves)


def load_variables_checkpoint(
    path: pathlib.Path,
    variables_template: flax_typing.VariableDict,
    *,
    use_ema: bool = True,
) -> flax_typing.VariableDict:
    """Restores model variables from an inference or full training checkpoint.

    Supports both lean inference-only variable checkpoints and full
    training-state checkpoints containing EMA and raw parameter subtrees,
    extracting only the requested weights without allocating optimizer state.

    Args:
        path: Path to the MessagePack checkpoint file.
        variables_template: Variable dictionary template containing concrete
            arrays or abstract shape-and-dtype leaves.
        use_ema: Whether to extract EMA parameters instead of raw parameters
            when loading a full training-state checkpoint. Ignored with a
            warning for lean inference-only checkpoints.

    Returns:
        Restored Flax variable dictionary matching the template.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        ValueError: If the checkpoint matches neither a lean variables
            checkpoint nor a full training-state checkpoint for the template,
            or if any leaf shape or dtype mismatches.
    """
    restored_paths, restored_leaves = _restore_raw_entries(path.read_bytes())
    template_paths, _, _ = _flatten_tree(variables_template)

    if restored_paths == template_paths:
        if not use_ema:
            _LOGGER.warning(
                "Checkpoint %s stores a single exported weight set; ignoring use_ema=False.",
                path,
            )
        return _decode_tree(variables_template, restored_paths, restored_leaves)

    prefix = _EMA_PARAMS_PREFIX if use_ema else _PARAMS_PREFIX
    sub_entries = tuple(
        (entry_path.removeprefix(prefix), entry_leaf)
        for entry_path, entry_leaf in zip(restored_paths, restored_leaves, strict=True)
        if _matches_subtree_prefix(entry_path, prefix)
    )
    sub_paths = tuple(path for path, _ in sub_entries)
    sub_leaves = tuple(leaf for _, leaf in sub_entries)

    if sub_paths == template_paths:
        return _decode_tree(variables_template, sub_paths, sub_leaves)

    raise ValueError(
        f"Checkpoint {path} does not match variables_template as either a lean variables "
        f"checkpoint or a TrainState checkpoint ({prefix!r} subtree): expected "
        f"{len(template_paths)} leaves, found {len(restored_paths)} total and "
        f"{len(sub_paths)} under {prefix!r}."
    )


def export_inference_checkpoint(
    src_path: pathlib.Path,
    dst_path: pathlib.Path,
    variables_template: flax_typing.VariableDict,
    *,
    use_ema: bool = True,
) -> pathlib.Path:
    """Exports lean inference-only model variables to a new checkpoint file.

    Loads only the requested model variables without allocating optimizer state
    and writes them atomically to the destination path.

    Args:
        src_path: Source checkpoint file storing a full training state or lean
            variables.
        dst_path: Destination path for the exported lean MessagePack checkpoint.
        variables_template: Variable dictionary template containing concrete
            arrays or abstract shape-and-dtype leaves.
        use_ema: Whether to export EMA parameters instead of raw parameters
            when the source is a full training-state checkpoint.

    Returns:
        Destination checkpoint path after the atomic write completes.
    """
    variables = load_variables_checkpoint(src_path, variables_template, use_ema=use_ema)
    return save_checkpoint(dst_path, variables)


def resolve_run_dir(run_dir: pathlib.Path) -> pathlib.Path:
    """Resolves a direct run directory or experiment parent to the latest run.

    Args:
        run_dir: Either a direct run directory containing a checkpoints
            subdirectory or a parent directory containing timestamped run
            subdirectories.

    Returns:
        Resolved run directory containing a checkpoints subdirectory.

    Raises:
        FileNotFoundError: If neither the given directory nor any immediate
            child directory contains a checkpoints subdirectory.
    """
    checkpoints_name = config_lib.ArtifactName.CHECKPOINTS_DIR
    if (run_dir / checkpoints_name).is_dir():
        return run_dir
    if run_dir.is_dir():
        latest = max(
            (
                child
                for child in run_dir.iterdir()
                if child.is_dir() and (child / checkpoints_name).is_dir()
            ),
            key=operator.attrgetter("name"),
            default=None,
        )
        if latest is not None:
            return latest
    if run_dir.is_file():
        raise FileNotFoundError(
            f"No {checkpoints_name} directory found at {run_dir} (got a file; pass a run "
            f"directory containing {checkpoints_name}/ instead)."
        )
    raise FileNotFoundError(
        f"No {checkpoints_name} directory found in {run_dir} or its subdirectories."
    )
