"""Registered JAX PyTree batch types and static-bucket collation."""

from collections.abc import Sequence
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import vocab


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ProteinExample:
    """Unpadded single protein example ready for bucketed collation.

    Attributes:
        tokens: 1D ``int32`` token array ``[BOS] + aa_ids + [EOS]``.
        cond_cont: 1D ``float32`` array of z-scored continuous properties.
        cond_cont_mask: 1D ``bool`` array marking observed continuous properties.
        cond_cat: 1D ``int32`` array ``[superkingdom_id, fold_family_id]``.
    """

    tokens: np.ndarray
    cond_cont: np.ndarray
    cond_cont_mask: np.ndarray
    cond_cat: np.ndarray


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ProteinBatch:
    """Padded batch of protein sequences and conditioning targets as a JAX PyTree.

    Attributes:
        tokens: Token IDs ``[BOS] + residues + [EOS] + [PAD]...``.
        seq_mask: ``True`` on ``[BOS]..[EOS]``, ``False`` on ``[PAD]``.
        residue_mask: ``True`` on residue positions, ``False`` on
            ``[BOS]``, ``[EOS]``, and ``[PAD]``.
        lengths: Unpadded token length per sequence including ``[BOS]`` and ``[EOS]``.
        cond_cont: Z-scored continuous properties, ``0.0`` where masked.
        cond_cont_mask: ``True`` where each continuous property is observed.
        cond_cat: Categorical conditioning IDs ``[superkingdom_id, fold_family_id]``.
    """

    tokens: jt.Int[jt.Array, "batch seq"]
    seq_mask: jt.Bool[jt.Array, "batch seq"]
    residue_mask: jt.Bool[jt.Array, "batch seq"]
    lengths: jt.Int[jt.Array, "batch"]  # noqa: F821
    cond_cont: jt.Float[jt.Array, "batch num_cont"]
    cond_cont_mask: jt.Bool[jt.Array, "batch num_cont"]
    cond_cat: jt.Int[jt.Array, "batch 2"]


def select_bucket(token_len: int, buckets: Sequence[int]) -> int:
    """Returns the smallest bucket length in ``buckets`` that fits ``token_len``.

    Args:
        token_len: Total sequence length in tokens (including ``[BOS]``/``[EOS]``).
        buckets: Strictly ascending positive static bucket lengths.

    Returns:
        Smallest bucket ``b >= token_len``.

    Raises:
        ValueError: If ``buckets`` is invalid, ``token_len <= 0``, or
            ``token_len`` exceeds the largest bucket.
    """
    validated_buckets = config_lib.validate_buckets(buckets)
    if token_len <= 0:
        raise ValueError(f"token_len must be positive, got {token_len}.")

    for bucket in validated_buckets:
        if token_len <= bucket:
            return bucket
    raise ValueError(f"token_len ({token_len}) exceeds largest bucket ({validated_buckets[-1]}).")


def _extract_example_arrays(
    example: ProteinExample,
    *,
    idx: int,
    pad_len: int,
    num_cont: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validates and converts one ``ProteinExample`` into typed NumPy arrays."""
    tok = np.asarray(example.tokens, dtype=np.int32)
    if tok.ndim != 1:
        raise ValueError(f"Example {idx} tokens must be 1D, got shape {tok.shape}.")
    length = tok.shape[0]
    if length == 0 or length > pad_len:
        raise ValueError(f"Example {idx} token length ({length}) must be in [1, {pad_len}].")

    cont = np.asarray(example.cond_cont, dtype=np.float32)
    cont_mask = np.asarray(example.cond_cont_mask, dtype=bool)
    cat = np.asarray(example.cond_cat, dtype=np.int32)
    if cont.shape != (num_cont,) or cont_mask.shape != (num_cont,):
        raise ValueError(
            f"Example {idx} cond_cont/mask shapes {cont.shape}/{cont_mask.shape} "
            f"do not match expected ({num_cont},)."
        )
    if cat.shape != (2,):
        raise ValueError(f"Example {idx} cond_cat must have shape (2,), got {cat.shape}.")
    return tok, cont, cont_mask, cat


def collate_examples(examples: Sequence[ProteinExample], pad_len: int) -> ProteinBatch:
    """Pads a sequence of ``ProteinExample`` instances into a ``ProteinBatch``.

    Args:
        examples: Non-empty sequence of unpadded protein examples.
        pad_len: Target static sequence length to pad to.

    Returns:
        ``ProteinBatch`` with arrays backed by JAX arrays.

    Raises:
        ValueError: If ``examples`` is empty, ``pad_len <= 0``, or example shapes
            are inconsistent or exceed ``pad_len``.
    """
    if not examples:
        raise ValueError("Cannot collate an empty sequence of examples.")
    if pad_len <= 0:
        raise ValueError(f"pad_len must be positive, got {pad_len}.")

    first_cont = np.asarray(examples[0].cond_cont, dtype=np.float32)
    if first_cont.ndim != 1:
        raise ValueError(f"Expected 1D cond_cont, got shape {first_cont.shape}.")
    num_cont = first_cont.shape[0]
    batch_size = len(examples)

    tokens = np.full((batch_size, pad_len), vocab.PAD_ID, dtype=np.int32)
    seq_mask = np.zeros((batch_size, pad_len), dtype=bool)
    lengths = np.empty(batch_size, dtype=np.int32)
    cond_cont = np.zeros((batch_size, num_cont), dtype=np.float32)
    cond_cont_mask = np.zeros((batch_size, num_cont), dtype=bool)
    cond_cat = np.empty((batch_size, 2), dtype=np.int32)

    for idx, example in enumerate(examples):
        tok, cont, cont_mask, cat = _extract_example_arrays(
            example, idx=idx, pad_len=pad_len, num_cont=num_cont
        )
        length = tok.shape[0]
        tokens[idx, :length] = tok
        seq_mask[idx, :length] = True
        lengths[idx] = length
        cond_cont_mask[idx] = cont_mask
        cond_cont[idx] = np.where(cont_mask, cont, np.float32(0.0))
        cond_cat[idx] = cat

    residue_mask = (
        seq_mask & (tokens != vocab.BOS_ID) & (tokens != vocab.EOS_ID) & (tokens != vocab.PAD_ID)
    )

    return ProteinBatch(
        tokens=jnp.asarray(tokens, dtype=jnp.int32),
        seq_mask=jnp.asarray(seq_mask, dtype=bool),
        residue_mask=jnp.asarray(residue_mask, dtype=bool),
        lengths=jnp.asarray(lengths, dtype=jnp.int32),
        cond_cont=jnp.asarray(cond_cont, dtype=jnp.float32),
        cond_cont_mask=jnp.asarray(cond_cont_mask, dtype=bool),
        cond_cat=jnp.asarray(cond_cat, dtype=jnp.int32),
    )
