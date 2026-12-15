"""Unit tests for ProteinBatch PyTree, bucket selection, and collation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import jaxtypes as jt
from tinyprot.data import batch, vocab


def _make_example(
    seq: str,
    *,
    cond_cont: tuple[float, ...] = (0.1, -0.2, 0.3, 0.4, -0.5, 0.6),
    cond_cont_mask: tuple[bool, ...] = (True, True, True, True, True, True),
    cond_cat: tuple[int, int] = (1, 10),
) -> batch.ProteinExample:
    return batch.ProteinExample(
        tokens=vocab.encode_sequence(seq),
        cond_cont=np.array(cond_cont, dtype=np.float32),
        cond_cont_mask=np.array(cond_cont_mask, dtype=bool),
        cond_cat=np.array(cond_cat, dtype=np.int32),
    )


@pytest.mark.parametrize(
    ("token_len", "expected"),
    (
        (1, 128),
        (128, 128),
        (129, 256),
        (256, 256),
        (385, 512),
        (512, 512),
    ),
)
def test_select_bucket(token_len: int, expected: int):
    assert batch.select_bucket(token_len, (128, 256, 384, 512)) == expected


@pytest.mark.parametrize(
    ("token_len", "buckets", "match"),
    (
        (10, (), "non-empty"),
        (10, (0, 128), "must be positive"),
        (10, (256, 128), "strictly sorted"),
        (0, (128, 256), "must be positive"),
        (513, (128, 256, 384, 512), "exceeds largest bucket"),
    ),
)
def test_select_bucket_validation(token_len: int, buckets: tuple[int, ...], match: str):
    with pytest.raises(ValueError, match=match):
        batch.select_bucket(token_len, buckets)


def test_collate_examples_masks_padding_and_zeroes_unobserved_cond():
    ex1 = _make_example(
        "MKT",
        cond_cont=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        cond_cont_mask=(True, False, True, False, True, True),
        cond_cat=(1, 42),
    )
    ex2 = _make_example("ACDEF", cond_cat=(3, 0))

    collated = batch.collate_examples([ex1, ex2], pad_len=10)

    assert collated.tokens.shape == (2, 10)
    assert collated.tokens.dtype == jnp.int32
    assert collated.seq_mask.dtype == jnp.bool_
    assert collated.residue_mask.dtype == jnp.bool_
    assert collated.cond_cont.dtype == jnp.float32
    assert collated.cond_cat.dtype == jnp.int32

    assert np.array_equal(np.asarray(collated.lengths), np.array([5, 7], dtype=np.int32))
    # First sequence: [BOS, M, K, T, EOS, PAD, PAD, PAD, PAD, PAD]
    assert np.array_equal(
        np.asarray(collated.seq_mask[0]),
        np.array([True, True, True, True, True, False, False, False, False, False]),
    )
    assert np.array_equal(
        np.asarray(collated.residue_mask[0]),
        np.array([False, True, True, True, False, False, False, False, False, False]),
    )
    assert np.all(np.asarray(collated.tokens[0, 5:]) == vocab.PAD_ID)
    assert np.all(np.asarray(collated.tokens[1, 7:]) == vocab.PAD_ID)

    # Masked continuous values must be zeroed.
    assert np.allclose(
        np.asarray(collated.cond_cont[0]),
        np.array([1.0, 0.0, 3.0, 0.0, 5.0, 6.0], dtype=np.float32),
    )
    assert np.array_equal(np.asarray(collated.cond_cat), np.array([[1, 42], [3, 0]]))


def test_protein_batch_pytree_and_jit():
    collated = batch.collate_examples([_make_example("MKT"), _make_example("ACDE")], pad_len=8)

    leaves, treedef = jax.tree_util.tree_flatten(collated)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(restored, batch.ProteinBatch)
    assert np.array_equal(np.asarray(restored.tokens), np.asarray(collated.tokens))

    @jax.jit
    def count_residues(b: batch.ProteinBatch) -> jt.Array:
        return jnp.sum(b.residue_mask, axis=-1)

    counts = count_residues(collated)
    assert np.array_equal(np.asarray(counts), np.array([3, 4]))


def test_protein_batch_runtime_typecheck_rejects_bad_shape():
    with pytest.raises(jt.TypeCheckError):
        batch.ProteinBatch(
            tokens=jnp.zeros((2, 8), dtype=jnp.int32),
            seq_mask=jnp.ones((2, 8), dtype=bool),
            residue_mask=jnp.ones((2, 8), dtype=bool),
            lengths=jnp.array([8, 8], dtype=jnp.int32),
            cond_cont=jnp.zeros((2, 6), dtype=jnp.float32),
            cond_cont_mask=jnp.ones((2, 6), dtype=bool),
            cond_cat=jnp.zeros((2, 3), dtype=jnp.int32),
        )


def test_collate_examples_validation():
    ex = _make_example("ACDEFG")  # 8 tokens with BOS/EOS
    with pytest.raises(ValueError, match="empty"):
        batch.collate_examples([], pad_len=8)
    with pytest.raises(ValueError, match="pad_len must be positive"):
        batch.collate_examples([ex], pad_len=0)
    with pytest.raises(ValueError, match="token length"):
        batch.collate_examples([ex], pad_len=7)
