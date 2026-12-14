"""Unit tests for canonical amino acid vocabulary and tokenization."""

import numpy as np
import pytest

from tinyprot.data import vocab


def test_vocab_constants_and_indices():
    assert len(vocab.AMINO_ACIDS) == 20
    assert vocab.NUM_AA == 20
    assert vocab.MASK_ID == 20
    assert vocab.PAD_ID == 21
    assert vocab.BOS_ID == 22
    assert vocab.EOS_ID == 23
    assert vocab.VOCAB_SIZE == 24
    assert len(set(vocab.AMINO_ACIDS)) == 20
    for idx, aa in enumerate(vocab.AMINO_ACIDS):
        assert vocab.AA_TO_ID[aa] == idx
        assert vocab.ID_TO_AA[idx] == aa


@pytest.mark.parametrize(
    ("seq", "expected"),
    (
        ("ACDEFGHIKLMNPQRSTVWY", True),
        ("M", True),
        ("", False),
        ("MKTLLVX", False),
        ("mktllv", False),
        ("MKT*LLV", False),
        ("MKTU", False),
    ),
)
def test_is_canonical_sequence(seq: str, *, expected: bool):
    assert vocab.is_canonical_sequence(seq) is expected


def test_encode_and_decode_round_trip():
    seq = "ACDEFGHIKLMNPQRSTVWY"
    tokens = vocab.encode_sequence(seq)

    assert tokens.dtype == np.int32
    assert tokens.shape == (len(seq) + 2,)
    assert int(tokens[0]) == vocab.BOS_ID
    assert int(tokens[-1]) == vocab.EOS_ID
    assert np.array_equal(tokens[1:-1], np.arange(20, dtype=np.int32))
    assert vocab.decode_tokens(tokens) == seq


def test_decode_strips_specials_and_renders_mask_as_x():
    tokens = np.array(
        [
            vocab.BOS_ID,
            vocab.AA_TO_ID["M"],
            vocab.MASK_ID,
            vocab.AA_TO_ID["K"],
            vocab.MASK_ID,
            vocab.EOS_ID,
            vocab.PAD_ID,
            vocab.PAD_ID,
        ],
        dtype=np.int32,
    )
    assert vocab.decode_tokens(tokens) == "MXKX"


@pytest.mark.parametrize("bad_seq", ("", "MKT1", "MKTX", "mkt"))
def test_encode_rejects_invalid_sequences(bad_seq: str):
    with pytest.raises(ValueError, match=r"Non-canonical|non-empty"):
        vocab.encode_sequence(bad_seq)


def test_decode_rejects_non_1d_and_out_of_range():
    with pytest.raises(ValueError, match="Expected 1D"):
        vocab.decode_tokens(np.zeros((2, 3), dtype=np.int32))

    with pytest.raises(ValueError, match="out of range"):
        vocab.decode_tokens(np.array([0, vocab.VOCAB_SIZE], dtype=np.int32))

    with pytest.raises(ValueError, match="out of range"):
        vocab.decode_tokens(np.array([-1], dtype=np.int32))
